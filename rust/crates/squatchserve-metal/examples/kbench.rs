//! Kernel speed for the decode-time matrix-vector shapes of Qwen4-35B-A3B
//! (one token): time per call and effective weight bandwidth.

// The Metal backend exists only on macOS; elsewhere this example is a stub
// (so `cargo build --workspace --all-targets` works on every machine).
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("this example needs macOS (the Metal backend)");
}

#[cfg(target_os = "macos")]
fn main() {
    mac::main()
}

#[cfg(target_os = "macos")]
mod mac {
use squatchserve_core::backend::*;
use std::time::Instant;

pub fn main() {
    let be = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let mut seed = 1u64;
    let mut bytes = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 56) as u8
            })
            .collect()
    };
    // warm the GPU clock up first
    {
        let v: Vec<u16> = vec![0x3F80; 4096 * 4096];
        let w = LinearWeight::Bf16(be.upload(HostData::Bf16(&v), &[4096, 4096]).unwrap());
        let x = be.upload(HostData::Bf16(&v[..4096 * 64]), &[64, 4096]).unwrap();
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 {
            let _ = be.linear(&x, &w).unwrap();
            be.synchronize().unwrap();
        }
    }
    if std::env::args().nth(1).as_deref() == Some("bw") {
        // kbench bw: the GPU's memory bandwidth as our kernels see it:
        // a 1 GiB row copy (read + write) and a 1 GiB bf16 matrix-vector
        // product (read only), each the middle of 9 timed calls
        let (r, c) = (65536usize, 8192usize);
        let a = be.zeros(DType::BF16, &[r, c]).unwrap();
        let b = be.zeros(DType::BF16, &[r, c]).unwrap();
        let w = LinearWeight::Bf16(be.zeros(DType::BF16, &[r, c]).unwrap());
        let x = be.zeros(DType::BF16, &[1, c]).unwrap();
        let gib = (r * c * 2) as f64;
        let time = |f: &mut dyn FnMut()| -> f64 {
            f();
            be.synchronize().unwrap();
            let mut v: Vec<f64> = (0..9)
                .map(|_| {
                    let _ = be.take_gpu_seconds();
                    f();
                    be.synchronize().unwrap();
                    be.take_gpu_seconds()
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v[4]
        };
        let tc = time(&mut || be.copy_rows(&b, 0, &a, 0, r).unwrap());
        let tg = time(&mut || {
            let _ = be.linear(&x, &w).unwrap();
        });
        println!("copy 1 GiB:          {:>7.2} ms GPU, {:>5.0} GB/s (read + write)", tc * 1e3, 2.0 * gib / tc / 1e9);
        println!("bf16 gemv 1 GiB:     {:>7.2} ms GPU, {:>5.0} GB/s (read)", tg * 1e3, gib / tg / 1e9);
        return;
    }
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    // (name, out, in, bits; 16 = bf16)
    // the real decode shapes of the Unsloth MLX checkpoint (most dense
    // weights are 8-bit there; routed experts 4-bit gate/up)
    let shapes = [
        ("dn in_qkv 8-bit", 8192usize, 2048usize, 8usize),
        ("dn in_z 8-bit", 4096, 2048, 8),
        ("dn out 8-bit", 2048, 4096, 8),
        ("hc down 8-bit", 260, 8192, 8),
        ("hc up 8-bit", 8192, 256, 8),
        ("attn q 8-bit", 8192, 2048, 8),
        ("attn k 8-bit", 512, 2048, 8),
        ("shared gate 8-bit", 512, 2048, 8),
        ("shared down 8-bit", 2048, 512, 8),
        ("expert gate 4-bit", 512, 2048, 4),
        ("router bf16", 256, 2048, 16),
        ("lm head 8-bit", 248320, 2048, 8),
    ];
    for (name, m, k, bits) in shapes {
        let xb: Vec<u16> = (0..rows * k).map(|i| squatchserve_core::numerics::f32_to_bf16_bits(((i * 7919) % 200) as f32 / 100.0 - 1.0)).collect();
        let x = be.upload(HostData::Bf16(&xb), &[rows, k]).unwrap();
        // enough copies of the weight that they can't all sit in the GPU's caches
        let one = if bits == 16 { m * k * 2 } else { m * k * bits / 8 + m * k / 64 * 4 };
        let copies = (1usize << 30).div_ceil(one).clamp(1, 512);
        let mut ws = Vec::new();
        let mut wbytes = 0;
        for _ in 0..copies {
            let (w, wb) = if bits == 16 {
                let v: Vec<u16> = bytes(m * k * 2).chunks(2).map(|c| (c[0] as u16 & 0x3F) | 0x3C00).collect();
                (LinearWeight::Bf16(be.upload(HostData::Bf16(&v), &[m, k]).unwrap()), m * k * 2)
            } else {
                let g = m * k / 64;
                let sc: Vec<u16> = (0..g).map(|_| squatchserve_core::numerics::f32_to_bf16_bits(0.01)).collect();
                let bi: Vec<u16> = (0..g).map(|_| squatchserve_core::numerics::f32_to_bf16_bits(-0.05)).collect();
                (
                    LinearWeight::Affine {
                        w: be.upload(HostData::U8(&bytes(m * k * bits / 8)), &[m, k * bits / 8]).unwrap(),
                        scales: be.upload(HostData::Bf16(&sc), &[m, k / 64]).unwrap(),
                        biases: be.upload(HostData::Bf16(&bi), &[m, k / 64]).unwrap(),
                        bits,
                        group: 64,
                        out: m,
                        inp: k,
                    },
                    m * k * bits / 8 + g * 4,
                )
            };
            ws.push(w);
            wbytes = wb;
        }
        for w in &ws {
            let _ = be.linear(&x, w).unwrap();
        }
        be.synchronize().unwrap();
        let n = 200;
        let _ = be.take_gpu_seconds();
        let t = Instant::now();
        for i in 0..n {
            let _ = be.linear(&x, &ws[i % ws.len()]).unwrap();
        }
        be.synchronize().unwrap();
        let wall = t.elapsed().as_secs_f64() / n as f64;
        let gpu = be.take_gpu_seconds() / n as f64;
        println!("{name:<20} {m:>6}x{k:<5} {:>8.1} µs GPU ({:>8.1} µs wall)  {:>6.0} GB/s", gpu * 1e6, wall * 1e6, wbytes as f64 / gpu / 1e9);
    }
    // routed experts as decoding runs them (rows 1 only): route 8 of 256,
    // gate/up 4-bit 512x2048, down 5-bit 2048x512; 64 different router
    // rows in turn, so the experts read change from call to call
    if rows == 1 {
        let (ne, inter, hid) = (256usize, 512usize, 2048usize);
        let aff = |be: &squatchserve_metal::MetalBackend, m: usize, k: usize, bits: usize, raw: Vec<u8>| {
            let g = m * k / 64;
            let sc: Vec<u16> = (0..g).map(|_| squatchserve_core::numerics::f32_to_bf16_bits(0.01)).collect();
            let bi: Vec<u16> = (0..g).map(|_| squatchserve_core::numerics::f32_to_bf16_bits(-0.05)).collect();
            LinearWeight::Affine {
                w: be.upload(HostData::U8(&raw), &[m, k * bits / 8]).unwrap(),
                scales: be.upload(HostData::Bf16(&sc), &[m, k / 64]).unwrap(),
                biases: be.upload(HostData::Bf16(&bi), &[m, k / 64]).unwrap(),
                bits,
                group: 64,
                out: m,
                inp: k,
            }
        };
        let mut ex = Vec::new();
        for _ in 0..ne {
            let (g, u, d) = (bytes(inter * hid / 2), bytes(inter * hid / 2), bytes(hid * inter * 5 / 8));
            ex.push(Expert { gate: aff(&be, inter, hid, 4, g), up: aff(&be, inter, hid, 4, u), down: aff(&be, hid, inter, 5, d) });
        }
        let es = be.prepare_experts(ex).unwrap();
        let xb: Vec<u16> = (0..hid).map(|i| squatchserve_core::numerics::f32_to_bf16_bits(((i * 7919) % 200) as f32 / 100.0 - 1.0)).collect();
        let x = be.upload(HostData::Bf16(&xb), &[1, hid]).unwrap();
        let ls: Vec<Tensor> = (0..64)
            .map(|_| {
                let l: Vec<u16> = bytes(ne).iter().map(|&b| squatchserve_core::numerics::f32_to_bf16_bits(b as f32 / 64.0 - 2.0)).collect();
                be.upload(HostData::Bf16(&l), &[1, ne]).unwrap()
            })
            .collect();
        for l in &ls {
            let _ = be.moe_routed(&x, l, &es, 8, true).unwrap();
        }
        be.synchronize().unwrap();
        let n = 200;
        let _ = be.take_gpu_seconds();
        let t = Instant::now();
        for i in 0..n {
            let _ = be.moe_routed(&x, &ls[i % ls.len()], &es, 8, true).unwrap();
        }
        be.synchronize().unwrap();
        let wall = t.elapsed().as_secs_f64() / n as f64;
        let gpu = be.take_gpu_seconds() / n as f64;
        let gb = 8.0 * ((2 * (inter * hid / 2) + hid * inter * 5 / 8) + 3 * (inter * hid / 64) * 4) as f64;
        println!("{:<20} {:>12} {:>8.1} µs GPU ({:>8.1} µs wall)  {:>6.0} GB/s", "routed experts", "8 of 256", gpu * 1e6, wall * 1e6, gb / gpu / 1e9);
    }
}
}
