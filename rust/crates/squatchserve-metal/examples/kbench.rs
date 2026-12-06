//! Kernel speed for the decode-time matrix-vector shapes of Qwen4-35B-A3B
//! (one token): time per call and effective weight bandwidth.
use squatchserve_core::backend::*;
use std::time::Instant;

fn main() {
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
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    // (name, out, in, bits; 16 = bf16)
    let shapes = [
        ("in_qkv 4-bit", 8192usize, 2048usize, 4usize),
        ("out_proj 8-bit", 2048, 4096, 8),
        ("hyper down 4-bit", 260, 8192, 4),
        ("hyper up 4-bit", 8192, 512, 4),
        ("router bf16", 256, 2048, 16),
        ("q_proj 4-bit", 8192, 2048, 4),
        ("shared gate 4-bit", 512, 2048, 4),
        ("lm head 8-bit", 248320, 2048, 8),
    ];
    for (name, m, k, bits) in shapes {
        let xb: Vec<u16> = (0..rows * k).map(|i| squatchserve_core::numerics::f32_to_bf16_bits(((i * 7919) % 200) as f32 / 100.0 - 1.0)).collect();
        let x = be.upload(HostData::Bf16(&xb), &[rows, k]).unwrap();
        let (w, wbytes) = if bits == 16 {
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
        for _ in 0..5 {
            let _ = be.linear(&x, &w).unwrap();
        }
        be.synchronize().unwrap();
        let n = 200;
        let _ = be.take_gpu_seconds();
        let t = Instant::now();
        for _ in 0..n {
            let _ = be.linear(&x, &w).unwrap();
        }
        be.synchronize().unwrap();
        let wall = t.elapsed().as_secs_f64() / n as f64;
        let gpu = be.take_gpu_seconds() / n as f64;
        println!("{name:<20} {m:>6}x{k:<5} {:>8.1} µs GPU ({:>8.1} µs wall)  {:>6.0} GB/s", gpu * 1e6, wall * 1e6, wbytes as f64 / gpu / 1e9);
    }
}
