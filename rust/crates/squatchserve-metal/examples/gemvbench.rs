//! Decode matrix-vector kernels on the real Qwen4-35B-A3B (Unsloth MLX)
//! 8-bit shapes, run back to back as decoding runs them (a serial encoder:
//! each call waits for the one before): the best of 4 median GPU times per
//! call, effective weight bandwidth, for the lean several-row kernels
//! ("new", `MetalBackend::set_gemv_lean(true)`) against gemv_aff ("old"),
//! and how many outputs have the same bf16 bits (all should).
//!
//! usage: gemvbench [rows]   (input rows, 1..8; at 1 row both are gemv_aff)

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
    use squatchserve_core::numerics::f32_to_bf16_bits;

    pub fn main() {
        let be = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
        be.set_concurrent(false).unwrap();
        let set = |on: bool| be.set_gemv_lean(on);
        let mut mismatched = false;
        let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1).clamp(1, 8);
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        // (name, out, in, calls per token in the real model)
        let shapes = [
            ("hc down (+inject)", 260usize, 8192usize, 80usize),
            ("hc up", 8192, 256, 80),
            ("dn in_qkv", 8192, 2048, 30),
            ("dn in_z", 4096, 2048, 30),
            ("dn in_b / in_a", 32, 2048, 60),
            ("dn out", 2048, 4096, 30),
            ("attn q", 8192, 2048, 10),
            ("attn k / v", 512, 2048, 20),
            ("attn idx_qk", 640, 2048, 10),
            ("attn o", 2048, 4096, 10),
            ("shared gate / up", 512, 2048, 80),
            ("shared down", 2048, 512, 40),
            ("lm head", 248320, 2048, 1),
        ];
        let mut tot_old = 0.0;
        let mut tot_new = 0.0;
        for (name, m, k, per_tok) in shapes {
            let xb: Vec<u16> = (0..rows * k).map(|_| f32_to_bf16_bits((rnd() % 2000) as f32 / 1000.0 - 1.0)).collect();
            let x = be.upload(HostData::Bf16(&xb), &[rows, k]).unwrap();
            let one = m * k + m * k / 64 * 4;
            let copies = (1usize << 30).div_ceil(one).clamp(1, 256);
            let mut ws = Vec::new();
            for _ in 0..copies {
                let q: Vec<u8> = (0..m * k).map(|_| rnd() as u8).collect();
                let sc: Vec<u16> = (0..m * k / 64).map(|_| f32_to_bf16_bits(0.002 + (rnd() % 100) as f32 * 1e-4)).collect();
                let bi: Vec<u16> = (0..m * k / 64).map(|_| f32_to_bf16_bits(-0.2 + (rnd() % 100) as f32 * 1e-3)).collect();
                ws.push(LinearWeight::Affine {
                    w: be.upload(HostData::U8(&q), &[m, k]).unwrap(),
                    scales: be.upload(HostData::Bf16(&sc), &[m, k / 64]).unwrap(),
                    biases: be.upload(HostData::Bf16(&bi), &[m, k / 64]).unwrap(),
                    bits: 8,
                    group: 64,
                    out: m,
                    inp: k,
                });
            }
            // value check on the first copy
            set(false);
            let a = be.to_host_f32(&be.linear(&x, &ws[0]).unwrap()).unwrap();
            set(true);
            let b = be.to_host_f32(&be.linear(&x, &ws[0]).unwrap()).unwrap();
            let (mut maxd, mut maxrel, mut same) = (0.0f32, 0.0f32, 0usize);
            for (p, q) in a.iter().zip(&b) {
                let d = (p - q).abs();
                maxd = maxd.max(d);
                maxrel = maxrel.max(d / p.abs().max(1e-3));
                if f32_to_bf16_bits(*p) == f32_to_bf16_bits(*q) {
                    same += 1;
                }
            }
            let time = |on: bool| -> f64 {
                set(on);
                let calls = 64usize;
                let mut v: Vec<f64> = (0..7)
                    .map(|rep| {
                        be.synchronize().unwrap();
                        let _ = be.take_gpu_seconds();
                        for i in 0..calls {
                            let _ = be.linear(&x, &ws[(rep * calls + i) % ws.len()]).unwrap();
                        }
                        be.synchronize().unwrap();
                        be.take_gpu_seconds() / calls as f64
                    })
                    .collect();
                v.sort_by(f64::total_cmp);
                v[3]
            };
            // warm-up, then alternate to even out clock changes
            let _ = time(false);
            let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
            for _ in 0..4 {
                t_old = t_old.min(time(false));
                t_new = t_new.min(time(true));
            }
            let gb = one as f64 / 1e9;
            tot_old += t_old * per_tok as f64;
            tot_new += t_new * per_tok as f64;
            println!(
                "{name:<18} {m:>6}x{k:<5} old {:>7.1} µs {:>4.0} GB/s   new {:>7.1} µs {:>4.0} GB/s   same bf16 {same}/{}  max diff {maxd:.2e} (rel {maxrel:.1e})",
                t_old * 1e6,
                gb / t_old,
                t_new * 1e6,
                gb / t_new,
                a.len()
            );
            mismatched |= same != a.len();
        }
        set(false);
        println!("per token (these calls): old {:.2} ms, new {:.2} ms", tot_old * 1e3, tot_new * 1e3);
        if mismatched {
            eprintln!("the lean kernel's bits differ from gemv_aff");
            std::process::exit(1);
        }
    }
}
