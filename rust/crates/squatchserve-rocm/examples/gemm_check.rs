//! How often does a backend's bf16 matrix product differ from the exactly
//! rounded result (sum in f64, then rounded to bf16)? With float32
//! accumulation it should be well under 1% of outputs, each by one bf16 step.
//!   cargo run --release -p squatchserve-rocm --example gemm_check
use squatchserve_core::backend::*;
use squatchserve_core::numerics::{bf16_to_f32, f32_to_bf16_bits as f32_to_bf16};

fn main() {
    let be = squatchserve_rocm::RocmBackend::new().unwrap();
    let mut seed = 12345u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    for &(n, m, k) in &[(1usize, 512usize, 2048usize), (16, 512, 2048), (64, 1024, 2048), (300, 512, 4096), (2048, 256, 2048), (2048, 512, 8192)] {
        let x: Vec<u16> = (0..n * k).map(|_| f32_to_bf16(rnd() * 2.0)).collect();
        let w: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(rnd() * 0.05)).collect();
        let xt = be.upload(HostData::Bf16(&x), &[n, k]).unwrap();
        let wt = LinearWeight::Bf16(be.upload(HostData::Bf16(&w), &[m, k]).unwrap());
        let y = be.to_host_f32(&be.linear(&xt, &wt).unwrap()).unwrap();
        let (mut off1, mut worse) = (0usize, 0usize);
        for r in 0..n {
            for c in 0..m {
                let mut s = 0f64;
                for i in 0..k {
                    s += bf16_to_f32(x[r * k + i]) as f64 * bf16_to_f32(w[c * k + i]) as f64;
                }
                let exact = f32_to_bf16(s as f32);
                let got = f32_to_bf16(y[r * m + c]);
                let d = (exact as i32 - got as i32).abs();
                if d == 1 { off1 += 1 } else if d > 1 { worse += 1 }
            }
        }
        let t = (n * m) as f64;
        println!("n {n:>5} m {m:>5} k {k:>5}: {:.3}% one bf16 step off, {:.3}% more", 100.0 * off1 as f64 / t, 100.0 * worse as f64 / t);
    }
}
