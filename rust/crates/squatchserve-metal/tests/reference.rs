//! The Metal backend against the CPU reference (op by op) and against the
//! PyTorch reference (the shared suite).
//!   cargo test -p squatchserve-metal --release                        # ops vs CPU (seconds)
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> \
//!     cargo test -p squatchserve-metal --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_metal() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_metal::MetalBackend::new().expect("open the metal device");
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the metal backend does not match the reference");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Metal ops differ from the CPU backend");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn mlx_quantized_ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run_affine(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Metal affine ops differ from the CPU backend");
}

/// Long key lists take the split (flash-decoding) path; compare with the CPU.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn long_attention_matches_the_cpu_backend() {
    use squatchserve_core::backend::*;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let (h, hkv, hd, cap) = (16usize, 2usize, 256usize, 3000usize);
    let mut seed = 7u64;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                squatchserve_core::numerics::f32_to_bf16_bits(((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0)
            })
            .collect()
    };
    let (k, v) = (rnd(cap * hkv * hd), rnd(cap * hkv * hd));
    let groups: Vec<u32> = (0..700u32).filter(|g| g % 3 != 1).collect();
    // 2 queries: the decoding (split) kernel; 24: the prompt kernel
    for nq in [2usize, 24] {
        let q = rnd(nq * h * hd);
        let queries: Vec<AttnQuery> = (0..nq)
            .map(|j| match j % 3 {
                0 => AttnQuery { pos: 2047 - j, keys: KeySelection::Causal },
                1 => AttnQuery { pos: 2999 - j, keys: KeySelection::Groups(Arc::new(groups.clone())) },
                _ => AttnQuery { pos: 5 + 37 * j, keys: KeySelection::Causal },
            })
            .collect();
        let run = |be: &dyn Backend| -> Vec<f32> {
            let kt = be.upload(HostData::Bf16(&k), &[cap, hkv * hd]).unwrap();
            let vt = be.upload(HostData::Bf16(&v), &[cap, hkv * hd]).unwrap();
            let qt = be.upload(HostData::Bf16(&q), &[nq, h * hd]).unwrap();
            let o = be.attention(&qt, &kt, &vt, &queries, h, hkv, hd, 4, 0.0625).unwrap();
            be.to_host_f32(&o).unwrap()
        };
        let (a, b) = (run(&gpu), run(&cpu));
        if nq == 24 {
            // the shared-head prompt kernel gives exactly what the per-head one gives
            // SAFETY (set_var): this test is the only one in the binary that reads this variable.
            unsafe { std::env::set_var("SQUATCHSERVE_ATTN_SIMPLE", "1") };
            let simple = run(&gpu);
            unsafe { std::env::remove_var("SQUATCHSERVE_ATTN_SIMPLE") };
            let same = a.iter().zip(&simple).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            assert_eq!(same, a.len(), "prompt attention kernels differ in {} values", a.len() - same);
        }
        let off = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() > (x.abs().max(y.abs()) * (1.0 / 128.0)).max(1e-3)).count();
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("attention {nq} queries: {off} of {} values off by more than a bf16 step (largest difference {worst})", a.len());
        assert!(off * 200 <= a.len(), "{nq} queries: {off} of {} values differ", a.len());
    }
}
