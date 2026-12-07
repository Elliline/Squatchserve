//! The Vulkan backend against the CPU backend (op by op) and against the
//! shared PyTorch reference (the whole model):
//!   cargo test -p squatchserve-vulkan --release -- --ignored --nocapture
//!   (the suite needs SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder>)

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the vulkan device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_vulkan() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_vulkan::VulkanBackend::new().expect("open the vulkan device");
    eprintln!("{}", backend.describe());
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the vulkan backend does not match the reference");
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    eprintln!("{}", gpu.describe());
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Vulkan ops differ from the CPU backend");
}

/// How far the prompt-sized product is from the exact answer, with the matrix
/// units (f16 cooperative matrices) and without (SQUATCHSERVE_VK_COOPMAT=0):
/// outputs whose bf16 rounding differs from the float64 sum's, rounded.
/// Model-like activations (norm-sized rows with a few large values) and
/// weights; k = 2048 and 4096.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn matrix_units_accuracy() {
    use squatchserve_core::backend::{Backend, HostData, LinearWeight};
    use squatchserve_core::numerics::{bf16_to_f32, f32_to_bf16_bits, round_bf16_f64};
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let normal = |r: &mut dyn FnMut() -> f64| (-2.0 * r().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * r()).cos();
    let run = |coopmat: bool, x: &[u16], w: &[u16], n: usize, m: usize, k: usize| -> Vec<f32> {
        // SAFETY: tests in this file don't read the environment concurrently with this.
        unsafe { std::env::set_var("SQUATCHSERVE_VK_COOPMAT", if coopmat { "1" } else { "0" }) };
        let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
        let xt = gpu.upload(HostData::Bf16(x), &[n, k]).unwrap();
        let wt = LinearWeight::Bf16(gpu.upload(HostData::Bf16(w), &[m, k]).unwrap());
        let y = gpu.linear(&xt, &wt).unwrap();
        gpu.to_host_f32(&y).unwrap()
    };
    for k in [2048usize, 4096] {
        let (n, m) = (256usize, 512usize);
        let mut x = vec![0u16; n * k];
        for (i, v) in x.iter_mut().enumerate() {
            let big = i % 97 == 0;
            *v = f32_to_bf16_bits((normal(&mut rnd) * if big { 20.0 } else { 0.7 }) as f32);
        }
        let w: Vec<u16> = (0..m * k).map(|_| f32_to_bf16_bits((normal(&mut rnd) * 0.02) as f32)).collect();
        let mut truth = vec![0f64; n * m];
        for r in 0..n {
            for c in 0..m {
                let mut s = 0f64;
                for j in 0..k {
                    s += bf16_to_f32(x[r * k + j]) as f64 * bf16_to_f32(w[c * k + j]) as f64;
                }
                truth[r * m + c] = round_bf16_f64(s);
            }
        }
        let mut flips = [0usize; 2];
        for cm in [false, true] {
            let y = run(cm, &x, &w, n, m, k);
            flips[cm as usize] = y.iter().zip(&truth).filter(|(a, b)| **a as f64 != **b).count();
            eprintln!("k {k}: {} {} of {} outputs differ from the exact sum after rounding", if cm { "matrix units" } else { "fma kernel  " }, flips[cm as usize], n * m);
        }
        // (on a GPU without f16 cooperative matrices both runs use the fma kernel)
        assert!(flips[1] <= flips[0], "the matrix units are less accurate than the fma kernel");
    }
}

/// Lossy weight formats against the exact model (perplexity, KL, top-1,
/// fact answers) and their recorded baselines; see squatchserve_core::quality.
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn quality_against_baselines() {
    let backend = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("open the GPU"));
    let (reports, worse) = squatchserve_core::quality::run_from_env(backend, &mut std::io::stderr()).unwrap();
    for r in &reports {
        eprintln!("{}", squatchserve_core::quality::line(r));
        for (id, ok, text) in &r.facts {
            if !ok {
                eprintln!("  {} {id}: fact missing in {text:?}", r.mode);
            }
        }
    }
    assert!(worse.is_empty(), "worse than the baseline: {worse:#?}");
}

/// MTP rollback: forced rejections at every position, 1-3 drafts, short and
/// long prompts; the state after the rollback must equal, bit for bit, that
/// of a sequence that only saw the kept tokens (see squatchserve_core::rollback).
#[test]
#[ignore]
fn mtp_rollback_restores_state() {
    let dir = std::env::var("SQUATCHSERVE_MODEL_DIR").expect("SQUATCHSERVE_MODEL_DIR");
    let be: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let model = squatchserve_core::model::Model::load(std::path::Path::new(&dir), be, &squatchserve_core::model::LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let cases = squatchserve_core::rollback::run(&model, &[18, 2302], 3, 4).unwrap();
    let (table, ok) = squatchserve_core::rollback::report(&cases);
    println!("{table}");
    assert!(ok, "a rollback left a different state");
}

/// MTP drafting through the engine (`Generator`) gives exactly the plain
/// greedy tokens, on a short and a 3,500-token prompt, for every draft
/// count this backend allows (`Backend::invariant_rows`). Run alone
/// (--test-threads=1): it loads the model.
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_drafting_matches_plain_greedy() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let r = Reference::load(&reference_dir()).expect("reference");
    let short = r.prompts.iter().find(|p| p.id == "prose").expect("prose prompt").prompt_ids.clone();
    let mut long = Vec::new();
    while long.len() < 3500 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(3500);
    squatchserve_core::spec_check::greedy_drafting_matches_plain(&engine, &[("short", short), ("3,500 tokens", long)], 96).unwrap();
}

/// Sampled requests with drafting have exactly the plain sampling
/// distribution (the Studio's chi-square test, squatchserve_core::spec_check).
/// SQUATCHSERVE_SPEC_RUNS replies per setting (default 600).
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_sampled_drafting_matches_plain_sampling() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// silu and sigmoid (the shaders' own exp and division) bit for bit against
/// the CPU, over the whole bf16 range: every finite bf16 value, ±inf and
/// both zeros, except denormal inputs (the GPU flushes float32 denormals
/// to zero; activations never get that small). Results that are
/// themselves denormal (silu below about -87) are compared as zero
/// for the same reason. The random op tests never reach |x| > 89, where e^-x
/// overflows and a careless correctly-rounded division turns 0 · inf into
/// NaN (it once did, and the model suite caught it).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn silu_sigmoid_match_the_cpu_everywhere() {
    use squatchserve_core::backend::{Backend, HostData, Unary};
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let bits: Vec<u16> = (0..=u16::MAX).filter(|&b| ((b & 0x7F80) != 0x7F80 || (b & 0x7F) == 0) && ((b & 0x7F80) != 0 || (b & 0x7F) == 0)).collect();
    let flush = |v: f32| if v.is_subnormal() { 0.0f32.copysign(v) } else { v };
    for op in [Unary::Silu, Unary::Sigmoid] {
        let (xg, xc) = (gpu.upload(HostData::Bf16(&bits), &[1, bits.len()]).unwrap(), cpu.upload(HostData::Bf16(&bits), &[1, bits.len()]).unwrap());
        let g = gpu.to_host_f32(&gpu.unary(&xg, op).unwrap()).unwrap();
        let c = cpu.to_host_f32(&cpu.unary(&xc, op).unwrap()).unwrap();
        let bad: Vec<(u16, f32, f32)> = bits.iter().zip(g.iter().zip(&c)).filter(|(_, (a, b))| flush(**a).to_bits() != flush(**b).to_bits()).map(|(&x, (&a, &b))| (x, a, b)).collect();
        eprintln!("{op:?}: {} of {} inputs differ; first: {:?}", bad.len(), bits.len(), bad.iter().take(8).map(|&(x, a, b)| (squatchserve_core::numerics::bf16_to_f32(x), a, b)).collect::<Vec<_>>());
        assert!(bad.iter().all(|&(_, a, b)| !a.is_nan() && !b.is_nan()), "{op:?}: NaN");
        assert!(bad.len() * 10_000 <= bits.len(), "{op:?}: more than 1 in 10,000 inputs round differently from the CPU");
    }
}

/// `linear_unary` with the chain fused into the matrix-vector kernels
/// (halo-speed-3) gives the same bits as `linear` followed by a separate
/// `unary_chain`, for bf16, int8 and int4 weights, 1-8 rows, and the chains
/// the model uses (hyper-connection reads, the shared expert's gate).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn linear_unary_fused_matches_separate() {
    use squatchserve_core::backend::{Backend, HostData, LinearWeight, Unary};
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let bf = |v: f32| squatchserve_core::numerics::f32_to_bf16_bits(v);
    let chains: [&[Unary]; 4] = [
        &[Unary::Scale(0.25), Unary::Sigmoid, Unary::Scale(2.0)],
        &[Unary::Scale(0.25), Unary::Silu],
        &[Unary::Sigmoid],
        &[Unary::Silu, Unary::Scale(3.0)],
    ];
    let mut checked = 0;
    for &(m, k) in &[(8usize, 8192usize), (256, 2048), (1, 2048), (2048, 512), (8192, 256)] {
        let wv: Vec<u16> = (0..m * k).map(|_| bf(rnd() * 0.08)).collect();
        let wbytes: Vec<u8> = wv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut weights = vec![("bf16", LinearWeight::Bf16(gpu.upload(HostData::Bf16(&wv), &[m, k]).unwrap()))];
        for bits in [8u32, 4] {
            let (q, sc) = squatchserve_core::model::quantize_int(&wbytes, m, k, bits, 128);
            let w = LinearWeight::Quant {
                w: gpu.upload(HostData::U8(&q), &[m, q.len() / m]).unwrap(),
                scale: gpu.upload(HostData::F32(&sc), &[m, k / 128]).unwrap(),
                bits,
                group: 128,
                cols: k,
            };
            weights.push((if bits == 8 { "int8" } else { "int4" }, w));
        }
        for (name, w) in &weights {
            for n in 1..=8usize {
                let xv: Vec<u16> = (0..n * k).map(|_| bf(rnd() * 4.0)).collect();
                let x = gpu.upload(HostData::Bf16(&xv), &[n, k]).unwrap();
                for ops in chains {
                    let fused = gpu.to_host_f32(&gpu.linear_unary(&x, w, ops).unwrap()).unwrap();
                    let sep = gpu.to_host_f32(&gpu.unary_chain(&gpu.linear(&x, w).unwrap(), ops).unwrap()).unwrap();
                    let diff = fused.iter().zip(&sep).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(diff, 0, "{name} {m}x{k}, {n} row(s), {ops:?}: {diff} of {} values differ", fused.len());
                    checked += 1;
                }
            }
        }
    }
    eprintln!("{checked} cases, all bit for bit the same");
}

/// Up to `invariant_rows()` rows at once give, bit for bit, what each row
/// gives alone (the fused ops, both expert kinds, DeltaNet and attention
/// token by token): what MTP verification relies on. The expert kernels
/// read an expert once for all the rows routed to it (halo-speed-3).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn small_batches_are_batch_invariant() {
    use squatchserve_core::backend::Backend;
    let gpu: Arc<dyn Backend> = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    for rows in 2..=gpu.invariant_rows() {
        let results = squatchserve_core::conformance::batch_invariance(gpu.clone(), rows).unwrap();
        eprintln!("{rows} rows:\n{}", squatchserve_core::conformance::report(&results));
        assert!(results.iter().all(|r| r.ok), "{rows} rows at once give different bits than one at a time");
    }
}
