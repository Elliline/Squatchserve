//! FP8 dense weights on CUDA, checked on real model layers and timed.
//!   cargo run --release -p squatchserve-cuda --example fp8_check -- <bf16 model dir> [--bench]
//!
//! For each listed matrix of the bfloat16 checkpoint: quantize it to FP8 E4M3 (128 x 128
//! blocks, and one scale for the whole matrix), run `linear` on CUDA (1, 2, 3, 4 and 8 rows
//! use the small-batch gemv that reads the 8-bit data directly; 40 rows the prompt path) and
//! on the CPU backend with the same FP8 weight, and compare:
//!   - CUDA vs CPU on the same FP8 weight: only the order of the float32 sums may differ;
//!   - FP8 vs the original bf16 weight (CPU): the FP8 rounding itself;
//!   - one row alone vs the same row in a batch of 8: must be the same bits.
//! The activations are random (normal, scale 1); the weights are the model's own.
//! With --bench: time the 1-row product for bf16 and FP8 (enough copies of each matrix to
//! keep the L2 cache from helping) and report the bytes read per second.

use squatchserve_core::backend::{Backend, HostData, LinearWeight, Tensor};
use squatchserve_core::model::quantize_fp8_blocks;
use squatchserve_core::numerics::{f32_to_bf16_bits, fp8_e4m3_to_f32, round_bf16};
use squatchserve_core::safetensors::{Checkpoint, StDtype};
use std::time::Instant;

const MATS: [&str; 9] = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_z.weight",
    "model.language_model.layers.0.linear_attn.out_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.k_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
    "model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight",
    "model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight",
    "model.language_model.layers.38.linear_attn.out_proj.weight",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        // xorshift, then Box-Muller on two uniforms
        let mut u = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }
}

fn fp8_weight(be: &dyn Backend, w: &[u8], m: usize, k: usize, block: [usize; 2]) -> LinearWeight {
    let (q, s) = quantize_fp8_blocks(w, m, k, block);
    LinearWeight::Fp8Block {
        w: be.upload(HostData::U8(&q), &[m, k]).unwrap(),
        scale: be.upload(HostData::F32(&s), &[m.div_ceil(block[0]), k.div_ceil(block[1])]).unwrap(),
        block,
    }
}

fn bf16_tensor(be: &dyn Backend, v: &[u16], shape: &[usize]) -> Tensor {
    be.upload(HostData::Bf16(v), shape).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: fp8_check <bf16 model dir> [--bench]"));
    let bench = args.iter().any(|a| a == "--bench");
    let ck = Checkpoint::open_dir(&dir).unwrap();
    let gpu = squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut worst_order = 0f64;
    let mut all_ok = true;
    println!("| matrix | shape | block | rows | CUDA vs CPU, same FP8 weight: outputs differing (largest bf16 steps, cancellations aside; largest, % of output RMS) | FP8 vs bf16 weight: error RMS, % of output RMS | 1 row = row of 8 |");
    println!("|---|---|---|---|---|---|---|");
    for name in MATS {
        let v = ck.get(name).unwrap();
        assert!(v.dtype == StDtype::BF16 && v.shape.len() == 2, "{name}: {:?} {:?}", v.dtype, v.shape);
        let (m, k) = (v.shape[0], v.shape[1]);
        let bf: Vec<u16> = v.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let short = name.trim_start_matches("model.language_model.").trim_end_matches(".weight");
        let wb_cpu = LinearWeight::Bf16(bf16_tensor(&cpu, &bf, &[m, k]));
        for block in [[128, 128], [m, k]] {
            let wg = fp8_weight(&gpu, v.bytes(), m, k, block);
            let wc = fp8_weight(&cpu, v.bytes(), m, k, block);
            let mut row1: Vec<f32> = vec![];
            let mut x1: Vec<u16> = vec![];
            for n in [1usize, 2, 3, 4, 8, 40] {
                let mut xs: Vec<u16> = (0..n * k).map(|_| f32_to_bf16_bits(rng.next())).collect();
                if n == 1 {
                    x1 = xs.clone();
                } else if n == 8 {
                    // row 0 of the batch of 8 is the 1-row input
                    xs[..k].copy_from_slice(&x1);
                }
                let yg = gpu.to_host_f32(&gpu.linear(&bf16_tensor(&gpu, &xs, &[n, k]), &wg).unwrap()).unwrap();
                let yc = cpu.to_host_f32(&cpu.linear(&bf16_tensor(&cpu, &xs, &[n, k]), &wc).unwrap()).unwrap();
                let yb = cpu.to_host_f32(&cpu.linear(&bf16_tensor(&cpu, &xs, &[n, k]), &wb_cpu).unwrap()).unwrap();
                let rms = (yc.iter().map(|&a| (a as f64).powi(2)).sum::<f64>() / yc.len() as f64).sqrt().max(1e-30);
                let diff = yg.iter().zip(&yc).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let maxd = yg.iter().zip(&yc).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
                // distance in bf16 steps (outputs are bf16 values)
                let ord = |x: f32| {
                    let b = (x.to_bits() >> 16) as i32;
                    if b & 0x8000 != 0 { -(b & 0x7FFF) } else { b }
                };
                // an output whose terms cancel to almost nothing can differ by many steps from
                // float32 sum order alone: those count when the difference is also tiny next to
                // the output's typical size (0.01% of its RMS)
                let bad = |a: f32, b: f32| (ord(a) - ord(b)).abs() > 2 && ((a - b).abs() as f64) > 1e-4 * rms;
                let nbad = yg.iter().zip(&yc).filter(|(a, b)| bad(**a, **b)).count();
                let ulps = yg.iter().zip(&yc).filter(|(a, b)| !bad(**a, **b) || n == 40).map(|(a, b)| (ord(*a) - ord(*b)).abs()).max().unwrap_or(0);
                if n != 40 && std::env::var("FP8_CHECK_DIAG").is_ok() {
                    let (q, sc) = quantize_fp8_blocks(v.bytes(), m, k, block);
                    let scols = k.div_ceil(block[1]);
                    for (i, (a, b)) in yg.iter().zip(&yc).enumerate() {
                        if (ord(*a) - ord(*b)).abs() > 2 {
                            // shown, cancellation cases included
                            let (t, j) = (i / m, i % m);
                            let mut ex = 0f64;
                            let mut mag = 0f64;
                            for c in 0..k {
                                let wv = round_bf16(fp8_e4m3_to_f32(q[j * k + c]) * sc[(j / block[0]) * scols + c / block[1]]) as f64;
                                let xv = squatchserve_core::numerics::bf16_to_f32(xs[t * k + c]) as f64;
                                ex += wv * xv;
                                mag += (wv * xv).abs();
                            }
                            eprintln!("  diag {short} n={n} out[{t},{j}]: cuda {a:e} cpu {b:e} exact {ex:e} (sum of |terms| {mag:e})");
                        }
                    }
                }
                let err = (yc.iter().zip(&yb).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / yc.len() as f64).sqrt();
                // the products are the same, so only float32 sum order may differ: at most a
                // step or two of bf16 on an output. 40 rows run the prompt path (FP8 unpacked
                // to bf16, then cuBLAS), which this change doesn't touch: shown, not judged.
                let ok = n == 40 || nbad == 0;
                if n != 40 {
                    worst_order = worst_order.max(maxd / rms);
                }
                all_ok &= ok;
                let inv = match n {
                    1 => {
                        row1 = yg[..m].to_vec();
                        "-".to_string()
                    }
                    8 => {
                        let same = yg[..m].iter().zip(&row1).all(|(a, b)| a.to_bits() == b.to_bits());
                        all_ok &= same;
                        if same { "yes".into() } else { "NO".into() }
                    }
                    _ => "-".into(),
                };
                let bname = if block == [m, k] { "whole".to_string() } else { format!("{}x{}", block[0], block[1]) };
                println!(
                    "| {short} | {m}x{k} | {bname} | {n} | {diff}/{} ({ulps}; {:.3}%){} | {:.2}% | {inv} |",
                    yg.len(),
                    100.0 * maxd / rms,
                    if ok { "" } else { " **FAIL**" },
                    100.0 * err / rms
                );
            }
        }
    }
    println!(
        "\nlargest CUDA vs CPU difference on the gemv path (1-8 rows): {:.3}% of the output RMS (beyond 2 bf16 steps only where the terms cancel); {}",
        100.0 * worst_order,
        if all_ok { "ALL OK" } else { "FAILED" }
    );
    if bench {
        run_bench(&gpu, &ck);
    }
    if !all_ok {
        std::process::exit(1);
    }
}

fn run_bench(gpu: &squatchserve_cuda::CudaBackend, ck: &Checkpoint) {
    println!("\n| matrix | shape | bf16 µs | bf16 GB/s | FP8 µs | FP8 GB/s | speed-up |");
    println!("|---|---|---|---|---|---|---|");
    let mut tot = [0f64; 4];
    for name in MATS {
        let v = ck.get(name).unwrap();
        let (m, k) = (v.shape[0], v.shape[1]);
        let bf: Vec<u16> = v.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        // enough copies to pass ~400 MB of weights, so nothing comes from cache
        let copies = (400_000_000 / (m * k * 2)).clamp(4, 400);
        let wb: Vec<LinearWeight> = (0..copies).map(|_| LinearWeight::Bf16(bf16_tensor(gpu, &bf, &[m, k]))).collect();
        let w8: Vec<LinearWeight> = (0..copies * 2).map(|_| fp8_weight(gpu, v.bytes(), m, k, [128, 128])).collect();
        let x = bf16_tensor(gpu, &vec![f32_to_bf16_bits(0.5); k], &[1, k]);
        let time = |ws: &[LinearWeight]| -> f64 {
            for w in ws.iter().take(4) {
                gpu.linear(&x, w).unwrap();
            }
            gpu.synchronize().unwrap();
            let reps = 3;
            let t = Instant::now();
            for _ in 0..reps {
                for w in ws {
                    gpu.linear(&x, w).unwrap();
                }
            }
            gpu.synchronize().unwrap();
            t.elapsed().as_secs_f64() / (reps * ws.len()) as f64
        };
        let (tb, t8) = (time(&wb), time(&w8));
        let bb = (m * k * 2) as f64;
        let b8 = (m * k) as f64 + (m.div_ceil(128) * k.div_ceil(128) * 4) as f64;
        tot[0] += tb;
        tot[1] += bb;
        tot[2] += t8;
        tot[3] += b8;
        let short = name.trim_start_matches("model.language_model.").trim_end_matches(".weight");
        println!(
            "| {short} | {m}x{k} | {:.1} | {:.0} | {:.1} | {:.0} | {:.2}x |",
            tb * 1e6,
            bb / tb / 1e9,
            t8 * 1e6,
            b8 / t8 / 1e9,
            tb / t8
        );
    }
    println!("| all of the above | | {:.1} | {:.0} | {:.1} | {:.0} | {:.2}x |", tot[0] * 1e6, tot[1] / tot[0] / 1e9, tot[2] * 1e6, tot[3] / tot[2] / 1e9, tot[0] / tot[2]);
}
