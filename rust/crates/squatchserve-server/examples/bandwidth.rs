//! Memory bandwidth as decoding sees it: one-row linears over weights far
//! larger than any cache, timed by the wall clock (work queued, then one
//! read-back), on any backend this build has.
//!
//!   cargo run --release -p squatchserve-server --features rocm,vulkan --example bandwidth -- --backend vulkan
//!
//! Prints GB/s of weight bytes read, and microseconds per call, for bf16
//! (2 bytes per value), FP8 and int8 (1 byte, the q4 mix's dense layers)
//! weights, for the shapes decoding uses. `--only <text>` keeps the shapes
//! whose name contains the text. For the smallest shapes (32 or 4 rows)
//! the time is mostly launch cost: read "us per call", not GB/s. int8 GB/s
//! leaves out the scales (about 3% more).

use squatchserve_core::gguf::GgmlType;
use squatchserve_core::backend::{HostData, LinearWeight};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let backend = args.iter().position(|a| a == "--backend").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "auto".into());
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    println!("# {backend}: {}", be.name());
    // (rows, cols): the experts' gate/up and down, DeltaNet's qkv, the output layer
    let shapes = [
        (32usize, 2048usize, "deltanet a/b 32x2048"),
        (256, 2048, "router 256x2048"),
        (512, 2048, "expert gate/up 512x2048"),
        (2048, 512, "expert down 2048x512"),
        (2048, 2048, "2048x2048"),
        (4, 8192, "hc inject 4x8192"),
        (256, 8192, "hc mix down 256x8192"),
        (8192, 256, "hc mix up 8192x256"),
        (4096, 2048, "deltanet z 4096x2048"),
        (2048, 4096, "deltanet out 2048x4096"),
        (8192, 2048, "qkv 8192x2048"),
        (248320, 2048, "lm_head 248320x2048"),
    ];
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    for &(m, k, what) in shapes.iter().filter(|s| only.as_deref().is_none_or(|o| s.2.contains(o))) {
        let kinds: Vec<String> = args
            .iter()
            .position(|a| a == "--kinds")
            .and_then(|i| args.get(i + 1))
            .map(|v| v.split(',').map(String::from).collect())
            .unwrap_or(vec!["bf16".into(), "fp8".into(), "int8".into()]);
        for kind in kinds.iter().map(String::as_str) {
            let (fp8, int8) = (kind == "fp8", kind == "int8");
            // GGUF block types (q8_0, q4_k, q5_k, q6_k, iq4_xs): bytes as stored
            let gguf = match kind {
                "q8_0" => Some(GgmlType::Q8_0),
                "q4_k" => Some(GgmlType::Q4K),
                "q5_k" => Some(GgmlType::Q5K),
                "q6_k" => Some(GgmlType::Q6K),
                "iq4_xs" => Some(GgmlType::Iq4Xs),
                _ => None,
            };
            if gguf.is_some_and(|t| !k.is_multiple_of(t.block().0)) {
                continue;
            }
            let bytes_per = if fp8 || int8 { 1 } else { 2 };
            let one = match gguf {
                Some(t) => m * t.row_bytes(k as u64).unwrap() as usize,
                None => m * k * bytes_per,
            };
            let copies = (2usize << 30).div_ceil(one).max(2); // ~2 GB of weights
            let ws: Vec<LinearWeight> = (0..copies)
                .map(|i| {
                    if let Some(ty) = gguf {
                        let rb = one / m;
                        // small f16 scales (0x1000) in every byte pair: finite values
                        let b: Vec<u8> = (0..one).map(|j| if j % 2 == 1 { 0x10 } else { ((i * 31 + j * 7) % 200) as u8 }).collect();
                        LinearWeight::Gguf { w: be.upload(HostData::U8(&b), &[m, rb]).unwrap(), ty, out: m, inp: k }
                    } else if int8 {
                        let b: Vec<u8> = (0..m * k).map(|j| ((i * 31 + j * 7) % 200) as u8).collect();
                        let sc = vec![0.01f32; m * k.div_ceil(128)];
                        LinearWeight::Quant {
                            w: be.upload(HostData::U8(&b), &[m, k]).unwrap(),
                            scale: be.upload(HostData::F32(&sc), &[m, k.div_ceil(128)]).unwrap(),
                            bits: 8,
                            group: 128,
                            cols: k,
                        }
                    } else if fp8 {
                        let b: Vec<u8> = (0..m * k).map(|j| ((i * 31 + j * 7) % 120) as u8).collect();
                        let sc = vec![0.01f32; m.div_ceil(128) * k.div_ceil(128)];
                        LinearWeight::Fp8Block {
                            w: be.upload(HostData::U8(&b), &[m, k]).unwrap(),
                            scale: be.upload(HostData::F32(&sc), &[m.div_ceil(128), k.div_ceil(128)]).unwrap(),
                            block: [128, 128],
                        }
                    } else {
                        LinearWeight::Bf16(be.upload(HostData::Bf16(&vec![0x3c00u16; m * k]), &[m, k]).unwrap())
                    }
                })
                .collect();
            let x = be.upload(HostData::Bf16(&vec![0x3f80u16; k]), &[1, k]).unwrap();
            let mut best = 0f64;
            let mut best_us = f64::MAX;
            for _ in 0..3 {
                let mut last = None;
                let t = Instant::now();
                for _ in 0..3 {
                    for w in &ws {
                        last = Some(be.linear(&x, w).unwrap());
                    }
                }
                be.to_host_f32(&last.unwrap()).unwrap();
                let s = t.elapsed().as_secs_f64();
                best = best.max((3 * copies * one) as f64 / s / 1e9);
                best_us = best_us.min(1e6 * s / (3 * copies) as f64);
            }
            println!("{what:<26} {kind:<4} {copies:>5} copies: {best:>6.1} GB/s, {best_us:>8.1} us per call");
        }
    }
}
