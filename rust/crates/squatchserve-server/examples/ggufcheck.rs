//! Check the GGUF loader (`gguf_qwen4::checkpoint`) against the official
//! checkpoint: every tensor the official checkpoint has (minus the n-gram
//! table and the vision tower) must exist in the GGUF's virtual checkpoint
//! with the same shape and close values (cosine similarity).
//!   ggufcheck <folder with config.json + GGUF> <official checkpoint folder> [min cosine, default 0.99]
use squatchserve_core::config::Qwen4Config;
use squatchserve_core::gguf::{dequantize, GgufModel};
use squatchserve_core::numerics::fp8_e4m3_to_f32;
use squatchserve_core::safetensors::{Checkpoint, StDtype};
use std::path::Path;

fn official(ck: &Checkpoint, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let v = ck.get(name).ok()?;
    let vals: Vec<f32> = match v.dtype {
        StDtype::BF16 | StDtype::F32 => v.to_f32().ok()?,
        StDtype::F8E4M3 => {
            let s = ck.get(&name.replace(".weight", ".weight_scale_inv")).ok()?.to_f32().ok()?;
            let c = v.shape[1];
            let sc = c.div_ceil(128);
            v.bytes().iter().enumerate().map(|(i, &b)| fp8_e4m3_to_f32(b) * s[(i / c / 128) * sc + (i % c) / 128]).collect()
        }
        _ => return None,
    };
    Some((v.shape.clone(), vals))
}

fn ours(ck: &Checkpoint, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let v = ck.get(name).ok()?;
    if let Some((ty, cols)) = ck.gguf_type(name) {
        let mut out = vec![0f32; v.shape[0] * cols];
        dequantize(ty, v.bytes(), &mut out).ok()?;
        return Some((vec![v.shape[0], cols], out));
    }
    Some((v.shape.clone(), v.to_f32().ok()?))
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    if aa == 0.0 && bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt()).max(1e-30) }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&a[0]);
    let cfg = Qwen4Config::from_dir(dir).unwrap_or_else(|e| panic!("{}", e.message));
    let first = squatchserve_core::gguf_qwen4::find_gguf(dir).unwrap_or_else(|e| panic!("{}", e.message)).expect("no GGUF in the folder");
    let g = GgufModel::open(&first).unwrap_or_else(|e| panic!("{}", e.message));
    let v = squatchserve_core::gguf_qwen4::checkpoint(&g, &cfg).unwrap_or_else(|e| panic!("{}", e.message));
    let ck = Checkpoint::open_dir(Path::new(&a[1])).unwrap_or_else(|e| panic!("{}", e.message));
    let min: f64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.99);
    if let Some(pairs) = std::env::var("GGUFCHECK_CROSS").ok() {
        // ours=official,... : cosine of differently named tensors
        for p in pairs.split(',') {
            let (x, y) = p.split_once('=').unwrap();
            let (_, a) = ours(&v, x).unwrap();
            let (_, b) = official(&ck, y).unwrap();
            println!("{x} vs official {y}: {:.5}", cos(&a, &b));
        }
        return;
    }
    let mut names: Vec<&String> = ck.names().filter(|n| !n.contains("weight_scale_inv") && !n.contains("visual") && !n.contains("ple_embedding")).collect();
    names.sort();
    let (mut bad, mut missing, mut n) = (0, 0, 0);
    let mut worst: Vec<(f64, String)> = Vec::new();
    for name in names {
        let Some((s1, x)) = official(&ck, name) else { continue };
        let Some((s2, y)) = ours(&v, name) else {
            println!("MISSING {name}");
            missing += 1;
            continue;
        };
        n += 1;
        let flat = |s: &[usize]| -> Vec<usize> { if s.len() == 3 && s[1] == 1 { vec![s[0], s[2]] } else { s.to_vec() } };
        if flat(&s1) != flat(&s2) {
            println!("SHAPE {name}: official {s1:?}, ours {s2:?}");
            bad += 1;
            continue;
        }
        let c = cos(&x, &y);
        worst.push((c, name.clone()));
        // the MTP layer is Unsloth's updated one (Dec 7): not the same weights
        if c < min && !name.starts_with("mtp.") {
            println!("LOW {name}: cosine {c:.5}");
            bad += 1;
        }
    }
    let extra: Vec<&String> = v.names().filter(|nm| !ck.contains(nm) && !nm.contains("gguf_table")).collect();
    for e in &extra {
        println!("EXTRA {e}");
    }
    // the n-gram table: the same rows (spread over the table) from both
    for (pi, &layer) in cfg.ple_layers.iter().enumerate() {
        let t1 = squatchserve_core::ple::NgramTable::load(&ck, &cfg, layer, pi).unwrap_or_else(|e| panic!("{}", e.message));
        let t2 = squatchserve_core::ple::NgramTable::load_gguf(&v, &cfg, layer, pi).unwrap_or_else(|e| panic!("{}", e.message));
        let rows: Vec<u64> = (0..4096u64).map(|i| (i * 39_062_501) % 160_000_000).collect();
        let a = t1.gather(&rows).unwrap();
        let b = t2.gather(&rows).unwrap();
        let f = |x: &[u16]| -> Vec<f32> { x.iter().map(|&h| squatchserve_core::numerics::bf16_to_f32(h)).collect() };
        let (a, b) = (f(&a), f(&b));
        let hd = a.len() / rows.len();
        let mut low = 0;
        for i in 0..rows.len() {
            if cos(&a[i * hd..(i + 1) * hd], &b[i * hd..(i + 1) * hd]) < 0.98 {
                low += 1;
            }
        }
        println!("n-gram table layer {layer}: cosine {:.5} over {} rows, {low} rows below 0.98", cos(&a, &b), rows.len());
        if low > rows.len() / 100 {
            bad += 1;
        }
    }
    worst.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("worst:");
    for (c, nm) in worst.iter().take(12) {
        println!("  {c:.5} {nm}");
    }
    println!("{n} compared, {missing} missing, {bad} bad, {} extra", extra.len());
}
