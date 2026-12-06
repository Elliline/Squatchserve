//! Several conversations decoded together (Model::forward_batch): checks
//! that every sequence's logits are bit-for-bit what decoding it alone
//! gives, and times both ways.
//!   batch <model_dir> <reference.json> [steps] [batch sizes, e.g. 2,4]
//! Uses the reference suite's prompts (their prompt_ids), cycling through
//! them. Exits non-zero if anything differs.

use squatchserve_core::json;
use squatchserve_core::model::{LoadOptions, Model, SeqState};
use std::sync::Arc;
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let refj = json::parse(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let sizes: Vec<usize> = args.get(4).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![2, 4]);
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for p in refj.get("prompts").and_then(|v| v.as_array()).unwrap() {
        prompts.push(p.get("prompt_ids").and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect());
    }
    let start = |i: usize| -> (SeqState, u32) {
        let ids = &prompts[i % prompts.len()];
        let mut st = model.new_state(ids.len() + steps + 8).unwrap();
        let lg = model.forward(&mut st, ids, None).unwrap();
        (st, argmax(&lg))
    };
    let mut bad = 0;
    for &b in &sizes {
        // alone: each sequence by itself (same work order as plain decoding)
        let mut alone: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut t_alone = 0.0;
        for i in 0..b {
            let (mut st, mut next) = start(i);
            let mut seq = Vec::new();
            let t = Instant::now();
            for _ in 0..steps {
                let lg = model.forward(&mut st, &[next], None).unwrap();
                next = argmax(&lg);
                seq.push(lg);
            }
            t_alone += t.elapsed().as_secs_f64();
            alone.push(seq);
        }
        // together
        let mut sts: Vec<(SeqState, u32)> = (0..b).map(start).collect();
        let t = Instant::now();
        let mut diff = 0usize;
        let mut first_diff = None;
        for s in 0..steps {
            let ids: Vec<u32> = sts.iter().map(|x| x.1).collect();
            let mut refs: Vec<&mut SeqState> = sts.iter_mut().map(|x| &mut x.0).collect();
            let lgs = model.forward_batch(&mut refs, &ids).unwrap();
            for (i, lg) in lgs.iter().enumerate() {
                let d = lg.iter().zip(&alone[i][s]).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
                if d > 0 && first_diff.is_none() {
                    first_diff = Some((i, s, d));
                }
                diff += d;
                sts[i].1 = argmax(lg);
            }
        }
        let t_tog = t.elapsed().as_secs_f64();
        let toks = (b * steps) as f64;
        println!(
            "batch {b}: together {:.1} ms/step, {:.1} tok/s in total ({:.1} per user) | one at a time {:.1} tok/s in total | differing logits: {diff}{}",
            1000.0 * t_tog / steps as f64,
            toks / t_tog,
            toks / t_tog / b as f64,
            toks / t_alone,
            first_diff.map(|(i, s, d)| format!(" (first: sequence {i}, step {s}, {d} values)")).unwrap_or_default()
        );
        if diff > 0 {
            bad += 1;
        }
    }
    if bad > 0 {
        println!("RESULT: FAIL (batched decoding differs from decoding alone)");
        std::process::exit(1);
    }
    println!("RESULT: batched decoding identical to decoding alone, bit for bit");
}
