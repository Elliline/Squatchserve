//! Greedy decoding with the model's own MTP head drafting tokens.
//!
//! Each step the main model checks `[last token, draft 1..k]` in one batch
//! (`Model::forward_verify`) and keeps the drafts up to the first one it
//! disagrees with, plus its own next token; the rest is undone
//! (`Model::rollback`). The kept tokens are exactly the ones plain greedy
//! decoding would produce, provided the backend computes a batch of up to
//! k+1 tokens bit for bit like one token at a time (the CUDA backend's
//! small-batch kernels are built for that; `tests/reference.rs` checks it).

use crate::error::Result;
use crate::model::{Model, SeqState, VerifyCkpt};
use crate::sampling::argmax;
use std::time::Instant;

#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    /// Verify steps run.
    pub steps: usize,
    /// Draft tokens proposed and accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// Seconds in the draft head and in verify steps (rollback included).
    pub draft_s: f64,
    pub verify_s: f64,
    /// Seconds to the first token (prompt read + MTP over the prompt).
    pub first_s: f64,
}

fn rows(model: &Model, t: &crate::backend::Tensor, from: usize, n: usize) -> Result<crate::backend::Tensor> {
    let be = model.backend.as_ref();
    if from == 0 && n == t.rows() {
        return Ok(t.clone());
    }
    let r = be.zeros(t.dtype, &[n, t.cols()])?;
    be.copy_rows(&r, 0, t, from, n)?;
    Ok(r)
}

/// Plain greedy decoding: `max_new` tokens after `prompt` (stops early
/// after any of `stop`).
pub fn greedy(model: &Model, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<Vec<u32>> {
    let mut st = model.new_state(prompt.len() + max_new + 1)?;
    let mut logits = model.forward(&mut st, prompt, None)?;
    let mut out = Vec::with_capacity(max_new);
    while out.len() < max_new {
        let x = argmax(&logits);
        out.push(x);
        if stop.contains(&x) || out.len() == max_new {
            break;
        }
        logits = model.forward(&mut st, &[x], None)?;
    }
    Ok(out)
}

/// Greedy decoding with `drafts` (1..=7) MTP draft tokens per step.
/// Returns the same tokens as `greedy`.
pub fn greedy_mtp(model: &Model, prompt: &[u32], max_new: usize, drafts: usize, stop: &[u32]) -> Result<(Vec<u32>, SpecStats)> {
    let k = drafts.clamp(1, 7);
    let be = model.backend.as_ref();
    let mut stats = SpecStats::default();
    let cap = prompt.len() + max_new + k + 2;
    let mut st: SeqState = model.new_state(cap)?;
    let mut ms = model.new_mtp_state(cap)?;
    let t0 = Instant::now();
    let (logits, hs) = model.forward_hidden(&mut st, prompt, None)?;
    let mut x = argmax(&logits);
    let mut out = vec![x];
    if stop.contains(&x) || max_new <= 1 {
        be.synchronize()?;
        stats.first_s = t0.elapsed().as_secs_f64();
        return Ok((out, stats));
    }
    // MTP over the prompt: row t pairs position t with token t+1
    let mut ids: Vec<u32> = prompt[1..].to_vec();
    ids.push(x);
    let (am, mh) = model.mtp_step(&mut ms, &hs, &ids, 0)?;
    stats.first_s = t0.elapsed().as_secs_f64();
    let mut d1 = *am.last().unwrap();
    let mut mh_last = rows(model, &mh, mh.rows() - 1, 1)?;
    let mut m = prompt.len(); // tokens the main model has processed
    let mut ck = VerifyCkpt::default();
    while out.len() < max_new {
        // drafts
        let t = Instant::now();
        let mut d = vec![d1];
        for j in 1..k {
            let (am, h2) = model.mtp_step(&mut ms, &mh_last, &[d[j - 1]], m + j - 1)?;
            d.push(am[0]);
            mh_last = h2;
        }
        stats.draft_s += t.elapsed().as_secs_f64();
        // verify
        let t = Instant::now();
        let mut batch = vec![x];
        batch.extend_from_slice(&d);
        let (g, hs) = model.forward_verify(&mut st, &batch, &mut ck)?;
        let mut a = 0;
        while a < k && d[a] == g[a] {
            a += 1;
        }
        model.rollback(&mut st, &ck, a + 1)?;
        stats.verify_s += t.elapsed().as_secs_f64();
        stats.steps += 1;
        stats.drafted += k;
        stats.accepted += a;
        let mut done = false;
        for &tok in d[..a].iter().chain(std::iter::once(&g[a])) {
            out.push(tok);
            if stop.contains(&tok) || out.len() >= max_new {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
        // the draft head catches up on the kept positions
        let t = Instant::now();
        let mut ids: Vec<u32> = d[..a].to_vec();
        ids.push(g[a]);
        let hk = rows(model, &hs, 0, a + 1)?;
        let (am, mh) = model.mtp_step(&mut ms, &hk, &ids, m)?;
        d1 = *am.last().unwrap();
        mh_last = rows(model, &mh, a, 1)?;
        stats.draft_s += t.elapsed().as_secs_f64();
        m += a + 1;
        x = g[a];
    }
    Ok((out, stats))
}
