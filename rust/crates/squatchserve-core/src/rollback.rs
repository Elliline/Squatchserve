//! A direct test of the rollback behind MTP drafting.
//!
//! A verify pass (`Model::forward_verify`) feeds `[x, d1 .. dD]` with a
//! checkpoint; `Model::rollback` keeps only `x` and the accepted drafts.
//! Both ways of undoing are covered by whichever the backend uses: its own
//! per-token checkpoints (`Backend::native_deltanet_ckpt`, CUDA) or the
//! saved state plus a replay of the kept rows (every other backend). This forces rejections at every
//! position (keep 1 ..= D+1 of the D+1 tokens) and checks, bit for bit,
//! that the state equals that of a sequence that only ever saw the kept
//! tokens. The state covers the DeltaNet convolution and recurrent states,
//! the attention caches and the n-gram convolution across the
//! hyper-connection streams (`Model::state_dump`). Both sequences then
//! write a few more tokens, and their logits must match exactly too (so no
//! rejected row is ever read).

use crate::error::Result;
use crate::model::{Model, VerifyCkpt};

pub struct Case {
    pub prompt: usize,
    pub drafts: usize,
    pub keep: usize,
    /// first differing state part, or the step whose logits differ
    pub mismatch: Option<String>,
}

/// Prompt token ids (deterministic, spread over the vocabulary).
fn tokens(n: usize, salt: u32, vocab: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i.wrapping_mul(7919).wrapping_add(salt.wrapping_mul(104_729))) % (vocab as u32 - 2000).min(100_000)).collect()
}

fn first_difference(a: &[(String, Vec<u32>)], b: &[(String, Vec<u32>)]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} state parts vs {}", a.len(), b.len()));
    }
    for ((na, va), (_, vb)) in a.iter().zip(b) {
        if va.len() != vb.len() {
            return Some(format!("{na}: {} values vs {}", va.len(), vb.len()));
        }
        if let Some(i) = va.iter().zip(vb).position(|(x, y)| x != y) {
            let n = va.iter().zip(vb).filter(|(x, y)| x != y).count();
            return Some(format!("{na}: {n} of {} values differ (first at {i})", va.len()));
        }
    }
    None
}

/// Run every (prompt length, drafts 1 ..= max_drafts, keep) case.
pub fn run(model: &Model, prompts: &[usize], max_drafts: usize, after: usize) -> Result<Vec<Case>> {
    let vocab = model.cfg.vocab_size;
    let mut cases = Vec::new();
    for &plen in prompts {
        let prompt = tokens(plen, 1, vocab);
        for d in 1..=max_drafts {
            // x and the drafts: arbitrary tokens (whatever the model would
            // have drafted, the rollback must be the same)
            let feed = tokens(d + 1, 7 + d as u32, vocab);
            let more = tokens(after, 13, vocab);
            for keep in 1..=d + 1 {
                let room = plen + d + 1 + after + 8;
                // A: speculative pass, then roll back to `keep` tokens
                let mut a = model.new_state(room)?;
                model.forward(&mut a, &prompt, None)?;
                let mut ck = VerifyCkpt::default();
                model.forward_verify(&mut a, &feed, &mut ck)?;
                model.rollback(&mut a, &ck, keep)?;
                // B: only the kept tokens
                let mut b = model.new_state(room)?;
                model.forward(&mut b, &prompt, None)?;
                model.forward(&mut b, &feed[..keep], None)?;
                let mut mismatch = first_difference(&model.state_dump(&a)?, &model.state_dump(&b)?);
                if mismatch.is_none() {
                    for (j, &t) in more.iter().enumerate() {
                        let la = model.forward(&mut a, &[t], None)?;
                        let lb = model.forward(&mut b, &[t], None)?;
                        if la.iter().zip(&lb).any(|(x, y)| x.to_bits() != y.to_bits()) {
                            mismatch = Some(format!("logits of the token {} after the rollback differ", j + 1));
                            break;
                        }
                    }
                }
                if mismatch.is_none() {
                    mismatch = first_difference(&model.state_dump(&a)?, &model.state_dump(&b)?).map(|m| format!("after {after} more tokens: {m}"));
                }
                cases.push(Case { prompt: plen, drafts: d, keep, mismatch });
            }
        }
    }
    Ok(cases)
}

/// The cases as a table, and whether all passed.
pub fn report(cases: &[Case]) -> (String, bool) {
    let mut s = String::from("prompt  drafts  kept  result\n");
    let mut ok = true;
    for c in cases {
        ok &= c.mismatch.is_none();
        s.push_str(&format!(
            "{:>6}  {:>6}  {:>4}  {}\n",
            c.prompt,
            c.drafts,
            format!("{}/{}", c.keep, c.drafts + 1),
            c.mismatch.as_deref().unwrap_or("same state, same logits")
        ));
    }
    (s, ok)
}
