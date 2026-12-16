//! Checks that MTP drafting changes nothing but speed, shared by every
//! backend's tests (they need the model; see each crate's tests/reference.rs):
//!
//! - `greedy_drafting_matches_plain`: greedy output with 1-3 drafts, and
//!   with adaptive drafting, is token for token the plain greedy output.
//! - `sampled_drafting_matches_plain`: sampled output with 1-3 drafts, and
//!   with adaptive drafting, has
//!   the plain sampling distribution (a chi-square test per position over
//!   many short replies; written on the Mac Studio, moved here at the
//!   merge so CUDA, ROCm and Vulkan run the same test).

use crate::engine::{Engine, Generator};
use crate::sampling::{Sampler, SamplingParams};
use crate::spec::MtpOptions;

/// The draft counts to check on this engine's backend: 1-3, limited by
/// `Backend::invariant_rows`.
pub fn draft_counts(engine: &Engine) -> std::ops::RangeInclusive<usize> {
    1..=3usize.min(engine.model.backend.invariant_rows().saturating_sub(1))
}

/// The drafting settings to check: each fixed count of `draft_counts`,
/// then adaptive drafting up to the largest (which also decodes plainly
/// between drafting steps). Empty if the backend can't draft.
fn settings(engine: &Engine, sampled: bool) -> Vec<(String, MtpOptions)> {
    let counts = draft_counts(engine);
    let top = *counts.end();
    let mut v: Vec<(String, MtpOptions)> = counts.map(|n| (format!("{n} drafts"), MtpOptions { max_drafts: n, adaptive: false, sampled })).collect();
    if !v.is_empty() {
        v.push((format!("adaptive (0-{top} drafts)"), MtpOptions { max_drafts: top, adaptive: true, sampled }));
    }
    v
}

/// `n` tokens after `prompt`, observed by a sampler with `params` and
/// `seed`; `mtp` None = plain decoding. Also returns (drafts accepted,
/// drafts proposed).
pub fn reply(engine: &Engine, prompt: &[u32], n: usize, params: &SamplingParams, seed: u64, mtp: Option<MtpOptions>) -> Result<(Vec<u32>, (usize, usize)), String> {
    reply_steps(engine, prompt, n, params, seed, mtp).map(|(o, (a, p, _))| (o, (a, p)))
}

/// `reply`, also counting the drafting steps run.
pub fn reply_steps(engine: &Engine, prompt: &[u32], n: usize, params: &SamplingParams, seed: u64, mtp: Option<MtpOptions>) -> Result<(Vec<u32>, (usize, usize, usize)), String> {
    let mut s = Sampler::new(SamplingParams { seed: Some(seed), ..params.clone() });
    let mut g = Generator::with_drafting(engine, prompt.len() + n + 8, mtp).map_err(|e| e.to_string())?;
    g.prefill(prompt, None).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        out.push(g.next(&mut s).map_err(|e| e.to_string())?);
    }
    Ok((out, (g.accepted, g.drafted, g.draft_steps)))
}

/// Greedy decoding with each of `draft_counts` drafts gives exactly the
/// plain greedy tokens for each prompt (`n` tokens), and rejects at least
/// one draft somewhere (so rollback was exercised).
pub fn greedy_drafting_matches_plain(engine: &Engine, prompts: &[(&str, Vec<u32>)], n: usize) -> Result<(), String> {
    if engine.model.mtp.is_none() {
        return Err("no MTP head loaded".into());
    }
    if draft_counts(engine).is_empty() {
        return Err("this backend can't draft (Backend::invariant_rows is 1)".into());
    }
    let greedy = SamplingParams::greedy();
    for (name, ids) in prompts {
        let (plain, _) = reply(engine, ids, n, &greedy, 0, None)?;
        for (drafts, o) in settings(engine, false) {
            let (out, (acc, prop)) = reply(engine, ids, n, &greedy, 0, Some(o))?;
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!("{name}, {drafts}: {acc} of {prop} drafts accepted; same as plain for {same} of {n} tokens");
            if out != plain {
                return Err(format!("{name}, {drafts}: differs from plain greedy at token {same}"));
            }
            if acc >= prop {
                return Err(format!("{name}, {drafts}: no draft was ever rejected, so rollback went untested"));
            }
        }
    }
    Ok(())
}

/// DFlash2 drafting (the engine's `dflash` drafter) with each block size
/// in `blocks` gives exactly the plain greedy tokens for each prompt (`n`
/// tokens), and rejects at least one draft somewhere (so rollback was
/// exercised). Returns one line per (prompt, block): drafts kept, steps.
pub fn dflash_greedy_matches_plain(engine: &mut Engine, prompts: &[(&str, Vec<u32>)], n: usize, blocks: &[usize]) -> Result<Vec<String>, String> {
    let dr = engine.dflash.as_ref().ok_or("no DFlash2 drafter loaded")?;
    let top = dr.cfg.block_size.min(engine.model.backend.invariant_rows());
    if let Some(b) = blocks.iter().find(|&&b| b < 2 || b > top) {
        return Err(format!("block size {b}: this backend checks blocks of 2-{top}"));
    }
    let before = engine.drafter;
    engine.drafter = crate::engine::DrafterKind::DFlash2;
    let greedy = SamplingParams::greedy();
    let mut lines = Vec::new();
    // the drafter as loaded (its head and confidence cutoff), then whole
    // blocks checked with the target's whole head
    let (cutoff0, head0) = (dr.cutoff, dr.head_vocab());
    let full = dr.cfg.vocab;
    let mut run = |engine: &mut Engine| -> Result<(), String> {
        for (setting, cutoff, head) in [("as loaded", cutoff0, head0), ("whole blocks, whole head", 0.0, full)] {
            let mut dr = engine.dflash.take().ok_or("no drafter")?;
            dr.cutoff = cutoff;
            let set = dr.set_head_vocab(&engine.model, if head == full { 0 } else { head - 384 });
            engine.dflash = Some(dr);
            set.map_err(|e| e.to_string())?;
            for (name, ids) in prompts {
                let (plain, _) = reply(engine, ids, n, &greedy, 0, None)?;
                for &b in blocks {
                    let o = MtpOptions { max_drafts: b - 1, adaptive: false, sampled: false };
                    let (out, (acc, prop, steps)) = reply_steps(engine, ids, n, &greedy, 0, Some(o))?;
                    let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
                    let line = format!(
                        "{setting}: {name}, block {b}: {acc} of {prop} drafts kept in {steps} steps ({:.2} tokens a step); same as plain for {same} of {n} tokens",
                        1.0 + acc as f64 / steps.max(1) as f64
                    );
                    eprintln!("{line}");
                    lines.push(line);
                    if out != plain {
                        return Err(format!("{setting}: {name}, block {b}: differs from plain greedy at token {same}"));
                    }
                    if acc >= prop {
                        return Err(format!("{setting}: {name}, block {b}: no draft was ever rejected, so rollback went untested"));
                    }
                }
            }
        }
        Ok(())
    };
    let r = run(engine);
    // back to the drafter as loaded
    if let Some(mut dr) = engine.dflash.take() {
        dr.cutoff = cutoff0;
        if let Err(e) = dr.set_head_vocab(&engine.model, if head0 == full { 0 } else { head0 - 384 }) {
            eprintln!("drafter head not restored: {}", e.message);
        }
        engine.dflash = Some(dr);
    }
    engine.drafter = before;
    r.map(|_| lines)
}

/// Sampled requests with drafting give exactly the token distribution
/// plain sampling gives (speculative sampling). `runs` short replies (6
/// tokens) per setting with fixed seeds, plain and drafted (each of
/// `draft_counts`); at each position the token frequencies are compared
/// with a chi-square test. The test must also tell plain sampling at
/// temperature 1.0 from 0.8 with the same number of replies, so it can see
/// a real difference. Returns the smallest p-value.
pub fn sampled_drafting_matches_plain(engine: &Engine, runs: u64) -> Result<f64, String> {
    match engine.drafter {
        crate::engine::DrafterKind::DFlash2 if engine.dflash.is_none() => return Err("no DFlash2 drafter loaded".into()),
        crate::engine::DrafterKind::DFlash2 if engine.dflash_sampled_by_mtp => return Err("sampled requests draft with MTP on this engine (dflash_sampled_by_mtp): clear it to check DFlash2".into()),
        crate::engine::DrafterKind::DFlash2 => {}
        _ if engine.model.mtp.is_none() => return Err("no MTP head loaded".into()),
        _ => {}
    }
    // a short plain-text opening with many likely continuations (cheap to
    // read again for every reply, and varied enough to see differences)
    let prompt = engine.tokenizer.encode("My favourite animals, in no particular order:", false);
    let len = 6;
    let position = |replies: &[Vec<u32>], j: usize| -> Vec<u32> { replies.iter().map(|r| r[j]).collect() };
    let settings = [
        ("temperature 1.0, top-p 0.95, top-k 20", SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, ..SamplingParams::qwen_thinking() }),
        (
            "temperature 0.6, top-p 0.95, top-k 50, presence 1.5, repetition 1.1",
            SamplingParams { temperature: 0.6, top_p: 0.95, top_k: 50, presence_penalty: 1.5, repetition_penalty: 1.1, ..SamplingParams::qwen_thinking() },
        ),
    ];
    let drafting = self::settings(engine, true);
    if drafting.is_empty() {
        return Err("this backend can't draft (Backend::invariant_rows is 1)".into());
    }
    // len positions x drafting settings x sampling settings tests: fail
    // below 0.001 / tests
    let tests = len * drafting.len() * settings.len();
    let alpha = 0.001 / tests as f64;
    let mut worst = 1.0f64;
    for (name, params) in &settings {
        let plain: Vec<Vec<u32>> = (0..runs).map(|i| reply(engine, &prompt, len, params, 1_000_000 + i, None).map(|r| r.0)).collect::<Result<_, _>>()?;
        if name.starts_with("temperature 1.0") {
            // the test's power: temperature 0.8 must be told apart (a wrong
            // check would pull the output towards the head's guesses, which
            // differ from the main model's on about a third of tokens: a
            // bigger change than this)
            let cooler = SamplingParams { temperature: 0.8, ..params.clone() };
            let other: Vec<Vec<u32>> = (0..runs).map(|i| reply(engine, &prompt, len, &cooler, 2_000_000 + i, None).map(|r| r.0)).collect::<Result<_, _>>()?;
            let all = |v: &[Vec<u32>]| v.iter().flatten().copied().collect::<Vec<u32>>();
            let pv = same_distribution(&all(&plain), &all(&other));
            eprintln!("power check, temperature 1.0 vs 0.8 (all positions): p = {pv:.2e}");
            if pv >= 0.001 {
                return Err(format!("the test cannot tell temperature 1.0 from 0.8 (p = {pv:.2e}): more runs needed"));
            }
        }
        for (drafts, o) in &drafting {
            let mut stats = (0, 0);
            let mut drafted = Vec::with_capacity(runs as usize);
            for i in 0..runs {
                let (r, (a, p)) = reply(engine, &prompt, len, params, 3_000_000 + i, Some(o.clone()))?;
                stats.0 += a;
                stats.1 += p;
                drafted.push(r);
            }
            let ps: Vec<f64> = (0..len).map(|j| same_distribution(&position(&plain, j), &position(&drafted, j))).collect();
            let low = ps.iter().copied().fold(1.0, f64::min);
            worst = worst.min(low);
            eprintln!(
                "{name}, {drafts}: {} of {} drafts accepted; p-values by position {}",
                stats.0,
                stats.1,
                ps.iter().map(|p| format!("{p:.3}")).collect::<Vec<_>>().join(" ")
            );
            if !(stats.0 > 0 && stats.0 < stats.1) {
                return Err(format!("{name}, {drafts}: acceptance and rejection must both happen"));
            }
            if low <= alpha {
                return Err(format!("{name}, {drafts}: token frequencies differ from plain sampling (p = {low:.2e})"));
            }
        }
    }
    eprintln!("smallest p-value {worst:.4} (fails below {alpha:.1e})");
    Ok(worst)
}

/// Upper tail of the chi-square distribution: P(X >= x) with `k` degrees of
/// freedom (regularized upper incomplete gamma Q(k/2, x/2)).
pub fn chi2_tail(x: f64, k: usize) -> f64 {
    let (a, x) = (k as f64 / 2.0, x / 2.0);
    if x <= 0.0 {
        return 1.0;
    }
    let ln_gamma = |z: f64| -> f64 {
        // Lanczos (g = 7, n = 9)
        let c = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
        let z = z - 1.0;
        let mut s = c[0];
        for (i, &ci) in c.iter().enumerate().skip(1) {
            s += ci / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
    };
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        // series for P, then Q = 1 - P
        let (mut sum, mut term, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..10_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term < sum * 1e-15 {
                break;
            }
        }
        (1.0 - front * sum).max(0.0)
    } else {
        // continued fraction for Q (Lentz)
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        front * h
    }
}

/// Two-sample chi-square test that `a` and `b` (samples of tokens) come from
/// one distribution. Tokens seen fewer than 10 times in both together are
/// pooled into one category. Returns the p-value.
pub fn same_distribution(a: &[u32], b: &[u32]) -> f64 {
    use std::collections::BTreeMap;
    let mut ca: BTreeMap<u32, f64> = BTreeMap::new();
    let mut cb: BTreeMap<u32, f64> = BTreeMap::new();
    for &t in a {
        *ca.entry(t).or_default() += 1.0;
    }
    for &t in b {
        *cb.entry(t).or_default() += 1.0;
    }
    let mut cats: Vec<(f64, f64)> = Vec::new();
    let mut rest = (0.0, 0.0);
    let keys: std::collections::BTreeSet<u32> = ca.keys().chain(cb.keys()).copied().collect();
    for t in keys {
        let (x, y) = (ca.get(&t).copied().unwrap_or(0.0), cb.get(&t).copied().unwrap_or(0.0));
        if x + y >= 10.0 {
            cats.push((x, y));
        } else {
            rest.0 += x;
            rest.1 += y;
        }
    }
    if rest.0 + rest.1 > 0.0 {
        cats.push(rest);
    }
    if cats.len() < 2 || a.is_empty() || b.is_empty() {
        return 1.0;
    }
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (k1, k2) = ((nb / na).sqrt(), (na / nb).sqrt());
    let stat: f64 = cats.iter().map(|&(x, y)| (k1 * x - k2 * y).powi(2) / (x + y)).sum();
    chi2_tail(stat, cats.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_tail_known_values() {
        // textbook critical values: P(X >= x) for k degrees of freedom
        for (x, k, p) in [(3.841, 1, 0.05), (5.991, 2, 0.05), (9.210, 2, 0.01), (18.307, 10, 0.05), (0.0, 3, 1.0)] {
            let got = chi2_tail(x, k);
            assert!((got - p).abs() < 1e-3, "chi2_tail({x}, {k}) = {got}, expected {p}");
        }
    }

    #[test]
    fn same_distribution_tells_apart() {
        // same proportions: a high p-value; very different ones: tiny
        let a: Vec<u32> = (0..600).map(|i| (i % 3) as u32).collect();
        let b: Vec<u32> = (0..600).map(|i| ((i + 1) % 3) as u32).collect();
        assert!(same_distribution(&a, &b) > 0.5);
        let c: Vec<u32> = (0..600).map(|i| if i % 10 == 0 { 1 } else { 0 }).collect();
        assert!(same_distribution(&a, &c) < 1e-6);
    }
}
