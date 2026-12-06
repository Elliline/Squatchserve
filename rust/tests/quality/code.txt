//! Choosing the next token from the model's logits.
//!
//! Defaults are Qwen's recommended settings for Qwen4:
//!   thinking on:  temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence 0
//!   thinking off: temperature 0.7, top_p 0.80, top_k 20, min_p 0, presence 1.5
//! Temperature 0 means greedy: the highest logit, lowest token id on ties
//! (the same choice PyTorch's argmax makes).

use crate::error::{Error, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl SamplingParams {
    pub fn qwen_thinking() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
    pub fn qwen_non_thinking() -> Self {
        SamplingParams {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
    pub fn greedy() -> Self {
        SamplingParams { temperature: 0.0, ..Self::qwen_thinking() }
    }
    pub fn for_thinking(thinking: bool) -> Self {
        if thinking { Self::qwen_thinking() } else { Self::qwen_non_thinking() }
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::invalid(m.to_string()));
        if !(self.temperature.is_finite() && (0.0..=100.0).contains(&self.temperature)) {
            return bad("temperature must be between 0 and 100");
        }
        if !(self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad("top_p must be greater than 0 and at most 1");
        }
        if !(self.min_p.is_finite() && (0.0..=1.0).contains(&self.min_p)) {
            return bad("min_p must be between 0 and 1");
        }
        if !(self.presence_penalty.is_finite() && (-2.0..=2.0).contains(&self.presence_penalty)) {
            return bad("presence_penalty must be between -2 and 2");
        }
        if !(self.frequency_penalty.is_finite() && (-2.0..=2.0).contains(&self.frequency_penalty)) {
            return bad("frequency_penalty must be between -2 and 2");
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0 && self.repetition_penalty <= 10.0) {
            return bad("repetition_penalty must be greater than 0 and at most 10");
        }
        Ok(())
    }
}

/// Small, fast, seedable random numbers (SplitMix64). Not for secrets.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn from_entropy() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let addr = &t as *const u64 as u64;
        Rng(t ^ addr.rotate_left(32) ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Index of the largest value; the lowest index wins ties. NaN never wins.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Sampler state for one sequence: the penalties need to know which tokens
/// were already generated.
pub struct Sampler {
    pub params: SamplingParams,
    rng: Rng,
    counts: HashMap<u32, u32>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = match params.seed {
            Some(s) => Rng::new(s),
            None => Rng::from_entropy(),
        };
        Sampler { params, rng, counts: HashMap::new() }
    }

    /// Record a generated token (for penalties).
    pub fn observe(&mut self, id: u32) {
        *self.counts.entry(id).or_insert(0) += 1;
    }

    /// Pick the next token. `logits` is modified (penalties, temperature).
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        self.apply_penalties(logits);
        if self.params.temperature == 0.0 {
            return argmax(logits);
        }
        let Some((idx, probs)) = self.candidates(logits) else { return argmax(logits) };
        let mass: f64 = probs.iter().sum();
        let mut r = self.rng.next_f64() * mass;
        for (j, &q) in probs.iter().enumerate() {
            if r < q {
                return idx[j];
            }
            r -= q;
        }
        idx[idx.len() - 1]
    }

    /// Speculative decoding: the token to emit where a draft model proposed
    /// `draft`. Returns `draft` if it is accepted, otherwise the replacement.
    /// Greedy: the highest logit (accepted when it is the draft). Sampling:
    /// accept with the target probability p(draft); on rejection sample from
    /// p with the draft removed. Since the draft is a single token chosen
    /// without randomness, this gives exactly the distribution `sample` does.
    pub fn verify_draft(&mut self, logits: &mut [f32], draft: u32) -> u32 {
        self.apply_penalties(logits);
        if self.params.temperature == 0.0 {
            return argmax(logits);
        }
        let Some((idx, probs)) = self.candidates(logits) else { return argmax(logits) };
        let mass: f64 = probs.iter().sum();
        let pd = idx.iter().position(|&i| i == draft).map_or(0.0, |j| probs[j] / mass);
        if self.rng.next_f64() < pd {
            return draft;
        }
        let rest = mass - pd * mass;
        if !(rest > 0.0) {
            return draft;
        }
        let mut r = self.rng.next_f64() * rest;
        let mut last = None;
        for (j, &q) in probs.iter().enumerate() {
            if idx[j] == draft {
                continue;
            }
            last = Some(idx[j]);
            if r < q {
                return idx[j];
            }
            r -= q;
        }
        last.unwrap_or(draft)
    }

    /// Penalties apply to generated tokens only (like vLLM's defaults).
    fn apply_penalties(&self, logits: &mut [f32]) {
        let p = &self.params;
        if p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
            for (&id, &n) in &self.counts {
                let Some(l) = logits.get_mut(id as usize) else { continue };
                if p.repetition_penalty != 1.0 {
                    *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
                }
                *l -= p.presence_penalty + p.frequency_penalty * n as f32;
            }
        }
    }

    /// The tokens that may be sampled and their (unnormalized) probabilities,
    /// highest first: top_k, temperature, min_p, top_p. None if no logit is finite.
    fn candidates(&self, logits: &[f32]) -> Option<(Vec<u32>, Vec<f64>)> {
        let p = &self.params;
        // Candidates: top_k (0 = all), sorted by logit, highest first (ties: lower id first)
        let mut idx: Vec<u32> = (0..logits.len() as u32).filter(|&i| logits[i as usize].is_finite()).collect();
        if idx.is_empty() {
            return None;
        }
        let k = if p.top_k == 0 { idx.len() } else { p.top_k.min(idx.len()) };
        let cmp = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, cmp);
            idx.truncate(k);
        }
        idx.sort_by(cmp);
        let t = p.temperature as f64;
        let maxl = logits[idx[0] as usize] as f64;
        let mut probs: Vec<f64> = idx.iter().map(|&i| ((logits[i as usize] as f64 - maxl) / t).exp()).collect();
        let total: f64 = probs.iter().sum();
        for q in probs.iter_mut() {
            *q /= total;
        }
        // min_p: drop tokens below min_p * top probability
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let cut = probs[0] * p.min_p as f64;
            keep = probs.iter().take_while(|&&q| q >= cut).count().max(1);
        }
        // top_p: smallest prefix whose mass reaches top_p
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut n = 0;
            for &q in probs.iter().take(keep) {
                acc += q;
                n += 1;
                if acc >= p.top_p as f64 {
                    break;
                }
            }
            keep = n.max(1);
        }
        idx.truncate(keep);
        probs.truncate(keep);
        Some((idx, probs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speculative verification must give the same distribution as sampling,
    /// whatever the draft is (a likely token, an unlikely one, or one outside top_k).
    #[test]
    fn verify_draft_keeps_the_distribution() {
        let logits = [0.0f32, 1.0, 2.0, -1.0, 0.5];
        let params = SamplingParams { temperature: 0.8, top_p: 0.95, top_k: 4, min_p: 0.0, presence_penalty: 0.0, frequency_penalty: 0.0, repetition_penalty: 1.0, seed: Some(7) };
        let trials = 200_000;
        let mut want = [0usize; 5];
        let mut s = Sampler::new(params.clone());
        for _ in 0..trials {
            want[s.sample(&mut logits.clone()) as usize] += 1;
        }
        for draft in [2u32, 0, 3] {
            let mut got = [0usize; 5];
            let mut s = Sampler::new(SamplingParams { seed: Some(11 + draft as u64), ..params.clone() });
            for _ in 0..trials {
                got[s.verify_draft(&mut logits.clone(), draft) as usize] += 1;
            }
            for t in 0..5 {
                let (a, b) = (want[t] as f64 / trials as f64, got[t] as f64 / trials as f64);
                assert!((a - b).abs() < 0.006, "draft {draft}, token {t}: sampling {a:.4}, verified {b:.4}");
            }
        }
        // greedy: the highest logit, whatever the draft
        let mut g = Sampler::new(SamplingParams::greedy());
        assert_eq!(g.verify_draft(&mut logits.clone(), 0), 2);
        assert_eq!(g.verify_draft(&mut logits.clone(), 2), 2);
    }

    #[test]
    fn greedy_lowest_index_on_ties() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        let mut s = Sampler::new(SamplingParams::greedy());
        assert_eq!(s.sample(&mut [0.0, 5.0, 5.0]), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut p = SamplingParams::qwen_thinking();
        p.top_k = 1;
        p.seed = Some(7);
        let mut s = Sampler::new(p);
        for _ in 0..20 {
            assert_eq!(s.sample(&mut [0.1, 2.0, 1.9, -1.0]), 1);
        }
    }

    #[test]
    fn seeded_sampling_repeats() {
        let mut p = SamplingParams::qwen_thinking();
        p.seed = Some(42);
        let run = |p: &SamplingParams| {
            let mut s = Sampler::new(p.clone());
            (0..50).map(|_| s.sample(&mut [1.0, 1.1, 0.9, 1.05, 0.2])).collect::<Vec<_>>()
        };
        assert_eq!(run(&p), run(&p));
    }

    #[test]
    fn presence_penalty_lowers_seen_tokens() {
        let mut p = SamplingParams::greedy();
        p.presence_penalty = 1.5;
        let mut s = Sampler::new(p);
        s.observe(0);
        assert_eq!(s.sample(&mut [2.0, 1.0]), 1);
    }
}
