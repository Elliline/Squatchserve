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

/// The distribution a sampler draws from for one position: candidate ids,
/// highest probability first (ties: lower id first), with their
/// probabilities. `probs` are each candidate's share of the candidates left
/// after top-k (before min-p and top-p), so the kept ones sum to `mass`
/// (at most 1); the probability of drawing `ids[i]` is `probs[i] / mass`.
/// Greedy (temperature 0) is one id with probability 1 and `fixed` set
/// (no random number is used to choose it).
#[derive(Debug, Clone, PartialEq)]
pub struct Dist {
    pub ids: Vec<u32>,
    pub probs: Vec<f64>,
    pub mass: f64,
    pub fixed: bool,
}

impl Dist {
    fn one(id: u32) -> Dist {
        Dist { ids: vec![id], probs: vec![1.0], mass: 1.0, fixed: true }
    }
    /// The probability of drawing `id` (0 if it is not a candidate).
    pub fn prob(&self, id: u32) -> f64 {
        self.ids.iter().position(|&i| i == id).map_or(0.0, |j| self.probs[j] / self.mass)
    }
    /// Draw with `u` uniform in [0, 1).
    pub fn draw(&self, u: f64) -> u32 {
        let mut r = u * self.mass;
        for (j, &q) in self.probs.iter().enumerate() {
            if r < q {
                return self.ids[j];
            }
            r -= q;
        }
        self.ids[self.ids.len() - 1]
    }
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

    /// Whether the penalties are on (they change the logits).
    pub fn penalized(&self) -> bool {
        let p = &self.params;
        p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0
    }

    /// The next random number, uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }

    /// Pick the next token. `logits` is modified (penalties).
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        let d = self.dist_mut(logits, &[]);
        if d.fixed {
            return d.ids[0];
        }
        let u = self.rng.next_f64();
        d.draw(u)
    }

    /// The distribution `sample` would draw from if the tokens in `extra`
    /// had been observed too (in addition to the ones already observed).
    /// `logits` is not changed.
    pub fn dist(&self, logits: &[f32], extra: &[u32]) -> Dist {
        let mut l = logits.to_vec();
        self.dist_mut(&mut l, extra)
    }

    fn dist_mut(&self, logits: &mut [f32], extra: &[u32]) -> Dist {
        let p = &self.params;
        // Penalties apply to generated tokens only (like vLLM's defaults).
        if self.penalized() {
            let mut counts;
            let counts_ref = if extra.is_empty() {
                &self.counts
            } else {
                counts = self.counts.clone();
                for &id in extra {
                    *counts.entry(id).or_insert(0) += 1;
                }
                &counts
            };
            for (&id, &n) in counts_ref {
                let Some(l) = logits.get_mut(id as usize) else { continue };
                if p.repetition_penalty != 1.0 {
                    *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
                }
                *l -= p.presence_penalty + p.frequency_penalty * n as f32;
            }
        }
        if p.temperature == 0.0 {
            return Dist::one(argmax(logits));
        }
        // Candidates: top_k (0 = all), sorted by logit, highest first (ties: lower id first)
        let cmp = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
        let mut idx: Vec<u32> = if p.top_k > 0 && p.top_k < 1024 {
            top_k_finite(logits, p.top_k)
        } else {
            let mut idx: Vec<u32> = (0..logits.len() as u32).filter(|&i| logits[i as usize].is_finite()).collect();
            let k = if p.top_k == 0 { idx.len() } else { p.top_k.min(idx.len()) };
            if k > 0 && k < idx.len() {
                idx.select_nth_unstable_by(k - 1, cmp);
                idx.truncate(k);
            }
            idx.sort_by(cmp);
            idx
        };
        if idx.is_empty() {
            return Dist::one(argmax(logits));
        }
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
        let mass: f64 = probs.iter().sum();
        Dist { ids: idx, probs, mass, fixed: false }
    }
}

/// The `k` finite values ranked highest (higher value first, lower index
/// first on ties), in that order: one pass, keeping a short sorted list.
fn top_k_finite(v: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<u32> = Vec::with_capacity(k + 1);
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            continue;
        }
        if best.len() == k {
            // indices only grow, so a tie with the last kept one ranks after it
            if x.total_cmp(&v[best[k - 1] as usize]) != std::cmp::Ordering::Greater {
                continue;
            }
        }
        // first position whose value is below x (equal values keep their lower index first)
        let pos = best.partition_point(|&b| v[b as usize].total_cmp(&x) != std::cmp::Ordering::Less);
        best.insert(pos, i as u32);
        best.truncate(k);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut rng = Rng::new(5);
        for case in 0..200 {
            let n = 1 + (rng.next_u64() % 3000) as usize;
            // few distinct values, so many ties; some infinities and NaN
            let v: Vec<f32> = (0..n)
                .map(|_| match rng.next_u64() % 50 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    2 => f32::INFINITY,
                    r => (r % 17) as f32 * 0.25 - 2.0,
                })
                .collect();
            let mut all: Vec<u32> = (0..n as u32).filter(|&i| v[i as usize].is_finite()).collect();
            all.sort_by(|a, b| v[*b as usize].total_cmp(&v[*a as usize]).then(a.cmp(b)));
            for k in [1, 2, 7, 20, 50, 5000] {
                let want: Vec<u32> = all.iter().copied().take(k).collect();
                assert_eq!(top_k_finite(&v, k), want, "case {case}, k {k}");
            }
        }
    }

    #[test]
    fn dist_with_extra_equals_observing_first() {
        let mut p = SamplingParams::qwen_thinking();
        p.presence_penalty = 1.0;
        p.frequency_penalty = 0.5;
        p.repetition_penalty = 1.2;
        let logits: Vec<f32> = (0..300).map(|i| ((i * 37) % 101) as f32 * 0.05 - 1.0).collect();
        let mut a = Sampler::new(p.clone());
        a.observe(3);
        let mut b = Sampler::new(p);
        b.observe(3);
        b.observe(17);
        b.observe(17);
        assert_eq!(a.dist(&logits, &[17, 17]), b.dist(&logits, &[]));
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
