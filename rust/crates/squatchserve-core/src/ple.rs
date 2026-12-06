//! The n-gram table ("PLE", per-layer embeddings) of Qwen4.
//!
//! At one layer (layer index 1 in Qwen4-35B-A3B: `ple_layer_ids = [2]`),
//! every token looks up 16 rows of a 160-million-row table: 8 rows hashed
//! from the token and the one before it (bigram), 8 from the last three
//! tokens (trigram). The rows are 128 numbers each; joined they make a 2048
//! vector that is projected and mixed into the hidden streams.
//!
//! The table is 20 GB of FP8 split into 128 shards. It stays memory-mapped
//! on the host for every backend (only 16 rows per token are read, ~2 KB),
//! the same choice vLLM makes with its PLE CPU offload. The rows are decoded
//! here and uploaded as a small bf16 `[n, 2048]` tensor.
//!
//! Hashing follows the reference exactly (64-bit wrapping multiply, XOR,
//! non-negative remainder). History before the prompt, and history across an
//! end-of-text token, counts as the end-of-text token.

use crate::config::Qwen4Config;
use crate::error::{Error, Result};
use crate::numerics::{bf16_to_f32, f32_to_bf16_bits, fp8_e4m3_to_f32};
use crate::safetensors::{Checkpoint, StDtype, TensorView};

#[derive(Clone)]
pub struct NgramTable {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub eos: u32,
    pub multipliers: Vec<i64>,
    pub head_vocab: Vec<i64>,
    pub head_offset: Vec<i64>,
    pub rows_per_shard: usize,
    shards: Vec<TensorView>,
    /// bf16 value of the per-tensor scale
    scale: f32,
}

const MASK64: u128 = (1u128 << 64) - 1;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// The reference's `_build_layer_multipliers` (used to check the checkpoint).
pub fn layer_multipliers(unigram_vocab: u64, ngram_size: usize, ple_index: u64, seed: u64) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half = (multiplier_max / 2).max(1);
    let base = seed.wrapping_add(PRIME_1.wrapping_mul(ple_index));
    (0..ngram_size as u64)
        .map(|i| {
            let v = ((base as u128 + (GAMMA as u128) * (i as u128 + 1)) & MASK64) as u64;
            (2 * (splitmix64(v) % half) + 1) as i64
        })
        .collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// The reference's per-head table sizes: the k-th prime after `base - 1`.
pub fn head_vocab_sizes(base: u64, heads: usize, ple_index: usize) -> Vec<i64> {
    let mut out = Vec::new();
    let mut p = base - 1;
    let first = ple_index * heads;
    for k in 0..first + heads {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
        if k >= first {
            out.push(p as i64);
        }
    }
    out
}

impl NgramTable {
    pub fn load(ck: &Checkpoint, cfg: &Qwen4Config, layer: usize, ple_index: usize) -> Result<Self> {
        let p = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let multipliers = ck.get(&format!("{p}.layer_multipliers"))?.to_i64()?;
        let head_vocab = ck.get(&format!("{p}.ngram_heads_vocab_sizes"))?.to_i64()?;
        let head_offset = ck.get(&format!("{p}.ngram_heads_offsets"))?.to_i64()?;
        let heads = cfg.ngram_heads();
        if multipliers.len() != cfg.ngram_size || head_vocab.len() != heads || head_offset.len() != heads {
            return Err(Error::model("n-gram table buffers have unexpected sizes"));
        }
        // Check the stored hashing constants against the reference formulas.
        let want = layer_multipliers(cfg.vocab_size as u64, cfg.ngram_size, ple_index as u64, cfg.ngram_seed);
        if want != multipliers {
            return Err(Error::model("n-gram multipliers in the checkpoint don't match the reference formula"));
        }
        let want_sizes = head_vocab_sizes(cfg.ngram_vocab_base, heads, ple_index);
        if want_sizes != head_vocab {
            return Err(Error::model("n-gram head sizes in the checkpoint don't match the reference formula"));
        }
        let mut off = 0i64;
        for (i, &s) in head_vocab.iter().enumerate() {
            if head_offset[i] != off {
                return Err(Error::model("n-gram head offsets are not the running sum of the sizes"));
            }
            off += s;
        }
        let total = off as u64;
        let padded = total.div_ceil(cfg.ngram_vocab_divisor) * cfg.ngram_vocab_divisor;
        let head_dim = cfg.ple_head_dim();
        let parts = cfg.split_ngram_parts;
        if padded % parts as u64 != 0 {
            return Err(Error::model("n-gram table doesn't split evenly into its shards"));
        }
        let rows_per_shard = (padded / parts as u64) as usize;
        let mut shards = Vec::with_capacity(parts);
        for s in 0..parts {
            shards.push(ck.get_checked(&format!("{p}.ngram_embedding.shard_{s}.weight"), StDtype::F8E4M3, &[rows_per_shard, head_dim])?);
        }
        let sv = ck.get(&format!("{p}.ngram_embedding.weight_scale"))?;
        if sv.numel() != 1 {
            return Err(Error::model("n-gram table scale is not a single number"));
        }
        let scale = bf16_to_f32(f32_to_bf16_bits(sv.to_f32()?[0]));
        Ok(NgramTable {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            head_dim,
            eos: cfg.eos_token_id,
            multipliers,
            head_vocab,
            head_offset,
            rows_per_shard,
            shards,
            scale,
        })
    }

    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Table rows for each new token. `history` holds the tokens before the
    /// new ones (only the last `ngram_size - 1` matter; missing ones count as
    /// end-of-text). Returns `n * heads` row numbers.
    pub fn row_ids(&self, history: &[u32], new: &[u32]) -> Vec<u64> {
        let ctx = self.context_len();
        let mut hist: Vec<u32> = vec![self.eos; ctx.saturating_sub(history.len())];
        hist.extend_from_slice(&history[history.len().saturating_sub(ctx)..]);
        hist.extend_from_slice(new);
        let heads = self.heads_per_ngram * (self.ngram_size - 1);
        let mut out = Vec::with_capacity(new.len() * heads);
        for t in 0..new.len() {
            let j = ctx + t; // index of the new token in hist
            // shifted[s] = hist[j - s] unless an end-of-text token sits in hist[j-s .. j-1]
            let mut shifted = vec![self.eos as i64; self.ngram_size];
            shifted[0] = hist[j] as i64;
            for s in 1..self.ngram_size {
                if j < s {
                    break;
                }
                // the segment restarts after any eos in positions j-s .. j-1
                if hist[j - s..j].contains(&self.eos) {
                    break;
                }
                shifted[s] = hist[j - s] as i64;
            }
            for ngram in 2..=self.ngram_size {
                let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
                for (pos, &sh) in shifted.iter().enumerate().take(ngram).skip(1) {
                    mixed ^= sh.wrapping_mul(self.multipliers[pos]);
                }
                let start = (ngram - 2) * self.heads_per_ngram;
                for h in start..start + self.heads_per_ngram {
                    let id = mixed.rem_euclid(self.head_vocab[h]) + self.head_offset[h];
                    out.push(id as u64);
                }
            }
        }
        out
    }

    /// The bf16 embedding `[n, heads*head_dim]` for the given row ids, as bf16
    /// bits: each value is `rb(fp8 · scale)`, like the reference's FP8 lookup.
    /// Start reading the whole table into the page cache in the background
    /// (the pages stay ordinary, reclaimable cache). Without this every new
    /// n-gram is a page fault from disk while decoding: 16 of them per token
    /// took 0.8 ms on Sparky.
    pub fn prefetch_all(&self) {
        for v in &self.shards {
            v.will_need(0, v.bytes().len());
        }
    }

    pub fn gather(&self, rows: &[u64]) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(rows.len() * self.head_dim);
        // start every row's read first, so cold rows load in parallel
        for &r in rows {
            let (shard, row) = ((r / self.rows_per_shard as u64) as usize, (r % self.rows_per_shard as u64) as usize);
            if let Some(v) = self.shards.get(shard) {
                v.will_need(row * self.head_dim, self.head_dim);
            }
        }
        for &r in rows {
            let shard = (r / self.rows_per_shard as u64) as usize;
            let row = (r % self.rows_per_shard as u64) as usize;
            let view = self.shards.get(shard).ok_or_else(|| Error::model(format!("n-gram row {r} is outside the table")))?;
            let bytes = &view.bytes()[row * self.head_dim..(row + 1) * self.head_dim];
            for &b in bytes {
                out.push(f32_to_bf16_bits(fp8_e4m3_to_f32(b) * self.scale));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primes_after_base() {
        // the first primes after 9_999_999 are 10_000_019, 10_000_079, ...
        assert_eq!(head_vocab_sizes(10_000_000, 2, 0), vec![10_000_019, 10_000_079]);
    }
}
