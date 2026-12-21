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
    store: Store,
}

/// Where the table's rows live.
#[derive(Clone)]
enum Store {
    /// Qwen's FP8 checkpoint: equal shards of the whole table, one per-tensor
    /// scale (its bf16 value).
    Fp8 { shards: Vec<TensorView>, scale: f32 },
    /// MLX files: one affine-quantized table per hash head, `(weight, scales,
    /// biases)`; values are `rb(scale · q + bias)` like every MLX weight.
    Affine { heads: Vec<(TensorView, TensorView, TensorView)>, bits: usize, group: usize },
    /// A GGUF: the whole table as one matrix of quantized rows
    /// (`[rows, row bytes]`), each row dequantized as stored.
    Gguf { table: TensorView, ty: crate::gguf::GgmlType },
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
            store: Store::Fp8 { shards, scale },
        })
    }

    /// The table from an MLX checkpoint (`model.layers.{layer}.ple...`): one
    /// quantized table per head, sized by the reference's prime formula. The
    /// hashing constants are not stored there; they come from the reference
    /// formulas (the FP8 loader checks those formulas against Qwen's stored
    /// values).
    pub fn load_mlx(ck: &Checkpoint, cfg: &Qwen4Config, layer: usize, ple_index: usize) -> Result<Self> {
        let p = format!("model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        let heads = cfg.ngram_heads();
        let head_dim = cfg.ple_head_dim();
        let multipliers = layer_multipliers(cfg.vocab_size as u64, cfg.ngram_size, ple_index as u64, cfg.ngram_seed);
        let head_vocab = head_vocab_sizes(cfg.ngram_vocab_base, heads, ple_index);
        let mut head_offset = Vec::with_capacity(heads);
        let mut off = 0i64;
        for &v in &head_vocab {
            head_offset.push(off);
            off += v;
        }
        let mut tables = Vec::with_capacity(heads);
        let (mut bits, mut group) = (0usize, 0usize);
        for (h, &rows) in head_vocab.iter().enumerate() {
            let w = ck.get(&format!("{p}.{h}.weight"))?;
            let sc = ck.get(&format!("{p}.{h}.scales"))?;
            let bi = ck.get(&format!("{p}.{h}.biases"))?;
            let rows = rows as usize;
            let bad = |m: &str| Error::model(format!("n-gram table {h}: {m}"));
            if w.dtype != StDtype::U32 || w.shape.len() != 2 || w.shape[0] != rows {
                return Err(bad("unexpected weight shape"));
            }
            if (w.shape[1] * 32) % head_dim != 0 {
                return Err(bad("packed width doesn't fit the head size"));
            }
            let b = w.shape[1] * 32 / head_dim;
            if sc.dtype != StDtype::BF16 || bi.dtype != StDtype::BF16 || sc.shape != bi.shape || sc.shape.len() != 2 || sc.shape[0] != rows || sc.shape[1] == 0 || head_dim % sc.shape[1] != 0 {
                return Err(bad("unexpected scales/biases"));
            }
            let g = head_dim / sc.shape[1];
            if !(2..=8).contains(&b) || (h > 0 && (b != bits || g != group)) {
                return Err(bad("unsupported or mixed bit widths"));
            }
            (bits, group) = (b, g);
            tables.push((w, sc, bi));
        }
        Ok(NgramTable {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            head_dim,
            eos: cfg.eos_token_id,
            multipliers,
            head_vocab,
            head_offset,
            rows_per_shard: 0,
            store: Store::Affine { heads: tables, bits, group },
        })
    }

    /// The table from a GGUF (`gguf_qwen4`): one matrix of quantized rows;
    /// the hashing constants come from the reference formulas (as for MLX).
    pub fn load_gguf(ck: &Checkpoint, cfg: &Qwen4Config, layer: usize, ple_index: usize) -> Result<Self> {
        let name = format!("model.language_model.layers.{layer}.ple.ple_embedding.gguf_table.weight");
        let heads = cfg.ngram_heads();
        let head_dim = cfg.ple_head_dim();
        let multipliers = layer_multipliers(cfg.vocab_size as u64, cfg.ngram_size, ple_index as u64, cfg.ngram_seed);
        let head_vocab = head_vocab_sizes(cfg.ngram_vocab_base, heads, ple_index);
        let mut head_offset = Vec::with_capacity(heads);
        let mut off = 0i64;
        for &v in &head_vocab {
            head_offset.push(off);
            off += v;
        }
        let table = ck.get(&name)?;
        let (ty, cols) = ck.gguf_type(&name).ok_or_else(|| Error::model(format!("{name} is not a GGUF table")))?;
        if cols != head_dim || (table.shape[0] as i64) < off {
            return Err(Error::model(format!("{name}: {} rows of {cols}, expected at least {off} rows of {head_dim}", table.shape[0])));
        }
        Ok(NgramTable {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            head_dim,
            eos: cfg.eos_token_id,
            multipliers,
            head_vocab,
            head_offset,
            rows_per_shard: 0,
            store: Store::Gguf { table, ty },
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

    /// The memory-mapped pieces of the table: the FP8 shards, or each MLX
    /// head's weight, scales and biases.
    fn views(&self) -> Vec<&TensorView> {
        match &self.store {
            Store::Fp8 { shards, .. } => shards.iter().collect(),
            Store::Affine { heads, .. } => heads.iter().flat_map(|(w, s, b)| [w, s, b]).collect(),
            Store::Gguf { table, .. } => vec![table],
        }
    }

    /// Bytes of the whole table as stored (20.5 GB of FP8 for Qwen4-35B-A3B).
    pub fn bytes(&self) -> u64 {
        self.views().iter().map(|v| v.bytes().len() as u64).sum()
    }

    /// Read the table into the page cache, shard by shard (the pages stay
    /// ordinary, reclaimable cache). Without this every new n-gram is a page
    /// fault from disk while decoding: 16 of them per token took 0.8 ms on
    /// Sparky. Each shard is read before the next is started (one byte per
    /// page is touched, after a readahead hint), so `enough(still_to_read)`
    /// is asked before each shard with what is really left; once it says
    /// no, the rest is read from disk on demand, as with `Never`. Returns
    /// the bytes read.
    pub fn prefetch(&self, mut enough: impl FnMut(u64) -> bool) -> u64 {
        let total = self.bytes();
        let mut done = 0u64;
        for v in self.views() {
            if !enough(total - done) {
                break;
            }
            let bytes = v.bytes();
            v.will_need(0, bytes.len());
            let mut sum = 0u8;
            for i in (0..bytes.len()).step_by(4096) {
                // SAFETY: i < bytes.len(); a volatile read so the page is really faulted in
                sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(bytes.as_ptr().add(i)) });
            }
            std::hint::black_box(sum);
            done += bytes.len() as u64;
        }
        done
    }

    pub fn gather(&self, rows: &[u64]) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(rows.len() * self.head_dim);
        let (shards, scale) = match &self.store {
            Store::Fp8 { shards, scale } => (shards, *scale),
            Store::Gguf { table, ty } => {
                let row = table.shape[1];
                for &r in rows {
                    if (r as usize) < table.shape[0] {
                        table.will_need(r as usize * row, row);
                    }
                }
                let mut vals = vec![0f32; self.head_dim];
                for &r in rows {
                    let r = r as usize;
                    if r >= table.shape[0] {
                        return Err(Error::model(format!("n-gram row {r} is outside the table")));
                    }
                    crate::gguf::dequantize(*ty, &table.bytes()[r * row..(r + 1) * row], &mut vals)?;
                    out.extend(vals.iter().map(|&v| f32_to_bf16_bits(v)));
                }
                return Ok(out);
            }
            Store::Affine { heads, bits, group } => {
                for &r in rows {
                    let r = r as i64;
                    let h = (0..self.head_vocab.len())
                        .find(|&h| r >= self.head_offset[h] && r < self.head_offset[h] + self.head_vocab[h])
                        .ok_or_else(|| Error::model(format!("n-gram row {r} is outside the table")))?;
                    let local = (r - self.head_offset[h]) as usize;
                    let (w, sc, bi) = &heads[h];
                    let row_bytes = self.head_dim * bits / 8;
                    let groups = self.head_dim / group;
                    let packed = &w.bytes()[local * row_bytes..(local + 1) * row_bytes];
                    let s = &sc.bytes()[local * groups * 2..(local + 1) * groups * 2];
                    let b = &bi.bytes()[local * groups * 2..(local + 1) * groups * 2];
                    for c in 0..self.head_dim {
                        let g = c / group;
                        let sv = bf16_to_f32(u16::from_le_bytes([s[2 * g], s[2 * g + 1]]));
                        let bv = bf16_to_f32(u16::from_le_bytes([b[2 * g], b[2 * g + 1]]));
                        out.push(f32_to_bf16_bits(crate::backend::affine_value(packed, c, *bits, sv, bv)));
                    }
                }
                return Ok(out);
            }
        };
        // start every row's read first, so cold rows load in parallel
        for &r in rows {
            let (shard, row) = ((r / self.rows_per_shard as u64) as usize, (r % self.rows_per_shard as u64) as usize);
            if let Some(v) = shards.get(shard) {
                v.will_need(row * self.head_dim, self.head_dim);
            }
        }
        for &r in rows {
            let shard = (r / self.rows_per_shard as u64) as usize;
            let row = (r % self.rows_per_shard as u64) as usize;
            let view = shards.get(shard).ok_or_else(|| Error::model(format!("n-gram row {r} is outside the table")))?;
            let bytes = &view.bytes()[row * self.head_dim..(row + 1) * self.head_dim];
            for &b in bytes {
                out.push(f32_to_bf16_bits(fp8_e4m3_to_f32(b) * scale));
            }
        }
        Ok(out)
    }
}

/// Whether to read the n-gram table into memory when a model loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlePrefetch {
    /// Only while free memory ([`mem_available`]: MemAvailable on Linux,
    /// free + inactive pages on macOS) stays at least what is left to read
    /// plus the spare memory [`prefetch_headroom`] keeps; checked again
    /// before every shard. On Linux MemAvailable counts page cache (the
    /// table's own pages too) as free, so what stops it is other programs
    /// taking memory, e.g. a second model being loaded; on macOS the table's
    /// pages turn active as they are read and stop counting. On macOS the
    /// model's whole size also counts as used, read yet or not
    /// ([`room_for_table`]); the margin must cover what is allocated after
    /// the check (a DFlash2 drafter, the KV cache).
    ///
    /// The default: it can't push a busy machine into swap or out of memory.
    Auto,
    /// Always read the whole table (the old behaviour).
    Always,
    /// Never: every row is read from disk the first time it's needed.
    Never,
}

/// Free memory to keep spare, beyond the table itself, before `Auto` reads
/// it: the default everywhere but macOS, and the most macOS keeps.
pub const PREFETCH_HEADROOM: u64 = 30 << 30;

/// The least macOS keeps spare, however small the machine.
pub const MAC_MIN_HEADROOM: u64 = 8 << 30;

/// The spare memory `Auto` keeps on a Mac with `total` bytes of memory: an
/// eighth of it, from [`MAC_MIN_HEADROOM`] up to [`PREFETCH_HEADROOM`]. A
/// 64 GB Mac keeps 8 GB, a 128 GB one 16 GB, 240 GB and up 30 GB. Unknown
/// memory keeps the full [`PREFETCH_HEADROOM`].
pub fn headroom_for_machine(total: Option<u64>) -> u64 {
    match total {
        Some(t) => (t / 8).clamp(MAC_MIN_HEADROOM, PREFETCH_HEADROOM),
        None => PREFETCH_HEADROOM,
    }
}

/// SQUATCHSERVE_PLE_HEADROOM_GB as bytes: a number of GiB from 0 to 1024.
/// None for anything else.
fn parse_headroom_gb(v: &str) -> Option<u64> {
    let gb: f64 = v.trim().parse().ok()?;
    (gb.is_finite() && (0.0..=1024.0).contains(&gb)).then(|| (gb * (1u64 << 30) as f64) as u64)
}

/// The spare memory `Auto` keeps beyond the table: SQUATCHSERVE_PLE_HEADROOM_GB
/// if set (GiB), else on macOS [`headroom_for_machine`] of this Mac's memory,
/// else [`PREFETCH_HEADROOM`] (Linux and the rest: unchanged). Worked out once.
pub fn prefetch_headroom() -> u64 {
    use std::sync::OnceLock;
    static HEADROOM: OnceLock<u64> = OnceLock::new();
    *HEADROOM.get_or_init(|| {
        let default = if cfg!(target_os = "macos") { headroom_for_machine(mem_total()) } else { PREFETCH_HEADROOM };
        match std::env::var("SQUATCHSERVE_PLE_HEADROOM_GB") {
            Err(_) => default,
            Ok(v) => parse_headroom_gb(&v).unwrap_or_else(|| {
                eprintln!("SQUATCHSERVE_PLE_HEADROOM_GB={v:?} not understood (GiB, 0 to 1024): using the default");
                default
            }),
        }
    })
}

/// This machine's memory in bytes (hw.memsize on macOS; None elsewhere,
/// where nothing uses it).
pub fn mem_total() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: the name is NUL-terminated, v is a u64 and len its size, as
        // hw.memsize (a 64-bit integer) needs; no new value is set.
        let r = unsafe { libc::sysctlbyname(c"hw.memsize".as_ptr(), (&mut v as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
        (r == 0 && len == std::mem::size_of::<u64>() && v > 0).then_some(v)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

impl PlePrefetch {
    /// `auto`, `on`/`always`/`1`, `off`/`never`/`0`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(PlePrefetch::Auto),
            "on" | "always" | "1" | "true" => Some(PlePrefetch::Always),
            "off" | "never" | "0" | "false" => Some(PlePrefetch::Never),
            _ => None,
        }
    }

    /// The setting from SQUATCHSERVE_PLE_PREFETCH; `Auto` when unset or not
    /// understood (with a warning).
    pub fn from_env() -> Self {
        match std::env::var("SQUATCHSERVE_PLE_PREFETCH") {
            Err(_) => PlePrefetch::Auto,
            Ok(v) => PlePrefetch::parse(&v).unwrap_or_else(|| {
                eprintln!("SQUATCHSERVE_PLE_PREFETCH={v:?} not understood (auto, on, off): using auto");
                PlePrefetch::Auto
            }),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PlePrefetch::Auto => "auto",
            PlePrefetch::Always => "on",
            PlePrefetch::Never => "off",
        }
    }
}

/// `Auto`'s rule: the bytes still to read plus [`prefetch_headroom`] must be
/// free. Unknown free memory (see `mem_available`) counts as not enough.
pub fn plenty_of_memory(available: Option<u64>, still_to_read: u64) -> bool {
    fits(available, still_to_read, prefetch_headroom())
}

/// `available` covers `still_to_read` plus `headroom`.
pub fn fits(available: Option<u64>, still_to_read: u64, headroom: u64) -> bool {
    available.is_some_and(|a| a >= still_to_read.saturating_add(headroom))
}

/// Whether a tensor counts towards the model's size for [`room_for_table`]:
/// every weight but the n-gram table (prefetched separately) and the vision
/// tower (never loaded).
pub fn is_model_weight(name: &str) -> bool {
    !name.contains("ngram_embedding") && !name.starts_with("vision_tower.") && !name.starts_with("model.visual.")
}

/// `Auto`'s rule for a model of `model_bytes` (its weights, without the
/// table): [`plenty_of_memory`], and on macOS also [`fits_whole_model`].
/// The weights are mapped from disk and fill in as they are first read, so
/// right after loading most of them still count as free memory; the second
/// check counts all of them as used. Linux: [`plenty_of_memory`] only, as
/// before.
pub fn room_for_table(model_bytes: u64, still_to_read: u64) -> bool {
    if !plenty_of_memory(mem_available(), still_to_read) {
        return false;
    }
    if cfg!(target_os = "macos") {
        fits_whole_model(mem_total(), mem_committed(), model_bytes, still_to_read, prefetch_headroom())
    } else {
        true
    }
}

/// The table's bytes still to read fit in what is left of `total` after the
/// memory nothing can drop (`committed`: wired, anonymous and compressed
/// pages), the model's whole size (read yet or not) and `headroom`. Cached
/// file pages, the model's own included, count as reclaimable, so nothing is
/// counted twice. Unknown memory counts as not enough.
pub fn fits_whole_model(total: Option<u64>, committed: Option<u64>, model_bytes: u64, still_to_read: u64, headroom: u64) -> bool {
    match (total, committed) {
        (Some(t), Some(c)) => t.saturating_sub(c).saturating_sub(model_bytes).saturating_sub(headroom) >= still_to_read,
        _ => false,
    }
}

/// MemAvailable from /proc/meminfo, in bytes (None where there is none).
#[cfg(not(target_os = "macos"))]
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Available memory on macOS, in bytes: free pages (which include the
/// speculative ones) plus inactive pages, from host_statistics64: vm_stat's
/// "free" + "speculative" + "inactive" lines. Like Linux's MemAvailable this counts memory the kernel
/// can hand out by dropping or compressing pages nobody is using. None if the
/// call fails.
#[cfg(target_os = "macos")]
pub fn mem_available() -> Option<u64> {
    let (stats, page) = vm_stats()?;
    Some(pages_to_bytes(stats.free_count, stats.inactive_count, page))
}

/// Memory nothing can simply drop, in bytes: wired + anonymous + compressed
/// pages (vm_stat's "wired down", "Anonymous pages" and "occupied by
/// compressor" lines). macOS only; None elsewhere, where nothing uses it.
pub fn mem_committed() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let (s, page) = vm_stats()?;
        let pages = s.wire_count as u64 + s.internal_page_count as u64 + s.compressor_page_count as u64;
        Some(pages.saturating_mul(page))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// host_statistics64's page counts and the page size.
#[cfg(target_os = "macos")]
fn vm_stats() -> Option<(libc::vm_statistics64, u64)> {
    use std::sync::OnceLock;
    // One host port for the whole run: each mach_host_self() adds a send right.
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    #[allow(deprecated)] // libc points to the mach2 crate; it is the same call
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    let mut stats = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: stats is a zeroed vm_statistics64 and count is its size in
    // integer_t units, as HOST_VM_INFO64 expects; the kernel writes at most that.
    let kr = unsafe { libc::host_statistics64(host, libc::HOST_VM_INFO64, stats.as_mut_ptr().cast(), &mut count) };
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    // SAFETY: zeroed is a valid vm_statistics64 (plain integers) and the call succeeded.
    let stats = unsafe { stats.assume_init() };
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return None;
    }
    Some((stats, page as u64))
}

/// (free + inactive) pages in bytes, without overflowing.
#[cfg(any(target_os = "macos", test))]
fn pages_to_bytes(free: u32, inactive: u32, page: u64) -> u64 {
    (free as u64 + inactive as u64).saturating_mul(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_setting_parses() {
        assert_eq!(PlePrefetch::parse("auto"), Some(PlePrefetch::Auto));
        assert_eq!(PlePrefetch::parse(" ON "), Some(PlePrefetch::Always));
        assert_eq!(PlePrefetch::parse("0"), Some(PlePrefetch::Never));
        assert_eq!(PlePrefetch::parse("off"), Some(PlePrefetch::Never));
        assert_eq!(PlePrefetch::parse("sometimes"), None);
    }

    #[test]
    fn auto_prefetch_needs_table_plus_headroom() {
        const G: u64 = 1 << 30;
        let h = PREFETCH_HEADROOM;
        assert!(!fits(None, 20 * G, h));
        assert!(!fits(Some(49 * G), 20 * G, h));
        assert!(fits(Some(50 * G), 20 * G, h));
        // near the end only the remaining shards need to fit
        assert!(fits(Some(31 * G), G, h));
        assert!(!fits(Some(29 * G), 0, h));
    }

    #[test]
    fn mac_headroom_sized_to_the_machine() {
        const G: u64 = 1 << 30;
        let table = 10.7 * G as f64;
        let table = table as u64;
        // 64 GB Mac, ~34 GB free with the model loaded: the 10.7 GB table loads
        // (the old flat 30 GB refused it).
        assert_eq!(headroom_for_machine(Some(64 * G)), 8 * G);
        assert!(fits(Some(34 * G), table, headroom_for_machine(Some(64 * G))));
        assert!(!fits(Some(34 * G), table, PREFETCH_HEADROOM));
        // small boxes still refuse: 16 GB can't have 18.7 GB free, 24 GB with 14 free
        assert!(!fits(Some(12 * G), table, headroom_for_machine(Some(16 * G))));
        assert!(!fits(Some(14 * G), table, headroom_for_machine(Some(24 * G))));
        // bigger Macs keep more, never more than the old 30 GB; unknown keeps 30
        assert_eq!(headroom_for_machine(Some(128 * G)), 16 * G);
        assert_eq!(headroom_for_machine(Some(512 * G)), PREFETCH_HEADROOM);
        assert_eq!(headroom_for_machine(None), PREFETCH_HEADROOM);
    }

    #[test]
    fn whole_model_counts_as_used() {
        const G: u64 = 1 << 30;
        let gib = |x: f64| (x * G as f64) as u64;
        let total = Some(64 * G);
        let committed = Some(gib(7.5)); // wired + anonymous + compressed, measured with the 4-bit engine live
        let h = headroom_for_machine(total);
        // the 56 GB FP8 test model (35.3 GiB of weights + 0.85 MTP, what the
        // loader counts) and its 19.1 GiB table: refused on 64 GB, though right
        // after mapping ~31 GiB counted as free and the old rule loaded it
        // (and the Mac thrashed)
        assert!(fits(Some(gib(30.9)), gib(19.1), h));
        assert!(!fits_whole_model(total, committed, gib(35.3 + 0.85), gib(19.1), h));
        // and with only the wired memory this Mac always has (2.7 GiB)
        assert!(!fits_whole_model(total, Some(gib(2.7)), gib(35.3 + 0.85), gib(19.1), h));
        // the live 4-bit model (20.9 GiB + 0.85 MTP from the FP8 folder) and
        // its 10.7 GiB table: allowed (the DFlash2 drafter, 0.74 GiB, loads
        // later and comes out of the margin)
        assert!(fits_whole_model(total, committed, gib(20.9 + 0.85), gib(10.7), h));
        // unknown memory refuses
        assert!(!fits_whole_model(None, committed, 0, 1, h));
        assert!(!fits_whole_model(total, None, 0, 1, h));
        // a model bigger than the machine doesn't wrap round
        assert!(!fits_whole_model(total, committed, 200 * G, 1, h));
    }

    #[test]
    fn model_weights_leave_out_table_and_vision() {
        // names as the 4-bit MLX and FP8 folders have them
        assert!(is_model_weight("model.layers.3.mlp.switch_mlp.gate_proj.weight"));
        assert!(is_model_weight("model.language_model.layers.3.self_attn.q_proj.weight"));
        assert!(is_model_weight("mtp.layers.0.mlp.experts.0.down_proj.weight"));
        assert!(is_model_weight("lm_head.weight"));
        assert!(!is_model_weight("model.layers.1.ple.ple_embedding.ngram_embedding.7.weight"));
        assert!(!is_model_weight("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"));
        assert!(!is_model_weight("vision_tower.blocks.0.attn.qkv.weight"));
        assert!(!is_model_weight("model.visual.blocks.0.attn.qkv.weight"));
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn mem_committed_reads_this_mac() {
        let c = mem_committed().expect("host_statistics64");
        assert!(c > 0 && c <= mem_total().unwrap(), "{c}");
    }

    #[test]
    fn headroom_setting_parses() {
        const G: u64 = 1 << 30;
        assert_eq!(parse_headroom_gb("12"), Some(12 * G));
        assert_eq!(parse_headroom_gb(" 0.5 "), Some(G / 2));
        assert_eq!(parse_headroom_gb("0"), Some(0));
        for bad in ["", "-1", "nan", "inf", "2000", "lots"] {
            assert_eq!(parse_headroom_gb(bad), None, "{bad:?}");
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn mem_total_reads_this_mac() {
        let t = mem_total().expect("hw.memsize");
        assert!(t >= 1 << 30 && t < 1 << 50, "{t}");
    }

    #[test]
    fn pages_to_bytes_adds_and_saturates() {
        assert_eq!(pages_to_bytes(2, 3, 16384), 5 * 16384);
        assert_eq!(pages_to_bytes(u32::MAX, u32::MAX, u64::MAX), u64::MAX);
    }

    // Before the macOS path, mem_available() read /proc/meminfo only, which
    // macOS doesn't have, so it was always None there and Auto never prefetched.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn mem_available_reads_this_machine() {
        let a = mem_available().expect("available memory should be readable on macOS and Linux");
        assert!(a > 0, "available memory read as 0");
        assert!(a < 1 << 50, "available memory {a} is not believable");
    }

    #[test]
    fn primes_after_base() {
        // the first primes after 9_999_999 are 10_000_019, 10_000_079, ...
        assert_eq!(head_vocab_sizes(10_000_000, 2, 0), vec![10_000_019, 10_000_079]);
    }
}
