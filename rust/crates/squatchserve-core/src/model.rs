//! The Qwen4 graph, written once for every backend.
//!
//! Layout (Qwen4-35B-A3B): 40 layers in 10 blocks of
//! 3 × (Gated DeltaNet → MoE) + 1 × (Qwen Sparse Attention → MoE).
//! The hidden state is 4 "hyper-connection" streams of 2048 each; every
//! sub-block reads a mix of the streams and writes its output back into all
//! four with learned weights. Layer 1 also adds the n-gram table (PLE).
//! MoE: 256 experts, 8 routed + 1 shared (gated) per token.
//!
//! Every step below mirrors `modeling_qwen4_moe.py` from transformers 5.26,
//! op for op, so the bf16 rounding points match (see `backend.rs`).

use crate::backend::*;
use crate::numerics::{bf16_to_f32, quantize_fp8_block};
use crate::config::{LayerKind, Qwen4Config};
use crate::error::{Error, Result};
use crate::ple::{mem_available, prefetch_headroom, room_for_table, NgramTable, PlePrefetch};
use crate::safetensors::{Checkpoint, StDtype, TensorView};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub struct HyperWeights {
    norm: Tensor,
    down: LinearWeight,
    up: LinearWeight,
    inject: Option<LinearWeight>,
}

pub struct DeltaNetWeights {
    in_qkv: LinearWeight,
    in_z: LinearWeight,
    in_b: LinearWeight,
    in_a: LinearWeight,
    conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
    out: LinearWeight,
}

pub struct AttnWeights {
    q: LinearWeight,
    k: LinearWeight,
    v: LinearWeight,
    o: LinearWeight,
    q_norm: Tensor,
    k_norm: Tensor,
    idx_qk: LinearWeight,
    idx_q_norm: Tensor,
    idx_k_norm: Tensor,
}

pub struct MoeWeights {
    router: LinearWeight,
    experts: ExpertSet,
    sh_gate: LinearWeight,
    sh_up: LinearWeight,
    sh_down: LinearWeight,
    sh_gate_w: LinearWeight,
}

pub struct PleWeights {
    table: NgramTable,
    key: LinearWeight,
    value: LinearWeight,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor,
}

pub enum Mixer {
    DeltaNet(DeltaNetWeights),
    Attention(AttnWeights),
}

pub struct Layer {
    pub kind: LayerKind,
    attn_hc: HyperWeights,
    mixer: Mixer,
    mlp_hc: HyperWeights,
    moe: MoeWeights,
    ple: Option<PleWeights>,
}

/// The MTP (multi-token prediction) head's weights: one extra decoder layer
/// that guesses the token after next from the next token's embedding and
/// the main model's last hyper-connection streams (see `mtp_step`).
pub struct MtpWeights {
    pub fc_embedding: LinearWeight,
    pub fc_hidden: LinearWeight,
    pub pre_fc_norm_embedding: Tensor,
    pub pre_fc_norm_hidden: Tensor,
    pub mixer: HyperWeights,
    pub layers: Vec<(HyperWeights, AttnWeights, HyperWeights, MoeWeights)>,
    /// The draft head's output layer: a copy of some lm_head rows (drafts
    /// only guess, so a cheaper head that covers the common tokens pays),
    /// and the token id of each row. None: the full lm_head.
    pub head: Option<(LinearWeight, Vec<u32>)>,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub load_mtp: bool,
    /// Reading the n-gram table into memory after loading; the default
    /// comes from SQUATCHSERVE_PLE_PREFETCH, else `Auto`.
    pub ple_prefetch: PlePrefetch,
    /// How the checkpoint's bf16 matrices are kept (the FP8 experts stay FP8).
    pub weights: WeightFormat,
    /// Where to take the MTP head from when the model's own files have none
    /// (Unsloth's MLX files leave it out; Qwen's FP8 checkpoint has it).
    pub mtp_dir: Option<PathBuf>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { load_mtp: true, ple_prefetch: PlePrefetch::from_env(), weights: WeightFormat::Bf16, mtp_dir: None }
    }
}

/// With `WeightFormat::Q4`, the last this many layers (and the MTP head)
/// keep their experts in FP8, as llama.cpp's UD-Q4_K_M keeps them at 5-6 bits:
/// the layers nearest the output cost the most accuracy at 4 bits.
pub const Q4_FP8_LAYERS: usize = 8;

/// Storage for the checkpoint's bf16 matrices. Only `Bf16` is exact (what
/// the reference suite checks); the others trade accuracy for speed, since
/// writing a token reads every active weight once. The MoE router and the
/// shared-expert gate stay bf16 in every format (expert choice is sensitive).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WeightFormat {
    /// As stored: exact.
    #[default]
    Bf16,
    /// FP8 E4M3 with one float32 scale per 128 x 128 block (the format of
    /// the checkpoint's own experts), quantized at load: 8 bits a weight.
    Fp8,
    /// int8, one float32 scale per 128 columns: 8.25 bits a weight.
    Q8,
    /// The 4-bit profile (like llama.cpp's Q4_K_M, a mix): the routed
    /// experts' gate and up projections in int4 with one float32 scale per 32
    /// columns (5 bits a weight, scales fitted per group), except in the last
    /// `Q4_FP8_LAYERS` layers; the experts' down projections as stored (FP8);
    /// the dense weights in int8 (as `Q8`). The experts' gate and up are most
    /// of the model; the rest is what costs the most accuracy at 4 bits.
    Q4,
}

impl WeightFormat {
    pub fn parse(s: &str) -> Option<WeightFormat> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "exact" => Some(WeightFormat::Bf16),
            "fp8" => Some(WeightFormat::Fp8),
            "q8" | "int8" | "8" | "8bit" | "8-bit" => Some(WeightFormat::Q8),
            "q4" | "int4" | "4" | "4bit" | "4-bit" => Some(WeightFormat::Q4),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            WeightFormat::Bf16 => "bf16",
            WeightFormat::Fp8 => "fp8",
            WeightFormat::Q8 => "q8",
            WeightFormat::Q4 => "q4",
        }
    }
    /// (bits, group) of the dense weights in the integer formats.
    pub fn quant(&self) -> Option<(u32, usize)> {
        match self {
            WeightFormat::Q8 | WeightFormat::Q4 => Some((8, 128)),
            _ => None,
        }
    }

    /// (bits, group) of the routed experts' gate and up projections, when
    /// they are converted (FP8 in the checkpoint) to integers.
    pub fn expert_quant(&self) -> Option<(u32, usize)> {
        match self {
            WeightFormat::Q4 => Some((4, 32)),
            _ => None,
        }
    }
}

/// Symmetric integer quantization of a row-major bf16 matrix (see
/// `LinearWeight::Quant`): per group, 8 bits: scale = largest |w| / 127 and
/// q = round(w / scale); 4 bits: levels -8..7 with a fitted scale (`fit_int4`).
/// Returns (bytes, scales).
pub fn quantize_int(bf16: &[u8], m: usize, k: usize, bits: u32, group: usize) -> (Vec<u8>, Vec<f32>) {
    quantize_int_with(|i| crate::numerics::bf16_to_f32(u16::from_le_bytes([bf16[2 * i], bf16[2 * i + 1]])), m, k, bits, group)
}

/// `quantize_int` of an FP8 block-scaled matrix: each weight is first its
/// exact bf16 value rb(fp8 * scale), as the reference sees it.
pub fn quantize_int_fp8(fp8: &[u8], scale: &[f32], m: usize, k: usize, block: [usize; 2], bits: u32, group: usize) -> (Vec<u8>, Vec<f32>) {
    let sk = k.div_ceil(block[1]);
    quantize_int_with(
        |i| {
            let (r, c) = (i / k, i % k);
            crate::numerics::round_bf16(crate::numerics::fp8_e4m3_to_f32(fp8[i]) * scale[(r / block[0]) * sk + c / block[1]])
        },
        m,
        k,
        bits,
        group,
    )
}

fn quantize_int_with(w: impl Fn(usize) -> f32 + Sync, m: usize, k: usize, bits: u32, group: usize) -> (Vec<u8>, Vec<f32>) {
    if m == 0 || k == 0 || group == 0 {
        return (Vec::new(), Vec::new());
    }
    let w = &w;
    let qmax = if bits == 8 { 127.0f32 } else { 7.0 };
    let row_bytes = k * bits as usize / 8;
    let gpr = k / group;
    let mut q = vec![0u8; m * row_bytes];
    let mut scales = vec![0f32; m * gpr];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
    let per = m.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ti, (qs, ss)) in q.chunks_mut(per * row_bytes).zip(scales.chunks_mut(per * gpr)).enumerate() {
            sc.spawn(move || {
                for (rl, (qrow, srow)) in qs.chunks_mut(row_bytes).zip(ss.chunks_mut(gpr)).enumerate() {
                    let r = ti * per + rl;
                    let mut xs = vec![0f32; group];
                    let mut lv = vec![0i32; group];
                    for (g, sv) in srow.iter_mut().enumerate() {
                        let cols = g * group..(g + 1) * group;
                        for (j, c) in cols.clone().enumerate() {
                            xs[j] = w(r * k + c);
                        }
                        let scale = if bits == 4 {
                            fit_int4(&xs, &mut lv)
                        } else {
                            let amax = xs.iter().map(|x| x.abs()).fold(0f32, f32::max);
                            let scale = if amax > 0.0 && amax.is_finite() { amax / qmax } else { 1.0 };
                            for (l, &x) in lv.iter_mut().zip(&xs) {
                                *l = (x / scale).round().clamp(-qmax, qmax) as i32;
                            }
                            scale
                        };
                        *sv = scale;
                        for (j, c) in cols.enumerate() {
                            let v = lv[j];
                            if bits == 8 {
                                qrow[c] = v as i8 as u8;
                            } else {
                                let nib = (v as u8) & 0x0F;
                                qrow[c / 2] |= if c % 2 == 0 { nib } else { nib << 4 };
                            }
                        }
                    }
                }
            });
        }
    });
    (q, scales)
}

/// One group of 4-bit weights: levels -8..7 and a scale, chosen to make
/// the x²-weighted squared error small (as llama.cpp's make_qx_quants):
/// try scales around (signed extreme) / -8, round, refit the scale by least
/// squares, keep the best. Returns the scale; the levels go to `lv`.
fn fit_int4(xs: &[f32], lv: &mut [i32]) -> f32 {
    let mut ext = 0f32;
    for &x in xs {
        if x.abs() > ext.abs() {
            ext = x;
        }
    }
    if ext == 0.0 || !ext.is_finite() {
        lv.iter_mut().for_each(|l| *l = 0);
        return 1.0;
    }
    let wts: Vec<f64> = xs.iter().map(|&x| (x as f64) * (x as f64)).collect();
    let mut best = (f64::NEG_INFINITY, 0f64);
    let mut l = vec![0i32; xs.len()];
    // (step -10 is plain rounding with scale |extreme| / 7, so the result is
    // never worse than that)
    for step in -10..=9 {
        let iscale = -(8.0 + 0.1 * step as f64) / ext as f64;
        let (mut sumlx, mut suml2) = (0f64, 0f64);
        for (j, &x) in xs.iter().enumerate() {
            l[j] = (iscale * x as f64).round().clamp(-8.0, 7.0) as i32;
            sumlx += wts[j] * x as f64 * l[j] as f64;
            suml2 += wts[j] * (l[j] * l[j]) as f64;
        }
        // with the least-squares scale sumlx/suml2, the error falls by sumlx²/suml2
        if suml2 > 0.0 && sumlx * sumlx / suml2 > best.0 {
            best = (sumlx * sumlx / suml2, sumlx / suml2);
            lv.copy_from_slice(&l);
        }
    }
    if best.0 == f64::NEG_INFINITY {
        // no finite fit (a NaN in the group): zeros, not the last group's levels
        lv.iter_mut().for_each(|l| *l = 0);
        return 1.0;
    }
    best.1 as f32
}

/// FP8 E4M3 with one scale per `block` (rows x columns) of a row-major
/// bf16 matrix: scale = largest |w| / 448, so every value fits.
pub fn quantize_fp8_blocks(bf16: &[u8], m: usize, k: usize, block: [usize; 2]) -> (Vec<u8>, Vec<f32>) {
    if m == 0 || k == 0 || block[0] == 0 || block[1] == 0 {
        return (Vec::new(), Vec::new());
    }
    let (br, bc) = (m.div_ceil(block[0]), k.div_ceil(block[1]));
    let w = |i: usize| crate::numerics::bf16_to_f32(u16::from_le_bytes([bf16[2 * i], bf16[2 * i + 1]]));
    let mut q = vec![0u8; m * k];
    let mut scales = vec![0f32; br * bc];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
    let per = br.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ti, (qs, ss)) in q.chunks_mut(per * block[0] * k).zip(scales.chunks_mut(per * bc)).enumerate() {
            sc.spawn(move || {
                let r0 = ti * per * block[0];
                for (bi, sv) in ss.iter_mut().enumerate() {
                    let (rb, cb) = (bi / bc, bi % bc);
                    let rows = (r0 + rb * block[0])..(r0 + (rb + 1) * block[0]).min(m);
                    let cols = (cb * block[1])..((cb + 1) * block[1]).min(k);
                    let mut amax = 0f32;
                    for r in rows.clone() {
                        for c in cols.clone() {
                            amax = amax.max(w(r * k + c).abs());
                        }
                    }
                    let scale = if amax > 0.0 && amax.is_finite() { amax / 448.0 } else { 1.0 };
                    *sv = scale;
                    for r in rows.clone() {
                        for c in cols.clone() {
                            qs[(r - r0) * k + c] = crate::numerics::f32_to_fp8_e4m3(w(r * k + c) / scale);
                        }
                    }
                }
            });
        }
    });
    (q, scales)
}

pub struct Model {
    pub cfg: Qwen4Config,
    pub backend: Arc<dyn Backend>,
    embed: Tensor,
    layers: Vec<Layer>,
    final_hc: HyperWeights,
    lm_head: LinearWeight,
    /// A cheaper copy of the output layer stored in the checkpoint
    /// (`draft_head.weight`, e.g. FP8), used only to make drafts (greedy MTP
    /// drafts and DFlash2); every kept token is still checked with `lm_head`.
    /// None: drafts use `lm_head` (or its cut, see `draft_head`).
    draft_lm: Option<LinearWeight>,
    inv_freq: Vec<f32>,
    pub mtp: Option<MtpWeights>,
    pub load_seconds: f64,
    /// What the cache of converted weights did on this load (empty for bf16).
    pub weight_cache: String,
    /// How the bf16 matrices are kept (see `WeightFormat`).
    pub weights: WeightFormat,
    /// Debug: when SQUATCHSERVE_DUMP_DIR is set, intermediate activations of
    /// each forward pass are written there (see tests/reference/dump_layers.py).
    dump: Option<std::sync::Mutex<Dumper>>,
    /// Test only: undo verify steps by replaying (`DnCkpt::Replay`, what
    /// backends without `native_deltanet_ckpt` use) even where the backend
    /// has its own checkpoints, so CUDA can check the replay path too.
    pub force_replay: bool,
    /// Loaded from a GGUF file (see `crate::gguf_qwen4`).
    pub gguf: bool,
}

impl Model {
    /// Writing activation dumps (SQUATCHSERVE_DUMP_DIR)? Drafting is off then:
    /// the dump path keeps no rollback checkpoints.
    pub fn dumping(&self) -> bool {
        self.dump.is_some()
    }
}

/// Collects named activations and writes them as dump.bin + dump.json, the
/// same layout dump_layers.py writes for the reference.
struct Dumper {
    dir: PathBuf,
    entries: Vec<(String, usize, usize, Vec<f32>)>,
}

impl Dumper {
    fn flush(&mut self) -> Result<()> {
        use std::io::Write;
        std::fs::create_dir_all(&self.dir)?;
        let mut f = std::fs::File::create(self.dir.join("dump.bin"))?;
        let mut index = Vec::new();
        let mut off = 0usize;
        for (name, rows, cols, data) in &self.entries {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            f.write_all(&bytes)?;
            index.push((name.clone(), crate::json::Value::obj([
                ("rows", crate::json::Value::int(*rows as i64)),
                ("cols", crate::json::Value::int(*cols as i64)),
                ("offset", crate::json::Value::int(off as i64)),
            ])));
            off += bytes.len();
        }
        std::fs::write(self.dir.join("dump.json"), crate::json::to_string(&crate::json::Value::Object(index)))?;
        Ok(())
    }
}

/// The MTP head's default cut for a GGUF output head (ids kept before the last 384).
pub const GGUF_MTP_VOCAB: usize = 65536;

/// SQUATCHSERVE_MTP_VOCAB as set (None: unset), read once per load so both
/// MTP load paths treat a bad value the same way (the load fails).
fn mtp_vocab_env() -> Result<Option<usize>> {
    match std::env::var("SQUATCHSERVE_MTP_VOCAB").ok().filter(|v| !v.trim().is_empty()) {
        None => Ok(None),
        Some(_) => Ok(Some(crate::dflash::env_usize("SQUATCHSERVE_MTP_VOCAB", 0)?)),
    }
}

/// The MTP draft head's vocabulary, for greedy drafts only (sampled drafts
/// and the verify step always use the whole lm_head, so the output is
/// unchanged).
///
/// - With a draft head stored in the checkpoint (`draft`, see
///   `Model::draft_lm`) the drafts use it, whole by default;
///   SQUATCHSERVE_MTP_VOCAB=N cuts it as the DFlash2 drafter cuts a head
///   (`dflash::sub_head`: the first N ids, rounded up to 128, plus the last 384).
/// - Otherwise the lm_head, whole by default, except for a GGUF head:
///   `GGUF_MTP_VOCAB` (Halo 2026-12-18, Vulkan, greedy MTP with 1 draft:
///   chat 63.0 -> 66.9, prose 58.1 -> 62.2, code 71.3 -> 76.6 tok/s, same
///   text; 32,768 was no better).
/// - SQUATCHSERVE_MTP_VOCAB=N (0 keeps the whole head): a bf16 head keeps the
///   ids below N plus the last 320; any other format (FP8 block, NVFP4, int8,
///   GGUF, MLX affine) is cut by `dflash::sub_head` (N rounded up to 128, plus
///   the last 384), and a head it can't cut is used whole. On Sparky with the
///   whole bf16/FP8 head 65,536 lost more accepted drafts than it saved
///   (~/reports/cuda-speed-night1.md); with the int8 head of the halo-q8 build
///   it gains (2026-12-20: MTP2 76.4 -> 83.2 tok/s on 12 prompts, same text).
///   The cut head is a second copy of its rows.
fn draft_head(be: &dyn Backend, lm_head: &LinearWeight, draft: Option<&LinearWeight>, vocab: usize, env: Option<usize>) -> Result<Option<(LinearWeight, Vec<u32>)>> {
    if let Some(dw) = draft {
        if let Some(lim) = env.filter(|&n| n > 0)
            && let Some(cut) = crate::dflash::sub_head(be, dw, vocab, lim)?
        {
            return Ok(Some(cut));
        }
        return Ok(Some((dw.clone(), (0..vocab as u32).collect())));
    }
    let is_gguf = matches!(lm_head, LinearWeight::Gguf { .. });
    let (lim, src) = match env {
        Some(n) => (n, format!("SQUATCHSERVE_MTP_VOCAB={n}")),
        None if is_gguf => (GGUF_MTP_VOCAB, format!("the GGUF default MTP head cut ({GGUF_MTP_VOCAB})")),
        None => return Ok(None),
    };
    if lim == 0 {
        return Ok(None);
    }
    if let LinearWeight::Bf16(w) = lm_head {
        let tail = 320.min(vocab);
        if lim.saturating_add(tail) >= vocab {
            return Ok(None);
        }
        let rows = lim + tail;
        let t = be.zeros(DType::BF16, &[rows, w.cols()])?;
        be.copy_rows(&t, 0, w, 0, lim)?;
        be.copy_rows(&t, lim, w, vocab - tail, tail)?;
        let map = (0..lim as u32).chain((vocab - tail) as u32..vocab as u32).collect();
        return Ok(Some((LinearWeight::Bf16(t), map)));
    }
    // a speed-up only: if the head can't be cut (format, size or memory), draft with the whole head
    match crate::dflash::sub_head(be, lm_head, vocab, lim) {
        Ok(Some(h)) => Ok(Some(h)),
        Ok(None) => {
            eprintln!("squatchserve: {src}: the MTP head uses the whole output head (this head can't be cut to that size)");
            Ok(None)
        }
        Err(e) => {
            eprintln!("squatchserve: {src}: cutting the MTP head failed ({e}); using the whole output head");
            Ok(None)
        }
    }
}

struct Loader<'a> {
    ck: &'a Checkpoint,
    be: &'a dyn Backend,
    cfg: &'a Qwen4Config,
    weights: WeightFormat,
    /// a checked cache of converted weights
    cache: Option<crate::weight_cache::CacheFile>,
    /// entries the cache didn't have
    missed: std::cell::Cell<usize>,
    /// cache entries used so far (copied into a new cache after a miss)
    used: std::cell::RefCell<Vec<(String, crate::weight_cache::EntryKind)>>,
    model_dir: &'a Path,
    /// a new cache being written as weights are converted
    writer: std::cell::RefCell<Option<crate::weight_cache::CacheWriter>>,
    writer_err: std::cell::RefCell<Option<Error>>,
    /// MLX layout (mlx-lm / Unsloth files): `model.layers...` names,
    /// affine-quantized linears, stacked experts, fused hyper-connection rows.
    mlx: bool,
}

/// An MLX quantized linear's three tensors.
struct MlxParts {
    w: TensorView,
    scales: TensorView,
    biases: TensorView,
}

impl<'a> Loader<'a> {
    /// A loader that keeps every weight as stored (no conversion, no cache),
    /// for a checkpoint in Qwen's own layout.
    fn exact(ck: &'a Checkpoint, be: &'a dyn Backend, cfg: &'a Qwen4Config, dir: &'a Path) -> Loader<'a> {
        Loader {
            ck,
            be,
            cfg,
            weights: WeightFormat::Bf16,
            cache: None,
            missed: std::cell::Cell::new(0),
            used: std::cell::RefCell::new(Vec::new()),
            model_dir: dir,
            writer: std::cell::RefCell::new(None),
            writer_err: std::cell::RefCell::new(None),
            mlx: false,
        }
    }
}

/// SQUATCHSERVE_MTP_WEIGHTS=fp8: the MTP head's 16-bit matrices
/// (its attention, shared expert, experts, hyper-connections and input
/// projections) converted at load as `--weights` would convert them, without
/// the weight cache; the head's router and the output layer are untouched.
/// It only drafts, and every draft is checked by the main model, so the
/// output is the same; drafts read about half the bytes. Unset (or bf16):
/// as the main model's weights. Not applied to a head from `mtp_dir`.
fn mtp_weights_from_env() -> Option<WeightFormat> {
    let v = std::env::var("SQUATCHSERVE_MTP_WEIGHTS").ok()?;
    if v.trim().is_empty() {
        return None;
    }
    match WeightFormat::parse(&v) {
        // fp8 only: every backend that drafts reads FP8 blocks (not all read integer weights)
        Some(WeightFormat::Fp8) => Some(WeightFormat::Fp8),
        Some(WeightFormat::Bf16) => None,
        _ => {
            eprintln!("SQUATCHSERVE_MTP_WEIGHTS={v:?}: not fp8 or bf16; the MTP head stays as stored");
            None
        }
    }
}

impl<'a> Loader<'a> {
    /// This loader converting the checkpoint's bf16 matrices to `weights`
    /// (as `--weights` does), with no weight cache: for the MTP head
    /// (`mtp_weights_from_env`).
    fn converting(&self, weights: WeightFormat) -> Loader<'a> {
        Loader {
            ck: self.ck,
            be: self.be,
            cfg: self.cfg,
            weights,
            cache: None,
            missed: std::cell::Cell::new(0),
            used: std::cell::RefCell::new(Vec::new()),
            model_dir: self.model_dir,
            writer: std::cell::RefCell::new(None),
            writer_err: std::cell::RefCell::new(None),
            mlx: self.mlx,
        }
    }
}

impl Loader<'_> {
    /// The checkpoint's name for a tensor (names are written in Qwen's layout).
    fn name(&self, n: &str) -> String {
        if self.mlx { n.replacen("model.language_model.", "model.", 1) } else { n.to_string() }
    }

    /// `prefix.weight/.scales/.biases` if `prefix` is an MLX quantized linear.
    fn mlx_parts(&self, prefix: &str) -> Result<Option<MlxParts>> {
        let p = self.name(prefix);
        if !self.mlx || !self.ck.contains(&format!("{p}.scales")) {
            return Ok(None);
        }
        Ok(Some(MlxParts { w: self.ck.get(&format!("{p}.weight"))?, scales: self.ck.get(&format!("{p}.scales"))?, biases: self.ck.get(&format!("{p}.biases"))? }))
    }

    /// An affine-quantized linear `[out, inp]` from its three tensors (bits
    /// and group size follow from the shapes).
    fn affine(&self, parts: MlxParts, out: usize, inp: usize) -> Result<LinearWeight> {
        let MlxParts { mut w, scales, biases } = parts;
        let name = w.name.clone();
        let bad = |m: String| Error::model(format!("{name}: {m}"));
        if w.dtype != StDtype::U32 || w.shape.len() != 2 || w.shape[0] != out || inp == 0 || (w.shape[1] * 32) % inp != 0 {
            return Err(bad(format!("packed weight is {:?} {:?}, expected U32 [{out}, in·bits/32] for {inp} inputs", w.dtype, w.shape)));
        }
        let bits = w.shape[1] * 32 / inp;
        if scales.dtype != StDtype::BF16 || biases.dtype != StDtype::BF16 || scales.shape != biases.shape || scales.shape.len() != 2 || scales.shape[0] != out || scales.shape[1] == 0 || inp % scales.shape[1] != 0 {
            return Err(bad(format!("scales/biases {:?} don't fit [{out}, {inp}]", scales.shape)));
        }
        let group = inp / scales.shape[1];
        if !(2..=8).contains(&bits) {
            return Err(bad(format!("{bits}-bit weights are not supported")));
        }
        // A nonzero scale or bias below 2^-119 could make a dequantized weight
        // subnormal, which GPU float->bf16 conversions flush to zero (the
        // Metal kernels rely on this never happening). Real checkpoints have
        // none; refuse rather than compute different numbers per backend.
        for t in [&scales, &biases] {
            let tiny = t.bytes().chunks_exact(2).any(|b| {
                let v = u16::from_le_bytes([b[0], b[1]]);
                v & 0x7FFF != 0 && (v >> 7) & 0xFF < 8
            });
            if tiny {
                return Err(bad(format!("{} has a nonzero value below 2^-119 (not supported)", t.name)));
            }
        }
        w.shape = vec![out, inp * bits / 8];
        Ok(LinearWeight::Affine {
            w: self.be.load_weight(&MappedWeight { view: w }, DType::U8)?,
            scales: self.be.load_weight(&MappedWeight { view: scales }, DType::BF16)?,
            biases: self.be.load_weight(&MappedWeight { view: biases }, DType::BF16)?,
            bits,
            group,
            out,
            inp,
        })
    }

    /// A converted matrix `name` (without `.weight`): from the cache when it
    /// has exactly this entry, else `convert()` (and added to a new cache).
    fn converted(&self, name: &str, kind: crate::weight_cache::EntryKind, wshape: &[usize], sshape: &[usize], convert: impl FnOnce() -> (Vec<u8>, Vec<f32>)) -> Result<(Tensor, Tensor)> {
        if let Some(c) = &self.cache {
            if let Some((w, s)) = c.get(name, &kind) {
                let t = (self.be.upload(HostData::U8(w), wshape)?, self.be.upload(HostData::F32(&s), sshape)?);
                if self.writer.borrow().is_some() {
                    self.write(name, kind, w.to_vec(), s);
                } else {
                    self.used.borrow_mut().push((name.to_string(), kind));
                }
                return Ok(t);
            }
            self.missed.set(self.missed.get() + 1);
            // the first miss: start a full new cache with what was used so far
            if self.missed.get() == 1 && self.writer_err.borrow().is_none() {
                match crate::weight_cache::CacheWriter::create(self.model_dir, self.weights.name(), false) {
                    Ok(w) => {
                        *self.writer.borrow_mut() = Some(w);
                        for (n, k) in std::mem::take(&mut *self.used.borrow_mut()) {
                            if let Some((w, s)) = c.get(&n, &k) {
                                self.write(&n, k, w.to_vec(), s);
                            }
                        }
                    }
                    Err(e) => *self.writer_err.borrow_mut() = Some(e),
                }
            }
        }
        let (q, sc) = convert();
        let t = (self.be.upload(HostData::U8(&q), wshape)?, self.be.upload(HostData::F32(&sc), sshape)?);
        self.write(name, kind, q, sc);
        Ok(t)
    }

    /// Add an entry to the cache being written (if any; on error, stop writing).
    fn write(&self, name: &str, kind: crate::weight_cache::EntryKind, q: Vec<u8>, sc: Vec<f32>) {
        let mut wr = self.writer.borrow_mut();
        if let Some(w) = wr.as_mut() {
            if let Err(e) = w.add(self.ck, name, kind, q, sc) {
                *self.writer_err.borrow_mut() = Some(e);
                *wr = None;
            }
        }
    }

    /// `converted` for an integer matrix.
    fn converted_int(&self, prefix: &str, out: usize, inp: usize, bits: u32, group: usize, convert: impl FnOnce() -> (Vec<u8>, Vec<f32>)) -> Result<LinearWeight> {
        let kind = crate::weight_cache::EntryKind { bits, group, block: [0, 0], rows: out, cols: inp };
        let (w, scale) = self.converted(prefix, kind, &[out, inp * bits as usize / 8], &[out, inp / group], convert)?;
        Ok(LinearWeight::Quant { w, scale, bits, group, cols: inp })
    }

    fn tensor(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let mut v = self.ck.get(&self.name(name))?;
        let numel: usize = shape.iter().product();
        if v.numel() != numel {
            return Err(Error::model(format!("tensor {name} has shape {:?}, expected {:?}", v.shape, shape)));
        }
        let want = match dtype {
            DType::BF16 => StDtype::BF16,
            DType::F32 => v.dtype, // F32 or BF16 accepted (converted)
            DType::U8 => StDtype::F8E4M3,
        };
        // raw bytes: FP8 values, or packed FP4 pairs
        let bytes_ok = dtype == DType::U8 && v.dtype == StDtype::U8;
        if v.dtype != want && !bytes_ok {
            return Err(Error::model(format!("tensor {name} is {:?}, expected {:?}", v.dtype, want)));
        }
        v.shape = shape.to_vec();
        self.be.load_weight(&MappedWeight { view: v }, dtype)
    }

    /// A linear weight `[out, in]`: bf16 (quantized if `weights` says so),
    /// or FP8 with a `weight_scale_inv`.
    fn linear(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        if let Some(parts) = self.mlx_parts(prefix)? {
            return self.affine(parts, out, inp);
        }
        if let Some((bits, group)) = self.weights.quant() {
            let v = self.ck.get(&self.name(&format!("{prefix}.weight")))?;
            if v.dtype == StDtype::BF16 && v.shape == [out, inp] && inp % group == 0 {
                return self.converted_int(prefix, out, inp, bits, group, || quantize_int(v.bytes(), out, inp, bits, group));
            }
        }
        if self.weights == WeightFormat::Fp8 {
            let v = self.ck.get(&self.name(&format!("{prefix}.weight")))?;
            if v.dtype == StDtype::BF16 && v.shape == [out, inp] {
                let block = [128, 128];
                let kind = crate::weight_cache::EntryKind { bits: 0, group: 0, block, rows: out, cols: inp };
                let (w, scale) = self.converted(prefix, kind, &[out, inp], &[out.div_ceil(block[0]), inp.div_ceil(block[1])], || quantize_fp8_blocks(v.bytes(), out, inp, block))?;
                return Ok(LinearWeight::Fp8Block { w, scale, block });
            }
        }
        self.linear_exact(prefix, out, inp)
    }

    /// A routed expert's linear: as `linear`, and with `WeightFormat::Q4` the
    /// checkpoint's FP8 gate and up projections become int4 (8 -> 5 bits a
    /// weight) unless `keep` (down projections, and the last layers' experts).
    fn expert_linear(&self, prefix: &str, out: usize, inp: usize, keep: bool) -> Result<LinearWeight> {
        if let Some((bits, group)) = self.weights.expert_quant().filter(|_| !keep) {
            let v = self.ck.get(&self.name(&format!("{prefix}.weight")))?;
            if v.dtype == StDtype::F8E4M3 && self.ck.contains(&self.name(&format!("{prefix}.weight_scale_inv"))) {
                let block = self.cfg.fp8_block.ok_or_else(|| Error::model(format!("{prefix} is FP8 but config.json has no FP8 block size")))?;
                let sv = self.ck.get(&self.name(&format!("{prefix}.weight_scale_inv")))?;
                let sshape = [out.div_ceil(block[0]), inp.div_ceil(block[1])];
                if v.shape == [out, inp] && sv.dtype == StDtype::F32 && sv.shape == sshape && inp % group == 0 {
                    return self.converted_int(prefix, out, inp, bits, group, || {
                        let scale: Vec<f32> = sv.bytes().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                        quantize_int_fp8(v.bytes(), &scale, out, inp, block, bits, group)
                    });
                }
            }
        }
        self.linear(prefix, out, inp)
    }

    /// `linear`, never converted to another format (`--weights` doesn't
    /// apply). Weights the checkpoint itself stores quantized are used as
    /// stored: MLX packed weights (e.g. the 8-bit shared-expert gate in the
    /// 4-bit MLX files) and NVFP4.
    fn linear_exact(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        if let Some(parts) = self.mlx_parts(prefix)? {
            return self.affine(parts, out, inp);
        }
        let wname = format!("{prefix}.weight");
        let sname = format!("{}.weight_scale_inv", self.name(prefix));
        let v = self.ck.get(&self.name(&wname))?;
        if let Some((ty, cols)) = self.ck.gguf_type(&self.name(&wname)) {
            if cols != inp || v.shape.first() != Some(&out) {
                return Err(Error::model(format!("{wname} is a GGUF {} [{}, {cols}], expected [{out}, {inp}]", ty.name(), v.shape[0])));
            }
            return Ok(LinearWeight::Gguf { w: self.be.load_weight(&MappedWeight { view: v }, DType::U8)?, ty, out, inp });
        }
        if v.dtype == StDtype::U8 {
            return self.nvfp4(prefix, out, inp);
        }
        if v.shape != [out, inp] {
            return Err(Error::model(format!("tensor {wname} has shape {:?}, expected [{out}, {inp}]", v.shape)));
        }
        match v.dtype {
            StDtype::BF16 => Ok(LinearWeight::Bf16(self.tensor(&wname, &[out, inp], DType::BF16)?)),
            // int8 with one float32 scale per `group` weights of a row (SAIT's nvfp4-mixed-halo-q8)
            StDtype::I8 => self.int8(prefix, out, inp),
            StDtype::F8E4M3 if !self.ck.contains(&sname) && self.ck.contains(&format!("{}.weight_scale", self.name(prefix))) => self.mxfp8(prefix, out, inp),
            StDtype::F8E4M3 => {
                let block = self.cfg.fp8_block.ok_or_else(|| Error::model(format!("{wname} is FP8 but config.json has no FP8 block size")))?;
                let sshape = [out.div_ceil(block[0]), inp.div_ceil(block[1])];
                let sv = self.ck.get(&sname)?;
                if sv.dtype != StDtype::F32 || sv.shape != sshape {
                    return Err(Error::model(format!("{sname} is {:?} {:?}, expected F32 {:?}", sv.dtype, sv.shape, sshape)));
                }
                Ok(LinearWeight::Fp8Block {
                    w: self.tensor(&wname, &[out, inp], DType::U8)?,
                    scale: self.tensor(&sname, &sshape, DType::F32)?,
                    block,
                })
            }
            other => Err(Error::model(format!("{wname} has unsupported dtype {other:?}"))),
        }
    }

    /// A stored int8 linear weight (SAIT's `nvfp4-mixed-halo-q8`, Q8_0's arithmetic):
    /// two's-complement `weight [out, in]` (I8) and float32 `weight_scale [out, in/group]`,
    /// the group a power of two from 32 up that divides `in`; the weight is
    /// `q * scale` (`LinearWeight::Quant`, bits 8).
    fn int8(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale");
        let mut w = self.ck.get_checked(&self.name(&wname), StDtype::I8, &[out, inp])?;
        let sv = self.ck.get(&self.name(&sname))?;
        let ncols = match sv.shape.as_slice() {
            [r, c] if *r == out && *c > 0 => *c,
            s => return Err(Error::model(format!("{sname} has shape {s:?}, expected [{out}, in / group]"))),
        };
        let group = inp / ncols;
        if sv.dtype != StDtype::F32 || group * ncols != inp || group < 32 || !group.is_power_of_two() {
            return Err(Error::model(format!("{sname} is {:?} {:?}: int8 weights need F32 scales, one per 32, 64, ... columns of {wname} [{out}, {inp}]", sv.dtype, sv.shape)));
        }
        let scale = self.tensor(&sname, &[out, ncols], DType::F32)?;
        // the bytes as they are (the backends read them as two's complement)
        w.dtype = StDtype::U8;
        let w = self.be.load_weight(&MappedWeight { view: w }, DType::U8)?;
        Ok(LinearWeight::Quant { w, scale, bits: 8, group, cols: inp })
    }

    /// An MXFP8 linear weight (ModelOpt's mixed-precision builds): E4M3
    /// `weight [out, in]` and E8M0 `weight_scale [out, in/32]`. Each scale
    /// is a power of two, exact in float32, so this is a block-scaled FP8
    /// weight with block `[1, 32]` that dequantizes to the same numbers.
    fn mxfp8(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        use crate::numerics::{mxfp8_scales, MXFP8_GROUP};
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale");
        let w = self.ck.get_checked(&self.name(&wname), StDtype::F8E4M3, &[out, inp])?;
        if inp % MXFP8_GROUP != 0 {
            return Err(Error::model(format!("{wname}: MXFP8 needs the input size to be a multiple of {MXFP8_GROUP}")));
        }
        let sshape = [out, inp / MXFP8_GROUP];
        let sv = self.ck.get(&self.name(&sname))?;
        if sv.dtype != StDtype::U8 || sv.shape != sshape {
            return Err(Error::model(format!("{sname} is {:?} {:?}, expected U8 (E8M0) {sshape:?}", sv.dtype, sv.shape)));
        }
        let scale = mxfp8_scales(sv.bytes(), w.bytes(), out, inp).map_err(|m| Error::model(format!("{sname}: {m}")))?;
        Ok(LinearWeight::Fp8Block { w: self.tensor(&wname, &[out, inp], DType::U8)?, scale: self.be.upload(HostData::F32(&scale), &sshape)?, block: [1, MXFP8_GROUP] })
    }

    /// An NVFP4 linear weight (ModelOpt): packed `weight [out, in/2]`,
    /// `weight_scale [out, in/16]` (E4M3), `weight_scale_2` (float32).
    /// `input_scale` (for 4-bit activations) is not used: activations stay bf16.
    fn nvfp4(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        let wname = format!("{prefix}.weight");
        if inp % 32 != 0 {
            return Err(Error::model(format!("{wname}: NVFP4 needs the input size to be a multiple of 32")));
        }
        let sname = format!("{prefix}.weight_scale");
        let sv = self.ck.get(&sname)?;
        if sv.dtype != StDtype::F8E4M3 || sv.shape != [out, inp / 16] {
            return Err(Error::model(format!("{sname} is {:?} {:?}, expected F8_E4M3 [{out}, {}]", sv.dtype, sv.shape, inp / 16)));
        }
        let g = self.ck.get(&format!("{prefix}.weight_scale_2"))?;
        if g.numel() != 1 {
            return Err(Error::model(format!("{prefix}.weight_scale_2 is not a single number")));
        }
        let global = g.to_f32()?[0];
        if !(global.is_finite() && global > 0.0) {
            return Err(Error::model(format!("{prefix}.weight_scale_2 is {global}")));
        }
        Ok(LinearWeight::Nvfp4 { w: self.tensor(&wname, &[out, inp / 2], DType::U8)?, scale: self.tensor(&sname, &[out, inp / 16], DType::U8)?, global })
    }

    fn norm(&self, name: &str, len: usize) -> Result<Tensor> {
        self.tensor(&format!("{name}.weight"), &[len], DType::BF16)
    }

    /// A norm the model applies as `x · (1 + w)`. mlx-lm stores these with the
    /// 1 already added (`rb(1 + w)`); we take it off again. That is exact for
    /// every value (checked here): `f32(rb(w' - 1) + 1)` gives back w' bit for
    /// bit, so the norm computes exactly what MLX's does.
    fn norm_unit(&self, name: &str, len: usize) -> Result<Tensor> {
        if !self.mlx {
            return self.norm(name, len);
        }
        let v = self.ck.get_checked(&self.name(&format!("{name}.weight")), StDtype::BF16, &[len])?;
        let mut bits = v.to_u16();
        for b in bits.iter_mut() {
            let w = crate::numerics::bf16_to_f32(*b);
            let off = crate::numerics::f32_to_bf16_bits(w - 1.0);
            if crate::numerics::bf16_to_f32(off) + 1.0 != w {
                return Err(Error::model(format!("{name}: MLX norm weight {w} can't be shifted back exactly")));
            }
            *b = off;
        }
        self.be.upload(HostData::Bf16(&bits), &[len])
    }

    fn hyper(&self, prefix: &str, combine: bool) -> Result<HyperWeights> {
        let c = self.cfg;
        let hc = c.hc_hidden();
        let down_name = format!("{prefix}.input_mix_weight_down");
        if combine && self.mlx && !self.ck.contains(&self.name(&format!("{prefix}.block_inject_weight.weight"))) {
            // mlx-lm stores [down; inject] as one matrix of lowrank + streams rows
            let rows = |a: usize, b: usize| -> Result<LinearWeight> {
                match self.mlx_parts(&down_name)? {
                    Some(p) => {
                        let parts = MlxParts { w: p.w.rows(a, b)?, scales: p.scales.rows(a, b)?, biases: p.biases.rows(a, b)? };
                        self.affine(parts, b - a, hc)
                    }
                    None => {
                        let v = self.ck.get(&self.name(&format!("{down_name}.weight")))?;
                        if v.dtype != StDtype::BF16 || v.shape != [c.hc_lowrank + c.hc_count, hc] {
                            return Err(Error::model(format!("{down_name}: expected bf16 [{}, {hc}]", c.hc_lowrank + c.hc_count)));
                        }
                        Ok(LinearWeight::Bf16(self.be.load_weight(&MappedWeight { view: v.rows(a, b)? }, DType::BF16)?))
                    }
                }
            };
            return Ok(HyperWeights {
                norm: self.norm_unit(&format!("{prefix}.hc_norm"), hc)?,
                down: rows(0, c.hc_lowrank)?,
                up: self.linear(&format!("{prefix}.input_mix_weight_up"), hc, c.hc_lowrank)?,
                inject: Some(rows(c.hc_lowrank, c.hc_lowrank + c.hc_count)?),
            });
        }
        Ok(HyperWeights {
            norm: self.norm_unit(&format!("{prefix}.hc_norm"), hc)?,
            down: self.linear(&format!("{prefix}.input_mix_weight_down"), c.hc_lowrank, hc)?,
            up: self.linear(&format!("{prefix}.input_mix_weight_up"), hc, c.hc_lowrank)?,
            inject: if combine { Some(self.linear(&format!("{prefix}.block_inject_weight"), c.hc_count, hc)?) } else { None },
        })
    }

    fn deltanet(&self, p: &str) -> Result<DeltaNetWeights> {
        let c = self.cfg;
        let (kd, vd, d) = (c.lin_key_dim(), c.lin_value_dim(), c.hidden_size);
        let conv_dim = 2 * kd + vd;
        Ok(DeltaNetWeights {
            in_qkv: self.linear(&format!("{p}.in_proj_qkv"), conv_dim, d)?,
            in_z: self.linear(&format!("{p}.in_proj_z"), vd, d)?,
            in_b: self.linear(&format!("{p}.in_proj_b"), c.lin_v_heads, d)?,
            in_a: self.linear(&format!("{p}.in_proj_a"), c.lin_v_heads, d)?,
            conv: self.tensor(&format!("{p}.conv1d.weight"), &[conv_dim, c.lin_conv_kernel], DType::BF16)?,
            a_log: self.tensor(&format!("{p}.A_log"), &[c.lin_v_heads], DType::BF16)?,
            dt_bias: self.tensor(&format!("{p}.dt_bias"), &[c.lin_v_heads], DType::BF16)?,
            norm: self.norm(&format!("{p}.norm"), c.lin_v_dim)?,
            out: self.linear(&format!("{p}.out_proj"), d, vd)?,
        })
    }

    fn attention(&self, p: &str) -> Result<AttnWeights> {
        let c = self.cfg;
        let (d, hd) = (c.hidden_size, c.head_dim);
        Ok(AttnWeights {
            q: self.linear(&format!("{p}.q_proj"), c.num_heads * hd * 2, d)?,
            k: self.linear(&format!("{p}.k_proj"), c.num_kv_heads * hd, d)?,
            v: self.linear(&format!("{p}.v_proj"), c.num_kv_heads * hd, d)?,
            o: self.linear(&format!("{p}.o_proj"), d, c.num_heads * hd)?,
            q_norm: self.norm_unit(&format!("{p}.q_norm"), hd)?,
            k_norm: self.norm_unit(&format!("{p}.k_norm"), hd)?,
            idx_qk: self.linear(&format!("{p}.indexer.index_qk_proj"), (c.indexer_heads + c.indexer_kv_heads) * c.indexer_head_dim, d)?,
            idx_q_norm: self.norm_unit(&format!("{p}.indexer.q_layernorm"), c.indexer_head_dim)?,
            idx_k_norm: self.norm_unit(&format!("{p}.indexer.k_layernorm"), c.indexer_head_dim)?,
        })
    }

    /// `small`: the 4-bit format may convert these experts' gate and up.
    fn moe(&self, p: &str, small: bool) -> Result<MoeWeights> {
        let c = self.cfg;
        let d = c.hidden_size;
        let mut experts = Vec::with_capacity(c.num_experts);
        if self.mlx && self.ck.contains(&self.name(&format!("{p}.switch_mlp.gate_proj.weight"))) {
            // mlx-lm stacks the experts: [experts, out, in] per projection
            let stacked = |proj: &str, e: usize, out: usize, inp: usize| -> Result<LinearWeight> {
                let parts = self.mlx_parts(&format!("{p}.switch_mlp.{proj}"))?.ok_or_else(|| Error::model(format!("{p}.switch_mlp.{proj} is not quantized")))?;
                for t in [&parts.w, &parts.scales, &parts.biases] {
                    if t.shape.first() != Some(&c.num_experts) {
                        return Err(Error::model(format!("{} doesn't hold {} experts", t.name, c.num_experts)));
                    }
                }
                let parts = MlxParts { w: parts.w.index0(e)?, scales: parts.scales.index0(e)?, biases: parts.biases.index0(e)? };
                self.affine(parts, out, inp)
            };
            for e in 0..c.num_experts {
                experts.push(Expert {
                    gate: stacked("gate_proj", e, c.moe_intermediate, d)?,
                    up: stacked("up_proj", e, c.moe_intermediate, d)?,
                    down: stacked("down_proj", e, d, c.moe_intermediate)?,
                });
            }
        }
        let fused = format!("{p}.experts.gate_up_proj");
        if experts.is_empty() && !self.ck.contains(&format!("{p}.experts.0.gate_proj.weight")) && self.ck.contains(&fused) {
            experts = self.fused_experts_as_fp8(p)?;
        }
        for e in experts.len()..c.num_experts {
            let ep = format!("{p}.experts.{e}");
            experts.push(Expert {
                gate: self.expert_linear(&format!("{ep}.gate_proj"), c.moe_intermediate, d, !small)?,
                up: self.expert_linear(&format!("{ep}.up_proj"), c.moe_intermediate, d, !small)?,
                down: self.expert_linear(&format!("{ep}.down_proj"), d, c.moe_intermediate, true)?,
            });
        }
        // one FP8 layout per layer: a checkpoint mixing MXFP8 ([1, 32]) and
        // block-scaled FP8 experts is refused (packed expert kernels take
        // one block size for the whole layer)
        let mixed = {
            let mut blocks = experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]).filter_map(|w| match w {
            LinearWeight::Fp8Block { block, .. } => Some(*block),
            _ => None,
        });
            blocks.next().and_then(|b0| blocks.find(|b| *b != b0).map(|b| (b0, b)))
        };
        if let Some((b0, b)) = mixed {
            return Err(Error::model(format!("{p}: experts mix FP8 blocks {b0:?} and {b:?}")));
        }
        Ok(MoeWeights {
            router: self.linear_exact(&format!("{p}.gate"), c.num_experts, d)?,
            experts: self.be.prepare_experts(experts)?,
            sh_gate: self.linear(&format!("{p}.shared_expert.gate_proj"), c.shared_intermediate, d)?,
            sh_up: self.linear(&format!("{p}.shared_expert.up_proj"), c.shared_intermediate, d)?,
            sh_down: self.linear(&format!("{p}.shared_expert.down_proj"), d, c.shared_intermediate)?,
            sh_gate_w: self.linear_exact(&format!("{p}.shared_expert_gate"), 1, d)?,
        })
    }

    /// Experts stored fused in bf16 (`experts.gate_up_proj [E, 2I, D]`,
    /// gate rows first, and `experts.down_proj [E, D, I]`; the NVFP4 build
    /// keeps its MTP head's experts this way), quantized to FP8 blocks so
    /// they run on the FP8 expert kernels. Only the draft head uses this:
    /// its guesses are checked, so the quantization can't change output.
    fn fused_experts_as_fp8(&self, p: &str) -> Result<Vec<Expert>> {
        let c = self.cfg;
        let (d, inter, ne) = (c.hidden_size, c.moe_intermediate, c.num_experts);
        let block = c.fp8_block.unwrap_or([128, 128]);
        let gu = self.ck.get_checked(&format!("{p}.experts.gate_up_proj"), StDtype::BF16, &[ne, 2 * inter, d])?;
        let dn = self.ck.get_checked(&format!("{p}.experts.down_proj"), StDtype::BF16, &[ne, d, inter])?;
        let bf = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|x| bf16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect() };
        let (gub, dnb) = (gu.bytes(), dn.bytes());
        type Q = (Vec<u8>, Vec<f32>);
        // quantize on all cores (16 experts per thread), upload in order
        let parts: Vec<(Q, Q, Q)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..ne)
                .collect::<Vec<_>>()
                .chunks(16)
                .map(|es| {
                    let es = es.to_vec();
                    sc.spawn(move || {
                        es.into_iter()
                            .map(|e| {
                                let g = bf(&gub[e * 2 * inter * d * 2..(e * 2 * inter + inter) * d * 2]);
                                let u = bf(&gub[(e * 2 * inter + inter) * d * 2..(e + 1) * 2 * inter * d * 2]);
                                let w = bf(&dnb[e * d * inter * 2..(e + 1) * d * inter * 2]);
                                (quantize_fp8_block(&g, inter, d, block), quantize_fp8_block(&u, inter, d, block), quantize_fp8_block(&w, d, inter, block))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("expert conversion thread")).collect()
        });
        let up = |(w, s): &Q, rows: usize, cols: usize| -> Result<LinearWeight> {
            let sshape = [rows.div_ceil(block[0]), cols.div_ceil(block[1])];
            Ok(LinearWeight::Fp8Block { w: self.be.upload(HostData::U8(w), &[rows, cols])?, scale: self.be.upload(HostData::F32(s), &sshape)?, block })
        };
        parts.iter().map(|(g, u, w)| Ok(Expert { gate: up(g, inter, d)?, up: up(u, inter, d)?, down: up(w, d, inter)? })).collect()
    }

    fn ple(&self, layer: usize, ple_index: usize) -> Result<PleWeights> {
        let c = self.cfg;
        let p = format!("model.language_model.layers.{layer}.ple");
        let hc = c.hc_hidden();
        Ok(PleWeights {
            table: if self.mlx {
                NgramTable::load_mlx(self.ck, c, layer, ple_index)?
            } else if self.ck.is_gguf() {
                NgramTable::load_gguf(self.ck, c, layer, ple_index)?
            } else {
                NgramTable::load(self.ck, c, layer, ple_index)?
            },
            key: self.linear(&format!("{p}.key_proj"), hc, c.ple_embed_dim)?,
            value: self.linear(&format!("{p}.value_proj"), c.hidden_size, c.ple_embed_dim)?,
            norm_key: self.norm_unit(&format!("{p}.norm_key"), hc)?,
            norm_query: self.norm_unit(&format!("{p}.norm_query"), hc)?,
            norm_conv: self.norm_unit(&format!("{p}.norm_conv"), hc)?,
            conv: self.tensor(&format!("{p}.conv1d.weight"), &[hc, c.ple_conv_kernel], DType::BF16)?,
        })
    }
}

/// The MTP head's attention caches: per layer `[k, v, idx_raw, idx_comp]`.
pub struct MtpState {
    capacity: usize,
    /// The caches never grow past this many positions (unless one call
    /// needs more); see `SeqState::limit`.
    limit: usize,
    layers: Vec<[Tensor; 4]>,
}

impl MtpState {
    /// Cap how far the caches may grow (see `limit`).
    pub fn set_limit(&mut self, tokens: usize) {
        self.limit = tokens;
    }
}

/// What an MTP step computes after the head's layers (`Model::mtp_run`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum MtpHead {
    /// Nothing: only the caches and the streams.
    Skip,
    /// The argmax of the last row.
    LastArgmax,
    /// The argmax of the last row and its probability (host softmax).
    LastArgmaxConf,
    /// The full-vocabulary logits of the last row (sampled drafting).
    LastLogits,
    /// The argmax of every row.
    AllArgmax,
}

/// What `Model::rollback` needs to undo the tail of a verify step.
#[derive(Default)]
pub struct VerifyCkpt {
    p0: usize,
    n: usize,
    layers: Vec<LayerCkpt>,
}

#[derive(Default)]
struct LayerCkpt {
    dn: Option<DnCkpt>,
    /// The n-gram conv state before the step, and the step's conv inputs.
    ple: Option<(Tensor, Tensor)>,
}

/// How a DeltaNet layer's verify step can be undone.
enum DnCkpt {
    /// The backend's `deltanet_ckpt`: conv and recurrent states after each
    /// token but the last (`Backend::native_deltanet_ckpt`).
    States(Tensor, Tensor),
    /// Any backend: the states before the step and the delta rule's inputs
    /// (conv input, qkv after the conv, g, beta); the kept rows are replayed.
    Replay { conv_old: Tensor, rec_old: Tensor, conv_in: Tensor, qkv: Tensor, g: Tensor, beta: Tensor },
}

/// Per-sequence caches.
pub struct SeqState {
    /// Tokens processed so far (the n-gram table needs the last few).
    pub tokens: Vec<u32>,
    capacity: usize,
    /// The caches never grow past this many tokens (unless a single call
    /// needs more): set it to the prompt plus max_tokens so doubling can't
    /// reserve far more GPU memory than the request can use.
    limit: usize,
    layers: Vec<LayerState>,
    /// Target features captured in every pass (the DFlash2 drafter's input).
    pub taps: Option<Taps>,
}

impl SeqState {
    /// Cap how far the caches may grow (see `limit`).
    pub fn set_limit(&mut self, tokens: usize) {
        self.limit = tokens;
    }
}

/// Which 2048-wide tensor stands for target layer L (the model has
/// `hc_count` residual streams, the drafter reads one vector per layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapKind {
    /// What layer L+1's attention-side stream mix reads from the streams
    /// after layer L (the final mixer after the last layer).
    NextMix,
    /// The mean of the streams after layer L.
    StreamMean,
}

/// Features captured during the normal forward pass, no second pass:
/// after each pass `got[j]` holds `[n, hidden]` for target layer
/// `layers[j]` (0-based), for the pass's n tokens.
pub struct Taps {
    pub layers: Vec<usize>,
    pub kind: TapKind,
    pub got: Vec<Option<Tensor>>,
}

impl Taps {
    pub fn new(layers: Vec<usize>, kind: TapKind) -> Taps {
        let got = vec![None; layers.len()];
        Taps { layers, kind, got }
    }
}

enum LayerCache {
    Linear { conv: Tensor, rec: Tensor },
    Attn { k: Tensor, v: Tensor, idx_raw: Tensor, idx_comp: Tensor },
}

struct LayerState {
    cache: LayerCache,
    ple_conv: Option<Tensor>,
}

impl SeqState {
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Time spent in each part of a forward pass (for the speed report): wall
/// time, or with `gpu_clock` set the device's busy time where the backend
/// measures it (no host gaps; each part still ends with a synchronize).
#[derive(Debug, Default, Clone)]
pub struct Timings {
    pub gpu_clock: bool,
    pub embed: f64,
    pub ple: f64,
    pub hyper: f64,
    pub deltanet: f64,
    pub attention: f64,
    pub moe_router: f64,
    pub moe_experts: f64,
    pub moe_shared: f64,
    pub head: f64,
}

/// Time since `start` (synchronized): device busy time with `gpu`, else wall.
fn moe_clock(be: &dyn Backend, gpu: bool, start: Instant) -> Result<f64> {
    be.synchronize()?;
    let wall = start.elapsed().as_secs_f64();
    let g = be.take_gpu_time();
    Ok(if gpu { g.unwrap_or(wall) } else { wall })
}

impl Timings {
    pub fn add(&mut self, o: &Timings) {
        self.embed += o.embed;
        self.ple += o.ple;
        self.hyper += o.hyper;
        self.deltanet += o.deltanet;
        self.attention += o.attention;
        self.moe_router += o.moe_router;
        self.moe_experts += o.moe_experts;
        self.moe_shared += o.moe_shared;
        self.head += o.head;
    }
    pub fn total(&self) -> f64 {
        self.embed + self.ple + self.hyper + self.deltanet + self.attention + self.moe_router + self.moe_experts + self.moe_shared + self.head
    }
}

impl Model {
    pub fn load(dir: &Path, backend: Arc<dyn Backend>, opts: &LoadOptions) -> Result<Model> {
        let t0 = Instant::now();
        let cfg = Qwen4Config::from_dir(dir)?;
        // integer formats are converted at load: refuse early on a backend
        // that can't run them (rather than failing every request later)
        if opts.weights.quant().is_some() && matches!(backend.name(), "cuda" | "metal") {
            return Err(Error::invalid(format!("--weights {} is not supported by the {} backend yet; use bf16 or fp8", opts.weights.name(), backend.name())));
        }
        let ck = match crate::gguf_qwen4::find_gguf(dir)? {
            // a GGUF (with Qwen's config.json and tokenizer next to it)
            Some(_) if matches!(backend.name(), "cuda" | "metal") => {
                return Err(Error::invalid(format!("GGUF weights are not supported by the {} backend yet", backend.name())));
            }
            Some(first) => crate::gguf_qwen4::checkpoint(&crate::gguf::GgufModel::open(&first)?, &cfg)?,
            None => Checkpoint::open_dir(dir)?,
        };
        let be: &dyn Backend = backend.as_ref();
        let mlx = !ck.contains("model.language_model.embed_tokens.weight") && ck.contains("model.embed_tokens.weight");
        // the cache of converted weights (lossy formats only)
        use crate::weight_cache as wc;
        let mut cache_note = String::new();
        let mut cache = None;
        let mut writer = None;
        let mut ident = None;
        if opts.weights != WeightFormat::Bf16 && !mlx && wc::enabled() {
            let fname = opts.weights.name();
            match wc::identity(dir, &ck, fname) {
                Err(e) => cache_note = format!("weight cache off: {e}"),
                Ok(id) => {
                    let t = Instant::now();
                    match wc::CacheFile::open(dir, fname, &id, &ck) {
                        Ok(c) => {
                            cache_note = format!("weight cache: {} entries checked in {:.1} s", c.len(), t.elapsed().as_secs_f64());
                            cache = Some(c);
                        }
                        Err(why) => {
                            let exists = wc::cache_path(dir, fname).exists();
                            cache_note = if exists { format!("weight cache ignored ({why}); ") } else { String::new() };
                            match wc::CacheWriter::create(dir, fname, true) {
                                Ok(w) => {
                                    cache_note.push_str("converting and writing a new weight cache");
                                    writer = Some(w);
                                }
                                Err(e) => cache_note.push_str(&format!("converting (can't write a weight cache: {e})")),
                            }
                        }
                    }
                    ident = Some(id);
                }
            }
        }
        let l = Loader {
            ck: &ck,
            be,
            cfg: &cfg,
            weights: opts.weights,
            cache,
            missed: std::cell::Cell::new(0),
            used: std::cell::RefCell::new(Vec::new()),
            model_dir: dir,
            writer: std::cell::RefCell::new(writer),
            writer_err: std::cell::RefCell::new(None),
            mlx,
        };
        let d = cfg.hidden_size;
        let embed = match l.mlx_parts("model.language_model.embed_tokens")? {
            // a quantized embedding is expanded once to bf16 (1 GB): lookups stay exact copies
            Some(parts) => be.upload(HostData::Bf16(&dequant_affine_rows(&parts.w, &parts.scales, &parts.biases, cfg.vocab_size, d)?), &[cfg.vocab_size, d])?,
            None => l.tensor("model.language_model.embed_tokens.weight", &[cfg.vocab_size, d], DType::BF16)?,
        };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{i}");
            let kind = cfg.layer_kinds[i];
            let mixer = match kind {
                LayerKind::LinearAttention => Mixer::DeltaNet(l.deltanet(&format!("{p}.linear_attn"))?),
                LayerKind::SparseAttention => Mixer::Attention(l.attention(&format!("{p}.self_attn"))?),
            };
            let ple = match cfg.ple_layers.iter().position(|&x| x == i) {
                Some(idx) => Some(l.ple(i, idx)?),
                None => None,
            };
            layers.push(Layer {
                kind,
                attn_hc: l.hyper(&format!("{p}.attn_hyper_connection"), true)?,
                mixer,
                mlp_hc: l.hyper(&format!("{p}.mlp_hyper_connection"), true)?,
                // the last Q4_FP8_LAYERS layers keep their experts as stored
                moe: l.moe(&format!("{p}.mlp"), i + Q4_FP8_LAYERS < cfg.num_layers)?,
                ple,
            });
        }
        let final_hc = l.hyper("model.language_model.hyper_connection_mixer", false)?;
        let lm_head = l.linear("lm_head", cfg.vocab_size, d)?;
        // a draft-only copy of the output layer, used as stored (see `draft_lm`)
        let draft_lm = if ck.contains(&l.name("draft_head.weight")) { Some(l.linear_exact("draft_head", cfg.vocab_size, d)?) } else { None };
        let has_mtp = |ck: &Checkpoint, l: &Loader| ck.contains(&l.name("mtp.fc_embedding.weight")) || ck.contains("mtp.fc_embedding.scales");
        let mtp_vocab = if opts.load_mtp { mtp_vocab_env()? } else { None };
        // bytes of an MTP head loaded from another folder (for the prefetch rule)
        let mtp_dir_bytes = std::cell::Cell::new(0u64);
        let mtp = if !opts.load_mtp {
            None
        } else if cfg.mtp_layers > 0 && has_mtp(&ck, &l) {
            let head = draft_head(be, &lm_head, draft_lm.as_ref(), cfg.vocab_size, mtp_vocab)?;
            Some(match mtp_weights_from_env() {
                // a format the main loader already converts to goes through it (and its cache)
                Some(w) if w != l.weights => load_mtp(&l.converting(w), cfg.mtp_layers, head)?,
                _ => load_mtp(&l, cfg.mtp_layers, head)?,
            })
        } else if let Some(mdir) = &opts.mtp_dir {
            let mtp_bytes = &mtp_dir_bytes;
            // the head from another checkpoint of the same model (same
            // sizes). It is a speed-up only: if it doesn't fit this model,
            // load without it (no drafting) rather than fail the load.
            let from_dir = || -> Result<MtpWeights> {
                let mcfg = Qwen4Config::from_dir(mdir)?;
                // every size the head's weights and its forward pass depend on
                // (it is loaded with its own config but run with the main model's)
                let head_shape = |c: &Qwen4Config| {
                    (
                        [c.hidden_size, c.hc_count, c.hc_lowrank, c.vocab_size, c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim],
                        [c.indexer_heads, c.indexer_kv_heads, c.indexer_head_dim, c.indexer_budget, c.indexer_group],
                        [c.num_experts, c.experts_per_token, c.moe_intermediate, c.shared_intermediate, usize::from(c.norm_topk_prob)],
                        (c.rms_norm_eps.to_bits(), c.rope_theta.to_bits()),
                    )
                };
                if head_shape(&mcfg) != head_shape(&cfg) {
                    return Err(Error::model("the MTP checkpoint is for a different model"));
                }
                let mck = Checkpoint::open_dir(mdir)?;
                mtp_bytes.set(mck.bytes_where(|n| n.starts_with("mtp.")));
                let ml = Loader::exact(&mck, be, &mcfg, mdir);
                if mcfg.mtp_layers == 0 || !has_mtp(&mck, &ml) {
                    return Err(Error::model("no MTP head in that checkpoint"));
                }
                load_mtp(&ml, mcfg.mtp_layers, draft_head(be, &lm_head, draft_lm.as_ref(), cfg.vocab_size, mtp_vocab)?)
            };
            match from_dir() {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!("warning: MTP head from {} not used ({e}); loading without drafting", mdir.display());
                    mtp_dir_bytes.set(0);
                    None
                }
            }
        } else {
            None
        };
        let inv_freq = cfg.inv_freq();
        // Warm the n-gram tables into the page cache in the background, if
        // the setting and free memory allow (see PlePrefetch). Checked after
        // the weights are placed: on unified-memory GPUs they come out of the
        // same RAM.
        let mode = opts.ple_prefetch;
        let tables: Vec<NgramTable> = layers.iter().filter_map(|l| l.ple.as_ref().map(|p| p.table.clone())).collect();
        if !tables.is_empty() && mode != PlePrefetch::Never {
            let total: u64 = tables.iter().map(NgramTable::bytes).sum();
            let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
            // The model's weights, all of them whether read yet or not (the
            // table and the unused vision tower aside), plus an MTP head
            // from another folder: Auto counts them as used (room_for_table).
            let model_bytes = ck.bytes_where(crate::ple::is_model_weight) + mtp_dir_bytes.get();
            let free = mem_available();
            if mode == PlePrefetch::Auto && !room_for_table(model_bytes, total) {
                eprintln!(
                    "ple-prefetch: skipped (auto): {:.1} GB free, {:.1} GB model, {} of {} GB in use and not reclaimable, needs {:.1} GB table + {:.1} GB spare; rows read from disk on demand",
                    gb(free.unwrap_or(0)),
                    gb(model_bytes),
                    crate::ple::mem_committed().map_or("unknown".to_string(), |c| format!("{:.1}", gb(c))),
                    crate::ple::mem_total().map_or("unknown".to_string(), |t| format!("{:.0}", gb(t))),
                    gb(total),
                    gb(prefetch_headroom())
                );
            } else {
                let spare = if mode == PlePrefetch::Auto { format!(", {:.1} GB kept spare", gb(prefetch_headroom())) } else { String::new() };
                eprintln!(
                    "ple-prefetch: reading the {:.1} GB table into memory ({}): {} GB free{spare}",
                    gb(total),
                    mode.name(),
                    free.map_or("unknown".to_string(), |f| format!("{:.1}", gb(f)))
                );
                let _ = std::thread::Builder::new().name("ple-prefetch".into()).spawn(move || {
                    let started = std::time::Instant::now();
                    let mut done = 0u64;
                    for t in &tables {
                        let later = total - done - t.bytes();
                        let read = t.prefetch(|left| mode == PlePrefetch::Always || room_for_table(model_bytes, left + later));
                        done += read;
                        if read < t.bytes() {
                            break;
                        }
                    }
                    if done < total {
                        eprintln!("ple-prefetch: stopped after {:.1} of {:.1} GB: no room left for the rest + {:.1} GB spare", gb(done), gb(total), gb(prefetch_headroom()));
                    } else {
                        eprintln!(
                            "ple-prefetch: done, {:.1} GB table in memory in {:.1} s; {} GB free now",
                            gb(total),
                            started.elapsed().as_secs_f64(),
                            mem_available().map_or("unknown".to_string(), |f| format!("{:.1}", gb(f)))
                        );
                    }
                });
            }
        }
        backend.synchronize()?;
        if let Some(w) = l.writer.borrow_mut().take() {
            match ident.map(|id| w.finish(id)) {
                Some(Ok(())) => cache_note = "converted; weight cache written".into(),
                Some(Err(e)) => cache_note = format!("converted; writing the weight cache failed: {e}"),
                None => {}
            }
        }
        if let Some(e) = l.writer_err.borrow_mut().take() {
            cache_note = format!("converted; writing the weight cache failed: {e}");
        }
        if l.missed.get() > 0 {
            cache_note = format!("weight cache lacked {} entries: {cache_note}", l.missed.get());
        }
        drop(l);
        let dump = std::env::var_os("SQUATCHSERVE_DUMP_DIR").map(|d| std::sync::Mutex::new(Dumper { dir: PathBuf::from(d), entries: Vec::new() }));
        Ok(Model { cfg, backend, embed, layers, final_hc, lm_head, draft_lm, inv_freq, mtp, load_seconds: t0.elapsed().as_secs_f64(), weights: opts.weights, dump, weight_cache: cache_note, force_replay: false, gguf: ck.is_gguf() })
    }

    /// Debug: with SQUATCHSERVE_DEBUG_FEED_DIR set to a reference dump folder,
    /// each layer starts from the reference's own input to it, so the
    /// difference at a layer's output is that layer's alone.
    fn debug_feed(&self, name: &str) -> Result<Option<Tensor>> {
        let Some(dir) = std::env::var_os("SQUATCHSERVE_DEBUG_FEED_DIR") else { return Ok(None) };
        let dir = PathBuf::from(dir);
        let idx = crate::json::parse(&std::fs::read_to_string(dir.join("dump.json"))?).map_err(|e| Error::invalid(e.to_string()))?;
        let Some(e) = idx.get(name) else { return Ok(None) };
        let (rows, cols, off) = (
            e.get("rows").and_then(crate::json::Value::as_i64).unwrap_or(0) as usize,
            e.get("cols").and_then(crate::json::Value::as_i64).unwrap_or(0) as usize,
            e.get("offset").and_then(crate::json::Value::as_i64).unwrap_or(0) as usize,
        );
        let raw = std::fs::read(dir.join("dump.bin"))?;
        let bits: Vec<u16> = raw[off..off + rows * cols * 4]
            .chunks_exact(4)
            .map(|b| crate::numerics::f32_to_bf16_bits(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect();
        Ok(Some(self.backend.upload(HostData::Bf16(&bits), &[rows, cols])?))
    }

    /// Debug dump of one activation (no-op unless SQUATCHSERVE_DUMP_DIR is set).
    fn dump(&self, name: &str, t: &Tensor) {
        if let Some(d) = &self.dump {
            if let Ok(v) = self.backend.to_host_f32(t) {
                if let Ok(mut d) = d.lock() {
                    d.entries.push((name.to_string(), t.rows(), t.cols(), v));
                }
            }
        }
    }

    /// Fresh caches for one sequence, with room for `capacity` tokens
    /// (they grow later if needed).
    pub fn new_state(&self, capacity: usize) -> Result<SeqState> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let capacity = capacity.max(1).next_multiple_of(c.indexer_group);
        let mut layers = Vec::with_capacity(c.num_layers);
        for layer in &self.layers {
            let cache = match layer.kind {
                LayerKind::LinearAttention => LayerCache::Linear {
                    conv: be.zeros(DType::BF16, &[c.lin_conv_kernel - 1, 2 * c.lin_key_dim() + c.lin_value_dim()])?,
                    rec: be.zeros(DType::F32, &[c.lin_v_heads, c.lin_k_dim, c.lin_v_dim])?,
                },
                LayerKind::SparseAttention => LayerCache::Attn {
                    k: be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                    v: be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                    idx_raw: be.zeros(DType::BF16, &[capacity, c.indexer_head_dim])?,
                    idx_comp: be.zeros(DType::BF16, &[capacity / c.indexer_group, c.indexer_head_dim])?,
                },
            };
            let ple_conv = match &layer.ple {
                Some(_) => Some(be.zeros(DType::BF16, &[(c.ple_conv_kernel - 1) * c.ngram_size, c.hc_hidden()])?),
                None => None,
            };
            layers.push(LayerState { cache, ple_conv });
        }
        Ok(SeqState { tokens: Vec::new(), capacity, limit: usize::MAX, layers, taps: None })
    }

    /// Grow the attention caches so `needed` tokens fit.
    /// Grow `st` now so `needed` tokens fit (the scheduler does this before
    /// a batched step, so one sequence's failure doesn't fail the batch).
    pub fn reserve(&self, st: &mut SeqState, needed: usize) -> Result<()> {
        self.ensure_capacity(st, needed)
    }

    fn ensure_capacity(&self, st: &mut SeqState, needed: usize) -> Result<()> {
        if needed <= st.capacity {
            return Ok(());
        }
        let be = self.backend.as_ref();
        let g = self.cfg.indexer_group;
        let new_cap = needed.max((st.capacity * 2).min(st.limit)).next_multiple_of(g);
        let used = st.pos();
        for ls in st.layers.iter_mut() {
            if let LayerCache::Attn { k, v, idx_raw, idx_comp } = &mut ls.cache {
                let grow = |t: &Tensor, rows: usize, used_rows: usize| -> Result<Tensor> {
                    let n = be.zeros(t.dtype, &[rows, t.cols()])?;
                    if used_rows > 0 {
                        be.copy_rows(&n, 0, t, 0, used_rows)?;
                    }
                    Ok(n)
                };
                *k = grow(k, new_cap, used)?;
                *v = grow(v, new_cap, used)?;
                *idx_raw = grow(idx_raw, new_cap, used)?;
                *idx_comp = grow(idx_comp, new_cap / g, used / g)?;
            }
        }
        st.capacity = new_cap;
        Ok(())
    }

    /// Run new tokens through the model, updating the caches, and return the
    /// logits (float32 copies of the bf16 logits) for the last new token.
    /// The features the last pass captured (`SeqState::taps`), one
    /// `[n, hidden]` per tapped layer, in the tap list's order.
    pub fn take_taps(&self, st: &mut SeqState) -> Result<Vec<Tensor>> {
        let t = st.taps.as_mut().ok_or_else(|| Error::invalid("this sequence has no taps"))?;
        t.got.iter_mut().map(|g| g.take().ok_or_else(|| Error::backend("a tapped layer was not captured"))).collect()
    }

    /// The token embedding table and output head (the DFlash2 drafter
    /// shares them).
    pub(crate) fn embed_table(&self) -> &Tensor {
        &self.embed
    }
    pub(crate) fn output_head(&self) -> &LinearWeight {
        &self.lm_head
    }
    /// The head drafts are made with: the checkpoint's draft head if it has
    /// one, else the output head. Never used to check a token.
    pub(crate) fn draft_output_head(&self) -> &LinearWeight {
        self.draft_lm.as_ref().unwrap_or(&self.lm_head)
    }
    /// Does the checkpoint carry its own draft head (`draft_head.weight`)?
    pub fn has_draft_head(&self) -> bool {
        self.draft_lm.is_some()
    }

    pub fn forward(&self, st: &mut SeqState, ids: &[u32], timings: Option<&mut Timings>) -> Result<Vec<f32>> {
        Ok(self.forward_hidden(st, ids, timings)?.0)
    }

    /// One decode step for several sequences together: `ids[i]` is the
    /// next token of `states[i]`. Returns each sequence's logits. The weight
    /// reads are shared; each sequence keeps its own caches and states. On a
    /// batch-invariant backend (`Backend::batch_invariant`) row i is exactly
    /// what `forward(states[i], &[ids[i]])` gives.
    pub fn forward_batch(&self, states: &mut [&mut SeqState], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let n = ids.len();
        if n == 0 || states.len() != n {
            return Err(Error::invalid("forward_batch needs one token per sequence"));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        if self.dump.is_some() {
            return Err(Error::invalid("forward_batch doesn't support dumps"));
        }
        let be = self.backend.as_ref();
        let c = &self.cfg;
        for st in states.iter_mut() {
            let need = st.pos() + 1;
            self.ensure_capacity(st, need)?;
        }
        let positions: Vec<u32> = states.iter().map(|s| s.pos() as u32).collect();
        let h = be.embedding(&self.embed, ids)?;
        let mut hs = be.tile_cols(&h, c.hc_count)?;
        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let mut rows = Vec::new();
                for (st, &id) in states.iter().zip(ids) {
                    rows.extend(ple.table.row_ids(&st.tokens, &[id]));
                }
                let emb = ple.table.gather(&rows)?;
                let emb = be.upload(HostData::Bf16(&emb), &[n, c.ple_embed_dim])?;
                let eps = c.rms_norm_eps;
                let kn = be.rms_norm(&be.linear(&emb, &ple.key)?, &ple.norm_key, c.hidden_size, eps, true)?;
                let val = be.linear(&emb, &ple.value)?;
                let qn = be.rms_norm(&hs, &ple.norm_query, c.hidden_size, eps, true)?;
                let gv = be.ple_gate(&kn, &qn, &val, c.hc_count)?;
                let gvn = be.rms_norm(&gv, &ple.norm_conv, c.hidden_size, eps, true)?;
                let pst: Vec<&Tensor> = states.iter().map(|s| s.layers[li].ple_conv.as_ref().expect("ple state")).collect();
                let conv = crate::fused::per_row(be, &gvn, n, &mut |i, r| be.conv1d_causal(r, &ple.conv, pst[i], c.ngram_size, true))?;
                let add = be.binary(&gv, &conv, Binary::Add, Broadcast::Same)?;
                hs = be.binary(&hs, &add, Binary::Add, Broadcast::Same)?;
            }
            let (x, iw) = self.hc_read(&layer.attn_hc, &hs)?;
            let y = match &layer.mixer {
                Mixer::DeltaNet(w) => {
                    let mut sts = Vec::with_capacity(n);
                    for s in states.iter() {
                        match &s.layers[li].cache {
                            LayerCache::Linear { conv, rec } => sts.push((conv, rec)),
                            _ => return Err(Error::backend("layer cache doesn't match the layer type")),
                        }
                    }
                    be.deltanet_rows(&x, &self.deltanet_params(w), &sts)?
                }
                Mixer::Attention(w) => {
                    let mut cs = Vec::with_capacity(n);
                    for s in states.iter() {
                        match &s.layers[li].cache {
                            LayerCache::Attn { k, v, idx_raw, idx_comp } => cs.push((k, v, idx_raw, idx_comp)),
                            _ => return Err(Error::backend("layer cache doesn't match the layer type")),
                        }
                    }
                    let caches: Vec<(&Tensor, &Tensor, &Tensor)> = cs.iter().map(|c| (c.0, c.1, c.2)).collect();
                    let (q, gate, iq) = be.attn_project_rows(&x, &self.attn_params(w), &positions, &caches)?;
                    let row = |t: &Tensor, i: usize| -> Result<Tensor> {
                        let r = be.empty(t.dtype, &[1, t.cols()])?;
                        be.copy_rows(&r, 0, t, i, 1)?;
                        Ok(r)
                    };
                    let mut atts = Vec::with_capacity(n);
                    for (i, cc) in cs.iter().enumerate() {
                        let p = positions[i];
                        atts.push(self.attn_core(w, &row(&q, i)?, &row(&gate, i)?, &row(&iq, i)?, &[p], p as usize, cc.0, cc.1, cc.2, cc.3)?);
                    }
                    let att = crate::fused::stack_rows(be, &atts.iter().collect::<Vec<_>>())?;
                    be.linear(&att, &w.o)?
                }
            };
            let (h2, x, iw) = self.hc_inject_read(&layer.mlp_hc, &hs, &y, iw.as_ref().expect("inject weights"))?;
            hs = h2;
            let y = be.moe(&x, &self.moe_params(&layer.moe))?;
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
        }
        for (st, &id) in states.iter_mut().zip(ids) {
            st.tokens.push(id);
        }
        let (x, _) = self.hc_read(&self.final_hc, &hs)?;
        let logits = be.to_host_f32(&be.linear(&x, &self.lm_head)?)?;
        let v = c.vocab_size;
        if logits.len() != n * v {
            return Err(Error::backend("forward_batch: unexpected logits size"));
        }
        Ok(logits.chunks_exact(v).map(<[f32]>::to_vec).collect())
    }

    /// `forward` for greedy decoding: the id of the last token's largest
    /// logit (lowest id on ties, as `sampling::argmax`), picked on the device
    /// (`Backend::argmax_rows`), so only the id is read back, not the logits.
    pub fn forward_argmax(&self, st: &mut SeqState, ids: &[u32]) -> Result<u32> {
        if ids.is_empty() {
            return Err(Error::invalid("forward needs at least one token"));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        let mut tm = Timings::default();
        let be = self.backend.as_ref();
        let n = ids.len();
        let hs = self.run_layers(st, ids, None, &mut tm, false)?;
        let last = if n == 1 {
            hs
        } else {
            let row = be.empty(DType::BF16, &[1, self.cfg.hc_hidden()])?;
            be.copy_rows(&row, 0, &hs, n - 1, 1)?;
            row
        };
        let (x, _) = self.hc_read(&self.final_hc, &last)?;
        let logits = be.linear(&x, &self.lm_head)?;
        be.argmax_rows(&logits)?.first().copied().ok_or_else(|| Error::backend("argmax_rows returned no row"))
    }

    /// `forward`, also returning the pre-mixer streams `[n, S·D]` of the
    /// new tokens (the MTP head's input).
    pub fn forward_hidden(&self, st: &mut SeqState, ids: &[u32], timings: Option<&mut Timings>) -> Result<(Vec<f32>, Tensor)> {
        if ids.is_empty() {
            return Err(Error::invalid("forward needs at least one token"));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        let mut tm = Timings { gpu_clock: timings.as_ref().is_some_and(|t| t.gpu_clock), ..Default::default() };
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let n = ids.len();
        let timed = timings.is_some();
        let hs = self.run_layers(st, ids, None, &mut tm, timed)?;
        let clock = |t: &mut f64, start: Instant| {
            if timed {
                be.synchronize().ok(); // timed runs only
                *t += start.elapsed().as_secs_f64();
            }
        };
        // Only the last token's logits are needed.
        let t = Instant::now();
        let last = if n == 1 {
            hs.clone()
        } else {
            let row = be.empty(DType::BF16, &[1, c.hc_hidden()])?;
            be.copy_rows(&row, 0, &hs, n - 1, 1)?;
            row
        };
        let (x, _) = self.hc_read(&self.final_hc, &last)?;
        self.dump("final.x", &x);
        let logits = be.linear(&x, &self.lm_head)?;
        self.dump("logits", &logits);
        let out = be.to_host_f32(&logits)?;
        if let Some(d) = &self.dump {
            if let Ok(mut d) = d.lock() {
                d.flush()?;
                d.entries.clear();
            }
        }
        clock(&mut tm.head, t);
        if let Some(acc) = timings {
            acc.add(&tm);
        }
        Ok((out, hs))
    }

    /// The layer stack over new tokens: returns the hyper-connection streams
    /// `[n, S·D]` before the final mixer and updates the caches. With
    /// `keep`, also records what `rollback` needs to undo the tail.
    fn run_layers(&self, st: &mut SeqState, ids: &[u32], mut keep: Option<&mut VerifyCkpt>, tm: &mut Timings, timed: bool) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let n = ids.len();
        let p0 = st.pos();
        self.ensure_capacity(st, p0 + n)?;
        if let Some(k) = keep.as_deref_mut() {
            k.p0 = p0;
            k.n = n;
            k.layers.clear();
        }
        let positions: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        if let Some(t) = st.taps.as_mut() {
            if t.layers.iter().any(|&l| l >= c.num_layers) {
                return Err(Error::invalid("a tapped layer is past the model's last layer"));
            }
            t.got.iter_mut().for_each(|g| *g = None);
        }
        let gpu_clock = tm.gpu_clock;
        if timed {
            be.synchronize()?;
            let _ = be.take_gpu_time();
        }
        let clock = |t: &mut f64, start: Instant| {
            if timed {
                be.synchronize().ok(); // timed runs only
                let wall = start.elapsed().as_secs_f64();
                let gpu = be.take_gpu_time();
                *t += if gpu_clock { gpu.unwrap_or(wall) } else { wall };
            }
        };

        let t = Instant::now();
        let h = be.embedding(&self.embed, ids)?;
        self.dump("embed", &h);
        let mut hs = be.tile_cols(&h, c.hc_count)?;
        clock(&mut tm.embed, t);

        // The next layer's first hyper-connection read, done with this
        // layer's last inject (`Backend::hc_inject_read`) when nothing
        // looks at or changes the streams in between.
        let mut next_read: Option<(Tensor, Option<Tensor>)> = None;
        let feed = std::env::var_os("SQUATCHSERVE_DEBUG_FEED_DIR").is_some();
        for (li, layer) in self.layers.iter().enumerate() {
            let ls = &mut st.layers[li];
            if li > 0 {
                if let Some(h) = self.debug_feed(&format!("layer{}.out", li - 1))? {
                    hs = h;
                }
            }
            let mut ck = LayerCkpt::default();
            if let Some(ple) = &layer.ple {
                let t = Instant::now();
                let pst = ls.ple_conv.as_ref().expect("ple state");
                let old = if keep.is_some() && n > 1 {
                    let o = be.empty(pst.dtype, &pst.shape)?;
                    be.copy_rows(&o, 0, pst, 0, pst.rows())?;
                    Some(o)
                } else {
                    None
                };
                let (add, gvn) = self.ple_forward(ple, &hs, pst, &st.tokens, ids)?;
                if let Some(o) = old {
                    ck.ple = Some((o, gvn));
                }
                self.dump(&format!("layer{li}.ple"), &add);
                hs = be.binary(&hs, &add, Binary::Add, Broadcast::Same)?;
                clock(&mut tm.ple, t);
            }
            let t = Instant::now();
            let (x, iw) = match next_read.take() {
                Some(r) => r,
                None => self.hc_read(&layer.attn_hc, &hs)?,
            };
            self.dump(&format!("layer{li}.attn_hc.x"), &x);
            if let Some(t) = st.taps.as_mut().filter(|t| t.kind == TapKind::NextMix) {
                for (j, &l) in t.layers.iter().enumerate() {
                    if l + 1 == li {
                        t.got[j] = Some(x.clone());
                    }
                }
            }
            let ls = &mut st.layers[li];
            let dumping = self.dump.is_some();
            clock(&mut tm.hyper, t);
            let t = Instant::now();
            let y = match (&layer.mixer, &ls.cache) {
                (Mixer::DeltaNet(w), LayerCache::Linear { conv, rec }) => {
                    let y = if dumping {
                        self.deltanet(w, &x, conv, rec, li)?.0
                    } else if keep.is_some() && n > 1 && be.native_deltanet_ckpt() && !self.force_replay {
                        // the backend records each token's states in the pass
                        let cc = be.empty(conv.dtype, &[(n - 1) * conv.rows(), conv.cols()])?;
                        let rc = be.empty(DType::F32, &[n - 1, rec.numel()])?;
                        let y = be.deltanet_ckpt(&x, &self.deltanet_params(w), conv, rec, &cc, &rc)?;
                        ck.dn = Some(DnCkpt::States(cc, rc));
                        y
                    } else if keep.is_some() && n > 1 {
                        // save the states before the pass and the delta rule's
                        // inputs; `rollback` restores and replays the kept rows
                        let (conv_old, rec_old) = (self.copy_tensor(conv)?, self.copy_tensor(rec)?);
                        let (y, (conv_in, qkv, g, beta)) = self.deltanet(w, &x, conv, rec, li)?;
                        ck.dn = Some(DnCkpt::Replay { conv_old, rec_old, conv_in, qkv, g, beta });
                        y
                    } else {
                        be.deltanet(&x, &self.deltanet_params(w), conv, rec)?
                    };
                    clock(&mut tm.deltanet, t);
                    y
                }
                (Mixer::Attention(w), LayerCache::Attn { k, v, idx_raw, idx_comp }) => {
                    let y = self.attention(w, &x, &positions, p0, k, v, idx_raw, idx_comp, li)?;
                    clock(&mut tm.attention, t);
                    y
                }
                _ => return Err(Error::backend("layer cache doesn't match the layer type")),
            };
            self.dump(&format!("layer{li}.mixer"), &y);
            let t = Instant::now();
            let (h2, x, iw) = self.hc_inject_read(&layer.mlp_hc, &hs, &y, iw.as_ref().expect("inject weights"))?;
            hs = h2;
            self.dump(&format!("layer{li}.mlp_hc.x"), &x);
            clock(&mut tm.hyper, t);
            let y = if dumping {
                self.moe(&layer.moe, &x, tm, timed, li)?
            } else {
                // router, routed and shared experts together (timed as "experts")
                let t = Instant::now();
                let y = be.moe(&x, &self.moe_params(&layer.moe))?;
                clock(&mut tm.moe_experts, t);
                y
            };
            self.dump(&format!("layer{li}.moe"), &y);
            let t = Instant::now();
            let iw = iw.as_ref().expect("inject weights");
            match self.layers.get(li + 1) {
                Some(next) if next.ple.is_none() && st.taps.is_none() && self.dump.is_none() && !feed => {
                    let (h2, x2, iw2) = self.hc_inject_read(&next.attn_hc, &hs, &y, iw)?;
                    hs = h2;
                    next_read = Some((x2, iw2));
                }
                _ => hs = be.hc_inject(&hs, &y, iw)?,
            }
            self.dump(&format!("layer{li}.out"), &hs);
            clock(&mut tm.hyper, t);
            if let Some(k) = keep.as_deref_mut() {
                k.layers.push(ck);
            }
            if let Some(t) = st.taps.as_mut() {
                let last = li + 1 == self.layers.len();
                for (j, &l) in t.layers.iter().enumerate() {
                    if l != li {
                        continue;
                    }
                    t.got[j] = Some(match t.kind {
                        TapKind::StreamMean => be.mean_rows(&hs.view(&[n * c.hc_count, c.hidden_size]), c.hc_count)?,
                        TapKind::NextMix if last => self.hc_read(&self.final_hc, &hs)?.0,
                        TapKind::NextMix => continue,
                    });
                }
            }
        }
        st.tokens.extend_from_slice(ids);
        Ok(hs)
    }

    /// Undo the tail of the last `run_layers` that kept a checkpoint: keep
    /// only its first `kept` tokens (1..=n). Attention cache rows past them
    /// are simply overwritten later (and never read before that).
    pub fn rollback(&self, st: &mut SeqState, ck: &VerifyCkpt, kept: usize) -> Result<()> {
        if kept == 0 || kept > ck.n || st.pos() != ck.p0 + ck.n {
            return Err(Error::invalid("rollback doesn't match the last checkpointed step"));
        }
        if kept == ck.n {
            return Ok(());
        }
        let be = self.backend.as_ref();
        for (ls, lc) in st.layers.iter_mut().zip(&ck.layers) {
            match (&ls.cache, &lc.dn) {
                (LayerCache::Linear { conv, rec }, Some(DnCkpt::States(cc, rc))) => {
                    let hist = conv.rows();
                    be.copy_rows(conv, 0, cc, (kept - 1) * hist, hist)?;
                    be.copy_rows(&rec.view(&[1, rec.numel()]), 0, rc, kept - 1, 1)?;
                }
                (LayerCache::Linear { conv, rec }, Some(DnCkpt::Replay { conv_old, rec_old, conv_in, qkv, g, beta })) => {
                    let c = &self.cfg;
                    self.restore_conv(conv, conv_old, conv_in, kept)?;
                    be.copy_rows(rec, 0, rec_old, 0, rec.rows())?;
                    // replay the kept tokens through the delta rule (output not needed)
                    let q = self.rows_of(qkv, 0, kept)?;
                    let gg = self.rows_of(g, 0, kept)?;
                    let bb = self.rows_of(beta, 0, kept)?;
                    be.delta_rule(&q, &gg, &bb, rec, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim)?;
                }
                (LayerCache::Linear { .. }, None) => return Err(Error::backend("rollback: a DeltaNet layer has no checkpoint")),
                _ => {}
            }
            if let (Some(state), Some((old, gvn))) = (&ls.ple_conv, &lc.ple) {
                // the conv state is the last `hist` inputs: old state, then
                // the kept tokens' inputs
                let hist = state.rows();
                let u = be.empty(state.dtype, &[hist + kept, state.cols()])?;
                be.copy_rows(&u, 0, old, 0, hist)?;
                be.copy_rows(&u, hist, gvn, 0, kept)?;
                be.copy_rows(state, 0, &u, kept, hist)?;
            }
        }
        st.tokens.truncate(ck.p0 + kept);
        Ok(())
    }

    /// Greedy step over `ids` that can be undone: the argmax token after
    /// each of them, the pre-mixer streams `[n, S·D]`, and the checkpoint
    /// for `rollback`.
    pub fn forward_verify(&self, st: &mut SeqState, ids: &[u32], ck: &mut VerifyCkpt) -> Result<(Vec<u32>, Tensor)> {
        self.check_ids(ids)?;
        let be = self.backend.as_ref();
        let mut tm = Timings::default();
        let hs = self.run_layers(st, ids, Some(ck), &mut tm, false)?;
        let (x, _) = self.hc_read(&self.final_hc, &hs)?;
        let logits = be.linear(&x, &self.lm_head)?;
        Ok((be.argmax_rows(&logits)?, hs))
    }

    /// `forward_verify` returning every row's logits (`[n · vocab]`, float32
    /// copies of the bf16 logits) instead of their argmax: for checking
    /// sampled drafts.
    pub fn forward_verify_logits(&self, st: &mut SeqState, ids: &[u32], ck: &mut VerifyCkpt) -> Result<(Vec<f32>, Tensor)> {
        self.check_ids(ids)?;
        let be = self.backend.as_ref();
        let mut tm = Timings::default();
        let hs = self.run_layers(st, ids, Some(ck), &mut tm, false)?;
        let (x, _) = self.hc_read(&self.final_hc, &hs)?;
        Ok((be.to_host_f32(&be.linear(&x, &self.lm_head)?)?, hs))
    }

    /// `forward` returning the logits after every new token, row by row
    /// (`[n · vocab]`, float32 copies of the bf16 logits): for scoring a
    /// text (`quality`) and for checking sampled drafts.
    pub fn forward_all_logits(&self, st: &mut SeqState, ids: &[u32]) -> Result<Vec<f32>> {
        self.check_ids(ids)?;
        let be = self.backend.as_ref();
        let mut tm = Timings::default();
        let hs = self.run_layers(st, ids, None, &mut tm, false)?;
        let (x, _) = self.hc_read(&self.final_hc, &hs)?;
        be.to_host_f32(&be.linear(&x, &self.lm_head)?)
    }

    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            return Err(Error::invalid("forward needs at least one token"));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        Ok(())
    }

    /// Fresh caches for the MTP draft head (its attention layers).
    pub fn new_mtp_state(&self, capacity: usize) -> Result<MtpState> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let mtp = self.mtp.as_ref().ok_or_else(|| Error::invalid("this model was loaded without its MTP head"))?;
        let capacity = capacity.max(1).next_multiple_of(c.indexer_group);
        let mut layers = Vec::new();
        for _ in &mtp.layers {
            layers.push([
                be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                be.zeros(DType::BF16, &[capacity, c.indexer_head_dim])?,
                be.zeros(DType::BF16, &[capacity / c.indexer_group, c.indexer_head_dim])?,
            ]);
        }
        Ok(MtpState { capacity, limit: usize::MAX, layers })
    }

    /// One MTP draft step at positions `p0..p0+n` (vLLM's Qwen4Exp MTP,
    /// "residual_linear_shared"): `hidden [n, S·D]` is the main model's
    /// pre-mixer streams at those positions (or the previous draft step's),
    /// `ids` the token after each position. Returns the predicted token
    /// after each `ids` entry and this step's pre-mixer streams. Drafts only
    /// guess: whatever they say, the verify step decides the output.
    pub fn mtp_step(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize) -> Result<(Vec<u32>, Tensor)> {
        let (am, hs, _) = self.mtp_run(ms, hidden, ids, p0, MtpHead::AllArgmax)?;
        Ok((am, hs))
    }

    /// `mtp_step` that runs the head's output layer for the last row only
    /// (the only prediction drafting uses): the predicted token after the
    /// last `ids` entry, and the streams of every row.
    pub fn mtp_step_last(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize) -> Result<(u32, Tensor)> {
        let (am, hs, _) = self.mtp_run(ms, hidden, ids, p0, MtpHead::LastArgmax)?;
        let last = am.last().copied().ok_or_else(|| Error::invalid("mtp_step_last: no tokens"))?;
        Ok((last, hs))
    }

    /// `mtp_step_last` that also returns the head's probability of its
    /// prediction (softmax over the head's vocabulary, the cut head's when
    /// it has one): for drafting another token only when the head is sure
    /// of this one. The logits come to the host (as the default
    /// `argmax_rows` reads them anyway); the token is the same argmax.
    pub fn mtp_step_last_conf(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize) -> Result<(u32, f32, Tensor)> {
        let (am, hs, conf) = self.mtp_run(ms, hidden, ids, p0, MtpHead::LastArgmaxConf)?;
        let last = am.last().copied().ok_or_else(|| Error::invalid("mtp_step_last_conf: no tokens"))?;
        let p = conf.and_then(|c| c.first().copied()).ok_or_else(|| Error::backend("mtp_step_last_conf: no confidence"))?;
        Ok((last, p, hs))
    }

    /// `mtp_step` without any prediction: only fills the head's caches and
    /// returns the streams (catching up on a prompt chunk that isn't the
    /// last: its output layer, ~1 GFLOP per row, would be thrown away).
    pub fn mtp_catch_up(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize) -> Result<Tensor> {
        Ok(self.mtp_run(ms, hidden, ids, p0, MtpHead::Skip)?.1)
    }

    /// `mtp_step` for sampled drafting: instead of each row's argmax, the
    /// head's logits for the last row (`[vocab]`, float32 copies of the bf16
    /// logits, always over the full vocabulary).
    pub fn mtp_step_logits(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize) -> Result<(Vec<f32>, Tensor)> {
        let (_, hs, lg) = self.mtp_run(ms, hidden, ids, p0, MtpHead::LastLogits)?;
        Ok((lg.unwrap_or_default(), hs))
    }

    #[allow(clippy::type_complexity)]
    fn mtp_run(&self, ms: &mut MtpState, hidden: &Tensor, ids: &[u32], p0: usize, head: MtpHead) -> Result<(Vec<u32>, Tensor, Option<Vec<f32>>)> {
        self.check_ids(ids)?;
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let mtp = self.mtp.as_ref().ok_or_else(|| Error::invalid("this model was loaded without its MTP head"))?;
        let (n, d, sc) = (ids.len(), c.hidden_size, c.hc_count);
        if hidden.rows() != n || hidden.cols() != c.hc_hidden() {
            return Err(Error::invalid("mtp_step: hidden rows don't match the tokens"));
        }
        if p0 + n > ms.capacity {
            let g = c.indexer_group;
            let new_cap = (p0 + n).max((ms.capacity * 2).min(ms.limit)).next_multiple_of(g);
            for l in ms.layers.iter_mut() {
                for (i, t) in l.iter_mut().enumerate() {
                    let rows = if i == 3 { new_cap / g } else { new_cap };
                    let used = if i == 3 { t.rows() } else { t.rows().min(p0) };
                    let nt = be.zeros(t.dtype, &[rows, t.cols()])?;
                    if used > 0 {
                        be.copy_rows(&nt, 0, t, 0, used)?;
                    }
                    *t = nt;
                }
            }
            ms.capacity = new_cap;
        }
        let eps = c.rms_norm_eps;
        let e = be.embedding(&self.embed, ids)?;
        let e = be.rms_norm(&e, &mtp.pre_fc_norm_embedding, d, eps, true)?;
        let fe = be.linear(&e, &mtp.fc_embedding)?;
        let h = be.rms_norm(hidden, &mtp.pre_fc_norm_hidden, c.hc_hidden(), eps, true)?;
        let fh = be.linear(&h.view(&[n * sc, d]), &mtp.fc_hidden)?;
        // the embedding branch is added to every stream
        let mut hs = be.binary(&fh.view(&[n, sc * d]), &be.tile_cols(&fe, sc)?, Binary::Add, Broadcast::Same)?;
        let positions: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        for (i, (ahc, aw, mhc, mw)) in mtp.layers.iter().enumerate() {
            let [k, v, ir, icomp] = &ms.layers[i];
            let (x, iw) = self.hc_read(ahc, &hs)?;
            let y = self.attention(aw, &x, &positions, p0, k, v, ir, icomp, usize::MAX)?;
            let (h2, x, iw) = self.hc_inject_read(mhc, &hs, &y, iw.as_ref().expect("inject weights"))?;
            hs = h2;
            let y = be.moe(&x, &self.moe_params(mw))?;
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
        }
        // the output layer only for the rows whose prediction is used
        let rows = match head {
            MtpHead::Skip => return Ok((Vec::new(), hs, None)),
            MtpHead::AllArgmax => hs.clone(),
            MtpHead::LastArgmax | MtpHead::LastArgmaxConf | MtpHead::LastLogits if n == 1 => hs.clone(),
            MtpHead::LastArgmax | MtpHead::LastArgmaxConf | MtpHead::LastLogits => {
                let r = be.empty(hs.dtype, &[1, hs.cols()])?;
                be.copy_rows(&r, 0, &hs, n - 1, 1)?;
                r
            }
        };
        let (x, _) = self.hc_read(&mtp.mixer, &rows)?;
        if head == MtpHead::LastLogits {
            // the full head: a sampled draft's distribution must cover every token
            let lg = be.to_host_f32(&be.linear(&x, &self.lm_head)?)?;
            return Ok((Vec::new(), hs, Some(lg)));
        }
        if head == MtpHead::LastArgmaxConf {
            let (w, map) = match &mtp.head {
                Some((w, map)) => (w, Some(map)),
                None => (&self.lm_head, None),
            };
            let lg = be.to_host_f32(&be.linear(&x, w)?)?;
            let i = crate::sampling::argmax(&lg) as usize;
            let m = lg.get(i).copied().unwrap_or(f32::NEG_INFINITY);
            // p(argmax) = 1 / sum exp(l - max)
            let z: f64 = lg.iter().map(|&l| ((l - m) as f64).exp()).sum();
            let p = if z.is_finite() && z > 0.0 { (1.0 / z) as f32 } else { 0.0 };
            let id = match map {
                Some(map) => *map.get(i).ok_or_else(|| Error::backend("mtp head map is shorter than its vocabulary"))?,
                None => i as u32,
            };
            return Ok((vec![id], hs, Some(vec![p])));
        }
        let ids = match &mtp.head {
            Some((w, map)) => be.argmax_rows(&be.linear(&x, w)?)?.into_iter().map(|i| map[i as usize]).collect(),
            None => be.argmax_rows(&be.linear(&x, &self.lm_head)?)?,
        };
        Ok((ids, hs, None))
    }

    fn copy_tensor(&self, t: &Tensor) -> Result<Tensor> {
        self.rows_of(t, 0, t.rows())
    }

    /// Rows `start .. start+count` of `t` as a new tensor.
    fn rows_of(&self, t: &Tensor, start: usize, count: usize) -> Result<Tensor> {
        let be = self.backend.as_ref();
        // a whole copy keeps the shape (3-D states); a slice is [count, cols]
        let shape = if start == 0 && count == t.rows() { t.shape.clone() } else { vec![count, t.cols()] };
        // every element is written below (count == 0: an empty tensor)
        let out = be.empty(t.dtype, &shape)?;
        if count > 0 {
            be.copy_rows(&out, 0, t, start, count)?;
        }
        Ok(out)
    }

    /// The state of a causal convolution after `keep` more inputs: the last
    /// `hist` rows of (state before, inputs[0..keep]), written into `live`.
    fn restore_conv(&self, live: &Tensor, old: &Tensor, inputs: &Tensor, keep: usize) -> Result<()> {
        let be = self.backend.as_ref();
        let hist = old.rows();
        if hist == 0 {
            return Ok(());
        }
        // all `hist` rows are written below
        let fresh = be.empty(old.dtype, &old.shape)?;
        if keep >= hist {
            be.copy_rows(&fresh, 0, inputs, keep - hist, hist)?;
        } else {
            be.copy_rows(&fresh, 0, old, keep, hist - keep)?;
            if keep > 0 {
                be.copy_rows(&fresh, hist - keep, inputs, 0, keep)?;
            }
        }
        be.copy_rows(live, 0, &fresh, 0, hist)
    }

    /// Every part of a sequence's state that later tokens can read, copied
    /// to the host as (name, f32 bit patterns): per layer the DeltaNet
    /// convolution and recurrent states, the n-gram convolution across the
    /// hyper-connection streams, and the attention caches' rows for the
    /// tokens so far (keys, values, indexer keys; compressed indexer keys of
    /// finished groups only: a later group is rewritten once it finishes).
    /// For tests (see `crate::rollback`).
    pub fn state_dump(&self, st: &SeqState) -> Result<Vec<(String, Vec<u32>)>> {
        let be = self.backend.as_ref();
        let pos = st.pos();
        let gs = self.cfg.indexer_group;
        let host = |t: &Tensor, rows: Option<usize>| -> Result<Vec<u32>> {
            let v = be.to_host_f32(t)?;
            let keep = rows.map_or(v.len(), |r| r * t.cols());
            Ok(v[..keep].iter().map(|x| x.to_bits()).collect())
        };
        let mut out = vec![("tokens".to_string(), st.tokens.clone())];
        for (i, ls) in st.layers.iter().enumerate() {
            match &ls.cache {
                LayerCache::Linear { conv, rec } => {
                    out.push((format!("layer {i} deltanet conv"), host(conv, None)?));
                    out.push((format!("layer {i} deltanet state"), host(rec, None)?));
                }
                LayerCache::Attn { k, v, idx_raw, idx_comp } => {
                    out.push((format!("layer {i} attention keys"), host(k, Some(pos))?));
                    out.push((format!("layer {i} attention values"), host(v, Some(pos))?));
                    out.push((format!("layer {i} indexer keys"), host(idx_raw, Some(pos))?));
                    out.push((format!("layer {i} indexer group keys"), host(idx_comp, Some(pos / gs))?));
                }
            }
            if let Some(pc) = &ls.ple_conv {
                out.push((format!("layer {i} hyper-stream n-gram conv"), host(pc, None)?));
            }
        }
        Ok(out)
    }

    /// Debug helper: run one layer's MoE on a given input; returns
    /// (routes, routed-experts output, full MoE output).
    pub fn debug_moe(&self, layer: usize, x: &Tensor) -> Result<(Vec<Route>, Tensor, Tensor)> {
        let w = &self.layers[layer].moe;
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let logits = be.to_host_f32(&be.linear(x, &w.router)?)?;
        let routes = route(&logits, x.rows(), c.num_experts, c.experts_per_token, c.norm_topk_prob);
        let routed = be.moe_experts(x, &routes, &w.experts)?;
        let mut tm = Timings::default();
        let full = self.moe(w, x, &mut tm, false, layer)?;
        Ok((routes, routed, full))
    }

    /// Debug helper: one layer's routed experts with given routes.
    pub fn debug_experts(&self, layer: usize, x: &Tensor, routes: &[Route]) -> Result<Tensor> {
        self.backend.moe_experts(x, routes, &self.layers[layer].moe.experts)
    }

    /// Gated residual read: returns the mixed input and, for blocks that
    /// write back, the injection weights.
    /// `hc_inject` of `y` into `hs`, then `hc_read` with `w`: (new hs, x, iw).
    fn hc_inject_read(&self, w: &HyperWeights, hs: &Tensor, y: &Tensor, iw: &Tensor) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let c = &self.cfg;
        let p = crate::fused::HcParams {
            norm: &w.norm,
            down: &w.down,
            up: &w.up,
            inject: w.inject.as_ref(),
            streams: c.hc_count,
            dim: c.hidden_size,
            eps: c.rms_norm_eps,
        };
        self.backend.hc_inject_read(hs, y, iw, &p)
    }

    fn hc_read(&self, w: &HyperWeights, hs: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let c = &self.cfg;
        let p = crate::fused::HcParams {
            norm: &w.norm,
            down: &w.down,
            up: &w.up,
            inject: w.inject.as_ref(),
            streams: c.hc_count,
            dim: c.hidden_size,
            eps: c.rms_norm_eps,
        };
        self.backend.hc_read(hs, &p)
    }

    fn deltanet_params<'a>(&'a self, w: &'a DeltaNetWeights) -> crate::fused::DeltaNetParams<'a> {
        let c = &self.cfg;
        crate::fused::DeltaNetParams {
            in_qkv: &w.in_qkv,
            in_z: &w.in_z,
            in_b: &w.in_b,
            in_a: &w.in_a,
            conv: &w.conv,
            a_log: &w.a_log,
            dt_bias: &w.dt_bias,
            norm: &w.norm,
            out: &w.out,
            hk: c.lin_k_heads,
            hv: c.lin_v_heads,
            dk: c.lin_k_dim,
            dv: c.lin_v_dim,
            eps: c.rms_norm_eps,
        }
    }

    fn moe_params<'a>(&'a self, w: &'a MoeWeights) -> crate::fused::MoeParams<'a> {
        crate::fused::MoeParams {
            router: &w.router,
            experts: &w.experts,
            sh_gate: &w.sh_gate,
            sh_up: &w.sh_up,
            sh_down: &w.sh_down,
            sh_gate_w: &w.sh_gate_w,
            top_k: self.cfg.experts_per_token,
            normalize: self.cfg.norm_topk_prob,
        }
    }

    fn attn_params<'a>(&'a self, w: &'a AttnWeights) -> crate::fused::AttnParams<'a> {
        let c = &self.cfg;
        crate::fused::AttnParams {
            q: &w.q,
            k: &w.k,
            v: &w.v,
            idx_qk: &w.idx_qk,
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            idx_q_norm: &w.idx_q_norm,
            heads: c.num_heads,
            kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            rot_dim: c.rotary_dim,
            idx_heads: c.indexer_heads,
            idx_dim: c.indexer_head_dim,
            eps: c.rms_norm_eps,
            inv_freq: &self.inv_freq,
        }
    }

    /// Returns the output and (conv input, delta-rule qkv, g, beta) for
    /// `rollback` on backends without `deltanet_ckpt`.
    #[allow(clippy::type_complexity)]
    fn deltanet(&self, w: &DeltaNetWeights, x: &Tensor, conv_state: &Tensor, rec: &Tensor, li: usize) -> Result<(Tensor, (Tensor, Tensor, Tensor, Tensor))> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let qkv_in = be.linear(x, &w.in_qkv)?;
        self.dump(&format!("layer{li}.dn.qkv"), &qkv_in);
        let z = be.linear(x, &w.in_z)?;
        let b = be.linear(x, &w.in_b)?;
        let a = be.linear(x, &w.in_a)?;
        let (g, beta) = be.deltanet_gates(&a, &b, &w.a_log, &w.dt_bias)?;
        let qkv = be.conv1d_causal(&qkv_in, &w.conv, conv_state, 1, true)?;
        let o = be.delta_rule(&qkv, &g, &beta, rec, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim)?;
        let o = be.gated_rms_norm(&o, &z, &w.norm, c.lin_v_dim, c.rms_norm_eps)?;
        self.dump(&format!("layer{li}.dn.normed"), &o);
        Ok((be.linear(&o, &w.out)?, (qkv_in, qkv, g, beta)))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        w: &AttnWeights,
        x: &Tensor,
        positions: &[u32],
        p0: usize,
        kc: &Tensor,
        vc: &Tensor,
        idx_raw: &Tensor,
        idx_comp: &Tensor,
        li: usize,
    ) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let (q, gate, iq) = be.attn_project(x, &self.attn_params(w), positions, p0, kc, vc, idx_raw)?;
        let att = self.attn_core(w, &q, &gate, &iq, positions, p0, kc, vc, idx_raw, idx_comp)?;
        self.dump(&format!("layer{li}.attn.gated"), &att);
        be.linear(&att, &w.o)
    }

    /// Attention after the projections (the caches already hold this
    /// step's keys): indexer keys for finished groups, key selection, gated
    /// attention. Returns the input of the output projection.
    #[allow(clippy::too_many_arguments)]
    fn attn_core(&self, w: &AttnWeights, q: &Tensor, gate: &Tensor, iq: &Tensor, positions: &[u32], p0: usize, kc: &Tensor, vc: &Tensor, idx_raw: &Tensor, idx_comp: &Tensor) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let (h, hkv, hd, rot) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim);
        let n = positions.len();
        let eps = c.rms_norm_eps;
        let (q, gate, iq) = (q.clone(), gate.clone(), iq.clone());

        // Indexer: compressed keys for each finished group of `gs` tokens.
        let (hi, di, gs) = (c.indexer_heads, c.indexer_head_dim, c.indexer_group);
        let (before, after) = (p0 / gs, (p0 + n) / gs);
        if after > before {
            let ng = after - before;
            let raw = be.empty(DType::BF16, &[ng * gs, di])?;
            be.copy_rows(&raw, 0, idx_raw, before * gs, ng * gs)?;
            let m = be.mean_rows(&raw, gs)?;
            let m = be.rms_norm(&m, &w.idx_k_norm, di, eps, true)?;
            let starts: Vec<u32> = (before..after).map(|g| (g * gs) as u32).collect();
            let m = be.rope(&m, &starts, di, rot, &self.inv_freq)?;
            be.copy_rows(idx_comp, before, &m, 0, ng)?;
        }

        // Which keys each query sees. Up to `budget` tokens of finished groups,
        // every finished group is chosen, which is plain causal attention.
        let budget_groups = c.indexer_budget / gs;
        let complete = |t: usize| (t + 1) / gs;
        let max_complete = complete(p0 + n - 1);
        let scale = 1.0 / (hd as f32).sqrt();
        let att = if max_complete > budget_groups {
            let scores = be.index_scores(&iq, idx_comp, max_complete, hi, di)?;
            be.attention_indexed(&q, &gate, kc, vc, positions, &scores, budget_groups, h, hkv, hd, gs, scale)?
        } else {
            let queries: Vec<AttnQuery> = positions.iter().map(|&p| AttnQuery { pos: p as usize, keys: KeySelection::Causal }).collect();
            be.attention_gated(&q, &gate, kc, vc, &queries, h, hkv, hd, gs, scale)?
        };
        Ok(att)
    }

    fn moe(&self, w: &MoeWeights, x: &Tensor, tm: &mut Timings, timed: bool, li: usize) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let n = x.rows();
        // the shared expert's input projections first, next to the router
        // (all read only x; overlapped where the device can)
        let (sg, sh_g, sh_u) = if timed {
            (None, None, None)
        } else {
            (Some(be.linear_unary(x, &w.sh_gate_w, &[Unary::Sigmoid])?), Some(be.linear(x, &w.sh_gate)?), Some(be.linear(x, &w.sh_up)?))
        };
        let t = Instant::now();
        let logits = be.linear(x, &w.router)?;
        if timed {
            be.synchronize()?;
            tm.moe_router += t.elapsed().as_secs_f64();
        }
        // routing (host or device, see Backend::moe_routed) and the experts
        let t = Instant::now();
        if logits.rows() != n || logits.cols() != c.num_experts {
            return Err(Error::backend("router output has the wrong shape"));
        }
        let routed = be.moe_routed(x, &logits, &w.experts, c.experts_per_token, c.norm_topk_prob)?;
        self.dump(&format!("layer{li}.moe.routed"), &routed);
        if timed {
            tm.moe_experts += moe_clock(be, tm.gpu_clock, t)?;
        }
        let t = Instant::now();
        let sg = match sg {
            Some(v) => v,
            None => be.linear_unary(x, &w.sh_gate_w, &[Unary::Sigmoid])?,
        };
        let sh_g = match sh_g {
            Some(v) => v,
            None => be.linear(x, &w.sh_gate)?,
        };
        let sh_u = match sh_u {
            Some(v) => v,
            None => be.linear(x, &w.sh_up)?,
        };
        let sh = be.swiglu(&sh_g, &sh_u)?;
        let sh = be.linear(&sh, &w.sh_down)?;
        self.dump(&format!("layer{li}.moe.shared"), &sh);
        let sh = be.binary(&sh, &sg, Binary::Mul, Broadcast::RowScalar)?;
        let y = be.binary(&routed, &sh, Binary::Add, Broadcast::Same)?;
        if timed {
            tm.moe_shared += moe_clock(be, tm.gpu_clock, t)?;
        }
        Ok(y)
    }

    /// Returns the n-gram addition and the convolution's input (for `rollback`).
    fn ple_forward(&self, w: &PleWeights, hs: &Tensor, conv_state: &Tensor, history: &[u32], ids: &[u32]) -> Result<(Tensor, Tensor)> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let eps = c.rms_norm_eps;
        let rows = w.table.row_ids(history, ids);
        let emb = w.table.gather(&rows)?;
        let emb = be.upload(HostData::Bf16(&emb), &[ids.len(), c.ple_embed_dim])?;
        let kn = be.rms_norm(&be.linear(&emb, &w.key)?, &w.norm_key, c.hidden_size, eps, true)?;
        let val = be.linear(&emb, &w.value)?;
        let qn = be.rms_norm(hs, &w.norm_query, c.hidden_size, eps, true)?;
        let gv = be.ple_gate(&kn, &qn, &val, c.hc_count)?;
        let gvn = be.rms_norm(&gv, &w.norm_conv, c.hidden_size, eps, true)?;
        let conv = be.conv1d_causal(&gvn, &w.conv, conv_state, c.ngram_size, true)?;
        Ok((be.binary(&gv, &conv, Binary::Add, Broadcast::Same)?, gvn))
    }
}

fn load_mtp(l: &Loader, layers: usize, head: Option<(LinearWeight, Vec<u32>)>) -> Result<MtpWeights> {
    let d = l.cfg.hidden_size;
    let mut mtp_layers = Vec::new();
    for i in 0..layers {
        let p = format!("mtp.layers.{i}");
        mtp_layers.push((
            l.hyper(&format!("{p}.attn_hyper_connection"), true)?,
            l.attention(&format!("{p}.self_attn"))?,
            l.hyper(&format!("{p}.mlp_hyper_connection"), true)?,
            l.moe(&format!("{p}.mlp"), false)?,
        ));
    }
    Ok(MtpWeights {
        fc_embedding: l.linear("mtp.fc_embedding", d, d)?,
        fc_hidden: l.linear("mtp.fc_hidden", d, d)?,
        pre_fc_norm_embedding: l.norm_unit("mtp.pre_fc_norm_embedding", d)?,
        pre_fc_norm_hidden: l.norm_unit("mtp.pre_fc_norm_hidden", l.cfg.hc_hidden())?,
        mixer: l.hyper("mtp.hyper_connection_mixer", false)?,
        layers: mtp_layers,
        head,
    })
}

/// Expand an MLX affine matrix `[rows, cols]` to bf16 bits on the host
/// (several threads; used for the embedding table).
fn dequant_affine_rows(w: &TensorView, scales: &TensorView, biases: &TensorView, rows: usize, cols: usize) -> Result<Vec<u16>> {
    if w.dtype != StDtype::U32 || w.shape.len() != 2 || w.shape[0] != rows || cols == 0 || (w.shape[1] * 32) % cols != 0 {
        return Err(Error::model(format!("{}: unexpected packed shape {:?}", w.name, w.shape)));
    }
    let bits = w.shape[1] * 32 / cols;
    if !(2..=8).contains(&bits) || scales.shape != biases.shape || scales.shape.len() != 2 || scales.shape[0] != rows || scales.shape[1] == 0 || cols % scales.shape[1] != 0 {
        return Err(Error::model(format!("{}: unexpected scales/biases", w.name)));
    }
    if scales.dtype != StDtype::BF16 || biases.dtype != StDtype::BF16 {
        return Err(Error::model(format!("{}: scales/biases are not bf16", w.name)));
    }
    let groups = scales.shape[1];
    let group = cols / groups;
    let row_bytes = cols * bits / 8;
    let (wb, sb, bb) = (w.bytes(), scales.bytes(), biases.bytes());
    let mut out = vec![0u16; rows * cols];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 64);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * cols).enumerate() {
            s.spawn(move || {
                for (ri, orow) in chunk.chunks_mut(cols).enumerate() {
                    let r = ci * per + ri;
                    let packed = &wb[r * row_bytes..(r + 1) * row_bytes];
                    for (c, o) in orow.iter_mut().enumerate() {
                        let g = r * groups + c / group;
                        let sv = crate::numerics::bf16_to_f32(u16::from_le_bytes([sb[2 * g], sb[2 * g + 1]]));
                        let bv = crate::numerics::bf16_to_f32(u16::from_le_bytes([bb[2 * g], bb[2 * g + 1]]));
                        *o = crate::numerics::f32_to_bf16_bits(affine_value(packed, c, bits, sv, bv));
                    }
                }
            });
        }
    });
    Ok(out)
}

/// MoE routing on the host (moved to `fused`; kept here for existing callers).
pub use crate::fused::route;

#[cfg(test)]
mod quant_tests {
    use super::*;
    use crate::backend::LinearWeight;
    use crate::numerics::{bf16_to_f32, f32_to_bf16_bits};

    #[test]
    fn quantize_int_round_trips_within_half_a_step() {
        let (m, k) = (5usize, 256usize);
        let vals: Vec<f32> = (0..m * k).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 300.0 * if i % 64 == 0 { 9.0 } else { 1.0 }).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect();
        for (bits, group) in [(8u32, 128usize), (4, 32)] {
            let (q, sc) = quantize_int(&bytes, m, k, bits, group);
            assert_eq!(q.len(), m * k * bits as usize / 8);
            assert_eq!(sc.len(), m * k / group);
            for r in 0..m {
                for g in 0..k / group {
                    let s = sc[r * (k / group) + g];
                    // x²-weighted squared error, and the same with plain rounding (scale amax / qmax)
                    let ws: Vec<f32> = (g * group..(g + 1) * group).map(|c| bf16_to_f32(f32_to_bf16_bits(vals[r * k + c]))).collect();
                    let qmax = if bits == 8 { 127.0f32 } else { 7.0 };
                    let plain = ws.iter().map(|w| w.abs()).fold(0f32, f32::max) / qmax;
                    let (mut err, mut err_plain) = (0f64, 0f64);
                    for (j, &w) in ws.iter().enumerate() {
                        let qv = LinearWeight::quant_value(&q, bits, k, r, g * group + j);
                        if bits == 8 {
                            assert!(qv.abs() <= 127, "q {qv} out of range");
                            assert!((qv as f32 * s - w).abs() <= s * 0.5 + 1e-6, "bits 8 r {r}: {} vs {w}", qv as f32 * s);
                        } else {
                            assert!((-8..=7).contains(&qv), "q {qv} out of range");
                        }
                        let wt = (w as f64) * (w as f64);
                        err += wt * ((qv as f32 * s - w) as f64).powi(2);
                        err_plain += wt * ((((w / plain).round().clamp(-qmax, qmax)) * plain - w) as f64).powi(2);
                    }
                    assert!(err <= err_plain * (1.0 + 1e-6) + 1e-12, "bits {bits} r {r} g {g}: error {err} > plain rounding's {err_plain}");
                }
            }
        }
    }
}

/// `Loader::linear_exact` on MLX packed weights and on plain ones.
#[cfg(test)]
mod linear_exact_tests {
    use super::*;
    use crate::numerics::f32_to_bf16_bits;
    use std::sync::Arc;

    /// Keeps uploaded bytes on the host; nothing else is needed to load.
    struct HostBytes;

    #[allow(unused_variables)]
    impl Backend for HostBytes {
        fn name(&self) -> &'static str {
            "host-bytes"
        }
        fn info(&self) -> BackendInfo {
            BackendInfo { name: "host-bytes".into(), device: "test".into(), memory_total: None, memory_free: None }
        }
        fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
            let (dtype, bytes): (DType, Vec<u8>) = match data {
                HostData::U8(b) => (DType::U8, b.to_vec()),
                HostData::Bf16(v) => (DType::BF16, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
                HostData::F32(v) => (DType::F32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
                #[allow(unreachable_patterns)]
                _ => unimplemented!(),
            };
            Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(bytes)))
        }
        fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> { unimplemented!() }
        fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> { unimplemented!() }
        fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> { unimplemented!() }
        fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> { unimplemented!() }
        fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> { unimplemented!() }
        fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> { unimplemented!() }
        fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> { unimplemented!() }
        fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> { unimplemented!() }
        fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> { unimplemented!() }
        fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> { unimplemented!() }
        fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> { unimplemented!() }
        fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> { unimplemented!() }
        fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> { unimplemented!() }
        fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> { unimplemented!() }
        fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> { unimplemented!() }
        fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> { unimplemented!() }
        fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> { unimplemented!() }
        fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> { unimplemented!() }
        fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> { unimplemented!() }
        fn attention(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            queries: &[AttnQuery],
            heads: usize,
            kv_heads: usize,
            head_dim: usize,
            group_size: usize,
            scale: f32,
        ) -> Result<Tensor> { unimplemented!() }
        fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> { unimplemented!() }
        fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> { unimplemented!() }
        fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> { unimplemented!() }
    }

    /// A safetensors file from (name, dtype, shape, bytes).
    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let (mut header, mut data) = (Vec::new(), Vec::new());
        for (name, dtype, shape, bytes) in tensors {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push(format!("\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", dims.join(","), data.len(), data.len() + bytes.len()));
            data.extend_from_slice(bytes);
        }
        let mut h = format!("{{{}}}", header.join(",")).into_bytes();
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(data);
        std::fs::write(path, f).unwrap();
    }

    fn bf16s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes()).collect()
    }

    #[test]
    fn linear_exact_uses_mlx_packed_weights_and_keeps_plain_ones() {
        // 2 outputs, 64 inputs. The gate is stored as MLX packs it: 8-bit
        // values in U32 words ([2, 64·8/32]), groups of 32 with a bf16 scale
        // and bias each. The router is a plain bf16 matrix.
        let (out, inp, group) = (2usize, 64usize, 32usize);
        // a new folder only this user can open; refuse one that exists
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("squatchserve-linear-exact-{}-{nonce:x}", std::process::id()));
        let mut b = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(&dir).expect("a new temporary folder");
        let packed: Vec<u8> = (0..out * inp).map(|i| (i * 37 % 251) as u8).collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.layers.0.mlp.shared_expert_gate.weight", "U32", vec![out, inp * 8 / 32], packed.clone()),
                ("model.layers.0.mlp.shared_expert_gate.scales", "BF16", vec![out, inp / group], bf16s(&[0.5, 0.25, 0.125, 1.0])),
                ("model.layers.0.mlp.shared_expert_gate.biases", "BF16", vec![out, inp / group], bf16s(&[-1.0, 0.0, 2.0, -0.5])),
                ("model.layers.0.mlp.gate.weight", "BF16", vec![out, inp], bf16s(&vec![0.75; out * inp])),
            ],
        );
        let ck = Checkpoint::open_dir(&dir).unwrap();
        let cfg = Qwen4Config::from_json(include_str!("../testdata/qwen4-config.json")).unwrap();
        let be = HostBytes;
        let mut l = Loader::exact(&ck, &be, &cfg, &dir);
        l.mlx = true;
        // names are given in Qwen's layout; the MLX loader maps them
        let gate = l.linear_exact("model.language_model.layers.0.mlp.shared_expert_gate", out, inp);
        let router = l.linear_exact("model.language_model.layers.0.mlp.gate", out, inp);
        // a wrong size is still refused (a wrong output count; a different
        // input count can read as another bit width, which `affine` derives
        // from the shapes, as for every MLX linear)
        let wrong = l.linear_exact("model.language_model.layers.0.mlp.shared_expert_gate", out + 1, inp);
        std::fs::remove_dir_all(&dir).ok();
        let bytes = |t: &Tensor| t.buf.downcast_ref::<Vec<u8>>().unwrap().clone();
        match gate.expect("the packed gate loads") {
            LinearWeight::Affine { w, scales, biases, bits, group: g, out: o, inp: i } => {
                assert_eq!((bits, g, o, i), (8, group, out, inp));
                assert_eq!(w.shape, vec![out, inp]); // 8 bits: one byte per weight
                assert_eq!(bytes(&w), packed);
                assert_eq!(scales.shape, vec![out, inp / group]);
                assert_eq!(biases.shape, vec![out, inp / group]);
            }
            other => panic!("expected the MLX affine weight, got {other:?}"),
        }
        match router.expect("the plain router loads") {
            LinearWeight::Bf16(t) => assert_eq!(t.shape, vec![out, inp]),
            other => panic!("expected a plain bf16 weight, got {other:?}"),
        }
        assert!(wrong.is_err(), "a packed weight of the wrong size must be refused");
    }

    /// (Here only to reuse HostBytes.) A backend that doesn't claim NVFP4 experts (the default) refuses
    /// them in `prepare_experts`, and still prepares other experts.
    #[test]
    fn nvfp4_experts_refused_without_the_capability() {
        let be = HostBytes;
        assert!(!be.supports_nvfp4_experts());
        let fp4 = || LinearWeight::Nvfp4 {
            w: be.upload(HostData::U8(&[0u8; 32]), &[2, 16]).unwrap(),
            scale: be.upload(HostData::U8(&[0x38u8; 4]), &[2, 2]).unwrap(),
            global: 1.0,
        };
        let bf = || LinearWeight::Bf16(be.upload(HostData::Bf16(&[0u16; 64]), &[2, 32]).unwrap());
        let err = be.prepare_experts(vec![Expert { gate: fp4(), up: fp4(), down: fp4() }]).err().expect("NVFP4 experts must be refused");
        assert!(err.message.contains("doesn't support NVFP4 experts"), "{}", err.message);
        // one NVFP4 weight is enough to refuse
        assert!(be.prepare_experts(vec![Expert { gate: bf(), up: bf(), down: fp4() }]).is_err());
        assert!(be.prepare_experts(vec![Expert { gate: bf(), up: bf(), down: bf() }]).is_ok());
    }
}
