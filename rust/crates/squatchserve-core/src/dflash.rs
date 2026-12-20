//! The DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2) and its
//! draft-and-verify decoder.
//!
//! Written for this engine from the DFlash paper (arXiv 2602.06036), the
//! model card and config, the published DFlash2 write-ups, and the maths
//! of the published reference implementation (read for the equations
//! only; see docs/dflash2.md for the list of points taken from it).
//!
//! The drafter is a small 5-layer model that sits next to the target:
//!
//! - **Context.** In the target's normal forward pass (no second pass) the
//!   2048-wide vectors of target layers 19, 23, 27, 31 and 35 are kept
//!   (`model::Taps`). For each token they are put side by side (10240),
//!   projected by `fc` to 2048 and RMS-normed (`hidden_norm`). Every
//!   drafter layer turns that into its own keys and values (its k/v
//!   projections, per-head k norm, rotary at the token's position); these
//!   are kept in the drafter's cache, one row per kept token.
//! - **Block.** A round drafts from a block of B slots: the last kept token
//!   (the anchor, not yet in the context) and B-1 mask tokens, embedded with
//!   the target's table, at positions m .. m+B-1. Each drafter layer:
//!   `x = norm(h)`, a two-tap grouped convolution over the block on x, the
//!   attention (queries from the block; keys/values: the context then the
//!   block, causal, sliding window 2048), the same convolution on the
//!   attention output, residual; then the same around a SwiGLU MLP. The
//!   convolution kernels are a fixed part plus a per-row correction
//!   predicted from x (`Backend::block_conv2`).
//! - **Choosing tokens.** The last layer's output is normed; the target's
//!   output head gives each draft slot's scores U. A candidate selector
//!   takes each slot's 16 best tokens and adds a pair term
//!   `<A[prev] ⊙ P h, B[cand]>` (two codebooks, one projection), then walks
//!   left to right from the anchor taking the best pair score (greedy), or
//!   drawing from softmax(score / temperature) (sampled).
//! - **Checking.** The target runs `[anchor, d1 .. d(B-1)]` in one pass
//!   (`Model::forward_verify`), keeps the drafts up to the first one it
//!   disagrees with, adds its own next token, and rolls the rest back
//!   (`Model::rollback`). Its taps for the kept rows join the context. So
//!   greedy output is the plain greedy output token for token, and sampled
//!   output (speculative sampling, `speculative::check`) has exactly the
//!   plain sampling distribution, whatever the drafter proposes.
//!
//! A block of B < 8 is the first B slots of the trained block of 8: the
//! attention and the convolutions only look back, so the first slots don't
//! depend on the later ones.

use crate::backend::{AttnQuery, Backend, DType, HostData, KeySelection, LinearWeight, MappedWeight, Tensor};
use crate::error::{Error, Result};
use crate::json::{self, Value};
use crate::model::{Model, SeqState, TapKind, Taps, VerifyCkpt};
use crate::numerics::{bf16_to_f32, f32_to_bf16_bits};
use crate::safetensors::{Checkpoint, StDtype, TensorView};
use crate::sampling::{argmax, Dist, Sampler};
use crate::spec::{Drafting, SpecStats, MAX_DRAFTS};
use crate::speculative;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

// ------------------------------------------------------------------ profile

/// SQUATCHSERVE_DFLASH2_PROFILE=1: time the parts of each drafting pass
/// (synchronized; slows the pass a little). Microseconds summed per part:
/// context, layers, head (output head + selector projection), copy to the
/// host, top-k, and passes counted.
pub static PROFILE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SQUATCHSERVE_DFLASH2_PROFILE").is_ok_and(|v| v == "1"))
}

fn prof(be: &dyn Backend, part: usize, t: &mut Instant) {
    if profiling() {
        be.synchronize().ok(); // profiling only (SQUATCHSERVE_DFLASH2_PROFILE)
        PROFILE[part].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        *t = Instant::now();
    }
}

/// The profile so far, and reset it: (context, layers, head, copy, top-k) ms per pass, passes.
pub fn take_profile() -> ([f64; 5], u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = PROFILE[5].swap(0, Relaxed);
    let mut v = [0.0; 5];
    for (i, x) in v.iter_mut().enumerate() {
        *x = PROFILE[i].swap(0, Relaxed) as f64 / 1000.0 / n.max(1) as f64;
    }
    (v, n)
}

// ------------------------------------------------------------------ config

/// The drafter's settings (its config.json). Anything this code doesn't
/// implement is refused at load, so a different drafter can't be run with
/// the wrong maths.
#[derive(Clone, Debug)]
pub struct DFlashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub rope_theta: f64,
    /// Per layer: the sliding window (keys with `q_pos - k_pos < w`), or
    /// None for full attention.
    pub windows: Vec<Option<usize>>,
    /// Trained block size (anchor + drafts).
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub mask_id: u32,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub vocab: usize,
}

/// `v[k]`, None when missing or null.
fn get<'v>(v: &'v Value, k: &str) -> Option<&'v Value> {
    v.get(k).filter(|x| !matches!(x, Value::Null))
}

impl DFlashConfig {
    pub fn from_json(text: &str) -> Result<DFlashConfig> {
        let root = json::parse(text).map_err(|e| Error::model(format!("drafter config.json: {e}")))?;
        let bad = |m: String| Error::model(format!("drafter config.json: {m}"));
        let num = |v: &Value, k: &str| -> Result<usize> {
            get(v, k).and_then(Value::as_i64).filter(|&n| n > 0).map(|n| n as usize).ok_or_else(|| bad(format!("{k} is missing or not a positive integer")))
        };
        let flt = |v: &Value, k: &str| -> Result<f64> { get(v, k).and_then(Value::as_f64).ok_or_else(|| bad(format!("{k} is missing"))) };
        let s = |v: &Value, k: &str| get(v, k).and_then(Value::as_str).map(str::to_string);
        let flag = |v: &Value, k: &str| get(v, k).and_then(Value::as_bool);
        let d = get(&root, "dflash_config").ok_or_else(|| bad("no dflash_config".into()))?;

        let arch = get(&root, "architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("");
        if arch != "DFlash2DraftModel" {
            return Err(bad(format!("architecture {arch:?} is not DFlash2DraftModel")));
        }
        // what this code computes; anything else is refused
        let expect = |ok: bool, what: &str| if ok { Ok(()) } else { Err(bad(format!("{what} is not supported"))) };
        expect(s(&root, "hidden_act").as_deref() == Some("silu"), "hidden_act other than silu")?;
        expect(flag(&root, "is_causal") == Some(true), "a non-causal drafter")?;
        expect(flag(&root, "has_embed_tokens") != Some(true), "a drafter with its own embeddings")?;
        expect(flag(&root, "use_gemma_norm") != Some(true), "gemma-style norms")?;
        expect(flag(&root, "attention_bias") != Some(true), "attention biases")?;
        expect(flag(&root, "attention_sink_bias") != Some(true) && flag(d, "attention_sink_bias") != Some(true), "attention sinks")?;
        expect(get(d, "attention_value_scale").is_none(), "attention_value_scale")?;
        expect(get(d, "projector_type").is_none(), "projector_type")?;
        expect(get(d, "final_logit_softcapping").is_none(), "final_logit_softcapping")?;
        expect(s(d, "attention_mode").as_deref().unwrap_or("gqa") == "gqa", "attention_mode other than gqa")?;
        expect(get(&root, "partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0) == 1.0, "partial rotary")?;
        expect(flag(&root, "is_neox_style").unwrap_or(true) && flag(&root, "rope_is_neox_style").unwrap_or(true), "non-neox rotary")?;
        if let Some(rs) = get(&root, "rope_scaling") {
            expect(s(rs, "rope_type").as_deref().unwrap_or("default") == "default", "rope scaling")?;
            expect(flag(rs, "use_fope") != Some(true), "fope")?;
        }
        if let Some(rs) = get(&root, "rope_parameters") {
            expect(s(rs, "rope_type").as_deref().unwrap_or("default") == "default", "rope scaling")?;
            expect(flag(rs, "use_fope") != Some(true), "fope")?;
        }
        expect(num(d, "conv_kernel_size")? == 2, "a convolution of other than 2 taps")?;

        let layers = num(&root, "num_hidden_layers")?;
        if layers > 256 {
            return Err(bad(format!("{layers} layers")));
        }
        let types: Vec<String> = match get(&root, "layer_types").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
            None => vec!["full_attention".into(); layers],
        };
        if types.len() != layers {
            return Err(bad(format!("{} layer_types for {layers} layers", types.len())));
        }
        let sliding = flag(&root, "use_sliding_window").unwrap_or(true);
        let window = get(&root, "sliding_window").and_then(Value::as_i64).filter(|&w| w > 0).map(|w| w as usize);
        let mut windows = Vec::with_capacity(layers);
        for t in &types {
            windows.push(match t.as_str() {
                "full_attention" => None,
                "sliding_attention" if sliding => Some(window.ok_or_else(|| bad("a sliding layer without sliding_window".into()))?),
                "sliding_attention" => None,
                other => return Err(bad(format!("layer type {other:?}"))),
            });
        }
        let target_layers: Vec<usize> = get(d, "target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("no target_layer_ids".into()))?
            .iter()
            .map(|v| v.as_i64().filter(|&n| n >= 0).map(|n| n as usize).ok_or_else(|| bad("a bad target layer id".into())))
            .collect::<Result<_>>()?;
        if target_layers.is_empty() || target_layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err(bad("target_layer_ids must be increasing".into()));
        }
        let cfg = DFlashConfig {
            hidden: num(&root, "hidden_size")?,
            layers,
            heads: num(&root, "num_attention_heads")?,
            kv_heads: num(&root, "num_key_value_heads")?,
            head_dim: num(&root, "head_dim")?,
            intermediate: num(&root, "intermediate_size")?,
            eps: flt(&root, "rms_norm_eps")? as f32,
            rope_theta: flt(&root, "rope_theta")?,
            windows,
            block_size: num(d, "block_size")?,
            target_layers,
            mask_id: u32::try_from(num(d, "mask_token_id")?).map_err(|_| bad("mask_token_id is too large".into()))?,
            conv_group: num(d, "conv_group_size")?,
            selector_rank: num(d, "selector_rank")?,
            selector_top_k: num(d, "selector_top_k")?,
            output_multiplier: get(d, "output_multiplier").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            vocab: num(&root, "vocab_size")?,
        };
        if cfg.heads % cfg.kv_heads != 0 || cfg.head_dim % 2 != 0 || cfg.hidden % cfg.conv_group != 0 {
            return Err(bad("head or group sizes don't divide".into()));
        }
        if cfg.layers > 256 || cfg.heads > 1024 || cfg.head_dim > 1024 || cfg.intermediate > 1 << 20 || cfg.hidden > 1 << 16 || cfg.vocab > 1 << 24 {
            return Err(bad("sizes out of range".into()));
        }
        if cfg.selector_top_k > cfg.vocab.min(1024) || cfg.selector_rank > 4096 {
            return Err(bad(format!("selector_top_k {} / selector_rank {} out of range", cfg.selector_top_k, cfg.selector_rank)));
        }
        if !(2..=MAX_DRAFTS + 1).contains(&cfg.block_size) {
            return Err(bad(format!("block_size {} (this engine checks at most {} tokens a step)", cfg.block_size, MAX_DRAFTS + 1)));
        }
        Ok(cfg)
    }

    fn groups(&self) -> usize {
        self.hidden / self.conv_group
    }
}

// ------------------------------------------------------------------ weights

struct DLayer {
    in_norm: Tensor,
    post_norm: Tensor,
    q: LinearWeight,
    k: LinearWeight,
    v: LinearWeight,
    o: LinearWeight,
    q_norm: Tensor,
    k_norm: Tensor,
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
    /// fixed kernels `[2 taps, C]` before and after the attention, and the
    /// correction projection `[2·2·G, C]` (pre taps, then post taps)
    attn_pre: Tensor,
    attn_post: Tensor,
    attn_kp: LinearWeight,
    mlp_pre: Tensor,
    mlp_post: Tensor,
    mlp_kp: LinearWeight,
}

/// A loaded DFlash2 drafter, for one target model.
pub struct DFlash2 {
    pub cfg: DFlashConfig,
    pub dir: PathBuf,
    /// Which target tensor stands for a target layer (see `TapKind`).
    pub tap: TapKind,
    layers: Vec<DLayer>,
    fc: LinearWeight,
    hidden_norm: Tensor,
    norm: Tensor,
    hidden_proj: LinearWeight,
    /// The selector's codebooks `[V, R]` bf16, read on the host (a few rows
    /// per draft).
    pred: TensorView,
    succ: TensorView,
    inv_freq: Vec<f32>,
    /// A smaller output head for the drafts (the first `n` token ids and
    /// the last 384, where the special tokens are) and the token id of each
    /// of its rows; None: the target's whole head.
    head: Option<(LinearWeight, Vec<u32>)>,
    /// Greedy steps check drafts only while the drafter's confidence that
    /// all of them are right stays at or above this (0: always all).
    pub cutoff: f32,
    _ck: Checkpoint,
}

/// Default size of the drafter's own output head (SQUATCHSERVE_DFLASH2_VOCAB;
/// 0 = the target's whole head) and default confidence cutoff
/// (SQUATCHSERVE_DFLASH2_CUTOFF): measured on Sparky (docs/dflash2.md,
/// "Speed-up").  The confidence is taken over the head's own tokens.
pub const DEFAULT_HEAD_VOCAB: usize = 65536;
pub const DEFAULT_CUTOFF: f32 = 0.1;

pub(crate) fn env_usize(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name).ok().filter(|v| !v.trim().is_empty()) {
        None => Ok(default),
        Some(v) => v.trim().parse().map_err(|_| Error::invalid(format!("{name} must be a whole number, not {v:?}"))),
    }
}

/// The first `n` rows of the output head plus its last 384 (the special
/// tokens), as a head of its own; None if that isn't smaller or the head's
/// format can't be cut (then the whole head is used).
pub(crate) fn sub_head(be: &dyn Backend, lm: &LinearWeight, vocab: usize, n: usize) -> Result<Option<(LinearWeight, Vec<u32>)>> {
    let tail = 384usize;
    if n.saturating_add(tail) >= vocab || vocab % 128 != 0 {
        return Ok(None);
    }
    let n = n.next_multiple_of(128).min(vocab - tail);
    if n + tail >= vocab {
        return Ok(None);
    }
    let map: Vec<u32> = (0..n as u32).chain((vocab - tail) as u32..vocab as u32).collect();
    // rows 0..a, then b rows from row `from`
    let cut = |t: &Tensor, a: usize, from: usize, b: usize| -> Result<Tensor> {
        let o = be.zeros(t.dtype, &[a + b, t.cols()])?;
        be.copy_rows(&o, 0, t, 0, a)?;
        be.copy_rows(&o, a, t, from, b)?;
        Ok(o)
    };
    let w = match lm {
        LinearWeight::Bf16(w) if w.rows() == vocab => LinearWeight::Bf16(cut(w, n, vocab - tail, tail)?),
        LinearWeight::Fp8Block { w, scale, block }
            if w.rows() == vocab && n % block[0] == 0 && tail % block[0] == 0 && vocab % block[0] == 0 && scale.rows() == vocab / block[0] =>
        {
            let b0 = block[0];
            LinearWeight::Fp8Block { w: cut(w, n, vocab - tail, tail)?, scale: cut(scale, n / b0, (vocab - tail) / b0, tail / b0)?, block: *block }
        }
        // NVFP4: one packed row and one row of E4M3 scales per output, one global scale
        LinearWeight::Nvfp4 { w, scale, global } if w.rows() == vocab && scale.rows() == vocab => {
            LinearWeight::Nvfp4 { w: cut(w, n, vocab - tail, tail)?, scale: cut(scale, n, vocab - tail, tail)?, global: *global }
        }
        // int8 with one scale per `group` columns of a row: rows cut with their scale rows
        LinearWeight::Quant { w, scale, bits, group, cols } if w.rows() == vocab && scale.rows() == vocab => {
            LinearWeight::Quant { w: cut(w, n, vocab - tail, tail)?, scale: cut(scale, n, vocab - tail, tail)?, bits: *bits, group: *group, cols: *cols }
        }
        // GGUF rows are independent byte rows: cut like any other rows
        LinearWeight::Gguf { w, ty, out, inp } if *out == vocab && w.rows() == vocab => {
            LinearWeight::Gguf { w: cut(w, n, vocab - tail, tail)?, ty: *ty, out: n + tail, inp: *inp }
        }
        // MLX affine (the Studio's 4-bit files): one packed row, one row of
        // scales and one of biases per output, so rows cut as they are
        LinearWeight::Affine { w, scales, biases, bits, group, out, inp }
            if *out == vocab && w.rows() == vocab && scales.rows() == vocab && biases.rows() == vocab =>
        {
            LinearWeight::Affine {
                w: cut(w, n, vocab - tail, tail)?,
                scales: cut(scales, n, vocab - tail, tail)?,
                biases: cut(biases, n, vocab - tail, tail)?,
                bits: *bits,
                group: *group,
                out: n + tail,
                inp: *inp,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some((w, map)))
}

/// SQUATCHSERVE_DFLASH2_TAP: "mix" (default) or "mean" (see `TapKind`).
pub fn tap_from_env() -> std::result::Result<TapKind, String> {
    match std::env::var("SQUATCHSERVE_DFLASH2_TAP").ok().as_deref().map(str::trim) {
        None | Some("") | Some("mix") => Ok(TapKind::NextMix),
        Some("mean") => Ok(TapKind::StreamMean),
        Some(v) => Err(format!("SQUATCHSERVE_DFLASH2_TAP must be mix or mean, not {v:?}")),
    }
}

impl DFlash2 {
    /// Load the drafter in `dir` for `model` (checks that they fit).
    pub fn load(dir: &Path, model: &Model, tap: TapKind) -> Result<DFlash2> {
        // settings first, so a mistyped one fails before any weights load
        let head_n = env_usize("SQUATCHSERVE_DFLASH2_VOCAB", DEFAULT_HEAD_VOCAB)?;
        let cutoff = match std::env::var("SQUATCHSERVE_DFLASH2_CUTOFF").ok().filter(|v| !v.trim().is_empty()) {
            None => DEFAULT_CUTOFF,
            Some(v) => v.trim().parse::<f32>().ok().filter(|c| (0.0..=1.0).contains(c)).ok_or_else(|| Error::invalid(format!("SQUATCHSERVE_DFLASH2_CUTOFF must be 0-1, not {v:?}")))?,
        };
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error::io(format!("can't read {}/config.json: {e}", dir.display())))?;
        let cfg = DFlashConfig::from_json(&text)?;
        let t = &model.cfg;
        if cfg.hidden != t.hidden_size || cfg.vocab != t.vocab_size {
            return Err(Error::model(format!(
                "the drafter is for hidden size {} and {} tokens; this model has {} and {}",
                cfg.hidden, cfg.vocab, t.hidden_size, t.vocab_size
            )));
        }
        if let Some(&l) = cfg.target_layers.iter().find(|&&l| l >= t.num_layers) {
            return Err(Error::model(format!("the drafter reads target layer {l}; this model has {} layers", t.num_layers)));
        }
        if cfg.mask_id as usize >= t.vocab_size {
            return Err(Error::model("the drafter's mask token is outside the vocabulary"));
        }
        let ck = Checkpoint::open_dir(dir)?;
        let be = model.backend.as_ref();
        let (c, hd, g) = (cfg.hidden, cfg.head_dim, cfg.groups());
        let get = |n: &str, shape: &[usize]| ck.get_checked(n, StDtype::BF16, shape);
        let tensor = |n: &str, shape: &[usize]| -> Result<Tensor> { be.load_weight(&MappedWeight { view: get(n, shape)? }, DType::BF16) };
        let lin = |n: &str, out: usize, inp: usize| -> Result<LinearWeight> { Ok(LinearWeight::Bf16(tensor(&format!("{n}.weight"), &[out, inp])?)) };
        let kernels = |n: &str| -> Result<(Tensor, Tensor)> {
            let v = get(n, &[2, 2, c])?;
            let up = |i: usize| -> Result<Tensor> { be.load_weight(&MappedWeight { view: v.index0(i)? }, DType::BF16) };
            Ok((up(0)?, up(1)?))
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("layers.{i}");
            let (attn_pre, attn_post) = kernels(&format!("{p}.attention_conv.base_kernel"))?;
            let (mlp_pre, mlp_post) = kernels(&format!("{p}.mlp_conv.base_kernel"))?;
            layers.push(DLayer {
                in_norm: tensor(&format!("{p}.input_layernorm.weight"), &[c])?,
                post_norm: tensor(&format!("{p}.post_attention_layernorm.weight"), &[c])?,
                q: lin(&format!("{p}.self_attn.q_proj"), cfg.heads * hd, c)?,
                k: lin(&format!("{p}.self_attn.k_proj"), cfg.kv_heads * hd, c)?,
                v: lin(&format!("{p}.self_attn.v_proj"), cfg.kv_heads * hd, c)?,
                o: lin(&format!("{p}.self_attn.o_proj"), c, cfg.heads * hd)?,
                q_norm: tensor(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
                k_norm: tensor(&format!("{p}.self_attn.k_norm.weight"), &[hd])?,
                gate: lin(&format!("{p}.mlp.gate_proj"), cfg.intermediate, c)?,
                up: lin(&format!("{p}.mlp.up_proj"), cfg.intermediate, c)?,
                down: lin(&format!("{p}.mlp.down_proj"), c, cfg.intermediate)?,
                attn_pre,
                attn_post,
                attn_kp: lin(&format!("{p}.attention_conv.kernel_projection"), 4 * g, c)?,
                mlp_pre,
                mlp_post,
                mlp_kp: lin(&format!("{p}.mlp_conv.kernel_projection"), 4 * g, c)?,
            });
        }
        let r = cfg.selector_rank;
        let fc = lin("fc", c, c * cfg.target_layers.len())?;
        let hidden_norm = tensor("hidden_norm.weight", &[c])?;
        let norm = tensor("norm.weight", &[c])?;
        let hidden_proj = lin("candidate_selector.hidden_projection", r, c)?;
        let pred = get("candidate_selector.predecessor_codebook", &[cfg.vocab, r])?;
        let succ = get("candidate_selector.successor_codebook", &[cfg.vocab, r])?;
        let theta = cfg.rope_theta as f32;
        let inv_freq = (0..hd / 2).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / hd as f32)).collect();
        let head = match head_n {
            0 => None,
            n => match sub_head(be, model.draft_output_head(), cfg.vocab, n) {
                Ok(Some(h)) => Some(h),
                Ok(None) => {
                    if n.saturating_add(384) < cfg.vocab {
                        eprintln!("squatchserve: the DFlash2 drafter uses the whole output head (this head's format can't be cut)");
                    }
                    None
                }
                Err(e) => {
                    eprintln!("squatchserve: the DFlash2 drafter uses the whole output head ({})", e.message);
                    None
                }
            },
        };
        Ok(DFlash2 { cfg, dir: dir.to_path_buf(), tap, layers, fc, hidden_norm, norm, hidden_proj, pred, succ, inv_freq, head, cutoff, _ck: ck })
    }

    /// Use a head of the first `n` token ids (+ the special tokens) for the
    /// drafts; 0 = the target's whole head.
    pub fn set_head_vocab(&mut self, model: &Model, n: usize) -> Result<()> {
        self.head = match n {
            0 => None,
            n => sub_head(model.backend.as_ref(), model.draft_output_head(), self.cfg.vocab, n)?,
        };
        Ok(())
    }

    /// Tokens the drafts can come from (the head's rows).
    pub fn head_vocab(&self) -> usize {
        self.head.as_ref().map_or(self.cfg.vocab, |h| h.1.len())
    }

    /// The taps the target must capture for this drafter.
    pub fn taps(&self) -> Taps {
        Taps::new(self.cfg.target_layers.clone(), self.tap)
    }

    fn codebook_row<'v>(&self, book: &'v TensorView, id: u32) -> &'v [u8] {
        let r = self.cfg.selector_rank * 2;
        let b = book.bytes();
        &b[id as usize * r..(id as usize + 1) * r]
    }
}

// ------------------------------------------------------------------ state

/// The drafter's cache: the context keys and values per layer, one row
/// per kept token (position = row). Rows past `ctx` are scratch for the
/// block being drafted.
pub struct DraftState {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    ctx: usize,
    cap: usize,
    limit: usize,
}

impl DraftState {
    pub fn new(dr: &DFlash2, be: &dyn Backend, capacity: usize) -> Result<DraftState> {
        let cap = capacity.max(16);
        let cols = dr.cfg.kv_heads * dr.cfg.head_dim;
        let mut k = Vec::with_capacity(dr.cfg.layers);
        let mut v = Vec::with_capacity(dr.cfg.layers);
        for _ in 0..dr.cfg.layers {
            k.push(be.zeros(DType::BF16, &[cap, cols])?);
            v.push(be.zeros(DType::BF16, &[cap, cols])?);
        }
        Ok(DraftState { k, v, ctx: 0, cap, limit: usize::MAX })
    }

    /// Tokens in the context.
    pub fn len(&self) -> usize {
        self.ctx
    }

    pub fn is_empty(&self) -> bool {
        self.ctx == 0
    }

    /// Cap how far the cache may grow.
    pub(crate) fn set_limit(&mut self, tokens: usize) {
        self.limit = tokens;
    }

    fn ensure(&mut self, be: &dyn Backend, needed: usize) -> Result<()> {
        if needed <= self.cap {
            return Ok(());
        }
        let new_cap = needed.max(self.cap.saturating_mul(2).min(self.limit));
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            let n = be.zeros(t.dtype, &[new_cap, t.cols()])?;
            if self.ctx > 0 {
                be.copy_rows(&n, 0, t, 0, self.ctx)?;
            }
            *t = n;
        }
        self.cap = new_cap;
        Ok(())
    }
}

/// What one drafting pass gives for its draft slots (host copies): the
/// output head's scores `[m, V]` and the selector's projected hidden
/// states `[m, R]`.
pub struct BlockScores {
    pub h: Vec<f32>,
    pub slots: usize,
    /// each slot's candidates (token ids): the selector's top-k by U, best
    /// first, and their U
    pub cands: Vec<Vec<u32>>,
    pub cand_u: Vec<Vec<f32>>,
    /// each slot's log-sum-exp of U over the head's tokens (the drafter's
    /// own confidence in a token is exp(U - lse))
    pub lse: Vec<f32>,
}

impl DFlash2 {
    /// Add `rows` tokens (positions `ds.len()` on) to the context from the
    /// target's taps of one pass (the first `rows` rows of each).
    pub fn add_context(&self, be: &dyn Backend, ds: &mut DraftState, taps: &[Tensor], rows: usize) -> Result<()> {
        if taps.len() != self.cfg.target_layers.len() || taps.iter().any(|t| t.rows() < rows || t.cols() != self.cfg.hidden) {
            return Err(Error::backend("drafter: the taps don't fit"));
        }
        if rows == 0 {
            return Ok(());
        }
        let c = &self.cfg;
        let p0 = ds.ctx;
        if profiling() {
            be.synchronize()?;
        }
        let mut t = Instant::now();
        ds.ensure(be, p0 + rows)?;
        let cat = be.concat_cols(&taps.iter().collect::<Vec<_>>())?;
        let cat = if cat.rows() == rows {
            cat
        } else {
            let r = be.empty(cat.dtype, &[rows, cat.cols()])?;
            be.copy_rows(&r, 0, &cat, 0, rows)?;
            r
        };
        let ctx = be.rms_norm(&be.linear(&cat, &self.fc)?, &self.hidden_norm, c.hidden, c.eps, false)?;
        let positions: Vec<u32> = (p0..p0 + rows).map(|p| p as u32).collect();
        for (li, l) in self.layers.iter().enumerate() {
            let k = be.rms_norm(&be.linear(&ctx, &l.k)?, &l.k_norm, c.head_dim, c.eps, false)?;
            let k = be.rope(&k, &positions, c.head_dim, c.head_dim, &self.inv_freq)?;
            let v = be.linear(&ctx, &l.v)?;
            be.copy_rows(&ds.k[li], p0, &k, 0, rows)?;
            be.copy_rows(&ds.v[li], p0, &v, 0, rows)?;
        }
        ds.ctx = p0 + rows;
        prof(be, 0, &mut t);
        Ok(())
    }

    /// One drafting pass over a block of `slots` (anchor + slots-1 masks)
    /// right after the context: the scores for the slots-1 draft slots.
    /// The block's own keys and values are written past the context and
    /// dropped afterwards (the context doesn't change).
    pub fn draft_block(&self, model: &Model, ds: &mut DraftState, anchor: u32, slots: usize) -> Result<BlockScores> {
        let be = model.backend.as_ref();
        let c = &self.cfg;
        if !(2..=c.block_size).contains(&slots) {
            return Err(Error::invalid(format!("a block of {slots} slots (the drafter was trained on {})", c.block_size)));
        }
        let p0 = ds.ctx;
        ds.ensure(be, p0 + slots)?;
        let mut ids = vec![c.mask_id; slots];
        ids[0] = anchor;
        let positions: Vec<u32> = (p0..p0 + slots).map(|p| p as u32).collect();
        let g = c.groups();
        if profiling() {
            be.synchronize()?;
            PROFILE[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut t = Instant::now();
        let mut h = be.embedding(model.embed_table(), &ids)?;
        for (li, l) in self.layers.iter().enumerate() {
            let x = be.rms_norm(&h, &l.in_norm, c.hidden, c.eps, false)?;
            let dk = be.linear(&x, &l.attn_kp)?;
            let xc = be.block_conv2(&x, &l.attn_pre, &dk, 0, c.conv_group)?;
            let q = be.rms_norm(&be.linear(&xc, &l.q)?, &l.q_norm, c.head_dim, c.eps, false)?;
            let q = be.rope(&q, &positions, c.head_dim, c.head_dim, &self.inv_freq)?;
            let k = be.rms_norm(&be.linear(&xc, &l.k)?, &l.k_norm, c.head_dim, c.eps, false)?;
            let k = be.rope(&k, &positions, c.head_dim, c.head_dim, &self.inv_freq)?;
            let v = be.linear(&xc, &l.v)?;
            be.copy_rows(&ds.k[li], p0, &k, 0, slots)?;
            be.copy_rows(&ds.v[li], p0, &v, 0, slots)?;
            let queries = window_queries(p0, slots, c.windows[li]);
            let att = be.attention(&q, &ds.k[li], &ds.v[li], &queries, c.heads, c.kv_heads, c.head_dim, 1, 1.0 / (c.head_dim as f32).sqrt())?;
            let a = be.linear(&att, &l.o)?;
            let a = be.block_conv2(&a, &l.attn_post, &dk, 2 * g, c.conv_group)?;
            h = be.binary(&h, &a, crate::backend::Binary::Add, crate::backend::Broadcast::Same)?;
            let y = be.rms_norm(&h, &l.post_norm, c.hidden, c.eps, false)?;
            let dm = be.linear(&y, &l.mlp_kp)?;
            let yc = be.block_conv2(&y, &l.mlp_pre, &dm, 0, c.conv_group)?;
            let m = be.linear(&be.swiglu(&be.linear(&yc, &l.gate)?, &be.linear(&yc, &l.up)?)?, &l.down)?;
            let m = be.block_conv2(&m, &l.mlp_post, &dm, 2 * g, c.conv_group)?;
            h = be.binary(&h, &m, crate::backend::Binary::Add, crate::backend::Broadcast::Same)?;
        }
        let out = be.rms_norm(&h, &self.norm, c.hidden, c.eps, false)?;
        prof(be, 1, &mut t);
        let n = slots - 1;
        let drafts = be.empty(out.dtype, &[n, c.hidden])?;
        be.copy_rows(&drafts, 0, &out, 1, n)?;
        let ud = match &self.head {
            Some((w, _)) => be.linear(&drafts, w)?,
            None => be.linear(&drafts, model.draft_output_head())?,
        };
        let hd = be.linear(&drafts, &self.hidden_proj)?;
        prof(be, 2, &mut t);
        let mut u = be.to_host_f32(&ud)?;
        if c.output_multiplier != 1.0 {
            u.iter_mut().for_each(|x| *x *= c.output_multiplier);
        }
        let h = be.to_host_f32(&hd)?;
        prof(be, 3, &mut t);
        let v = self.head.as_ref().map_or(c.vocab, |h| h.1.len());
        if u.len() != n * v || h.len() != n * c.selector_rank {
            return Err(Error::backend("drafter: unexpected output size"));
        }
        // each slot's top-k over the head's tokens, one thread per slot
        // (a slot whose thread can't be started is done on this thread)
        let k = c.selector_top_k;
        let tops = std::thread::scope(|sc| {
            let hs: Vec<_> = u.chunks_exact(v).map(|row| (row, std::thread::Builder::new().spawn_scoped(sc, move || top_k_lse(row, k)).ok())).collect();
            hs.into_iter().map(|(row, h)| h.and_then(|h| h.join().ok()).unwrap_or_else(|| top_k_lse(row, k))).collect::<Vec<_>>()
        });
        let (mut cands, mut cand_u, mut lse) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for (j, (idx, l)) in tops.into_iter().enumerate() {
            let row = &u[j * v..(j + 1) * v];
            cand_u.push(idx.iter().map(|&i| row[i as usize]).collect());
            cands.push(match &self.head {
                Some((_, map)) => idx.iter().map(|&i| map[i as usize]).collect(),
                None => idx,
            });
            lse.push(l);
        }
        prof(be, 4, &mut t);
        Ok(BlockScores { h, slots: n, cands, cand_u, lse })
    }

    /// Slot `j`'s candidates (best U first) and their pair scores after
    /// `prev`.
    pub fn slot_scores(&self, s: &BlockScores, j: usize, prev: u32) -> (Vec<u32>, Vec<f32>) {
        let r = self.cfg.selector_rank;
        let h = &s.h[j * r..(j + 1) * r];
        let cands = s.cands[j].clone();
        let a = self.codebook_row(&self.pred, prev);
        let scores = cands.iter().zip(&s.cand_u[j]).map(|(&b, &u)| pair_score(u, a, h, self.codebook_row(&self.succ, b))).collect();
        (cands, scores)
    }

    /// The greedy walk: each slot's best pair score after the token before.
    /// Also each pick's confidence: its probability under the slot's U.
    pub fn greedy_path(&self, s: &BlockScores, anchor: u32) -> (Vec<u32>, Vec<f32>) {
        let mut prev = anchor;
        let mut out = Vec::with_capacity(s.slots);
        let mut conf = Vec::with_capacity(s.slots);
        for j in 0..s.slots {
            let (cands, scores) = self.slot_scores(s, j, prev);
            let i = best(&scores);
            prev = cands[i];
            out.push(prev);
            conf.push((s.cand_u[j][i] - s.lse[j]).exp());
        }
        (out, conf)
    }
}

/// Queries for a block at `p0 .. p0+n`: causal, and inside the sliding
/// window when the layer has one.
fn window_queries(p0: usize, n: usize, window: Option<usize>) -> Vec<AttnQuery> {
    (p0..p0 + n)
        .map(|pos| {
            let keys = match window {
                Some(w) if pos + 1 > w => KeySelection::Groups(Arc::new((pos + 1 - w..=pos).map(|p| p as u32).collect())),
                _ => KeySelection::Causal,
            };
            AttnQuery { pos, keys }
        })
        .collect()
}

/// The `k` highest of `u` (NaN counts as lowest), best first; equal scores:
/// lower id first.
pub fn top_k(u: &[f32], k: usize) -> Vec<u32> {
    let key = |x: f32| if x.is_nan() { f32::NEG_INFINITY } else { x };
    let better = |a: (f32, u32), b: (f32, u32)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &x) in u.iter().enumerate() {
        let e = (key(x), i as u32);
        if top.len() == k && !better(e, top[k - 1]) {
            continue;
        }
        let at = top.iter().position(|&t| better(e, t)).unwrap_or(top.len());
        top.insert(at, e);
        top.truncate(k);
    }
    top.into_iter().map(|e| e.1).collect()
}

/// `top_k` and the log-sum-exp of `u` (NaN skipped).
pub fn top_k_lse(u: &[f32], k: usize) -> (Vec<u32>, f32) {
    let top = top_k(u, k);
    let m = top.first().map_or(f32::NEG_INFINITY, |&i| u[i as usize]);
    if !m.is_finite() {
        return (top, m);
    }
    let s: f32 = u.iter().filter(|x| !x.is_nan()).map(|&x| (x - m).exp()).sum();
    (top, m + s.ln())
}

/// Drafts to check: keep adding drafts while the drafter's confidence that
/// all of them are right stays at or above `cutoff` (at least one).
pub fn drafts_to_check(conf: &[f32], cutoff: f32) -> usize {
    let mut all = 1.0f32;
    for (j, &p) in conf.iter().enumerate() {
        all *= p;
        if j > 0 && !(all >= cutoff) {
            return j;
        }
    }
    conf.len()
}

/// `u + Σ_r a[r]·h[r]·b[r]` (a, b bf16 rows as bytes), in float32.
fn pair_score(u: f32, a: &[u8], h: &[f32], b: &[u8]) -> f32 {
    let bf = |x: &[u8], r: usize| bf16_to_f32(u16::from_le_bytes([x[2 * r], x[2 * r + 1]]));
    u + (0..h.len()).map(|r| bf(a, r) * h[r] * bf(b, r)).sum::<f32>()
}

/// Index of the highest score (NaN lowest; ties: the earlier one).
fn best(scores: &[f32]) -> usize {
    let mut b = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[b] || scores[b].is_nan() && !s.is_nan() {
            b = i;
        }
    }
    b
}

/// The selector's proposal for a sampled slot: softmax(score / t) over
/// the candidates (t ≤ 0: the best one).
pub fn proposal(cands: &[u32], scores: &[f32], temperature: f32) -> Dist {
    if temperature <= 0.0 {
        return Dist { ids: vec![cands[best(scores)]], probs: vec![1.0], mass: 1.0, fixed: true };
    }
    let t = temperature as f64;
    let top = scores.iter().map(|&s| s as f64 / t).filter(|s| !s.is_nan()).fold(f64::NEG_INFINITY, f64::max);
    let probs: Vec<f64> = scores.iter().map(|&s| if (s as f64).is_nan() { 0.0 } else { ((s as f64 / t) - top).exp() }).collect();
    let mass: f64 = probs.iter().sum();
    if !mass.is_finite() || mass <= 0.0 || probs.iter().any(|p| !p.is_finite()) {
        // non-finite scores: propose the best one alone (still checked exactly)
        return Dist { ids: vec![cands[best(scores)]], probs: vec![1.0], mass: 1.0, fixed: true };
    }
    Dist { ids: cands.to_vec(), probs, mass, fixed: false }
}

// ------------------------------------------------------------------ host fallbacks

/// `Backend::concat_cols` through the host.
pub fn host_concat_cols<B: Backend + ?Sized>(be: &B, parts: &[&Tensor]) -> Result<Tensor> {
    let first = parts.first().ok_or_else(|| Error::backend("concat_cols: nothing to join"))?;
    let n = first.rows();
    if parts.iter().any(|t| t.rows() != n || t.dtype != DType::BF16) {
        return Err(Error::backend("concat_cols: parts need the same rows, bf16"));
    }
    let host: Vec<Vec<f32>> = parts.iter().map(|t| be.to_host_f32(t)).collect::<Result<_>>()?;
    let total: usize = parts.iter().map(|t| t.cols()).sum();
    let mut out = vec![0u16; n * total];
    for r in 0..n {
        let mut at = r * total;
        for (t, h) in parts.iter().zip(&host) {
            let c = t.cols();
            for (o, &x) in out[at..at + c].iter_mut().zip(&h[r * c..(r + 1) * c]) {
                *o = f32_to_bf16_bits(x);
            }
            at += c;
        }
    }
    be.upload(HostData::Bf16(&out), &[n, total])
}

/// The two-tap block convolution on host slices (see `Backend::block_conv2`).
pub fn conv2_rows(x: &[f32], base: &[f32], dk: &[f32], ldk: usize, col: usize, n: usize, c: usize, group: usize) -> Vec<f32> {
    let g = c / group;
    let mut y = vec![0f32; n * c];
    for t in 0..n {
        let d = &dk[t * ldk + col..t * ldk + col + 2 * g];
        for ch in 0..c {
            let k0 = base[ch] + d[ch / group];
            let mut s = k0 * x[t * c + ch];
            if t > 0 {
                let k1 = base[c + ch] + d[g + ch / group];
                s += k1 * x[(t - 1) * c + ch];
            }
            y[t * c + ch] = s;
        }
    }
    y
}

/// `Backend::block_conv2` through the host.
pub fn host_block_conv2<B: Backend + ?Sized>(be: &B, x: &Tensor, base: &Tensor, dk: &Tensor, col: usize, group: usize) -> Result<Tensor> {
    let (n, c) = (x.rows(), x.cols());
    if group == 0 || c % group != 0 || base.numel() != 2 * c || dk.rows() != n || dk.cols() < col + 2 * (c / group) {
        return Err(Error::backend("block_conv2: shapes don't fit"));
    }
    let (xh, bh, dh) = (be.to_host_f32(x)?, be.to_host_f32(base)?, be.to_host_f32(dk)?);
    let y = conv2_rows(&xh, &bh, &dh, dk.cols(), col, n, c, group);
    let bits: Vec<u16> = y.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    be.upload(HostData::Bf16(&bits), &[n, c])
}

// ------------------------------------------------------------------ decoder

/// Draft-and-verify decoding of one sequence with the DFlash2 drafter
/// (the same steps as `spec::MtpDecoder`: `read` the prompt, `start` with
/// the first token, then `step` / `step_sampled`).
pub struct DFlashDecoder<'a> {
    model: &'a Model,
    dr: &'a DFlash2,
    st: SeqState,
    ds: DraftState,
    ck: VerifyCkpt,
    /// drafts per step (block size - 1)
    k: usize,
    sampled: bool,
    /// tokens kept by the target, and the last kept token (not yet run)
    m: usize,
    x: u32,
    started: bool,
    pub stats: SpecStats,
}

impl<'a> DFlashDecoder<'a> {
    pub fn new(model: &'a Model, dr: &'a DFlash2, capacity: usize, drafts: usize, sampled: bool) -> Result<Self> {
        let k = drafts.clamp(1, dr.cfg.block_size - 1);
        // a check of k+1 rows must compute what one row at a time would
        let cap = model.backend.invariant_rows().saturating_sub(1);
        if k > cap {
            return Err(Error::invalid(format!("{k} drafts a step: this backend checks at most {cap} (invariant_rows)")));
        }
        let mut st = model.new_state(capacity)?;
        st.taps = Some(dr.taps());
        let ds = DraftState::new(dr, model.backend.as_ref(), capacity)?;
        Ok(DFlashDecoder { model, dr, st, ds, ck: VerifyCkpt::default(), k, sampled, m: 0, x: 0, started: false, stats: SpecStats::default() })
    }

    /// Drafts per step.
    pub fn drafts(&self) -> usize {
        self.k
    }

    /// The drafter's context and the target must hold the same tokens.
    fn in_step(&self) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("DFlashDecoder: step before start"));
        }
        if self.ds.len() != self.st.pos() || self.m != self.st.pos() {
            return Err(Error::backend(format!("DFlash2: drafter context {} and target {} out of step", self.ds.len(), self.st.pos())));
        }
        Ok(())
    }

    fn keep(&mut self, rows: usize) -> Result<()> {
        let taps = self.model.take_taps(&mut self.st)?;
        self.dr.add_context(self.model.backend.as_ref(), &mut self.ds, &taps, rows)
    }

    /// The step's ending: roll back to `a` kept drafts, add their context,
    /// and return the new tokens.
    fn finish(&mut self, d: &[u32], a: usize, new: u32) -> Result<Vec<u32>> {
        self.model.rollback(&mut self.st, &self.ck, a + 1)?;
        self.keep(a + 1)?;
        self.stats.record(d.len(), a);
        let mut out = d[..a].to_vec();
        out.push(new);
        self.m += a + 1;
        self.x = new;
        Ok(out)
    }
}

impl Drafting for DFlashDecoder<'_> {
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if self.started {
            return Err(Error::invalid("DFlashDecoder::read after start"));
        }
        let logits = self.model.forward(&mut self.st, ids, None)?;
        self.keep(ids.len())?;
        Ok(logits)
    }

    fn start(&mut self, x: u32) -> Result<()> {
        if self.started {
            return Err(Error::invalid("DFlashDecoder::start twice"));
        }
        if self.ds.is_empty() || self.ds.len() != self.st.pos() {
            return Err(Error::invalid("DFlashDecoder::start before reading a prompt"));
        }
        self.m = self.st.pos();
        self.x = x;
        self.started = true;
        Ok(())
    }

    fn step(&mut self) -> Result<Vec<u32>> {
        if self.sampled {
            return Err(Error::invalid("a sampled DFlash2 decoder steps with its sampler (step_sampled)"));
        }
        self.in_step()?;
        let (model, k) = (self.model, self.k);
        let t = Instant::now();
        let scores = self.dr.draft_block(model, &mut self.ds, self.x, k + 1)?;
        let (mut d, conf) = self.dr.greedy_path(&scores, self.x);
        // check only the drafts the drafter is confident enough in (a choice
        // from the drafts alone: the output is the same either way)
        let k = if self.dr.cutoff > 0.0 { drafts_to_check(&conf, self.dr.cutoff) } else { k };
        d.truncate(k);
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut batch = vec![self.x];
        batch.extend_from_slice(&d);
        let (g, _) = model.forward_verify(&mut self.st, &batch, &mut self.ck)?;
        let mut a = 0;
        while a < k && d[a] == g[a] {
            a += 1;
        }
        let out = self.finish(&d, a, g[a]);
        self.stats.verify_s += t.elapsed().as_secs_f64();
        out
    }

    fn step_sampled(&mut self, sampler: &mut Sampler) -> Result<Vec<u32>> {
        if !self.sampled {
            return Err(Error::invalid("step_sampled on a greedy DFlash2 decoder"));
        }
        self.in_step()?;
        let (model, k) = (self.model, self.k);
        let t = Instant::now();
        let scores = self.dr.draft_block(model, &mut self.ds, self.x, k + 1)?;
        let temp = sampler.params.temperature;
        let mut d = Vec::with_capacity(k);
        let mut qs = Vec::with_capacity(k);
        let mut prev = self.x;
        for j in 0..k {
            let (cands, sc) = self.dr.slot_scores(&scores, j, prev);
            let q = proposal(&cands, &sc, temp);
            prev = if q.fixed { q.ids[0] } else { q.draw(sampler.uniform()) };
            d.push(prev);
            qs.push(q);
        }
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut batch = vec![self.x];
        batch.extend_from_slice(&d);
        let (logits, _) = model.forward_verify_logits(&mut self.st, &batch, &mut self.ck)?;
        let vocab = model.cfg.vocab_size;
        if logits.len() != (k + 1) * vocab {
            return Err(Error::backend("DFlash2 check: wrong number of logit rows"));
        }
        let mut before: Vec<u32> = Vec::with_capacity(k);
        let mut res = None;
        for (j, row) in logits.chunks_exact(vocab).enumerate() {
            let p = sampler.dist(row, &before);
            if j == k {
                let x = if p.fixed { p.ids[0] } else { p.draw(sampler.uniform()) };
                res = Some((k, x));
                break;
            }
            let (u, u2) = (sampler.uniform(), sampler.uniform());
            match speculative::check(&p, &qs[j], d[j], u, u2) {
                speculative::Check::Accept => before.push(d[j]),
                speculative::Check::Replace(y) => {
                    res = Some((j, y));
                    break;
                }
            }
        }
        let (a, new) = res.ok_or_else(|| Error::backend("DFlash2 check: no result"))?;
        let out = self.finish(&d, a, new);
        self.stats.verify_s += t.elapsed().as_secs_f64();
        out
    }

    fn sampled(&self) -> bool {
        self.sampled
    }

    fn stats(&self) -> &SpecStats {
        &self.stats
    }

    fn set_limit(&mut self, tokens: usize) {
        let room = tokens.saturating_add(self.k + 2);
        self.st.set_limit(room);
        self.ds.limit = room;
    }

    fn into_state(self: Box<Self>) -> SeqState {
        let mut st = self.st;
        st.taps = None;
        st
    }
}

/// Plain greedy check helper: greedy decoding with the drafter, `max_new`
/// tokens (stops after any of `stop`).
pub fn greedy_dflash(model: &Model, dr: &DFlash2, prompt: &[u32], max_new: usize, drafts: usize, stop: &[u32]) -> Result<(Vec<u32>, SpecStats)> {
    let mut dec = DFlashDecoder::new(model, dr, prompt.len() + max_new + drafts + 2, drafts, false)?;
    let t0 = Instant::now();
    let logits = dec.read(prompt)?;
    let x = argmax(&logits);
    let mut out = vec![x];
    dec.stats.first_s = t0.elapsed().as_secs_f64();
    if stop.contains(&x) || max_new <= 1 {
        return Ok((out, dec.stats));
    }
    dec.start(x)?;
    'outer: while out.len() < max_new {
        for tok in dec.step()? {
            out.push(tok);
            if stop.contains(&tok) || out.len() >= max_new {
                break 'outer;
            }
        }
    }
    Ok((out, dec.stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{"architectures":["DFlash2DraftModel"],"hidden_size":2048,"num_hidden_layers":5,
      "num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"hidden_act":"silu",
      "rms_norm_eps":1e-6,"rope_theta":10000000,"is_causal":true,"has_embed_tokens":false,"use_gemma_norm":false,
      "attention_bias":false,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
      "sliding_window":2048,"use_sliding_window":true,"vocab_size":248320,"partial_rotary_factor":1.0,
      "rope_scaling":{"rope_type":"default","use_fope":false},"is_neox_style":true,
      "dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077,"attention_mode":"gqa",
      "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16,"output_multiplier":1.0,
      "final_logit_softcapping":null,"projector_type":null,"attention_sink_bias":false,"attention_value_scale":null}}"#;

    #[test]
    fn reads_the_drafter_config() {
        let c = DFlashConfig::from_json(CONFIG).unwrap();
        assert_eq!((c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim, c.intermediate), (2048, 5, 16, 2, 128, 6144));
        assert_eq!(c.target_layers, vec![19, 23, 27, 31, 35]);
        assert_eq!((c.block_size, c.mask_id, c.conv_group, c.groups()), (8, 248077, 16, 128));
        assert_eq!(c.windows, vec![Some(2048); 5]);
        assert_eq!((c.selector_rank, c.selector_top_k), (256, 16));
    }

    #[test]
    fn refuses_maths_it_does_not_implement() {
        for (from, to) in [
            (r#""is_causal":true"#, r#""is_causal":false"#),
            (r#""conv_kernel_size":2"#, r#""conv_kernel_size":3"#),
            (r#""final_logit_softcapping":null"#, r#""final_logit_softcapping":30.0"#),
            (r#""hidden_act":"silu""#, r#""hidden_act":"gelu""#),
            (r#""has_embed_tokens":false"#, r#""has_embed_tokens":true"#),
            (r#""block_size":8"#, r#""block_size":9"#),
            (r#""target_layer_ids":[19,23,27,31,35]"#, r#""target_layer_ids":[23,19]"#),
            (r#""DFlash2DraftModel""#, r#""DFlashDraftModel""#),
        ] {
            let text = CONFIG.replace(from, to);
            assert_ne!(text, CONFIG, "{from}");
            assert!(DFlashConfig::from_json(&text).is_err(), "accepted {to}");
        }
    }

    #[test]
    fn convolution_taps_the_row_and_the_one_before_inside_the_block() {
        // 3 rows, 4 channels, groups of 2 (G = 2)
        let (n, c, group) = (3, 4, 2);
        let x: Vec<f32> = (0..n * c).map(|i| i as f32 + 1.0).collect();
        let base = vec![1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0];
        // dk columns: col offset 1, then tap0 g0,g1, tap1 g0,g1
        let ldk = 5;
        let mut dk = vec![9.0; n * ldk];
        for t in 0..n {
            dk[t * ldk + 1..t * ldk + 5].copy_from_slice(&[0.1 * t as f32, 0.0, 0.0, 1.0]);
        }
        let y = conv2_rows(&x, &base, &dk, ldk, 1, n, c, group);
        for t in 0..n {
            for ch in 0..c {
                let k0 = base[ch] + if ch < 2 { 0.1 * t as f32 } else { 0.0 };
                let k1 = base[c + ch] + if ch < 2 { 0.0 } else { 1.0 };
                let prev = if t > 0 { x[(t - 1) * c + ch] } else { 0.0 };
                let want = k0 * x[t * c + ch] + k1 * prev;
                assert!((y[t * c + ch] - want).abs() < 1e-6, "t {t} ch {ch}: {} vs {want}", y[t * c + ch]);
            }
        }
        // the first row never sees anything before the block
        assert_eq!(y[0], x[0]);
    }

    #[test]
    fn drafts_are_checked_while_the_drafter_is_confident() {
        assert_eq!(drafts_to_check(&[0.9, 0.8, 0.5, 0.9], 0.3), 4); // all: 0.9, 0.72, 0.36, 0.324
        assert_eq!(drafts_to_check(&[0.9, 0.8, 0.5, 0.9], 0.35), 3);
        assert_eq!(drafts_to_check(&[0.9, 0.8, 0.5, 0.9], 0.4), 2);
        assert_eq!(drafts_to_check(&[0.01, 0.01], 0.5), 1); // always at least one
        assert_eq!(drafts_to_check(&[1.0, 1.0, 1.0], 0.5), 3);
        assert_eq!(drafts_to_check(&[0.5, f32::NAN], 0.1), 1);
    }

    #[test]
    fn log_sum_exp_comes_with_the_top_k() {
        let u = [0.0f32, 1.0, f32::NAN, 2.0];
        let (top, l) = top_k_lse(&u, 2);
        assert_eq!(top, vec![3, 1]);
        let want = (1.0f32 + 1f32.exp() + 2f32.exp()).ln();
        assert!((l - want).abs() < 1e-5, "{l} vs {want}");
    }

    #[test]
    fn top_k_is_best_first_with_ties_to_the_lower_id() {
        let u = [0.5, 3.0, f32::NAN, 3.0, -1.0, 2.0];
        assert_eq!(top_k(&u, 3), vec![1, 3, 5]);
        assert_eq!(top_k(&u, 6), vec![1, 3, 5, 0, 4, 2]);
        assert_eq!(top_k(&[1.0], 4), vec![0]);
    }

    #[test]
    fn pair_score_adds_the_codebook_term() {
        let bytes = |v: &[f32]| v.iter().flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes()).collect::<Vec<u8>>();
        let a = bytes(&[1.0, 2.0, -1.0]);
        let b = bytes(&[0.5, 0.25, 4.0]);
        let h = [2.0, 4.0, 0.5];
        // 1·2·0.5 + 2·4·0.25 + (-1)·0.5·4 = 1 + 2 - 2 = 1
        assert_eq!(pair_score(10.0, &a, &h, &b), 11.0);
    }

    #[test]
    fn proposal_is_the_softmax_of_the_scores() {
        let q = proposal(&[7, 9], &[0.0, 2.0f32.ln()], 1.0);
        assert!((q.prob(9) - 2.0 / 3.0).abs() < 1e-9 && (q.prob(7) - 1.0 / 3.0).abs() < 1e-9);
        let q = proposal(&[7, 9], &[f32::INFINITY, 1.0], 1.0);
        assert!(q.fixed && q.ids == vec![7]);
        let q = proposal(&[7, 9], &[0.0, 1.0], 0.0);
        assert!(q.fixed && q.ids == vec![9]);
        // cooler: sharper
        let q = proposal(&[7, 9], &[0.0, 2.0f32.ln()], 0.5);
        assert!((q.prob(9) - 0.8).abs() < 1e-9);
    }

    #[test]
    fn the_window_limits_keys_only_past_its_length() {
        let q = window_queries(0, 3, Some(2048));
        assert!(q.iter().all(|q| q.keys == KeySelection::Causal));
        let q = window_queries(2046, 3, Some(2048));
        assert_eq!(q[0].keys, KeySelection::Causal);
        assert_eq!(q[1].keys, KeySelection::Causal); // pos 2047 sees 0..=2047, 2048 keys
        let keys = crate::backend::selected_keys(&q[2], 1);
        assert_eq!((keys.len(), keys[0], *keys.last().unwrap()), (2048, 1, 2048));
        assert!(window_queries(5000, 2, None).iter().all(|q| q.keys == KeySelection::Causal));
    }
}
