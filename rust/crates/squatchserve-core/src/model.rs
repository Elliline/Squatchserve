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
use crate::config::{LayerKind, Qwen4Config};
use crate::error::{Error, Result};
use crate::ple::NgramTable;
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
/// the main model's last hyper-connection streams (see `mtp_forward`).
pub struct MtpWeights {
    pub fc_embedding: LinearWeight,
    pub fc_hidden: LinearWeight,
    pub pre_fc_norm_embedding: Tensor,
    pub pre_fc_norm_hidden: Tensor,
    pub mixer: HyperWeights,
    pub layers: Vec<(HyperWeights, AttnWeights, HyperWeights, MoeWeights)>,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub load_mtp: bool,
    /// Where to take the MTP head from when the model's own files have none
    /// (Unsloth's MLX files leave it out; Qwen's FP8 checkpoint has it).
    pub mtp_dir: Option<PathBuf>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { load_mtp: true, mtp_dir: None }
    }
}

pub struct Model {
    pub cfg: Qwen4Config,
    pub backend: Arc<dyn Backend>,
    embed: Tensor,
    layers: Vec<Layer>,
    final_hc: HyperWeights,
    lm_head: LinearWeight,
    inv_freq: Vec<f32>,
    pub mtp: Option<MtpWeights>,
    pub load_seconds: f64,
    /// Debug: when SQUATCHSERVE_DUMP_DIR is set, intermediate activations of
    /// each forward pass are written there (see tests/reference/dump_layers.py).
    dump: Option<std::sync::Mutex<Dumper>>,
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

struct Loader<'a> {
    ck: &'a Checkpoint,
    be: &'a dyn Backend,
    cfg: &'a Qwen4Config,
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
        if v.dtype != want {
            return Err(Error::model(format!("tensor {name} is {:?}, expected {:?}", v.dtype, want)));
        }
        v.shape = shape.to_vec();
        self.be.load_weight(&MappedWeight { view: v }, dtype)
    }

    /// A linear weight `[out, in]`: bf16, or FP8 with a `weight_scale_inv`.
    fn linear(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        if let Some(parts) = self.mlx_parts(prefix)? {
            return self.affine(parts, out, inp);
        }
        let wname = format!("{prefix}.weight");
        let sname = format!("{}.weight_scale_inv", self.name(prefix));
        let v = self.ck.get(&self.name(&wname))?;
        if v.shape != [out, inp] {
            return Err(Error::model(format!("tensor {wname} has shape {:?}, expected [{out}, {inp}]", v.shape)));
        }
        match v.dtype {
            StDtype::BF16 => Ok(LinearWeight::Bf16(self.tensor(&wname, &[out, inp], DType::BF16)?)),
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

    fn moe(&self, p: &str) -> Result<MoeWeights> {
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
        let per_expert_tensors = experts.is_empty();
        for e in (0..c.num_experts).filter(|_| per_expert_tensors) {
            let ep = format!("{p}.experts.{e}");
            experts.push(Expert {
                gate: self.linear(&format!("{ep}.gate_proj"), c.moe_intermediate, d)?,
                up: self.linear(&format!("{ep}.up_proj"), c.moe_intermediate, d)?,
                down: self.linear(&format!("{ep}.down_proj"), d, c.moe_intermediate)?,
            });
        }
        Ok(MoeWeights {
            router: self.linear(&format!("{p}.gate"), c.num_experts, d)?,
            experts: self.be.prepare_experts(experts)?,
            sh_gate: self.linear(&format!("{p}.shared_expert.gate_proj"), c.shared_intermediate, d)?,
            sh_up: self.linear(&format!("{p}.shared_expert.up_proj"), c.shared_intermediate, d)?,
            sh_down: self.linear(&format!("{p}.shared_expert.down_proj"), d, c.shared_intermediate)?,
            sh_gate_w: self.linear(&format!("{p}.shared_expert_gate"), 1, d)?,
        })
    }

    fn ple(&self, layer: usize, ple_index: usize) -> Result<PleWeights> {
        let c = self.cfg;
        let p = format!("model.language_model.layers.{layer}.ple");
        let hc = c.hc_hidden();
        Ok(PleWeights {
            table: if self.mlx { NgramTable::load_mlx(self.ck, c, layer, ple_index)? } else { NgramTable::load(self.ck, c, layer, ple_index)? },
            key: self.linear(&format!("{p}.key_proj"), hc, c.ple_embed_dim)?,
            value: self.linear(&format!("{p}.value_proj"), c.hidden_size, c.ple_embed_dim)?,
            norm_key: self.norm_unit(&format!("{p}.norm_key"), hc)?,
            norm_query: self.norm_unit(&format!("{p}.norm_query"), hc)?,
            norm_conv: self.norm_unit(&format!("{p}.norm_conv"), hc)?,
            conv: self.tensor(&format!("{p}.conv1d.weight"), &[hc, c.ple_conv_kernel], DType::BF16)?,
        })
    }
}

/// Per-sequence caches.
/// Extras `forward_ext` can produce.
#[derive(Clone, Copy, Debug, Default)]
pub struct FwdOpts {
    /// Logits for every new token (`rows × vocab`), not only the last.
    pub all_logits: bool,
    /// The last layer's hyper-connection streams `[n, S·D]`.
    pub streams: bool,
    /// Save what `rollback` needs.
    pub replay: bool,
}

pub struct FwdOut {
    /// float32 copies of the bf16 logits: the last token's, or (with
    /// `all_logits`) every new token's, row after row.
    pub logits: Vec<f32>,
    pub streams: Option<Tensor>,
    pub replay: Option<Replay>,
}

/// Recurrent state before a `forward_ext` call, and the inputs needed to run
/// it forward again over a prefix of that call's tokens.
pub struct Replay {
    p0: usize,
    n: usize,
    items: Vec<ReplayItem>,
}

enum ReplayItem {
    DeltaNet { li: usize, conv: Tensor, rec: Tensor, qkv: Tensor, g: Tensor, beta: Tensor },
    Ple { li: usize, conv: Tensor, input: Tensor },
}

pub struct SeqState {
    /// Tokens processed so far (the n-gram table needs the last few).
    pub tokens: Vec<u32>,
    capacity: usize,
    layers: Vec<LayerState>,
    /// The MTP head's attention caches and how many positions they hold.
    mtp: Option<(Vec<LayerCache>, usize)>,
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
    /// Positions held by the MTP head's cache.
    pub fn mtp_pos(&self) -> usize {
        self.mtp.as_ref().map(|m| m.1).unwrap_or(0)
    }
    /// Forget the MTP head's cache after position `pos` (its entries beyond are
    /// overwritten when written again).
    pub fn mtp_truncate(&mut self, pos: usize) {
        if let Some(m) = self.mtp.as_mut() {
            m.1 = m.1.min(pos);
        }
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
        let ck = Checkpoint::open_dir(dir)?;
        let be: &dyn Backend = backend.as_ref();
        let mlx = !ck.contains("model.language_model.embed_tokens.weight") && ck.contains("model.embed_tokens.weight");
        let l = Loader { ck: &ck, be, cfg: &cfg, mlx };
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
                moe: l.moe(&format!("{p}.mlp"))?,
                ple,
            });
        }
        let final_hc = l.hyper("model.language_model.hyper_connection_mixer", false)?;
        let lm_head = l.linear("lm_head", cfg.vocab_size, d)?;
        let has_mtp = |ck: &Checkpoint, l: &Loader| ck.contains(&l.name("mtp.fc_embedding.weight")) || ck.contains("mtp.fc_embedding.scales");
        let mtp = if !opts.load_mtp {
            None
        } else if cfg.mtp_layers > 0 && has_mtp(&ck, &l) {
            Some(load_mtp(&l, cfg.mtp_layers)?)
        } else if let Some(mdir) = &opts.mtp_dir {
            // the head from another checkpoint of the same model (same sizes)
            let mcfg = Qwen4Config::from_dir(mdir)?;
            // every size the head's weights and its forward pass depend on (it
            // is loaded with its own config but run with the main model's)
            let head_shape = |c: &Qwen4Config| {
                (
                    [c.hidden_size, c.hc_count, c.hc_lowrank, c.vocab_size, c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim],
                    [c.indexer_heads, c.indexer_kv_heads, c.indexer_head_dim, c.indexer_budget, c.indexer_group],
                    [c.num_experts, c.experts_per_token, c.moe_intermediate, c.shared_intermediate, usize::from(c.norm_topk_prob)],
                    (c.rms_norm_eps.to_bits(), c.rope_theta.to_bits()),
                )
            };
            if head_shape(&mcfg) != head_shape(&cfg) {
                return Err(Error::model(format!("{}: the MTP checkpoint is for a different model", mdir.display())));
            }
            let mck = Checkpoint::open_dir(mdir)?;
            let ml = Loader { ck: &mck, be, cfg: &mcfg, mlx: false };
            if mcfg.mtp_layers == 0 || !has_mtp(&mck, &ml) {
                return Err(Error::model(format!("{}: no MTP head in this checkpoint", mdir.display())));
            }
            Some(load_mtp(&ml, mcfg.mtp_layers)?)
        } else {
            None
        };
        let inv_freq = cfg.inv_freq();
        backend.synchronize()?;
        let dump = std::env::var_os("SQUATCHSERVE_DUMP_DIR").map(|d| std::sync::Mutex::new(Dumper { dir: PathBuf::from(d), entries: Vec::new() }));
        Ok(Model { cfg, backend, embed, layers, final_hc, lm_head, inv_freq, mtp, load_seconds: t0.elapsed().as_secs_f64(), dump })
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
                LayerKind::SparseAttention => self.attn_cache(capacity)?,
            };
            let ple_conv = match &layer.ple {
                Some(_) => Some(be.zeros(DType::BF16, &[(c.ple_conv_kernel - 1) * c.ngram_size, c.hc_hidden()])?),
                None => None,
            };
            layers.push(LayerState { cache, ple_conv });
        }
        // the MTP head's caches only when drafting is used (`enable_mtp`)
        Ok(SeqState { tokens: Vec::new(), capacity, layers, mtp: None })
    }

    /// Give a fresh state the MTP head's caches (before its prompt is read).
    pub fn enable_mtp(&self, st: &mut SeqState) -> Result<()> {
        let m = self.mtp.as_ref().ok_or_else(|| Error::invalid("no MTP head loaded"))?;
        if st.mtp.is_none() {
            st.mtp = Some((m.layers.iter().map(|_| self.attn_cache(st.capacity)).collect::<Result<Vec<_>>>()?, 0));
        }
        Ok(())
    }

    fn attn_cache(&self, capacity: usize) -> Result<LayerCache> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        Ok(LayerCache::Attn {
            k: be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
            v: be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
            idx_raw: be.zeros(DType::BF16, &[capacity, c.indexer_head_dim])?,
            idx_comp: be.zeros(DType::BF16, &[capacity / c.indexer_group, c.indexer_head_dim])?,
        })
    }

    /// Grow the attention caches so `needed` tokens fit.
    fn ensure_capacity(&self, st: &mut SeqState, needed: usize) -> Result<()> {
        if needed <= st.capacity {
            return Ok(());
        }
        let be = self.backend.as_ref();
        let g = self.cfg.indexer_group;
        let new_cap = needed.max(st.capacity * 2).next_multiple_of(g);
        let used = st.pos();
        let grow_cache = |cache: &mut LayerCache, used: usize| -> Result<()> {
            if let LayerCache::Attn { k, v, idx_raw, idx_comp } = cache {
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
            Ok(())
        };
        for ls in st.layers.iter_mut() {
            grow_cache(&mut ls.cache, used)?;
        }
        if let Some((caches, mpos)) = st.mtp.as_mut() {
            for cache in caches.iter_mut() {
                grow_cache(cache, *mpos)?;
            }
        }
        st.capacity = new_cap;
        Ok(())
    }

    /// Run new tokens through the model, updating the caches, and return the
    /// logits (float32 copies of the bf16 logits) for the last new token.
    pub fn forward(&self, st: &mut SeqState, ids: &[u32], timings: Option<&mut Timings>) -> Result<Vec<f32>> {
        Ok(self.forward_ext(st, ids, timings, FwdOpts::default())?.logits)
    }

    /// `forward` with extras for speculative decoding: every token's logits,
    /// the last layer's streams (the MTP head's input), and what `rollback`
    /// needs to take back the tail of these tokens.
    pub fn forward_ext(&self, st: &mut SeqState, ids: &[u32], timings: Option<&mut Timings>, opts: FwdOpts) -> Result<FwdOut> {
        if ids.is_empty() {
            return Err(Error::invalid("forward needs at least one token"));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        let mut tm = Timings::default();
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let n = ids.len();
        let p0 = st.pos();
        self.ensure_capacity(st, p0 + n)?;
        let positions: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        let timed = timings.is_some();
        let gpu_clock = timings.as_ref().map(|t| t.gpu_clock).unwrap_or(false);
        tm.gpu_clock = gpu_clock;
        if timed {
            be.synchronize().ok();
            let _ = be.take_gpu_time();
        }
        let mut replay: Vec<ReplayItem> = Vec::new();
        let clock = |t: &mut f64, start: Instant| {
            if timed {
                be.synchronize().ok();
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

        for (li, layer) in self.layers.iter().enumerate() {
            let ls = &mut st.layers[li];
            if li > 0 {
                if let Some(h) = self.debug_feed(&format!("layer{}.out", li - 1))? {
                    hs = h;
                }
            }
            if let Some(ple) = &layer.ple {
                let t = Instant::now();
                let add = self.ple_forward(ple, &hs, ls.ple_conv.as_ref().expect("ple state"), &st.tokens, ids, li, if opts.replay { Some(&mut replay) } else { None })?;
                self.dump(&format!("layer{li}.ple"), &add);
                hs = be.binary(&hs, &add, Binary::Add, Broadcast::Same)?;
                clock(&mut tm.ple, t);
            }
            let t = Instant::now();
            let (x, iw) = self.hc_read(&layer.attn_hc, &hs)?;
            self.dump(&format!("layer{li}.attn_hc.x"), &x);
            clock(&mut tm.hyper, t);
            let t = Instant::now();
            let y = match (&layer.mixer, &ls.cache) {
                (Mixer::DeltaNet(w), LayerCache::Linear { conv, rec }) => {
                    let y = self.deltanet(w, &x, conv, rec, li, if opts.replay { Some(&mut replay) } else { None })?;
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
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
            let (x, iw) = self.hc_read(&layer.mlp_hc, &hs)?;
            self.dump(&format!("layer{li}.mlp_hc.x"), &x);
            clock(&mut tm.hyper, t);
            let y = self.moe(&layer.moe, &x, &mut tm, timed, li)?;
            self.dump(&format!("layer{li}.moe"), &y);
            let t = Instant::now();
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
            self.dump(&format!("layer{li}.out"), &hs);
            clock(&mut tm.hyper, t);
        }
        st.tokens.extend_from_slice(ids);

        let t = Instant::now();
        let streams = if opts.streams { Some(hs.clone()) } else { None };
        // Normally only the last token's logits are needed.
        let last = if n == 1 || opts.all_logits {
            hs
        } else {
            let row = be.zeros(DType::BF16, &[1, c.hc_hidden()])?;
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
        Ok(FwdOut { logits: out, streams, replay: if opts.replay { Some(Replay { p0, n, items: replay }) } else { None } })
    }

    /// Take back the last tokens of the `forward_ext` call that made `replay`,
    /// keeping its first `keep` tokens: the attention caches just forget the
    /// rest (they are overwritten later); the recurrent states are restored
    /// from the copies taken before the call and run over the kept tokens
    /// again (no matrix products needed: their inputs were saved).
    pub fn rollback(&self, st: &mut SeqState, replay: Replay, keep: usize) -> Result<()> {
        if keep >= replay.n {
            return Ok(());
        }
        if keep == 0 || st.pos() != replay.p0 + replay.n {
            return Err(Error::invalid("rollback: not the state this replay was made for"));
        }
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let head = |t: &Tensor| -> Result<Tensor> {
            let h = be.zeros(t.dtype, &[keep, t.cols()])?;
            be.copy_rows(&h, 0, t, 0, keep)?;
            Ok(h)
        };
        let restore = |dst: &Tensor, saved: &Tensor| be.copy_rows(dst, 0, saved, 0, saved.rows());
        for item in replay.items {
            match item {
                ReplayItem::DeltaNet { li, conv, rec, qkv, g, beta } => {
                    let (Mixer::DeltaNet(w), LayerCache::Linear { conv: cs, rec: rs }) = (&self.layers[li].mixer, &st.layers[li].cache) else {
                        return Err(Error::backend("rollback: layer kinds differ"));
                    };
                    restore(cs, &conv)?;
                    restore(rs, &rec)?;
                    let qkv = be.conv1d_causal(&head(&qkv)?, &w.conv, cs, 1, true)?;
                    be.delta_rule(&qkv, &head(&g)?, &head(&beta)?, rs, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim)?;
                }
                ReplayItem::Ple { li, conv, input } => {
                    let (Some(ple), Some(cs)) = (&self.layers[li].ple, &st.layers[li].ple_conv) else {
                        return Err(Error::backend("rollback: no n-gram block here"));
                    };
                    restore(cs, &conv)?;
                    be.conv1d_causal(&head(&input)?, &ple.conv, cs, c.ngram_size, true)?;
                }
            }
        }
        st.tokens.truncate(replay.p0 + keep);
        Ok(())
    }

    /// The MTP head on `tokens` (each the token after the one `hidden`'s row
    /// was computed for) and `hidden [m, S·D]` (the main model's last-layer
    /// streams, or the head's own from the previous guess), at the head's next
    /// positions. Returns the last row's logits and the head's streams.
    pub fn mtp_forward(&self, st: &mut SeqState, tokens: &[u32], hidden: &Tensor) -> Result<(Vec<f32>, Tensor)> {
        let w = self.mtp.as_ref().ok_or_else(|| Error::invalid("this model has no MTP head loaded"))?;
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let (m, d, s) = (tokens.len(), c.hidden_size, c.hc_count);
        if m == 0 || hidden.shape != [m, s * d] {
            return Err(Error::invalid("mtp_forward: tokens and hidden rows differ"));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        let p0 = st.mtp_pos();
        self.ensure_capacity(st, p0 + m)?;
        let positions: Vec<u32> = (p0..p0 + m).map(|p| p as u32).collect();
        let eps = c.rms_norm_eps;
        let e = be.embedding(&self.embed, tokens)?;
        let e = be.linear(&be.rms_norm(&e, &w.pre_fc_norm_embedding, d, eps, true)?, &w.fc_embedding)?;
        // one norm over all streams together, then each stream projected alone
        let hn = be.rms_norm(hidden, &w.pre_fc_norm_hidden, s * d, eps, true)?;
        let hp = be.linear(&hn.reshaped(&[m * s, d])?, &w.fc_hidden)?.reshaped(&[m, s * d])?;
        let mut x = be.binary(&be.tile_cols(&e, s)?, &hp, Binary::Add, Broadcast::Same)?;
        let mut tm = Timings::default();
        let (caches, _) = st.mtp.as_ref().ok_or_else(|| Error::invalid("this state has no MTP cache"))?;
        for (i, ((ahc, aw, mhc, moe), cache)) in w.layers.iter().zip(caches).enumerate() {
            let LayerCache::Attn { k, v, idx_raw, idx_comp } = cache else {
                return Err(Error::backend("MTP cache is not an attention cache"));
            };
            let li = 1000 + i;
            let (xi, iw) = self.hc_read(ahc, &x)?;
            let y = self.attention(aw, &xi, &positions, p0, k, v, idx_raw, idx_comp, li)?;
            x = be.hc_inject(&x, &y, iw.as_ref().expect("inject weights"))?;
            let (xi, iw) = self.hc_read(mhc, &x)?;
            let y = self.moe(moe, &xi, &mut tm, false, li)?;
            x = be.hc_inject(&x, &y, iw.as_ref().expect("inject weights"))?;
        }
        let last = if m == 1 {
            x.clone()
        } else {
            let row = be.zeros(DType::BF16, &[1, s * d])?;
            be.copy_rows(&row, 0, &x, m - 1, 1)?;
            row
        };
        let (xo, _) = self.hc_read(&w.mixer, &last)?;
        let logits = be.to_host_f32(&be.linear(&xo, &self.lm_head)?)?;
        if let Some(mt) = st.mtp.as_mut() {
            mt.1 = p0 + m;
        }
        Ok((logits, x))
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
    fn hc_read(&self, w: &HyperWeights, hs: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let s = c.hc_count as f32;
        let normed = be.rms_norm(hs, &w.norm, c.hidden_size, c.rms_norm_eps, true)?;
        // inject weights next to `down` (both read only `normed`)
        let iw = match &w.inject {
            Some(inj) => Some(be.linear_unary(&normed, inj, &[Unary::Scale(1.0 / s), Unary::Sigmoid, Unary::Scale(2.0)])?),
            None => None,
        };
        let m = be.linear_unary(&normed, &w.down, &[Unary::Scale(1.0 / s), Unary::Silu])?;
        let u = be.linear_unary(&m, &w.up, &[Unary::Sigmoid])?;
        let x = be.hc_mix(&normed, &u, c.hc_count)?;
        Ok((x, iw))
    }

    fn deltanet(&self, w: &DeltaNetWeights, x: &Tensor, conv_state: &Tensor, rec: &Tensor, li: usize, save: Option<&mut Vec<ReplayItem>>) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let qkv_in = be.linear(x, &w.in_qkv)?;
        self.dump(&format!("layer{li}.dn.qkv"), &qkv_in);
        let z = be.linear(x, &w.in_z)?;
        let b = be.linear(x, &w.in_b)?;
        let a = be.linear(x, &w.in_a)?;
        let (g, beta) = be.deltanet_gates(&a, &b, &w.a_log, &w.dt_bias)?;
        if let Some(items) = save {
            items.push(ReplayItem::DeltaNet { li, conv: self.snapshot(conv_state)?, rec: self.snapshot(rec)?, qkv: qkv_in.clone(), g: g.clone(), beta: beta.clone() });
        }
        let qkv = be.conv1d_causal(&qkv_in, &w.conv, conv_state, 1, true)?;
        let o = be.delta_rule(&qkv, &g, &beta, rec, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim)?;
        let o = be.gated_rms_norm(&o, &z, &w.norm, c.lin_v_dim, c.rms_norm_eps)?;
        self.dump(&format!("layer{li}.dn.normed"), &o);
        be.linear(&o, &w.out)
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
        let c = &self.cfg;
        let (h, hkv, hd, rot) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim);
        let n = positions.len();
        let eps = c.rms_norm_eps;

        // all four projections first: they only read x, so a device that can
        // overlap work runs them together
        let qg = be.linear(x, &w.q)?;
        let kl = be.linear(x, &w.k)?;
        let v = be.linear(x, &w.v)?;
        let qk = be.linear(x, &w.idx_qk)?;
        let q = be.strided_cols(&qg, h, 2 * hd, 0, hd)?;
        let gate = be.strided_cols(&qg, h, 2 * hd, hd, hd)?;
        let gate = be.unary(&gate, Unary::Sigmoid)?;
        let q = be.rms_norm(&q, &w.q_norm, hd, eps, true)?;
        let k = be.rms_norm(&kl, &w.k_norm, hd, eps, true)?;
        let q = be.rope(&q, positions, hd, rot, &self.inv_freq)?;
        let k = be.rope(&k, positions, hd, rot, &self.inv_freq)?;
        be.copy_rows(kc, p0, &k, 0, n)?;
        be.copy_rows(vc, p0, &v, 0, n)?;

        // Indexer: compressed keys for each finished group of `gs` tokens.
        let (hi, di, gs) = (c.indexer_heads, c.indexer_head_dim, c.indexer_group);
        let width = (hi + 1) * di;
        let iq = be.strided_cols(&qk, 1, width, 0, hi * di)?;
        let ik = be.strided_cols(&qk, 1, width, hi * di, di)?;
        let iq = be.rms_norm(&iq, &w.idx_q_norm, di, eps, true)?;
        let iq = be.rope(&iq, positions, di, rot, &self.inv_freq)?;
        be.copy_rows(idx_raw, p0, &ik, 0, n)?;
        let (before, after) = (p0 / gs, (p0 + n) / gs);
        if after > before {
            let ng = after - before;
            let raw = be.zeros(DType::BF16, &[ng * gs, di])?;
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
        let mut queries: Vec<AttnQuery> = positions.iter().map(|&p| AttnQuery { pos: p as usize, keys: KeySelection::Causal }).collect();
        if max_complete > budget_groups {
            let scores_t = be.index_scores(&iq, idx_comp, max_complete, hi, di)?;
            // the backend may choose the groups itself (no round trip to the host)
            let pos: Vec<usize> = positions.iter().map(|&p| p as usize).collect();
            if let Some(att) = be.attention_topk(&q, kc, vc, &pos, &scores_t, budget_groups, h, hkv, hd, gs, 1.0 / (hd as f32).sqrt())? {
                let att = be.binary(&att, &gate, Binary::Mul, Broadcast::Same)?;
                self.dump(&format!("layer{li}.attn.gated"), &att);
                return be.linear(&att, &w.o);
            }
            let scores = be.to_host_f32(&scores_t)?;
            for (i, q) in queries.iter_mut().enumerate() {
                let cg = complete(q.pos);
                if cg <= budget_groups {
                    continue;
                }
                let row = &scores[i * max_complete..i * max_complete + cg];
                let mut order: Vec<u32> = (0..cg as u32).collect();
                // highest score first; equal scores: lower group first
                order.select_nth_unstable_by(budget_groups - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
                order.truncate(budget_groups);
                q.keys = KeySelection::Groups(Arc::new(order));
            }
        }
        let att = be.attention(&q, kc, vc, &queries, h, hkv, hd, gs, 1.0 / (hd as f32).sqrt())?;
        let att = be.binary(&att, &gate, Binary::Mul, Broadcast::Same)?;
        self.dump(&format!("layer{li}.attn.gated"), &att);
        be.linear(&att, &w.o)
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
        let router_logits = be.linear(x, &w.router)?;
        if timed {
            tm.moe_router += moe_clock(be, tm.gpu_clock, t)?;
        }
        // the backend may route on the device (no round trip to the host);
        // that time counts as the experts'
        let t = Instant::now();
        let on_device = be.moe_routed(x, &router_logits, c.experts_per_token, c.norm_topk_prob, &w.experts)?;
        let routed = match on_device {
            Some(r) => r,
            None => {
                let routes = route(&be.to_host_f32(&router_logits)?, n, c.num_experts, c.experts_per_token, c.norm_topk_prob);
                be.moe_experts(x, &routes, &w.experts)?
            }
        };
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

    /// A copy of a state tensor.
    fn snapshot(&self, t: &Tensor) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = be.zeros(t.dtype, &t.shape)?;
        be.copy_rows(&c, 0, t, 0, t.rows())?;
        Ok(c)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_forward(&self, w: &PleWeights, hs: &Tensor, conv_state: &Tensor, history: &[u32], ids: &[u32], li: usize, save: Option<&mut Vec<ReplayItem>>) -> Result<Tensor> {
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
        if let Some(items) = save {
            items.push(ReplayItem::Ple { li, conv: self.snapshot(conv_state)?, input: gvn.clone() });
        }
        let conv = be.conv1d_causal(&gvn, &w.conv, conv_state, c.ngram_size, true)?;
        be.binary(&gv, &conv, Binary::Add, Broadcast::Same)
    }
}

fn load_mtp(l: &Loader, layers: usize) -> Result<MtpWeights> {
    let d = l.cfg.hidden_size;
    let mut mtp_layers = Vec::new();
    for i in 0..layers {
        let p = format!("mtp.layers.{i}");
        mtp_layers.push((
            l.hyper(&format!("{p}.attn_hyper_connection"), true)?,
            l.attention(&format!("{p}.self_attn"))?,
            l.hyper(&format!("{p}.mlp_hyper_connection"), true)?,
            l.moe(&format!("{p}.mlp"))?,
        ));
    }
    Ok(MtpWeights {
        fc_embedding: l.linear("mtp.fc_embedding", d, d)?,
        fc_hidden: l.linear("mtp.fc_hidden", d, d)?,
        pre_fc_norm_embedding: l.norm_unit("mtp.pre_fc_norm_embedding", d)?,
        pre_fc_norm_hidden: l.norm_unit("mtp.pre_fc_norm_hidden", l.cfg.hc_hidden())?,
        mixer: l.hyper("mtp.hyper_connection_mixer", false)?,
        layers: mtp_layers,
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

/// MoE routing on the host, as the reference does it: softmax (float32) over
/// the bf16 router logits, top-k (ties: lower expert index kept, as the
/// reference does), renormalize (float32), round to bf16.
pub fn route(logits: &[f32], n: usize, experts: usize, k: usize, normalize: bool) -> Vec<Route> {
    let mut routes = Vec::with_capacity(n * k);
    for t in 0..n {
        let row = &logits[t * experts..(t + 1) * experts];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
        let mut idx: Vec<usize> = (0..experts).collect();
        // Equal probabilities are common (the logits are bf16). At the cut-off the
        // reference (torch.topk on CUDA) keeps the lower expert index, so sort ties
        // by index. (Within the chosen 8 its order varies; that only changes the
        // order of an 8-term float32 sum.)
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        idx.truncate(k);
        let total: f32 = idx.iter().map(|&i| probs[i]).sum();
        for (slot, &e) in idx.iter().enumerate() {
            let w = if normalize { probs[e] / total } else { probs[e] };
            routes.push(Route { token: t as u32, slot: slot as u32, expert: e as u32, weight: crate::numerics::round_bf16(w) });
        }
    }
    routes
}
