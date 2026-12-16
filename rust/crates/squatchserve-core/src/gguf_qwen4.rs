//! A GGUF of Qwen4-35B-A3B (architecture `qwen4exp`, e.g. Unsloth's
//! UD-Q4_K_M) presented as a `Checkpoint` under the official tensor names, so
//! the model loads it like Qwen's own checkpoint.
//!
//! Quantized matrices stay as stored (U8 views of the GGUF blocks, marked
//! with their type: `Checkpoint::gguf_type`); the loader turns those into
//! `LinearWeight::Gguf`. What the converter changed is undone here, each
//! relation found by comparing with Qwen's checkpoint (`examples/ggufmatch`):
//! - norms the model applies as `x · (1 + w)` are stored as `1 + w`;
//! - DeltaNet's value heads are stored in the order [repeat][key head]
//!   instead of [key head][repeat] (rows of qkv's v part, z, b and a;
//!   out_proj's input columns; the conv's v channels; A and dt_bias);
//! - `ssm_a` holds `-exp(A_log)`;
//! - fused matrices: qkv + z, b + a, the hyper-connection down + inject,
//!   the indexer's q + k, and the MTP head's embedding + hidden projection
//!   (split along its inputs);
//! - the MTP layer is block `num_layers` (`nextn`).
//! Small float tensors become bf16 (their values came from bf16).

use crate::config::{LayerKind, Qwen4Config};
use crate::error::{Error, Result};
use crate::gguf::{GgmlType, GgufModel, MetaValue, TensorInfo};
use crate::numerics::f32_to_bf16_bits;
use crate::safetensors::{Checkpoint, CheckpointBuilder, StDtype};
use std::path::{Path, PathBuf};

/// The first (or only) part of the GGUF in a model folder, if there is one
/// (vision projectors, `mmproj*.gguf`, are not the model). More than one
/// candidate is an error naming them.
pub fn find_gguf(dir: &Path) -> Result<Option<PathBuf>> {
    let Some(mut v) = gguf_candidates(dir) else { return Ok(None) };
    match v.len() {
        0 => Ok(None),
        1 => Ok(v.pop()),
        _ => Err(Error::model(format!(
            "{} has several GGUF models ({}); keep one per folder",
            dir.display(),
            v.iter().filter_map(|p| p.file_name()?.to_str().map(String::from)).collect::<Vec<_>>().join(", ")
        ))),
    }
}

fn gguf_candidates(dir: &Path) -> Option<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        // regular files (or links to them) only: a pipe would block the load
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            !n.starts_with("mmproj") && (!n.contains("-of-") || n.contains("-00001-of-"))
        })
        .collect();
    v.sort();
    Some(v)
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect()
}

struct B<'a> {
    g: &'a GgufModel,
    files: Vec<usize>,
    b: CheckpointBuilder,
}

impl B<'_> {
    fn t(&self, name: &str) -> Result<(usize, &TensorInfo)> {
        let (p, t) = self.g.locate(name).ok_or_else(|| Error::model(format!("the GGUF has no tensor {name}")))?;
        Self::check_type(name, t.ty)?;
        Ok((self.files[p], t))
    }
    /// `[out, inp]` of a GGUF matrix (stored `[inp, out]`).
    fn dims2(&self, name: &str) -> Result<(usize, usize)> {
        let (_, t) = self.t(name)?;
        match t.dims[..] {
            [i, o] => Ok((o as usize, i as usize)),
            [i] => Ok((1, i as usize)),
            _ => Err(Error::model(format!("{name} is not a matrix ({:?})", t.dims))),
        }
    }
    /// A block type kept as stored for a matrix: those with GPU kernels
    /// (and `gguf::dequantize`). Anything else is refused at load (IQ4_NL
    /// is read only for the host-side n-gram table, see below).
    fn is_quant(ty: GgmlType) -> bool {
        matches!(ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs)
    }
    /// Whether the GPU kernels take rows of `inp` values of `ty` (Q8_0 rows
    /// are read as 4-byte words: an even number of 34-byte blocks).
    fn gpu_rows(ty: GgmlType, inp: usize) -> bool {
        ty.row_bytes(inp as u64).is_some_and(|rb| ty != GgmlType::Q8_0 || rb % 4 == 0)
    }
    /// The types this loader reads: the block types above and plain floats.
    fn check_type(name: &str, ty: GgmlType) -> Result<()> {
        if Self::is_quant(ty) || matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
            Ok(())
        } else {
            Err(Error::model(format!("{name}: GGUF type {} is not supported", ty.name())))
        }
    }
    /// A matrix as stored: quantized blocks, bf16, or float32/16 made bf16.
    fn matrix(&mut self, hf: &str, gg: &str) -> Result<()> {
        self.matrix_rows(hf, gg, 0, None)
    }
    /// Rows `a..b` of a matrix (all when `b` is None).
    fn matrix_rows(&mut self, hf: &str, gg: &str, a: usize, b: Option<usize>) -> Result<()> {
        let (out, inp) = self.dims2(gg)?;
        let b = b.unwrap_or(out);
        if a >= b || b > out {
            return Err(Error::model(format!("{gg}: rows {a}..{b} of {out}")));
        }
        let (file, t) = self.t(gg)?;
        let (ty, off) = (t.ty, t.offset as usize);
        let row = ty.row_bytes(inp as u64).ok_or_else(|| Error::model(format!("{gg}: bad row")))? as usize;
        if Self::is_quant(ty) && Self::gpu_rows(ty, inp) {
            return self.b.quant(&format!("{hf}.weight"), file, ty, b - a, inp, off + a * row);
        }
        if Self::is_quant(ty) {
            // rows the kernels can't take: decoded once, as bf16
            crate::gguf::check_decode(gg, (b - a) as u64 * inp as u64)?;
            let mut vals = vec![0f32; (b - a) * inp];
            crate::gguf::dequantize(ty, &self.g.bytes(gg).expect("located")[a * row..b * row], &mut vals)?;
            return self.b.owned(&format!("{hf}.weight"), StDtype::BF16, &[b - a, inp], &bf16_bytes(&vals));
        }
        if ty == GgmlType::Bf16 {
            return self.b.view(&format!("{hf}.weight"), file, StDtype::BF16, &[b - a, inp], off + a * row, off + b * row);
        }
        let (_, v) = self.g.f32(gg)?;
        self.b.owned(&format!("{hf}.weight"), StDtype::BF16, &[b - a, inp], &bf16_bytes(&v[a * inp..b * inp]))
    }
    /// A quantized matrix with its rows reordered: row `r` of the result is
    /// row `src[r]` of the GGUF tensor `gg` (rows `0..src.len()`).
    fn matrix_perm_rows(&mut self, hf: &str, gg: &str, src: &[usize]) -> Result<()> {
        let (out, inp) = self.dims2(gg)?;
        let (_, t) = self.t(gg)?;
        let ty = t.ty;
        let row = ty.row_bytes(inp as u64).ok_or_else(|| Error::model(format!("{gg}: bad row")))? as usize;
        if src.iter().any(|&r| r >= out) {
            return Err(Error::model(format!("{gg}: row out of range")));
        }
        let bytes = self.g.bytes(gg).expect("located");
        let mut v = Vec::with_capacity(src.len() * row);
        for &r in src {
            v.extend_from_slice(&bytes[r * row..(r + 1) * row]);
        }
        if Self::is_quant(ty) && Self::gpu_rows(ty, inp) {
            self.b.quant_owned(&format!("{hf}.weight"), ty, src.len(), inp, &v)
        } else {
            crate::gguf::check_decode(gg, src.len() as u64 * inp as u64)?;
            let mut vals = vec![0f32; src.len() * inp];
            crate::gguf::dequantize(ty, &v, &mut vals)?;
            self.b.owned(&format!("{hf}.weight"), StDtype::BF16, &[src.len(), inp], &bf16_bytes(&vals))
        }
    }
    /// A quantized matrix with its inputs (columns) rearranged in units of
    /// `unit` inputs (a multiple of the block size): unit `u` of each
    /// result row is unit `src[u]` of the GGUF row; also used to take a
    /// contiguous input range (`src` = a run of units).
    fn matrix_perm_cols(&mut self, hf: &str, gg: &str, unit: usize, src: &[usize]) -> Result<()> {
        let (out, inp) = self.dims2(gg)?;
        let (_, t) = self.t(gg)?;
        let ty = t.ty;
        let (bn, bs) = ty.block();
        if unit == 0 || !inp.is_multiple_of(unit) || src.iter().any(|&u| u >= inp / unit) {
            return Err(Error::model(format!("{gg}: can't rearrange {inp} inputs in units of {unit}")));
        }
        if !unit.is_multiple_of(bn) {
            // the units split blocks: rearrange the decoded values (as bf16)
            let (_, vals) = self.g.f32(gg)?;
            let mut v = Vec::with_capacity(out * src.len() * unit);
            for r in 0..out {
                for &u in src {
                    v.extend_from_slice(&vals[r * inp + u * unit..r * inp + (u + 1) * unit]);
                }
            }
            return self.b.owned(&format!("{hf}.weight"), StDtype::BF16, &[out, src.len() * unit], &bf16_bytes(&v));
        }
        let row = inp / bn * bs;
        let ub = unit / bn * bs;
        let bytes = self.g.bytes(gg).expect("located");
        let new_inp = src.len() * unit;
        let mut v = Vec::with_capacity(out * src.len() * ub);
        for r in 0..out {
            let rb = &bytes[r * row..(r + 1) * row];
            for &u in src {
                v.extend_from_slice(&rb[u * ub..(u + 1) * ub]);
            }
        }
        if Self::is_quant(ty) && Self::gpu_rows(ty, new_inp) {
            self.b.quant_owned(&format!("{hf}.weight"), ty, out, new_inp, &v)
        } else {
            crate::gguf::check_decode(gg, out as u64 * new_inp as u64)?;
            let mut vals = vec![0f32; out * new_inp];
            crate::gguf::dequantize(ty, &v, &mut vals)?;
            self.b.owned(&format!("{hf}.weight"), StDtype::BF16, &[out, new_inp], &bf16_bytes(&vals))
        }
    }
    /// A float vector as bf16 `shape`, minus `shift` (1 for `1 + w` norms),
    /// reordered by `src` when given.
    fn vector(&mut self, hf: &str, gg: &str, shift: f32, shape: &[usize], src: Option<&[usize]>) -> Result<()> {
        let (_, v) = self.g.f32(gg)?;
        let n: usize = shape.iter().product();
        if v.len() != n {
            return Err(Error::model(format!("{gg} has {} values, expected {n}", v.len())));
        }
        let v: Vec<f32> = match src {
            Some(s) => s.iter().map(|&i| v[i] - shift).collect(),
            None => v.iter().map(|x| x - shift).collect(),
        };
        self.b.owned(hf, StDtype::BF16, shape, &bf16_bytes(&v))
    }
}

/// Head order: value head `h` of the official layout is value head
/// `src[h]` of the GGUF (see the module docs).
fn v_head_src(k_heads: usize, v_heads: usize) -> Vec<usize> {
    assert!(k_heads > 0 && v_heads.is_multiple_of(k_heads), "config checks the head counts");
    let ratio = v_heads / k_heads;
    (0..v_heads).map(|h| (h % ratio) * k_heads + h / ratio).collect()
}

/// Check the GGUF's sizes against config.json (the GGUF and the config
/// must describe the same model).
fn check_meta(g: &GgufModel, c: &Qwen4Config) -> Result<()> {
    let arch = g.meta("general.architecture").and_then(MetaValue::as_str).unwrap_or("");
    if arch != "qwen4exp" {
        return Err(Error::model(format!("GGUF architecture {arch:?}: only qwen4exp (Qwen4-35B-A3B) is supported")));
    }
    let u = |k: &str| g.meta(&format!("qwen4exp.{k}")).and_then(MetaValue::as_u64);
    let checks: [(&str, usize); 10] = [
        ("embedding_length", c.hidden_size),
        ("block_count", c.num_layers + c.mtp_layers),
        ("expert_count", c.num_experts),
        ("expert_used_count", c.experts_per_token),
        ("expert_feed_forward_length", c.moe_intermediate),
        ("attention.head_count", c.num_heads),
        ("attention.head_count_kv", c.num_kv_heads),
        ("attention.key_length", c.head_dim),
        ("hyper_connection.count", c.hc_count),
        ("hyper_connection.low_rank", c.hc_lowrank),
    ];
    for (k, want) in checks {
        if u(k) != Some(want as u64) {
            return Err(Error::model(format!("GGUF qwen4exp.{k} is {:?}, config.json says {want}", u(k))));
        }
    }
    Ok(())
}

/// The GGUF at `path` (first part) under the official names.
pub fn checkpoint(g: &GgufModel, c: &Qwen4Config) -> Result<Checkpoint> {
    check_meta(g, c)?;
    let mut b = B { g, files: Vec::new(), b: CheckpointBuilder::default() };
    for f in &g.files {
        let i = b.b.add_file(f.clone());
        b.files.push(i);
    }
    let lm = "model.language_model";
    let d = c.hidden_size;
    let hc = c.hc_hidden();
    // token embedding: expanded once to bf16 (lookups stay exact copies)
    {
        let (_, v) = g.f32("token_embd.weight")?;
        if v.len() != c.vocab_size * d {
            return Err(Error::model("token_embd.weight has the wrong size"));
        }
        b.b.owned(&format!("{lm}.embed_tokens.weight"), StDtype::BF16, &[c.vocab_size, d], &bf16_bytes(&v))?;
    }
    b.matrix("lm_head", "output.weight")?;
    let hyper_final = |b: &mut B, hf: &str, gp: &str| -> Result<()> {
        b.vector(&format!("{hf}.hc_norm.weight"), &format!("{gp}_norm.weight"), 1.0, &[hc], None)?;
        b.matrix(&format!("{hf}.input_mix_weight_down"), &format!("{gp}_down.weight"))?;
        b.matrix(&format!("{hf}.input_mix_weight_up"), &format!("{gp}_up.weight"))
    };
    hyper_final(&mut b, &format!("{lm}.hyper_connection_mixer"), "output_hc")?;
    for li in 0..c.num_layers + c.mtp_layers {
        let mtp = li >= c.num_layers;
        let p = if mtp { format!("mtp.layers.{}", li - c.num_layers) } else { format!("{lm}.layers.{li}") };
        let gp = format!("blk.{li}");
        for (side, hcn) in [("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")] {
            let h = format!("{p}.{hcn}");
            b.vector(&format!("{h}.hc_norm.weight"), &format!("{gp}.hc_{side}_norm.weight"), 1.0, &[hc], None)?;
            b.matrix(&format!("{h}.input_mix_weight_up"), &format!("{gp}.hc_{side}_up.weight"))?;
            let di = format!("{gp}.hc_{side}_down_inject.weight");
            if b.dims2(&di)?.0 != c.hc_lowrank + c.hc_count {
                return Err(Error::model(format!("{di}: expected {} rows", c.hc_lowrank + c.hc_count)));
            }
            b.matrix_rows(&format!("{h}.input_mix_weight_down"), &di, 0, Some(c.hc_lowrank))?;
            b.matrix_rows(&format!("{h}.block_inject_weight"), &di, c.hc_lowrank, Some(c.hc_lowrank + c.hc_count))?;
        }
        let kind = if mtp { LayerKind::SparseAttention } else { c.layer_kinds[li] };
        match kind {
            LayerKind::LinearAttention => {
                let la = format!("{p}.linear_attn");
                let (kh, vh, kdim, vdim) = (c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim);
                let kd = kh * kdim;
                let vd = vh * vdim;
                let hs = v_head_src(kh, vh);
                // rows of q, k as stored; v and z by head
                let qkvz = format!("{gp}.attn_qkv_gate.weight");
                if b.dims2(&qkvz)?.0 != 2 * kd + 2 * vd {
                    return Err(Error::model(format!("{qkvz}: expected {} rows", 2 * kd + 2 * vd)));
                }
                let mut rows: Vec<usize> = (0..2 * kd).collect();
                for &h in &hs {
                    rows.extend(2 * kd + h * vdim..2 * kd + (h + 1) * vdim);
                }
                b.matrix_perm_rows(&format!("{la}.in_proj_qkv"), &qkvz, &rows)?;
                let zrows: Vec<usize> = hs.iter().flat_map(|&h| 2 * kd + vd + h * vdim..2 * kd + vd + (h + 1) * vdim).collect();
                b.matrix_perm_rows(&format!("{la}.in_proj_z"), &qkvz, &zrows)?;
                let ba = format!("{gp}.ssm_beta_alpha.weight");
                b.matrix_perm_rows(&format!("{la}.in_proj_b"), &ba, &hs)?;
                b.matrix_perm_rows(&format!("{la}.in_proj_a"), &ba, &hs.iter().map(|&h| vh + h).collect::<Vec<_>>())?;
                b.matrix_perm_cols(&format!("{la}.out_proj"), &format!("{gp}.ssm_out.weight"), vdim, &hs)?;
                // conv [channels, kernel]: q, k channels as stored, v by head
                let (_, conv) = g.f32(&format!("{gp}.ssm_conv1d.weight"))?;
                let kern = c.lin_conv_kernel;
                let ch = 2 * kd + vd;
                if conv.len() != ch * kern {
                    return Err(Error::model(format!("{gp}.ssm_conv1d.weight has the wrong size")));
                }
                let mut chans: Vec<usize> = (0..2 * kd).collect();
                for &h in &hs {
                    chans.extend(2 * kd + h * vdim..2 * kd + (h + 1) * vdim);
                }
                let cv: Vec<f32> = chans.iter().flat_map(|&s| conv[s * kern..(s + 1) * kern].to_vec()).collect();
                b.b.owned(&format!("{la}.conv1d.weight"), StDtype::BF16, &[ch, 1, kern], &bf16_bytes(&cv))?;
                let (_, a) = g.f32(&format!("{gp}.ssm_a"))?;
                if a.len() != vh || a.iter().any(|&x| !(x < 0.0)) {
                    return Err(Error::model(format!("{gp}.ssm_a: expected {vh} negative values")));
                }
                let alog: Vec<f32> = hs.iter().map(|&h| (-a[h]).ln()).collect();
                b.b.owned(&format!("{la}.A_log"), StDtype::BF16, &[vh], &bf16_bytes(&alog))?;
                b.vector(&format!("{la}.dt_bias"), &format!("{gp}.ssm_dt.bias"), 0.0, &[vh], Some(&hs))?;
                b.vector(&format!("{la}.norm.weight"), &format!("{gp}.ssm_norm.weight"), 0.0, &[vdim], None)?;
            }
            LayerKind::SparseAttention => {
                let sa = format!("{p}.self_attn");
                for (gg, h) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")] {
                    b.matrix(&format!("{sa}.{h}"), &format!("{gp}.{gg}.weight"))?;
                }
                b.vector(&format!("{sa}.q_norm.weight"), &format!("{gp}.attn_q_norm.weight"), 1.0, &[c.head_dim], None)?;
                b.vector(&format!("{sa}.k_norm.weight"), &format!("{gp}.attn_k_norm.weight"), 1.0, &[c.head_dim], None)?;
                let ihd = c.indexer_head_dim;
                b.vector(&format!("{sa}.indexer.q_layernorm.weight"), &format!("{gp}.indexer.q_norm.weight"), 1.0, &[ihd], None)?;
                b.vector(&format!("{sa}.indexer.k_layernorm.weight"), &format!("{gp}.indexer.k_norm.weight"), 1.0, &[ihd], None)?;
                // index_qk_proj = [q rows; k rows]
                let (_, q) = g.f32(&format!("{gp}.indexer.q_proj.weight"))?;
                let (_, k) = g.f32(&format!("{gp}.indexer.k_proj.weight"))?;
                let rows = (c.indexer_heads + c.indexer_kv_heads) * ihd;
                if q.len() + k.len() != rows * d {
                    return Err(Error::model(format!("{gp}.indexer: q and k projections have the wrong size")));
                }
                let mut qk = q;
                qk.extend(k);
                b.b.owned(&format!("{sa}.indexer.index_qk_proj.weight"), StDtype::BF16, &[rows, d], &bf16_bytes(&qk))?;
            }
        }
        let m = format!("{p}.mlp");
        b.matrix(&format!("{m}.gate"), &format!("{gp}.ffn_gate_inp.weight"))?;
        b.matrix(&format!("{m}.shared_expert_gate"), &format!("{gp}.ffn_gate_inp_shexp.weight"))?;
        for (gg, h) in [("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")] {
            b.matrix(&format!("{m}.shared_expert.{h}"), &format!("{gp}.ffn_{gg}_shexp.weight"))?;
            let en = format!("{gp}.ffn_{gg}_exps.weight");
            let (file, t) = b.t(&en)?;
            let (ty, off) = (t.ty, t.offset as usize);
            let [inp, out, ne] = t.dims[..] else { return Err(Error::model(format!("{en} is not [in, out, experts]"))) };
            let (inp, out, ne) = (inp as usize, out as usize, ne as usize);
            if ne != c.num_experts || !B::is_quant(ty) || !B::gpu_rows(ty, inp) {
                return Err(Error::model(format!(
                    "{en}: {ne} experts of {} with rows of {inp} (expected {} experts of a supported type; Q8_0 rows need an even number of blocks)",
                    ty.name(),
                    c.num_experts
                )));
            }
            let row = ty.row_bytes(inp as u64).ok_or_else(|| Error::model(format!("{en}: bad row")))? as usize;
            for e in 0..ne {
                b.b.quant(&format!("{m}.experts.{e}.{h}.weight"), file, ty, out, inp, off + e * out * row)?;
            }
        }
        if mtp {
            b.vector("mtp.pre_fc_norm_embedding.weight", &format!("{gp}.nextn.enorm.weight"), 1.0, &[d], None)?;
            b.vector("mtp.pre_fc_norm_hidden.weight", &format!("{gp}.nextn.hnorm.weight"), 1.0, &[hc], None)?;
            hyper_final(&mut b, "mtp.hyper_connection_mixer", &format!("{gp}.nextn.hc_head"))?;
            // eh_proj: inputs [embedding | hidden]
            let eh = format!("{gp}.nextn.eh_proj.weight");
            let (_, inp) = b.dims2(&eh)?;
            let half = inp / 2;
            let (_, t) = b.t(&eh)?;
            let unit = t.ty.block().0.max(1);
            if inp != 2 * d || !half.is_multiple_of(unit) {
                return Err(Error::model(format!("{eh}: {inp} inputs, expected 2 x {d} in whole blocks")));
            }
            let units = half / unit;
            b.matrix_perm_cols("mtp.fc_embedding", &eh, unit, &(0..units).collect::<Vec<_>>())?;
            b.matrix_perm_cols("mtp.fc_hidden", &eh, unit, &(units..2 * units).collect::<Vec<_>>())?;
        }
    }
    // the n-gram projection layers (the table itself: `NgramTable::load_gguf`)
    for &li in &c.ple_layers {
        let p = format!("{lm}.layers.{li}.ple");
        let gp = format!("blk.{li}");
        b.matrix(&format!("{p}.key_proj"), &format!("{gp}.ple_key.weight"))?;
        b.matrix(&format!("{p}.value_proj"), &format!("{gp}.ple_value.weight"))?;
        for n in ["norm_key", "norm_query", "norm_conv"] {
            b.vector(&format!("{p}.{n}.weight"), &format!("{gp}.ple_{n}.weight"), 1.0, &[hc], None)?;
        }
        let (_, conv) = g.f32(&format!("{gp}.ple_conv1d.weight"))?;
        b.b.owned(&format!("{p}.conv1d.weight"), StDtype::BF16, &[hc, 1, c.ple_conv_kernel], &bf16_bytes(&conv))?;
        // the table, as raw rows
        let tn = "per_layer_token_embd.weight";
        let (part, t) = g.locate(tn).ok_or_else(|| Error::model(format!("the GGUF has no tensor {tn}")))?;
        let file = b.files[part];
        let (ty, off) = (t.ty, t.offset as usize);
        // decoded on the host, row by row
        if !matches!(ty, GgmlType::Iq4Nl | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs) {
            return Err(Error::model(format!("{tn}: GGUF type {} is not supported", ty.name())));
        }
        let [hd, rows] = t.dims[..] else { return Err(Error::model("per_layer_token_embd.weight is not a matrix")) };
        b.b.quant(&format!("{p}.ple_embedding.gguf_table.weight"), file, ty, rows as usize, hd as usize, off)?;
    }
    Ok(b.b.build())
}

#[cfg(test)]
mod tests {
    #[test]
    fn head_order() {
        // GGUF head i = r * 16 + g holds official head g * 2 + r
        let s = super::v_head_src(16, 32);
        assert_eq!(&s[..4], &[0, 16, 1, 17]);
        assert_eq!(s[31], 31);
    }
}
