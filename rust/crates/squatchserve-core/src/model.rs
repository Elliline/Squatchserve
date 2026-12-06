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
use crate::safetensors::{Checkpoint, StDtype};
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

/// The MTP (multi-token prediction) head's weights. Loaded and checked so
/// the full checkpoint layout is covered; drafting with it is not wired up
/// yet (see HANDOFF.md).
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
    /// How the checkpoint's bf16 matrices are kept (the FP8 experts stay FP8).
    pub weights: WeightFormat,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { load_mtp: true, weights: WeightFormat::Bf16 }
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
}

impl Loader<'_> {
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
        let mut v = self.ck.get(name)?;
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

    /// A linear weight `[out, in]`: bf16 (quantized if `weights` says so),
    /// or FP8 with a `weight_scale_inv`.
    fn linear(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        if let Some((bits, group)) = self.weights.quant() {
            let v = self.ck.get(&format!("{prefix}.weight"))?;
            if v.dtype == StDtype::BF16 && v.shape == [out, inp] && inp % group == 0 {
                return self.converted_int(prefix, out, inp, bits, group, || quantize_int(v.bytes(), out, inp, bits, group));
            }
        }
        if self.weights == WeightFormat::Fp8 {
            let v = self.ck.get(&format!("{prefix}.weight"))?;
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
            let v = self.ck.get(&format!("{prefix}.weight"))?;
            if v.dtype == StDtype::F8E4M3 {
                let block = self.cfg.fp8_block.ok_or_else(|| Error::model(format!("{prefix} is FP8 but config.json has no FP8 block size")))?;
                let sv = self.ck.get(&format!("{prefix}.weight_scale_inv"))?;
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

    /// `linear`, never quantized.
    fn linear_exact(&self, prefix: &str, out: usize, inp: usize) -> Result<LinearWeight> {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.weight_scale_inv");
        let v = self.ck.get(&wname)?;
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

    fn hyper(&self, prefix: &str, combine: bool) -> Result<HyperWeights> {
        let c = self.cfg;
        let hc = c.hc_hidden();
        Ok(HyperWeights {
            norm: self.norm(&format!("{prefix}.hc_norm"), hc)?,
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
            q_norm: self.norm(&format!("{p}.q_norm"), hd)?,
            k_norm: self.norm(&format!("{p}.k_norm"), hd)?,
            idx_qk: self.linear(&format!("{p}.indexer.index_qk_proj"), (c.indexer_heads + c.indexer_kv_heads) * c.indexer_head_dim, d)?,
            idx_q_norm: self.norm(&format!("{p}.indexer.q_layernorm"), c.indexer_head_dim)?,
            idx_k_norm: self.norm(&format!("{p}.indexer.k_layernorm"), c.indexer_head_dim)?,
        })
    }

    /// `small`: the 4-bit format may convert these experts' gate and up.
    fn moe(&self, p: &str, small: bool) -> Result<MoeWeights> {
        let c = self.cfg;
        let d = c.hidden_size;
        let mut experts = Vec::with_capacity(c.num_experts);
        for e in 0..c.num_experts {
            let ep = format!("{p}.experts.{e}");
            experts.push(Expert {
                gate: self.expert_linear(&format!("{ep}.gate_proj"), c.moe_intermediate, d, !small)?,
                up: self.expert_linear(&format!("{ep}.up_proj"), c.moe_intermediate, d, !small)?,
                down: self.expert_linear(&format!("{ep}.down_proj"), d, c.moe_intermediate, true)?,
            });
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

    fn ple(&self, layer: usize, ple_index: usize) -> Result<PleWeights> {
        let c = self.cfg;
        let p = format!("model.language_model.layers.{layer}.ple");
        let hc = c.hc_hidden();
        Ok(PleWeights {
            table: NgramTable::load(self.ck, c, layer, ple_index)?,
            key: self.linear(&format!("{p}.key_proj"), hc, c.ple_embed_dim)?,
            value: self.linear(&format!("{p}.value_proj"), c.hidden_size, c.ple_embed_dim)?,
            norm_key: self.norm(&format!("{p}.norm_key"), hc)?,
            norm_query: self.norm(&format!("{p}.norm_query"), hc)?,
            norm_conv: self.norm(&format!("{p}.norm_conv"), hc)?,
            conv: self.tensor(&format!("{p}.conv1d.weight"), &[hc, c.ple_conv_kernel], DType::BF16)?,
        })
    }
}

/// Per-sequence caches.
pub struct SeqState {
    /// Tokens processed so far (the n-gram table needs the last few).
    pub tokens: Vec<u32>,
    capacity: usize,
    layers: Vec<LayerState>,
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

/// What a forward pass keeps besides the cache updates (MTP drafting and
/// verification need more than the last token's logits).
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardOpts {
    /// Logits for every new token, not only the last.
    pub all_logits: bool,
    /// The hc-wide residual stream `[n, hc·hidden]` after the last layer
    /// (before the final mixer): what the MTP head reads.
    pub residuals: bool,
    /// Keep what `Model::commit` needs to roll the recurrent state back to
    /// fewer of the new tokens.
    pub undo: bool,
}

pub struct ForwardOut {
    /// float32 copies of the bf16 logits: `[vocab]` for the last token, or
    /// `[n · vocab]` (row by row) with `all_logits`.
    pub logits: Vec<f32>,
    pub residuals: Option<Tensor>,
    pub undo: Option<Undo>,
}

/// The state a speculative forward pass changed, to keep only some of its
/// tokens (see `Model::commit`). Attention caches need nothing: their rows
/// are indexed by position, so the next pass simply overwrites the rejected
/// ones. Recurrent state (DeltaNet, convolutions) is rebuilt from a copy
/// taken before the pass plus the inputs of the kept tokens.
pub struct Undo {
    p0: usize,
    n: usize,
    layers: Vec<UndoLayer>,
}

#[derive(Default)]
struct UndoLayer {
    /// DeltaNet: conv state before, conv inputs, recurrent state before,
    /// and the delta rule's inputs (qkv after the convolution, g, beta).
    conv_old: Option<Tensor>,
    conv_in: Option<Tensor>,
    rec_old: Option<Tensor>,
    qkv: Option<Tensor>,
    g: Option<Tensor>,
    beta: Option<Tensor>,
    /// n-gram (PLE) convolution: state before and its inputs.
    ple_old: Option<Tensor>,
    ple_in: Option<Tensor>,
}

/// The MTP head's own attention caches (one full-attention layer). Row `q`
/// holds the head's keys for (main residual at position q, token q+1).
pub struct MtpState {
    capacity: usize,
    layers: Vec<(Tensor, Tensor, Tensor, Tensor)>,
}

/// Wall time spent in each part of a forward pass (for the speed report).
#[derive(Debug, Default, Clone)]
pub struct Timings {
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
        // the cache of converted weights (lossy formats only)
        use crate::weight_cache as wc;
        let mut cache_note = String::new();
        let mut cache = None;
        let mut writer = None;
        let mut ident = None;
        if opts.weights != WeightFormat::Bf16 && wc::enabled() {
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
        };
        let d = cfg.hidden_size;
        let embed = l.tensor("model.language_model.embed_tokens.weight", &[cfg.vocab_size, d], DType::BF16)?;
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
        let mtp = if opts.load_mtp && cfg.mtp_layers > 0 {
            let mut mtp_layers = Vec::new();
            for i in 0..cfg.mtp_layers {
                let p = format!("mtp.layers.{i}");
                mtp_layers.push((
                    l.hyper(&format!("{p}.attn_hyper_connection"), true)?,
                    l.attention(&format!("{p}.self_attn"))?,
                    l.hyper(&format!("{p}.mlp_hyper_connection"), true)?,
                    l.moe(&format!("{p}.mlp"), false)?,
                ));
            }
            Some(MtpWeights {
                fc_embedding: l.linear("mtp.fc_embedding", d, d)?,
                fc_hidden: l.linear("mtp.fc_hidden", d, d)?,
                pre_fc_norm_embedding: l.norm("mtp.pre_fc_norm_embedding", d)?,
                pre_fc_norm_hidden: l.norm("mtp.pre_fc_norm_hidden", cfg.hc_hidden())?,
                mixer: l.hyper("mtp.hyper_connection_mixer", false)?,
                layers: mtp_layers,
            })
        } else {
            None
        };
        let inv_freq = cfg.inv_freq();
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
        Ok(Model { cfg, backend, embed, layers, final_hc, lm_head, inv_freq, mtp, load_seconds: t0.elapsed().as_secs_f64(), weights: opts.weights, dump, weight_cache: cache_note })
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
        Ok(SeqState { tokens: Vec::new(), capacity, layers })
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
    pub fn forward(&self, st: &mut SeqState, ids: &[u32], timings: Option<&mut Timings>) -> Result<Vec<f32>> {
        Ok(self.forward_ex(st, ids, ForwardOpts::default(), timings)?.logits)
    }

    /// `forward` keeping more (see `ForwardOpts`).
    pub fn forward_ex(&self, st: &mut SeqState, ids: &[u32], opts: ForwardOpts, timings: Option<&mut Timings>) -> Result<ForwardOut> {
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
        let clock = |t: &mut f64, start: Instant| {
            if timed {
                be.synchronize().ok();
                *t += start.elapsed().as_secs_f64();
            }
        };

        let t = Instant::now();
        let h = be.embedding(&self.embed, ids)?;
        self.dump("embed", &h);
        let mut hs = be.tile_cols(&h, c.hc_count)?;
        clock(&mut tm.embed, t);
        let mut undo: Option<Undo> = opts.undo.then(|| Undo { p0, n, layers: Vec::with_capacity(self.layers.len()) });

        for (li, layer) in self.layers.iter().enumerate() {
            let ls = &mut st.layers[li];
            let mut ul = UndoLayer::default();
            if li > 0 {
                if let Some(h) = self.debug_feed(&format!("layer{}.out", li - 1))? {
                    hs = h;
                }
            }
            if let Some(ple) = &layer.ple {
                let t = Instant::now();
                let pc = ls.ple_conv.as_ref().expect("ple state");
                if undo.is_some() {
                    ul.ple_old = Some(self.copy_tensor(pc)?);
                }
                let (add, conv_in) = self.ple_forward(ple, &hs, pc, &st.tokens, ids)?;
                if undo.is_some() {
                    ul.ple_in = Some(conv_in);
                }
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
                    if undo.is_some() {
                        ul.conv_old = Some(self.copy_tensor(conv)?);
                        ul.rec_old = Some(self.copy_tensor(rec)?);
                    }
                    let (y, saved) = self.deltanet(w, &x, conv, rec, li)?;
                    if undo.is_some() {
                        let (conv_in, qkv, g, beta) = saved;
                        (ul.conv_in, ul.qkv, ul.g, ul.beta) = (Some(conv_in), Some(qkv), Some(g), Some(beta));
                    }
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
            if let Some(u) = undo.as_mut() {
                u.layers.push(ul);
            }
        }
        st.tokens.extend_from_slice(ids);
        let residuals = opts.residuals.then(|| hs.clone());

        // Only the last token's logits are needed (unless all were asked for).
        let t = Instant::now();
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
        Ok(ForwardOut { logits: out, residuals, undo })
    }

    fn copy_tensor(&self, t: &Tensor) -> Result<Tensor> {
        self.rows_of(t, 0, t.rows())
    }

    /// Rows `start .. start+count` of `t` as a new tensor.
    fn rows_of(&self, t: &Tensor, start: usize, count: usize) -> Result<Tensor> {
        let be = self.backend.as_ref();
        // a whole copy keeps the shape (3-D states); a slice is [count, cols]
        let shape = if start == 0 && count == t.rows() { t.shape.clone() } else { vec![count, t.cols()] };
        let out = be.zeros(t.dtype, &shape)?;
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
        let fresh = be.zeros(old.dtype, &old.shape)?;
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

    /// Keep only the first `keep` tokens of the pass `undo` came from (MTP
    /// verification rejected the rest): the sequence continues as if only
    /// those had been run. `keep` must be at least 1. Not atomic: after an
    /// error the state is half rolled back, so the sequence must be dropped.
    pub fn commit(&self, st: &mut SeqState, undo: Undo, keep: usize) -> Result<()> {
        if keep == 0 || st.pos() != undo.p0 + undo.n || undo.layers.len() != self.layers.len() {
            return Err(Error::invalid("commit: this undo record doesn't belong to the last forward pass"));
        }
        if keep >= undo.n {
            return Ok(());
        }
        let be = self.backend.as_ref();
        let c = &self.cfg;
        st.tokens.truncate(undo.p0 + keep);
        for (ls, ul) in st.layers.iter_mut().zip(&undo.layers) {
            if let (Some(old), Some(inp), Some(pc)) = (&ul.ple_old, &ul.ple_in, ls.ple_conv.as_ref()) {
                self.restore_conv(pc, old, inp, keep)?;
            }
            if let LayerCache::Linear { conv, rec } = &ls.cache {
                let (Some(conv_old), Some(conv_in), Some(rec_old), Some(qkv), Some(g), Some(beta)) = (&ul.conv_old, &ul.conv_in, &ul.rec_old, &ul.qkv, &ul.g, &ul.beta) else {
                    return Err(Error::backend("commit: missing DeltaNet undo data"));
                };
                self.restore_conv(conv, conv_old, conv_in, keep)?;
                be.copy_rows(rec, 0, rec_old, 0, rec.rows())?;
                // replay the kept tokens through the delta rule (output not needed)
                let q = self.rows_of(qkv, 0, keep)?;
                let gg = self.rows_of(g, 0, keep)?;
                let bb = self.rows_of(beta, 0, keep)?;
                be.delta_rule(&q, &gg, &bb, rec, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim)?;
            }
        }
        Ok(())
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

    /// The MTP head's caches, or None if the head isn't loaded.
    pub fn new_mtp_state(&self, capacity: usize) -> Result<Option<MtpState>> {
        let Some(mtp) = &self.mtp else { return Ok(None) };
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let capacity = capacity.max(1).next_multiple_of(c.indexer_group);
        let mut layers = Vec::new();
        for _ in &mtp.layers {
            layers.push((
                be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                be.zeros(DType::BF16, &[capacity, c.num_kv_heads * c.head_dim])?,
                be.zeros(DType::BF16, &[capacity, c.indexer_head_dim])?,
                be.zeros(DType::BF16, &[capacity / c.indexer_group, c.indexer_head_dim])?,
            ));
        }
        Ok(Some(MtpState { capacity, layers }))
    }

    /// The MTP head on `m` rows: row i pairs the residual `h[i]` (main model
    /// or the head's own previous output) at position `p0 + i` with the
    /// following token `next[i]`, and fills the head's cache row `p0 + i`.
    /// Returns the logits for the token after `next[m-1]` (a draft) and the
    /// head's residual for that last row (input to the next draft step).
    pub fn mtp_forward(&self, ms: &mut MtpState, h: &Tensor, next: &[u32], p0: usize) -> Result<(Vec<f32>, Tensor)> {
        let mtp = self.mtp.as_ref().ok_or_else(|| Error::invalid("the MTP head isn't loaded"))?;
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let (m, d, hc, eps) = (next.len(), c.hidden_size, c.hc_count, c.rms_norm_eps);
        if m == 0 || h.rows() != m || h.cols() != c.hc_hidden() {
            return Err(Error::invalid("mtp_forward: residual rows don't match the tokens"));
        }
        if let Some(&bad) = next.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary")));
        }
        // grow the head's caches if needed
        if p0 + m > ms.capacity {
            let g = c.indexer_group;
            let new_cap = (p0 + m).max(ms.capacity * 2).next_multiple_of(g);
            for (k, v, ir, ic) in ms.layers.iter_mut() {
                let grow = |t: &Tensor, rows: usize, used: usize| -> Result<Tensor> {
                    let n = be.zeros(t.dtype, &[rows, t.cols()])?;
                    if used > 0 {
                        be.copy_rows(&n, 0, t, 0, used)?;
                    }
                    Ok(n)
                };
                let used = p0.min(ms.capacity);
                *k = grow(k, new_cap, used)?;
                *v = grow(v, new_cap, used)?;
                *ir = grow(ir, new_cap, used)?;
                *ic = grow(ic, new_cap / g, used / g)?;
            }
            ms.capacity = new_cap;
        }
        // input: per stream s, fc_embedding(norm(emb(next))) + fc_hidden(norm(h)_s)
        let e = be.rms_norm(&be.embedding(&self.embed, next)?, &mtp.pre_fc_norm_embedding, d, eps, true)?;
        let fe = be.tile_cols(&be.linear(&e, &mtp.fc_embedding)?, hc)?;
        let hn = be.rms_norm(h, &mtp.pre_fc_norm_hidden, c.hc_hidden(), eps, true)?;
        let streams = Tensor::new(hn.dtype, vec![m * hc, d], hn.buf.clone());
        let fh = be.linear(&streams, &mtp.fc_hidden)?;
        let fh = Tensor::new(fh.dtype, vec![m, hc * d], fh.buf.clone());
        let mut hs = be.binary(&fh, &fe, Binary::Add, Broadcast::Same)?;
        let positions: Vec<u32> = (p0..p0 + m).map(|p| p as u32).collect();
        let mut tm = Timings::default();
        let li = self.layers.len();
        for ((attn_hc, attn, mlp_hc, moe), (k, v, ir, ic)) in mtp.layers.iter().zip(ms.layers.iter()) {
            let (x, iw) = self.hc_read(attn_hc, &hs)?;
            let y = self.attention(attn, &x, &positions, p0, k, v, ir, ic, li)?;
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
            let (x, iw) = self.hc_read(mlp_hc, &hs)?;
            let y = self.moe(moe, &x, &mut tm, false, li)?;
            hs = be.hc_inject(&hs, &y, iw.as_ref().expect("inject weights"))?;
        }
        let last = if m == 1 { hs } else { self.rows_of(&hs, m - 1, 1)? };
        let (x, _) = self.hc_read(&mtp.mixer, &last)?;
        let logits = be.to_host_f32(&be.linear(&x, &self.lm_head)?)?;
        Ok((logits, last))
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
        let m = be.linear(&normed, &w.down)?;
        let m = be.unary_chain(&m, &[Unary::Scale(1.0 / s), Unary::Silu])?;
        let u = be.linear(&m, &w.up)?;
        let u = be.unary(&u, Unary::Sigmoid)?;
        let x = be.hc_mix(&normed, &u, c.hc_count)?;
        let iw = match &w.inject {
            Some(inj) => {
                let iw = be.linear(&normed, inj)?;
                Some(be.unary_chain(&iw, &[Unary::Scale(1.0 / s), Unary::Sigmoid, Unary::Scale(2.0)])?)
            }
            None => None,
        };
        Ok((x, iw))
    }

    /// Returns the output and (conv input, delta-rule qkv, g, beta) for `Undo`.
    #[allow(clippy::type_complexity)]
    fn deltanet(&self, w: &DeltaNetWeights, x: &Tensor, conv_state: &Tensor, rec: &Tensor, li: usize) -> Result<(Tensor, (Tensor, Tensor, Tensor, Tensor))> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let qkv_in = be.linear(x, &w.in_qkv)?;
        self.dump(&format!("layer{li}.dn.qkv"), &qkv_in);
        let z = be.linear(x, &w.in_z)?;
        let b = be.linear(x, &w.in_b)?;
        let a = be.linear(x, &w.in_a)?;
        let qkv = be.conv1d_causal(&qkv_in, &w.conv, conv_state, 1, true)?;
        let (g, beta) = be.deltanet_gates(&a, &b, &w.a_log, &w.dt_bias)?;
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
        let c = &self.cfg;
        let (h, hkv, hd, rot) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim);
        let n = positions.len();
        let eps = c.rms_norm_eps;

        let qg = be.linear(x, &w.q)?;
        let q = be.strided_cols(&qg, h, 2 * hd, 0, hd)?;
        let gate = be.strided_cols(&qg, h, 2 * hd, hd, hd)?;
        let q = be.rms_norm(&q, &w.q_norm, hd, eps, true)?;
        let k = be.rms_norm(&be.linear(x, &w.k)?, &w.k_norm, hd, eps, true)?;
        let v = be.linear(x, &w.v)?;
        let q = be.rope(&q, positions, hd, rot, &self.inv_freq)?;
        let k = be.rope(&k, positions, hd, rot, &self.inv_freq)?;
        be.copy_rows(kc, p0, &k, 0, n)?;
        be.copy_rows(vc, p0, &v, 0, n)?;

        // Indexer: compressed keys for each finished group of `gs` tokens.
        let (hi, di, gs) = (c.indexer_heads, c.indexer_head_dim, c.indexer_group);
        let qk = be.linear(x, &w.idx_qk)?;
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
            let scores = be.to_host_f32(&be.index_scores(&iq, idx_comp, max_complete, hi, di)?)?;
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
        let gate = be.unary(&gate, Unary::Sigmoid)?;
        let att = be.binary(&att, &gate, Binary::Mul, Broadcast::Same)?;
        self.dump(&format!("layer{li}.attn.gated"), &att);
        be.linear(&att, &w.o)
    }

    fn moe(&self, w: &MoeWeights, x: &Tensor, tm: &mut Timings, timed: bool, li: usize) -> Result<Tensor> {
        let be = self.backend.as_ref();
        let c = &self.cfg;
        let n = x.rows();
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
            be.synchronize()?;
            tm.moe_experts += t.elapsed().as_secs_f64();
        }
        let t = Instant::now();
        let sg = be.unary(&be.linear(x, &w.sh_gate_w)?, Unary::Sigmoid)?;
        let sh = be.swiglu(&be.linear(x, &w.sh_gate)?, &be.linear(x, &w.sh_up)?)?;
        let sh = be.linear(&sh, &w.sh_down)?;
        self.dump(&format!("layer{li}.moe.shared"), &sh);
        let sh = be.binary(&sh, &sg, Binary::Mul, Broadcast::RowScalar)?;
        let y = be.binary(&routed, &sh, Binary::Add, Broadcast::Same)?;
        if timed {
            be.synchronize()?;
            tm.moe_shared += t.elapsed().as_secs_f64();
        }
        Ok(y)
    }

    /// Returns the n-gram addition and the convolution's input (for `Undo`).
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
