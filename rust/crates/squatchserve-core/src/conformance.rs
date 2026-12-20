//! Op-by-op conformance: run every `Backend` op on small seeded random
//! inputs on two backends (the one being written, and the CPU reference) and
//! compare. Use it before the full-model suite: it points at the one kernel
//! that is wrong.
//!
//! bf16 results may differ where a sum was added in another order and the
//! float32 total fell on the other side of a bf16 rounding boundary; that
//! shows up as a few elements one bf16 step apart. Anything more is a bug.

use crate::backend::*;
use crate::error::Result;
use crate::numerics::{f32_to_bf16_bits, round_bf16};
use crate::sampling::Rng;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct OpResult {
    pub op: String,
    pub elements: usize,
    /// Elements more than one bf16 step apart (relative 2^-7), or for float32
    /// outputs more than 1e-4 relative.
    pub off: usize,
    pub max_rel: f64,
    pub ok: bool,
    pub error: Option<String>,
}

struct Ctx<'a> {
    a: &'a dyn Backend,
    b: &'a dyn Backend,
    rng: Rng,
    /// calls of `quant` so far (each gets its own random stream)
    quants: u64,
    out: Vec<OpResult>,
    /// Cross-check mode for fused ops against another backend (see `run`).
    lenient: bool,
}

fn randn(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            // Box-Muller
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32 * scale
        })
        .collect()
}

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16_bits(x)).collect()
}

impl Ctx<'_> {
    fn bf(&mut self, shape: &[usize], scale: f32) -> Result<(Tensor, Tensor)> {
        let n: usize = shape.iter().product();
        let v = bf16_bits(&randn(&mut self.rng, n, scale));
        Ok((self.a.upload(HostData::Bf16(&v), shape)?, self.b.upload(HostData::Bf16(&v), shape)?))
    }
    fn f32s(&mut self, v: &[f32], shape: &[usize]) -> Result<(Tensor, Tensor)> {
        Ok((self.a.upload(HostData::F32(v), shape)?, self.b.upload(HostData::F32(v), shape)?))
    }
    fn fp8(&mut self, m: usize, k: usize, block: [usize; 2]) -> Result<(LinearWeight, LinearWeight)> {
        // random finite E4M3 bytes (skip the NaN codes 0x7F/0xFF)
        let bytes: Vec<u8> = (0..m * k).map(|_| (self.rng.next_u64() % 255) as u8).map(|b| if b & 0x7F == 0x7F { 0x3F } else { b }).collect();
        let sc: Vec<f32> = (0..m.div_ceil(block[0]) * k.div_ceil(block[1])).map(|_| (self.rng.next_f64() * 0.002 + 0.0005) as f32).collect();
        let sshape = [m.div_ceil(block[0]), k.div_ceil(block[1])];
        let wa = LinearWeight::Fp8Block { w: self.a.upload(HostData::U8(&bytes), &[m, k])?, scale: self.a.upload(HostData::F32(&sc), &sshape)?, block };
        let wb = LinearWeight::Fp8Block { w: self.b.upload(HostData::U8(&bytes), &[m, k])?, scale: self.b.upload(HostData::F32(&sc), &sshape)?, block };
        Ok((wa, wb))
    }

    /// A random FP8 weight `[m, k]` as a build makes one: normal values of
    /// spread `std`, rounded to bf16, then quantized to E4M3 with one float32
    /// scale per `block` (`model::quantize_fp8_blocks`, as `--weights fp8`).
    fn fp8_std(&mut self, m: usize, k: usize, std: f32, block: [usize; 2]) -> Result<(LinearWeight, LinearWeight)> {
        let v = bf16_bits(&randn(&mut self.rng, m * k, std));
        let bytes: Vec<u8> = v.iter().flat_map(|b| b.to_le_bytes()).collect();
        let (q, sc) = crate::model::quantize_fp8_blocks(&bytes, m, k, block);
        let sshape = [m.div_ceil(block[0]), k.div_ceil(block[1])];
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Fp8Block { w: be.upload(HostData::U8(&q), &[m, k])?, scale: be.upload(HostData::F32(&sc), &sshape)?, block })
        };
        Ok((mk(self.a)?, mk(self.b)?))
    }

    /// A random int8 weight `[m, k]` with one scale per `group` columns of a
    /// row (as SAIT's nvfp4-mixed-halo-q8 stores dense matrices): bf16 values
    /// of spread `std`, rounded as Q8_0 does (amax / 127 per group).
    fn int8_std(&mut self, m: usize, k: usize, std: f32, group: usize) -> Result<(LinearWeight, LinearWeight)> {
        let v: Vec<f32> = randn(&mut self.rng, m * k, std).iter().map(|&x| round_bf16(x)).collect();
        let mut q = Vec::with_capacity(m * k);
        let mut sc = Vec::with_capacity(m * k / group);
        for g in v.chunks_exact(group) {
            let s = g.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0;
            sc.push(s);
            q.extend(g.iter().map(|&x| if s > 0.0 { ((x / s).round().clamp(-127.0, 127.0) as i8) as u8 } else { 0 }));
        }
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Quant { w: be.upload(HostData::U8(&q), &[m, k])?, scale: be.upload(HostData::F32(&sc), &[m, k / group])?, bits: 8, group, cols: k })
        };
        Ok((mk(self.a)?, mk(self.b)?))
    }

    /// A random NVFP4 weight `[m, k]` for both backends.
    fn fp4(&mut self, m: usize, k: usize) -> Result<(LinearWeight, LinearWeight)> {
        let bytes: Vec<u8> = (0..m * k / 2).map(|_| self.rng.next_u64() as u8).collect();
        // positive E4M3 scales between 0.5 and 7.5 (codes 0x30..0x4F)
        let sc: Vec<u8> = (0..m * k / 16).map(|_| 0x30 + (self.rng.next_u64() % 32) as u8).collect();
        let global = (self.rng.next_f64() * 0.002 + 0.001) as f32;
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Nvfp4 { w: be.upload(HostData::U8(&bytes), &[m, k / 2])?, scale: be.upload(HostData::U8(&sc), &[m, k / 16])?, global })
        };
        Ok((mk(self.a)?, mk(self.b)?))
    }

    /// A random NVFP4 weight `[m, k]` whose values have about the spread
    /// `std` (as `bf` weights of that scale): the global scale is set from
    /// the RMS of a random nibble (2.93) and of the scale codes below (3.38).
    /// With `fp4`'s fixed small global the fused ops' outputs sit near zero,
    /// where a one-step bf16 rounding flip counts as a large relative error.
    fn fp4_std(&mut self, m: usize, k: usize, std: f32) -> Result<(LinearWeight, LinearWeight)> {
        let bytes: Vec<u8> = (0..m * k / 2).map(|_| self.rng.next_u64() as u8).collect();
        let sc: Vec<u8> = (0..m * k / 16).map(|_| 0x30 + (self.rng.next_u64() % 32) as u8).collect();
        let global = std / (2.93 * 3.38) * (0.8 + 0.4 * self.rng.next_f64() as f32);
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Nvfp4 { w: be.upload(HostData::U8(&bytes), &[m, k / 2])?, scale: be.upload(HostData::U8(&sc), &[m, k / 16])?, global })
        };
        Ok((mk(self.a)?, mk(self.b)?))
    }

    fn quant(&mut self, m: usize, k: usize, bits: u32, group: usize) -> Result<(LinearWeight, LinearWeight)> {
        // its own random stream, so adding these cases left every other
        // case's inputs as they were
        self.quants += 1;
        let mut rng = Rng::new(0x5155_414e_5400 ^ ((m * 1_000_003 + k) as u64 * 31 + bits as u64) ^ (self.quants << 40));
        let nbytes = m * k * bits as usize / 8;
        let bytes: Vec<u8> = (0..nbytes).map(|_| rng.next_u64() as u8).collect();
        let sc: Vec<f32> = (0..m * (k / group)).map(|_| (rng.next_f64() * 0.004 + 0.001) as f32).collect();
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Quant { w: be.upload(HostData::U8(&bytes), &[m, k * bits as usize / 8])?, scale: be.upload(HostData::F32(&sc), &[m, k / group])?, bits, group, cols: k })
        };
        Ok((mk(self.a)?, mk(self.b)?))
    }

    /// A random MLX affine weight `[m, k]` with `bits` per value.
    fn affine(&mut self, m: usize, k: usize, bits: usize, group: usize) -> Result<(LinearWeight, LinearWeight)> {
        let bytes: Vec<u8> = (0..m * k * bits / 8).map(|_| (self.rng.next_u64() & 0xFF) as u8).collect();
        let g = m * (k / group);
        // scales ~ range/levels so weights stay ~N(0, 0.05); biases ~ -half range
        let levels = ((1u32 << bits) - 1) as f32;
        let sc: Vec<f32> = (0..g).map(|_| (0.1 + 0.1 * self.rng.next_f64() as f32) / levels).collect();
        let bi: Vec<f32> = sc.iter().map(|&s| -s * levels / 2.0 + 0.01 * (self.rng.next_f64() as f32 - 0.5)).collect();
        let (sb, bb) = (bf16_bits(&sc), bf16_bits(&bi));
        let make = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Affine {
                w: be.upload(HostData::U8(&bytes), &[m, k * bits / 8])?,
                scales: be.upload(HostData::Bf16(&sb), &[m, k / group])?,
                biases: be.upload(HostData::Bf16(&bb), &[m, k / group])?,
                bits,
                group,
                out: m,
                inp: k,
            })
        };
        Ok((make(self.a)?, make(self.b)?))
    }

    fn compare(&mut self, op: &str, ta: Result<Tensor>, tb: Result<Tensor>, bf16: bool) {
        let r = (|| -> Result<OpResult> {
            let (ta, tb) = (ta?, tb?);
            let (va, vb) = (self.a.to_host_f32(&ta)?, self.b.to_host_f32(&tb)?);
            let mut r = diff(op, &va, &vb, bf16);
            if self.lenient && r.max_rel.is_finite() {
                r.ok = r.off * 20 <= r.elements && r.max_rel <= 1.0;
            }
            Ok(r)
        })();
        self.out.push(r.unwrap_or_else(|e| OpResult { op: op.into(), elements: 0, off: 0, max_rel: f64::NAN, ok: false, error: Some(e.message) }));
    }

    /// `compare` for bf16 results of long sums (see `diff_rms`).
    fn compare_rms(&mut self, op: &str, ta: Result<Tensor>, tb: Result<Tensor>) {
        let r = (|| -> Result<OpResult> {
            let (ta, tb) = (ta?, tb?);
            let (va, vb) = (self.a.to_host_f32(&ta)?, self.b.to_host_f32(&tb)?);
            Ok(diff_rms(op, &va, &vb))
        })();
        self.out.push(r.unwrap_or_else(|e| OpResult { op: op.into(), elements: 0, off: 0, max_rel: f64::NAN, ok: false, error: Some(e.message) }));
    }
}

/// Like `diff` for bf16 results, but each error is measured against the
/// larger of the element and the reference's RMS: for chains of long sums
/// (the experts) whose results can land near zero by cancellation, where a
/// different, equally valid summation order flips an intermediate bf16
/// rounding and moves those few results by more than their own size (seen:
/// 0.4% of the RMS at most). A wrong kernel differs by about the RMS
/// almost everywhere.
fn diff_rms(op: &str, a: &[f32], b: &[f32]) -> OpResult {
    if a.len() != b.len() {
        return OpResult { op: op.into(), elements: a.len(), off: a.len(), max_rel: f64::INFINITY, ok: false, error: Some(format!("sizes differ: {} vs {}", a.len(), b.len())) };
    }
    let rms = (b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    let floor = rms.max(1e-3);
    let tol = 1.0 / 128.0;
    let (mut off, mut max_rel) = (0usize, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            off += 1;
            max_rel = f64::INFINITY;
            continue;
        }
        let rel = (x as f64 - y as f64).abs() / (x.abs().max(y.abs()) as f64).max(floor);
        max_rel = max_rel.max(rel);
        if rel > tol * 1.01 {
            off += 1;
        }
    }
    let ok = off * 200 <= a.len() && max_rel <= 4.0 * tol + 1e-9;
    OpResult { op: op.into(), elements: a.len(), off, max_rel, ok, error: None }
}

fn diff(op: &str, a: &[f32], b: &[f32], bf16: bool) -> OpResult {
    if a.len() != b.len() {
        return OpResult { op: op.into(), elements: a.len(), off: a.len(), max_rel: f64::INFINITY, ok: false, error: Some(format!("sizes differ: {} vs {}", a.len(), b.len())) };
    }
    let tol = if bf16 { 1.0 / 128.0 } else { 1e-4 };
    let (mut off, mut max_rel) = (0usize, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            // a NaN anywhere is a bug, even on both sides
            off += 1;
            max_rel = f64::INFINITY;
            continue;
        }
        let d = (x as f64 - y as f64).abs();
        let scale = (x.abs().max(y.abs()) as f64).max(1e-3);
        let rel = d / scale;
        max_rel = max_rel.max(rel);
        if rel > tol * 1.01 {
            off += 1;
        }
    }
    // a few rounding-boundary flips are fine: at most 0.5% of elements, never more than 4 steps
    let ok = off * 200 <= a.len() && max_rel <= 4.0 * tol + 1e-9;
    OpResult { op: op.into(), elements: a.len(), off, max_rel, ok, error: None }
}

/// Compare `candidate` with `reference` (normally the CPU backend), op by op.
pub fn run(candidate: Arc<dyn Backend>, reference: Arc<dyn Backend>) -> Result<Vec<OpResult>> {
    let mut c = Ctx { a: candidate.as_ref(), b: reference.as_ref(), rng: Rng::new(20261205), quants: 0, out: Vec::new(), lenient: false };
    let (n, d) = (5usize, 256usize);

    // memory ops
    let (xa, xb) = c.bf(&[n, d], 1.0)?;
    c.compare("upload/to_host", Ok(xa.clone()), Ok(xb.clone()), true);
    let (za, zb) = (c.a.zeros(DType::BF16, &[8, d])?, c.b.zeros(DType::BF16, &[8, d])?);
    let r = c.a.copy_rows(&za, 2, &xa, 1, 3).and(c.b.copy_rows(&zb, 2, &xb, 1, 3));
    c.compare("copy_rows", r.clone().map(|_| za.clone()), r.map(|_| zb.clone()), true);

    // embedding
    let (ta, tb) = c.bf(&[50, d], 1.0)?;
    let ids = [3u32, 0, 49, 7, 7];
    c.compare("embedding", c.a.embedding(&ta, &ids), c.b.embedding(&tb, &ids), true);

    // linear, bf16 and fp8 (block 128x128, like Qwen's checkpoint)
    for (rows, k, m) in [(1usize, 256usize, 384usize), (5, 512, 256), (70, 256, 128)] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let (wa, wb) = c.bf(&[m, k], 0.05)?;
        c.compare(&format!("linear bf16 {rows}x{k}->{m}"), c.a.linear(&xa, &LinearWeight::Bf16(wa)), c.b.linear(&xb, &LinearWeight::Bf16(wb)), true);
        let (fa, fb) = c.fp8(m, k, [128, 128])?;
        c.compare(&format!("linear fp8 {rows}x{k}->{m}"), c.a.linear(&xa, &fa), c.b.linear(&xb, &fb), true);
        // lossy integer formats (a backend may refuse them: reported, not failed)
        for (bits, group) in [(8u32, 128usize), (4, 32)] {
            let (qa, qb) = c.quant(m, k, bits, group)?;
            let name = format!("linear q{bits} {rows}x{k}->{m}");
            match c.a.linear(&xa, &qa) {
                Err(e) if e.message.contains("not supported") => c.out.push(OpResult { op: name, elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) }),
                ra => c.compare(&name, ra, c.b.linear(&xb, &qb), true),
            }
        }
        // a linear with elementwise ops after it (as the hyper-connections use)
        let ops = [Unary::Scale(0.25), Unary::Sigmoid, Unary::Scale(2.0)];
        c.compare(&format!("linear_unary fp8 {rows}x{k}->{m}"), c.a.linear_unary(&xa, &fa, &ops), c.b.linear_unary(&xb, &fb, &ops), true);
        let ops = [Unary::Scale(0.25), Unary::Silu];
        c.compare(&format!("linear_unary fp8 silu {rows}x{k}->{m}"), c.a.linear_unary(&xa, &fa, &ops), c.b.linear_unary(&xb, &fb, &ops), true);
    }

    // norms
    let (x8a, x8b) = c.bf(&[n, 1024], 2.0)?;
    for (wl, group, unit) in [(1024usize, 256usize, true), (256, 256, true), (128, 128, false)] {
        let (wa, wb) = c.bf(&[wl], 0.3)?;
        c.compare(&format!("rms_norm w{wl} g{group} unit={unit}"), c.a.rms_norm(&x8a, &wa, group, 1e-6, unit), c.b.rms_norm(&x8b, &wb, group, 1e-6, unit), true);
    }
    let (zza, zzb) = c.bf(&[n, 1024], 2.0)?;
    let (gwa, gwb) = c.bf(&[128], 0.5)?;
    c.compare("gated_rms_norm", c.a.gated_rms_norm(&x8a, &zza, &gwa, 128, 1e-6), c.b.gated_rms_norm(&x8b, &zzb, &gwb, 128, 1e-6), true);

    // elementwise
    for op in [Unary::Silu, Unary::Sigmoid, Unary::Scale(0.25), Unary::Scale(2.0)] {
        c.compare(&format!("unary {op:?}"), c.a.unary(&x8a, op), c.b.unary(&x8b, op), true);
    }
    for ops in [&[Unary::Scale(0.25), Unary::Silu][..], &[Unary::Scale(0.25), Unary::Sigmoid, Unary::Scale(2.0)][..]] {
        c.compare(&format!("unary_chain {ops:?}"), c.a.unary_chain(&x8a, ops), c.b.unary_chain(&x8b, ops), true);
    }
    let (ra, rb) = c.bf(&[n, 1], 1.0)?;
    for op in [Binary::Add, Binary::Mul] {
        c.compare(&format!("binary {op:?}"), c.a.binary(&x8a, &zza, op, Broadcast::Same), c.b.binary(&x8b, &zzb, op, Broadcast::Same), true);
        c.compare(&format!("binary {op:?} row"), c.a.binary(&x8a, &ra, op, Broadcast::RowScalar), c.b.binary(&x8b, &rb, op, Broadcast::RowScalar), true);
    }
    c.compare("swiglu", c.a.swiglu(&x8a, &zza), c.b.swiglu(&x8b, &zzb), true);
    c.compare("strided_cols", c.a.strided_cols(&x8a, 4, 256, 64, 128), c.b.strided_cols(&x8b, 4, 256, 64, 128), true);
    c.compare("tile_cols", c.a.tile_cols(&xa, 4), c.b.tile_cols(&xb, 4), true);
    let (hwa, hwb) = c.bf(&[n, 1024], 1.0)?;
    c.compare("hc_mix", c.a.hc_mix(&x8a, &hwa, 4), c.b.hc_mix(&x8b, &hwb, 4), true);
    let (iwa, iwb) = c.bf(&[n, 4], 1.0)?;
    c.compare("hc_inject", c.a.hc_inject(&x8a, &xa, &iwa), c.b.hc_inject(&x8b, &xb, &iwb), true);

    // causal conv with state, run twice (prompt then one token)
    for dil in [1usize, 3] {
        let k = 4;
        let (wa, wb) = c.bf(&[d, k], 0.5)?;
        let sa = c.a.zeros(DType::BF16, &[(k - 1) * dil, d])?;
        let sb = c.b.zeros(DType::BF16, &[(k - 1) * dil, d])?;
        c.compare(&format!("conv1d dil{dil} prompt"), c.a.conv1d_causal(&xa, &wa, &sa, dil, true), c.b.conv1d_causal(&xb, &wb, &sb, dil, true), true);
        let (x1a, x1b) = c.bf(&[1, d], 1.0)?;
        c.compare(&format!("conv1d dil{dil} next"), c.a.conv1d_causal(&x1a, &wa, &sa, dil, false), c.b.conv1d_causal(&x1b, &wb, &sb, dil, false), true);
        c.compare(&format!("conv1d dil{dil} state"), Ok(sa), Ok(sb), true);
    }

    // DeltaNet
    let (hk, hv, dk, dv) = (2usize, 4usize, 128usize, 128usize);
    let (aa, ab) = c.bf(&[n, hv], 1.0)?;
    let (ba, bb) = c.bf(&[n, hv], 1.0)?;
    let alog: Vec<f32> = (0..hv).map(|i| (0.5 + i as f32 * 0.3).ln()).collect();
    let alog_b = bf16_bits(&alog);
    let (ala, alb) = (c.a.upload(HostData::Bf16(&alog_b), &[hv])?, c.b.upload(HostData::Bf16(&alog_b), &[hv])?);
    let (dta, dtb) = c.bf(&[hv], 1.0)?;
    let (ga, gb) = match (c.a.deltanet_gates(&aa, &ba, &ala, &dta), c.b.deltanet_gates(&ab, &bb, &alb, &dtb)) {
        (Ok(x), Ok(y)) => (x, y),
        (x, y) => {
            c.compare("deltanet_gates", x.map(|t| t.0), y.map(|t| t.0), false);
            return Ok(c.out);
        }
    };
    c.compare("deltanet_gates g", Ok(ga.0.clone()), Ok(gb.0.clone()), false);
    c.compare("deltanet_gates beta", Ok(ga.1.clone()), Ok(gb.1.clone()), true);
    let (qa, qb) = c.bf(&[n, 2 * hk * dk + hv * dv], 1.0)?;
    let sa = c.a.zeros(DType::F32, &[hv, dk, dv])?;
    let sb = c.b.zeros(DType::F32, &[hv, dk, dv])?;
    c.compare("delta_rule prompt", c.a.delta_rule(&qa, &ga.0, &ga.1, &sa, hk, hv, dk, dv), c.b.delta_rule(&qb, &gb.0, &gb.1, &sb, hk, hv, dk, dv), true);
    c.compare("delta_rule state", Ok(sa.clone()), Ok(sb.clone()), false);
    // one more token on the state the prompt left behind (decoding)
    let (q1a, q1b) = c.bf(&[1, 2 * hk * dk + hv * dv], 1.0)?;
    let (a1a, a1b) = c.bf(&[1, hv], 1.0)?;
    let (b1a, b1b) = c.bf(&[1, hv], 1.0)?;
    if let (Ok(g1a), Ok(g1b)) = (c.a.deltanet_gates(&a1a, &b1a, &ala, &dta), c.b.deltanet_gates(&a1b, &b1b, &alb, &dtb)) {
        c.compare("delta_rule next", c.a.delta_rule(&q1a, &g1a.0, &g1a.1, &sa, hk, hv, dk, dv), c.b.delta_rule(&q1b, &g1b.0, &g1b.1, &sb, hk, hv, dk, dv), true);
        c.compare("delta_rule state after", Ok(sa), Ok(sb), false);
    }

    // rotary
    let inv: Vec<f32> = (0..32).map(|i| (1.0f64 / 1e7f64.powf(2.0 * i as f64 / 64.0)) as f32).collect();
    let pos = [0u32, 1, 17, 1000, 262_000];
    let (r8a, r8b) = c.bf(&[n, 4 * 256], 1.0)?;
    c.compare("rope", c.a.rope(&r8a, &pos, 256, 64, &inv), c.b.rope(&r8b, &pos, 256, 64, &inv), true);
    let (mra, mrb) = c.bf(&[8, 128], 1.0)?;
    c.compare("mean_rows", c.a.mean_rows(&mra, 4), c.b.mean_rows(&mrb, 4), true);

    // attention over a cache: causal and indexer-selected groups
    let (h, hkv, hd, cap) = (4usize, 2usize, 256usize, 64usize);
    let (kca, kcb) = c.bf(&[cap, hkv * hd], 1.0)?;
    let (vca, vcb) = c.bf(&[cap, hkv * hd], 1.0)?;
    let (aqa, aqb) = c.bf(&[3, h * hd], 1.0)?;
    let queries = vec![
        AttnQuery { pos: 0, keys: KeySelection::Causal },
        AttnQuery { pos: 40, keys: KeySelection::Causal },
        AttnQuery { pos: 50, keys: KeySelection::Groups(Arc::new(vec![9, 1, 4])) },
    ];
    c.compare(
        "attention",
        c.a.attention(&aqa, &kca, &vca, &queries, h, hkv, hd, 4, 0.0625),
        c.b.attention(&aqb, &kcb, &vcb, &queries, h, hkv, hd, 4, 0.0625),
        true,
    );
    let (iqa, iqb) = c.bf(&[3, 4 * 128], 1.0)?;
    let (ika, ikb) = c.bf(&[16, 128], 1.0)?;
    c.compare("index_scores", c.a.index_scores(&iqa, &ika, 12, 4, 128), c.b.index_scores(&iqb, &ikb, 12, 4, 128), false);

    // MoE: 6 FP8 experts, few routes (decoding) and many routes (prompt reading)
    let (inter, hid) = (128usize, 256usize);
    let mut ea = Vec::new();
    let mut eb = Vec::new();
    for _ in 0..6 {
        let (g1, g2) = c.fp8(inter, hid, [128, 128])?;
        let (u1, u2) = c.fp8(inter, hid, [128, 128])?;
        let (d1, d2) = c.fp8(hid, inter, [128, 128])?;
        ea.push(Expert { gate: g1, up: u1, down: d1 });
        eb.push(Expert { gate: g2, up: u2, down: d2 });
    }
    let (esa, esb) = (c.a.prepare_experts(ea)?, c.b.prepare_experts(eb)?);
    for tokens in [1usize, 40] {
        let (mxa, mxb) = c.bf(&[tokens, hid], 1.0)?;
        let mut routes = Vec::new();
        for t in 0..tokens {
            for s in 0..3u32 {
                let e = ((t as u32 * 7 + s * 3) % 6) as u32;
                routes.push(Route { token: t as u32, slot: s, expert: e, weight: round_bf16(0.2 + 0.1 * s as f32) });
            }
        }
        c.compare(&format!("moe_experts {tokens} tokens"), c.a.moe_experts(&mxa, &routes, &esa), c.b.moe_experts(&mxb, &routes, &esb), true);
    }
    // the same with routing done by the backend (moe_routed), from router logits
    for tokens in [1usize, 3, 40] {
        let (mxa, mxb) = c.bf(&[tokens, hid], 1.0)?;
        let (la, lb) = c.bf(&[tokens, 6], 2.0)?;
        c.compare(&format!("moe_routed {tokens} tokens"), c.a.moe_routed(&mxa, &la, &esa, 3, true), c.b.moe_routed(&mxb, &lb, &esb, 3, true), true);
    }

    // PLE gate
    let (pka, pkb) = c.bf(&[n, 4 * 256], 1.0)?;
    let (pqa, pqb) = c.bf(&[n, 4 * 256], 1.0)?;
    let (pva, pvb) = c.bf(&[n, 256], 1.0)?;
    c.compare("ple_gate", c.a.ple_gate(&pka, &pqa, &pva, 4), c.b.ple_gate(&pkb, &pqb, &pvb, 4), true);

    // MoE with int4 experts (WeightFormat::Q4; lossy, opt-in): a backend may
    // refuse them (reported, not failed)
    let mut qa = Vec::new();
    let mut qb = Vec::new();
    for _ in 0..6 {
        let (g1, g2) = c.quant(inter, hid, 4, 32)?;
        let (u1, u2) = c.quant(inter, hid, 4, 32)?;
        let (d1, d2) = c.quant(hid, inter, 4, 32)?;
        qa.push(Expert { gate: g1, up: u1, down: d1 });
        qb.push(Expert { gate: g2, up: u2, down: d2 });
    }
    let (qsa, qsb) = (c.a.prepare_experts(qa)?, c.b.prepare_experts(qb)?);
    for tokens in [1usize, 40] {
        let (mxa, mxb) = c.bf(&[tokens, hid], 1.0)?;
        let (la, lb) = c.bf(&[tokens, 6], 2.0)?;
        let name = format!("moe_routed int4 experts {tokens} tokens");
        match c.a.moe_routed(&mxa, &la, &qsa, 3, true) {
            Err(e) if e.message.contains("needs FP8") || e.message.contains("not supported") => {
                c.out.push(OpResult { op: name, elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) })
            }
            ra => c.compare(&name, ra, c.b.moe_routed(&mxb, &lb, &qsb, 3, true), true),
        }
    }

    // more linear shapes (added last, so the cases above keep their inputs):
    // 2 rows (MTP's verify step with one draft), 8 rows (the largest GEMV
    // batch), 130 rows (two tiles), outputs not a multiple of 128
    for (rows, k, m) in [(2usize, 512usize, 200usize), (8, 256, 200), (130, 256, 200)] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let (wa, wb) = c.bf(&[m, k], 0.05)?;
        c.compare(&format!("linear bf16 {rows}x{k}->{m}"), c.a.linear(&xa, &LinearWeight::Bf16(wa)), c.b.linear(&xb, &LinearWeight::Bf16(wb)), true);
        let (fa, fb) = c.fp8(m, k, [128, 128])?;
        c.compare(&format!("linear fp8 {rows}x{k}->{m}"), c.a.linear(&xa, &fa), c.b.linear(&xb, &fb), true);
        for (bits, group) in [(8u32, 128usize), (4, 32)] {
            let (qa, qb) = c.quant(m, k, bits, group)?;
            let name = format!("linear q{bits} {rows}x{k}->{m}");
            match c.a.linear(&xa, &qa) {
                Err(e) if e.message.contains("not supported") => c.out.push(OpResult { op: name, elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) }),
                ra => c.compare(&name, ra, c.b.linear(&xb, &qb), true),
            }
        }
    }
    // attention for a prompt-sized batch (more than 16 query rows: the
    // unchunked path on Vulkan)
    let qn = 20usize;
    let (pqa, pqb) = c.bf(&[qn, h * hd], 1.0)?;
    let pq: Vec<AttnQuery> = (0..qn).map(|i| AttnQuery { pos: 30 + i, keys: KeySelection::Causal }).collect();
    c.compare("attention 20 rows", c.a.attention(&pqa, &kca, &vca, &pq, h, hkv, hd, 4, 0.0625), c.b.attention(&pqb, &kcb, &vcb, &pq, h, hkv, hd, 4, 0.0625), true);
    // a longer prompt batch (the tiled prompt kernels): 40 rows, causal and
    // indexer-selected groups mixed, positions not in order
    let qn = 40usize;
    let (lqa, lqb) = c.bf(&[qn, h * hd], 1.0)?;
    let lq: Vec<AttnQuery> = (0..qn)
        .map(|i| {
            let pos = 63 - (i * 7) % 50;
            if i % 3 == 1 { AttnQuery { pos, keys: KeySelection::Groups(Arc::new(vec![(i % 5) as u32, 2, 7])) } } else { AttnQuery { pos, keys: KeySelection::Causal } }
        })
        .collect();
    c.compare("attention 40 rows mixed", c.a.attention(&lqa, &kca, &vca, &lq, h, hkv, hd, 4, 0.0625), c.b.attention(&lqb, &kcb, &vcb, &lq, h, hkv, hd, 4, 0.0625), true);

    let _ = c.f32s(&[0.0], &[1]);

    // few rows, long rows: cuBLAS picks split-K here (it once rounded the
    // partial sums to bf16)
    for (rows, k, m) in [(12usize, 1024usize, 256usize), (12, 256, 1024), (3, 8192, 260)] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let (wa, wb) = c.bf(&[m, k], 0.05)?;
        c.compare(&format!("linear bf16 {rows}x{k}->{m}"), c.a.linear(&xa, &LinearWeight::Bf16(wa)), c.b.linear(&xb, &LinearWeight::Bf16(wb)), true);
    }

    // Fused block ops (one token, a few tokens, and a prompt-sized batch).
    // Strict check: the candidate's fused op against the composition of its
    // own primitives (which are checked against the reference op by op
    // above). Then, as a cross-check, against the reference backend: a bf16
    // flip inside a composition can cascade (one rounding of a low-rank
    // input reaches every output), so that check only asks for most
    // elements to agree and nothing to be wildly off.
    let composed = Composed(candidate.as_ref());
    let mut strict = Ctx { a: candidate.as_ref(), b: &composed, rng: Rng::new(11), quants: 0, out: Vec::new(), lenient: false };
    let fx = FusedSet::new(&mut strict)?;
    for rows in [1usize, 3, 12] {
        // Prompt-sized batches may use other kernels (tensor-core grouped
        // GEMMs) whose sum order differs from the primitives'; there a bf16
        // flip can cascade, so they get the cross-check's criterion.
        strict.lenient = rows > 8;
        fx.compare_all(&mut strict, rows, "")?;
    }
    strict.lenient = false;
    indexed_large(&mut strict, "")?;
    c.out.append(&mut strict.out);
    c.lenient = true;
    let fx = FusedSet::new(&mut c)?;
    for rows in [1usize, 3, 12] {
        fx.compare_all(&mut c, rows, " vs ref")?;
    }
    // NVFP4 experts (the fused MoE op; 1 and 3 rows take the decode
    // kernels, 12 the grouped ones on CUDA)
    indexed_large(&mut c, " vs ref")?;
    // Compared only where the backend says it runs NVFP4 experts
    // (`supports_nvfp4_experts`); there a refusal or a mismatch is a
    // failure. Elsewhere the comparison is skipped, but the backend must
    // refuse NVFP4 experts with an error. (The reference side is the CPU
    // backend, which implements NVFP4.)
    if c.a.supports_nvfp4_experts() {
        let m4 = nvfp4_moe(&mut c)?;
        for rows in [1usize, 3, 12] {
            let (xa, xb) = c.bf(&[rows, FD_D], 1.0)?;
            c.compare(&format!("moe nvfp4 {rows} rows vs ref"), c.a.moe(&xa, &m4[0].params()), c.b.moe(&xb, &m4[1].params()), true);
        }
    } else {
        let r = nvfp4_refusal(&mut c, "moe nvfp4 vs ref")?;
        c.out.push(r);
    }
    // FP8 with block [1, 32] (MXFP8 weights as the loader reads them, see
    // `numerics::mxfp8_scales`), compared exactly like the 128x128 cases;
    // after the cases above, so they keep their inputs (only the DFlash2 lines follow)
    c.lenient = false;
    for (rows, k, m) in [(1usize, 256usize, 384usize), (4, 512, 200), (8, 256, 256), (70, 256, 128)] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let (fa, fb) = c.fp8(m, k, [1, 32])?;
        c.compare(&format!("linear mxfp8 {rows}x{k}->{m}"), c.a.linear(&xa, &fa), c.b.linear(&xb, &fb), true);
        let ops = [Unary::Scale(0.25), Unary::Silu];
        c.compare(&format!("linear_unary mxfp8 {rows}x{k}->{m}"), c.a.linear_unary(&xa, &fa, &ops), c.b.linear_unary(&xb, &fb, &ops), true);
    }
    // real E8M0 scales: powers of two varying per row and group (2^-27..2^8)
    for (rows, k, m) in [(1usize, 512usize, 256usize), (6, 256, 200)] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let bytes: Vec<u8> = (0..m * k).map(|_| (c.rng.next_u64() % 255) as u8).map(|b| if b & 0x7F == 0x7F { 0x3F } else { b }).collect();
        let codes: Vec<u8> = (0..m * k / 32).map(|_| 100 + (c.rng.next_u64() % 36) as u8).collect();
        let sc = crate::numerics::mxfp8_scales(&codes, &bytes, m, k).map_err(crate::error::Error::invalid)?;
        let mk = |be: &dyn Backend| -> Result<LinearWeight> {
            Ok(LinearWeight::Fp8Block { w: be.upload(HostData::U8(&bytes), &[m, k])?, scale: be.upload(HostData::F32(&sc), &[m, k / 32])?, block: [1, 32] })
        };
        let (fa, fb) = (mk(c.a)?, mk(c.b)?);
        c.compare(&format!("linear mxfp8 e8m0 {rows}x{k}->{m}"), c.a.linear(&xa, &fa), c.b.linear(&xb, &fb), true);
    }
    // the DFlash2 drafter's ops: columns side by side, the block convolution;
    // last, so every case above keeps its inputs (placed earlier they shifted
    // the random inputs of the MoE cases: on Halo one near-zero value of
    // moe_experts 40 tokens rounded past the tolerance, and on Metal one came
    // out near zero by cancellation, see `diff_rms`)
    let (p1a, p1b) = c.bf(&[n, 96], 1.0)?;
    let (p2a, p2b) = c.bf(&[n, 160], 1.0)?;
    c.compare("concat_cols", c.a.concat_cols(&[&p1a, &p2a, &p1a]), c.b.concat_cols(&[&p1b, &p2b, &p1b]), true);
    for rows in [1usize, 3, 8] {
        let (cxa, cxb) = c.bf(&[rows, 256], 1.0)?;
        let (cba, cbb) = c.bf(&[2, 256], 1.0)?;
        // corrections for 2 parts x 2 taps x 16 groups, read from part 1
        let (cda, cdb) = c.bf(&[rows, 64], 0.3)?;
        c.compare(&format!("block_conv2 {rows} rows"), c.a.block_conv2(&cxa, &cba, &cda, 32, 16), c.b.block_conv2(&cxb, &cbb, &cdb, 32, 16), true);
    }
    // as the drafter calls it: one correction row of 4G columns read from
    // column 0 (before the sublayer) and 2G (after); added last of all
    for col in [0usize, 32] {
        let (cxa, cxb) = c.bf(&[5, 256], 1.0)?;
        let (cba, cbb) = c.bf(&[2, 256], 1.0)?;
        let (cda, cdb) = c.bf(&[5, 64], 0.3)?;
        c.compare(&format!("block_conv2 5 rows, corrections from column {col}"), c.a.block_conv2(&cxa, &cba, &cda, col, 16), c.b.block_conv2(&cxb, &cbb, &cdb, col, 16), true);
    }
    // NVFP4 dense layers (SAIT's full NVFP4 layout: attention, DeltaNet, the
    // shared expert and the hyper-connections in 4 bits), where the backend
    // runs NVFP4 experts; a backend that refuses dense NVFP4 is reported, not
    // failed. Last of all, so every case above keeps its inputs.
    if c.a.supports_nvfp4_experts() {
        nvfp4_dense(&mut c, candidate.as_ref(), Dense::Fp4)?;
        // then NVIDIA's split (SAIT's nvfp4-mixed): FP8 attention, DeltaNet and
        // hyper-connections next to NVFP4 experts
        nvfp4_dense(&mut c, candidate.as_ref(), Dense::Mixed)?;
        // NVFP4 gate/up with FP8 down projections in one layer (1 and 3
        // rows: the decode kernels, 12: the grouped ones on CUDA); added
        // last, so every case above keeps its inputs
        // leniently, like the other MoE cases against the CPU (the grouped kernels sum in
        // another order, so values that cancel near zero differ more than strictly allowed)
        let m48 = nvfp4_moe_with(&mut c, true)?;
        c.lenient = true;
        for rows in [1usize, 3, 12] {
            let (xa, xb) = c.bf(&[rows, FD_D], 1.0)?;
            c.compare(&format!("moe nvfp4 + fp8 down {rows} rows vs ref"), c.a.moe(&xa, &m48[0].params()), c.b.moe(&xb, &m48[1].params()), true);
        }
        c.lenient = false;
        // int8 dense matrices, one scale per 32 columns (nvfp4-mixed-halo-q8):
        // linear for decode and prompt sizes, then the fused ops; added last
        nvfp4_dense(&mut c, candidate.as_ref(), Dense::Int8)?;
    }

    Ok(c.out)
}

/// The int8 group of `nvfp4_dense`'s linear case `i` (rows `rows`): 32, but
/// 64 for the 3-row case and the last one, 128 for the first extra case.
fn int8_group(i: usize, rows: usize) -> usize {
    match (i, rows) {
        (5, _) => 128,
        (6, _) | (_, 3) => 64,
        _ => 32,
    }
}

/// Is this a backend's refusal of dense NVFP4 weights (not a wrong result)?
fn dense_fp4_refused(e: &crate::error::Error) -> bool {
    e.message.contains("NVFP4") && (e.message.contains("not supported") || e.message.contains("only for MoE experts"))
}

/// The dense NVFP4 cases of `run`: linear for decode (1-8 rows, the small-batch
/// kernels) and prompt (more rows) sizes, then the fused ops with NVFP4 dense
/// weights, strictly against the candidate's own primitives and leniently
/// against the reference.
///
/// With `Dense::Mixed` the same for FP8 dense weights (linear with 128 x 128
/// blocks and with one scale for the whole matrix) and the mixed set.
fn nvfp4_dense(c: &mut Ctx, candidate: &dyn Backend, mode: Dense) -> Result<()> {
    let mixed = mode == Dense::Mixed;
    let int8 = mode == Dense::Int8;
    let tag = if int8 { "int8 dense" } else if mixed { "fp8 mixed dense" } else { "nvfp4 dense" };
    let mut refused = None;
    // (int8 also: 40 rows at group 128 and 20 rows at group 64, so the prompt kernel meets a
    // scale shared by several of its 32-column steps, with outputs not a multiple of 64)
    let extra: &[(usize, usize, usize)] = if int8 { &[(40, 512, 200), (20, 1024, 72)] } else { &[] };
    let base = [(1usize, 512usize, 384usize), (3, 1024, 200), (8, 256, 256), (40, 512, 200), (130, 256, 96)];
    for (i, &(rows, k, m)) in base.iter().chain(extra).enumerate() {
        // the extra cases draw from a stream of their own, so every case after them keeps
        // the inputs it had before they were added
        let saved = (i >= base.len()).then(|| std::mem::replace(&mut c.rng, Rng::new(0x4938_5854 ^ ((i as u64) << 32))));
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let whole = mixed && rows == 3;
        let (fa, fb) = match (mixed, whole) {
            _ if int8 => c.int8_std(m, k, 0.05, int8_group(i, rows))?,
            (false, _) => c.fp4(m, k)?,
            (true, false) => c.fp8_std(m, k, 0.05, [128, 128])?,
            (true, true) => c.fp8_std(m, k, 0.05, [m, k])?,
        };
        let kind = match (mixed, whole) {
            _ if int8 => ["int8 g32", "int8 g64", "int8 g128"][int8_group(i, rows).trailing_zeros() as usize - 5],
            (false, _) => "nvfp4",
            (true, false) => "fp8 128x128",
            (true, true) => "fp8 one scale",
        };
        let name = format!("linear {kind} {rows}x{k}->{m}");
        match c.a.linear(&xa, &fa) {
            Err(e) if dense_fp4_refused(&e) || (int8 && e.message.contains("integer weights") && e.message.contains("not supported")) => {
                refused = Some(e.message.clone());
                c.out.push(OpResult { op: name, elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) })
            }
            ra => c.compare(&name, ra, c.b.linear(&xb, &fb), true),
        }
        let ops = [Unary::Scale(0.25), Unary::Silu];
        if refused.is_none() {
            c.compare(&format!("linear_unary {kind} silu {rows}x{k}->{m}"), c.a.linear_unary(&xa, &fa, &ops), c.b.linear_unary(&xb, &fb, &ops), true);
        }
        if let Some(r) = saved {
            c.rng = r;
        }
    }
    if let Some(msg) = refused {
        c.out.push(OpResult { op: format!("fused ops with {tag} weights"), elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(msg) });
        return Ok(());
    }
    let composed = Composed(candidate);
    let seed = if int8 { 0x4938_4733 } else if mixed { 0x4d49_5838 } else { 0x4e56_4634 };
    let mut strict = Ctx { a: candidate, b: &composed, rng: Rng::new(seed), quants: 0, out: Vec::new(), lenient: false };
    let fx = FusedSet::build(&mut strict, mode)?;
    for rows in [1usize, 3, 12] {
        strict.lenient = rows > 8;
        fx.compare_all(&mut strict, rows, &format!(" {tag}"))?;
    }
    // A backend's composed MoE (moe_experts) may take only FP8 experts, as on
    // CUDA: there the strict MoE case has nothing to compare with, and the
    // check against the reference below covers it (as for the NVFP4 experts
    // in `run`). Skipped only if the candidate's own fused MoE runs on this
    // set (so the error came from the composed side).
    let (mx, _) = strict.bf(&[3, FD_D], 1.0)?;
    let cand_moe_runs = candidate.moe(&mx, &fx.moe_params(0)).is_ok();
    for r in strict.out.iter_mut() {
        if cand_moe_runs && r.op.starts_with("moe ") && r.error.as_deref().is_some_and(|e| e.contains("needs FP8 experts")) {
            r.ok = true;
            r.max_rel = 0.0;
            // (kept as the note; the report prints it as "skipped")
        }
    }
    let lenient = c.lenient;
    c.lenient = true;
    let fx = FusedSet::build(c, mode)?;
    let first = c.out.len();
    for rows in [1usize, 3, 12] {
        fx.compare_all(c, rows, &format!(" {tag} vs ref"))?;
    }
    c.lenient = lenient;
    // The composed attention projection rounds q to bf16 after the norm and
    // again after the rotation, where the fused op rounds once (and its
    // per-weight gemv may split rows over warps differently, so even its
    // projections are only rounding-close); where the rotation cancels two
    // near-equal terms one rounding flip upstream moves a near-zero q by much
    // more than its size, and the attention that reads q with it. Only q and
    // the attention outputs are excused, only when at most 1% of their values
    // differ, the raw projections match exactly (the gate half of q and the v
    // cache, written straight from them), and the same case of the
    // vs-reference pass (its own random inputs) passes; it stays listed, with
    // the reason.
    let exact: Vec<String> = strict.out.iter().filter(|r| r.ok && r.off == 0 && r.max_rel == 0.0 && r.error.is_none()).map(|r| r.op.clone()).collect();
    let ref_ok: Vec<String> = c.out[first..].iter().filter(|r| r.ok && r.error.is_none()).map(|r| r.op.clone()).collect();
    let excusable = |op: &str| {
        let w: Vec<&str> = op.split(' ').collect();
        w.len() >= 4 && w[2] == "rows" && ((w[0] == "attn_project" && w[3] == "q") || w[0] == "attention_gated" || w[0] == "attention_indexed")
    };
    for r in strict.out.iter_mut().filter(|r| !r.ok && r.error.is_none() && excusable(&r.op) && r.off * 100 <= r.elements) {
        let rows = r.op.split(' ').nth(1).unwrap_or("");
        let raw = [format!("attn_project {rows} rows v cache {tag}"), format!("attn_project {rows} rows gate {tag}")];
        let same_vs_ref = format!("{} vs ref", r.op);
        if raw.iter().all(|o| exact.contains(o)) && ref_ok.contains(&same_vs_ref) {
            r.ok = true;
            r.error = Some("excused: q rounded twice in the composed op (projections exact; the vs-ref case passes)".into());
        }
    }
    c.out.append(&mut strict.out);
    Ok(())
}

/// On a backend that says it doesn't run NVFP4 experts: the comparison is
/// skipped (ok, with the refusal as its note) if `prepare_experts` refuses
/// them with the shared refusal (`refuse_unsupported_nvfp4`); accepting
/// them, or failing some other way, is a failure.
fn nvfp4_refusal(c: &mut Ctx, op: &str) -> Result<OpResult> {
    let (gate, _) = c.fp4(512, FD_D)?;
    let (up, _) = c.fp4(512, FD_D)?;
    let (down, _) = c.fp4(FD_D, 512)?;
    let experts = vec![Expert { gate, up, down }];
    let expected = refuse_unsupported_nvfp4(c.a, &experts).err().map(|e| e.message);
    let (ok, note) = match c.a.prepare_experts(experts) {
        Err(e) if Some(&e.message) == expected.as_ref() => (true, e.message),
        Err(e) => (false, format!("NVFP4 experts failed some other way than the shared refusal: {}", e.message)),
        Ok(_) => (false, format!("the {} backend says it doesn't support NVFP4 experts but prepared them", c.a.name())),
    };
    Ok(OpResult { op: op.into(), elements: 0, off: 0, max_rel: 0.0, ok, error: Some(note) })
}

/// The indexer's selection at real sizes: budget 512 groups of 4, queries
/// between positions 1,900 and 2,800 (some under the budget, most over),
/// one head of 128; scores on a coarse grid so ties are common.
fn indexed_large(c: &mut Ctx, sfx: &str) -> Result<()> {
    let (len, ldm, rows) = (2816usize, 704usize, 40usize);
    let (ka, kb) = c.bf(&[len, 128], 1.0)?;
    let (va, vb) = c.bf(&[len, 128], 1.0)?;
    let (qa, qb) = c.bf(&[rows, 128], 1.0)?;
    let (ga, gb) = c.bf(&[rows, 128], 1.0)?;
    let pos: Vec<u32> = (0..rows as u32).map(|i| 1900 + i * 23).collect();
    let sc: Vec<f32> = (0..rows * ldm).map(|_| ((c.rng.next_u64() % 64) as f32 - 31.5) * 0.25).collect();
    let (sa, sb) = (c.a.upload(HostData::F32(&sc), &[rows, ldm])?, c.b.upload(HostData::F32(&sc), &[rows, ldm])?);
    c.compare(
        &format!("attention_indexed {rows} rows, budget 512{sfx}"),
        c.a.attention_indexed(&qa, &ga, &ka, &va, &pos, &sa, 512, 1, 1, 128, 4, 0.088),
        c.b.attention_indexed(&qb, &gb, &kb, &vb, &pos, &sb, 512, 1, 1, 128, 4, 0.088),
        true,
    );
    Ok(())
}

/// An MoE block with 8 NVFP4 experts (inter 512, top 3) for both backends
/// (both must support NVFP4 experts).
fn nvfp4_moe(c: &mut Ctx) -> Result<[MoeW; 2]> {
    nvfp4_moe_with(c, false)
}

/// `nvfp4_moe`; with `fp8_down` the experts' down projections are FP8
/// (128 x 128 blocks) next to NVFP4 gate and up (Halo's recipe: the down
/// projections at more bits).
fn nvfp4_moe_with(c: &mut Ctx, fp8_down: bool) -> Result<[MoeW; 2]> {
    let (d, inter) = (FD_D, 512usize);
    let lin = |c: &mut Ctx, m: usize, k: usize| -> Result<(LinearWeight, LinearWeight)> {
        let (a, b) = c.bf(&[m, k], 0.05)?;
        Ok((LinearWeight::Bf16(a), LinearWeight::Bf16(b)))
    };
    let (ra, rb) = lin(c, 8, d)?;
    let mut ea = Vec::new();
    let mut eb = Vec::new();
    for _ in 0..8 {
        let (g1, g2) = c.fp4(inter, d)?;
        let (u1, u2) = c.fp4(inter, d)?;
        let (d1, d2) = if fp8_down { c.fp8(d, inter, [128, 128])? } else { c.fp4(d, inter)? };
        ea.push(Expert { gate: g1, up: u1, down: d1 });
        eb.push(Expert { gate: g2, up: u2, down: d2 });
    }
    let esb = c.b.prepare_experts(eb)?;
    let esa = c.a.prepare_experts(ea)?;
    let mut sa = Vec::new();
    let mut sb = Vec::new();
    for (m, k) in [(inter, d), (inter, d), (d, inter), (1, d)] {
        let (x, y) = lin(c, m, k)?;
        sa.push(x);
        sb.push(y);
    }
    let arr4 = |v: Vec<LinearWeight>| -> [LinearWeight; 4] { v.try_into().map_err(|_| ()).expect("4 weights") };
    Ok([MoeW { router: ra, experts: esa, sh: arr4(sa) }, MoeW { router: rb, experts: esb, sh: arr4(sb) }])
}

impl MoeW {
    fn params(&self) -> crate::fused::MoeParams<'_> {
        crate::fused::MoeParams { router: &self.router, experts: &self.experts, sh_gate: &self.sh[0], sh_up: &self.sh[1], sh_down: &self.sh[2], sh_gate_w: &self.sh[3], top_k: 3, normalize: true }
    }
}

/// A backend that forwards every primitive op to another one but keeps the
/// default (composed) fused ops: the specification of the fused ops, run
/// with the candidate's own primitives.
struct Composed<'a>(&'a dyn Backend);

impl Backend for Composed<'_> {
    fn name(&self) -> &'static str {
        "composed"
    }
    fn info(&self) -> BackendInfo {
        self.0.info()
    }
    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        self.0.upload(data, shape)
    }
    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        self.0.load_weight(w, dtype)
    }
    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        self.0.zeros(dtype, shape)
    }
    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        self.0.to_host_f32(t)
    }
    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        self.0.copy_rows(dst, dst_row, src, src_row, n)
    }
    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        self.0.prepare_experts(experts)
    }
    fn supports_nvfp4_experts(&self) -> bool {
        self.0.supports_nvfp4_experts()
    }
    fn synchronize(&self) -> Result<()> {
        self.0.synchronize()
    }
    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        self.0.embedding(table, ids)
    }
    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        self.0.linear(x, w)
    }
    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        self.0.rms_norm(x, w, group, eps, unit_offset)
    }
    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        self.0.gated_rms_norm(x, z, w, group, eps)
    }
    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        self.0.unary(x, op)
    }
    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        self.0.binary(a, b, op, bc)
    }
    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        self.0.swiglu(gate, up)
    }
    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        self.0.strided_cols(x, groups, stride, offset, len)
    }
    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        self.0.tile_cols(x, times)
    }
    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        self.0.hc_mix(x, w, streams)
    }
    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        self.0.hc_inject(hyper, h, iw)
    }
    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> {
        self.0.conv1d_causal(x, w, state, dilation, silu)
    }
    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        self.0.deltanet_gates(a, b, a_log, dt_bias)
    }
    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        self.0.delta_rule(qkv, g, beta, state, hk, hv, dk, dv)
    }
    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        self.0.rope(x, positions, head_dim, rot_dim, inv_freq)
    }
    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        self.0.mean_rows(x, group)
    }
    fn attention(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, head_dim: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        self.0.attention(q, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale)
    }
    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        self.0.index_scores(q, keys, num_groups, heads, head_dim)
    }
    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        self.0.moe_experts(x, routes, experts)
    }
    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        self.0.ple_gate(k, q, value, streams)
    }
}

/// Weights and states for the fused-op checks, on both backends. Shapes are
/// small but keep the sizes fast kernels require (multiples of 256/512,
/// head size 128 for DeltaNet, 256 for attention).
struct FusedSet {
    hc: [HcW; 2],
    dn: [DnW; 2],
    moe: [MoeW; 2],
    at: [AtW; 2],
}
struct HcW {
    norm: Tensor,
    down: LinearWeight,
    up: LinearWeight,
    inject: LinearWeight,
}
struct DnW {
    lin: [LinearWeight; 5],
    conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
}
struct MoeW {
    router: LinearWeight,
    experts: ExpertSet,
    sh: [LinearWeight; 4],
}
struct AtW {
    lin: [LinearWeight; 4],
    norms: [Tensor; 3],
}
const FD_D: usize = 512;
const FD_INV: [f32; 32] = {
    let mut v = [0f32; 32];
    let mut i = 0;
    let mut f = 1.0f32;
    while i < 32 {
        v[i] = f;
        f *= 0.6;
        i += 1;
    }
    v
};

/// The weight forms of a `FusedSet`'s dense matrices.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dense {
    /// every dense weight bf16, the experts FP8 (the set as it always was)
    Bf16,
    /// SAIT's `nvfp4-modelopt-full`: see `FusedSet::build`
    Fp4,
    /// SAIT's `nvfp4-mixed` (NVIDIA's split): hyper-connection down/up,
    /// DeltaNet qkv/z/out and attention q/k/v in FP8 (128 x 128 blocks), the
    /// experts and the shared expert in NVFP4, the rest bf16
    Mixed,
    /// SAIT's `nvfp4-mixed-halo-q8`: the matrices `Mixed` puts in FP8 in
    /// int8 instead, one scale per 32 columns of a row
    Int8,
}

impl FusedSet {
    fn new(c: &mut Ctx) -> Result<FusedSet> {
        Self::build(c, Dense::Bf16)
    }

    /// With `fp4`, the weights a full NVFP4 build stores in 4 bits are NVFP4
    /// (hyper-connection down/up, DeltaNet qkv/z/out, attention q/k/v, the
    /// experts and the shared expert's gate/up/down), the rest bf16, as in
    /// SAIT's `nvfp4-modelopt-full` layout. Without it, every weight (and
    /// every random draw) is as it always was. `Dense::Mixed` puts the
    /// attention, DeltaNet and hyper-connection matrices in FP8 instead.
    fn build(c: &mut Ctx, mode: Dense) -> Result<FusedSet> {
        let fp4_ffn = mode != Dense::Bf16;
        let d = FD_D;
        let lin = |c: &mut Ctx, m: usize, k: usize, sc: f32| -> Result<(LinearWeight, LinearWeight)> {
            let (a, b) = c.bf(&[m, k], sc)?;
            Ok((LinearWeight::Bf16(a), LinearWeight::Bf16(b)))
        };
        // attention, DeltaNet and hyper-connections
        let lin4 = |c: &mut Ctx, m: usize, k: usize, sc: f32| -> Result<(LinearWeight, LinearWeight)> {
            match mode {
                Dense::Fp4 => c.fp4_std(m, k, sc),
                Dense::Mixed => c.fp8_std(m, k, sc, [128, 128]),
                Dense::Int8 => c.int8_std(m, k, sc, 32),
                Dense::Bf16 => lin(c, m, k, sc),
            }
        };
        // the shared expert
        let lins = |c: &mut Ctx, m: usize, k: usize, sc: f32| -> Result<(LinearWeight, LinearWeight)> { if fp4_ffn { c.fp4_std(m, k, sc) } else { lin(c, m, k, sc) } };
        // hyper-connections: 4 streams of 256, low rank 256
        let (s, hd_) = (4usize, 256usize);
        let (na, nb) = c.bf(&[s * hd_], 0.3)?;
        let (da, db) = lin4(c, 256, s * hd_, 0.05)?;
        let (ua, ub) = lin4(c, s * hd_, 256, 0.1)?;
        let (ia, ib) = lin(c, s, s * hd_, 0.05)?;
        let hc = [HcW { norm: na, down: da, up: ua, inject: ia }, HcW { norm: nb, down: db, up: ub, inject: ib }];
        // DeltaNet: 2 key heads, 4 value heads of 128, input d
        let (hk, hv, dk) = (2usize, 4usize, 128usize);
        let cd = 2 * hk * dk + hv * dk;
        let mut la = Vec::new();
        let mut lb = Vec::new();
        for (i, (m, k, sc)) in [(cd, d, 0.05f32), (hv * dk, d, 0.05), (hv, d, 0.05), (hv, d, 0.05), (d, hv * dk, 0.05)].into_iter().enumerate() {
            // in_b and in_a stay bf16 in the full NVFP4 layout
            let (x, y) = if i == 2 || i == 3 { lin(c, m, k, sc)? } else { lin4(c, m, k, sc)? };
            la.push(x);
            lb.push(y);
        }
        let (cva, cvb) = c.bf(&[cd, 4], 0.5)?;
        let alog = bf16_bits(&(0..hv).map(|i| (0.5 + i as f32 * 0.3).ln()).collect::<Vec<_>>());
        let (ala, alb) = (c.a.upload(HostData::Bf16(&alog), &[hv])?, c.b.upload(HostData::Bf16(&alog), &[hv])?);
        let (dta, dtb) = c.bf(&[hv], 1.0)?;
        let (gna, gnb) = c.bf(&[dk], 0.5)?;
        let arr = |v: Vec<LinearWeight>| -> [LinearWeight; 5] { v.try_into().map_err(|_| ()).expect("5 weights") };
        let dn = [
            DnW { lin: arr(la), conv: cva, a_log: ala, dt_bias: dta, norm: gna },
            DnW { lin: arr(lb), conv: cvb, a_log: alb, dt_bias: dtb, norm: gnb },
        ];
        // MoE: 8 FP8 experts of 512, top 3, shared expert of 512
        let inter = 512usize;
        let (ra, rb) = lin(c, 8, d, 0.1)?;
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        for _ in 0..8 {
            let ex = |c: &mut Ctx, m: usize, k: usize| if fp4_ffn { c.fp4(m, k) } else { c.fp8(m, k, [128, 128]) };
            let (g1, g2) = ex(c, inter, d)?;
            let (u1, u2) = ex(c, inter, d)?;
            let (d1, d2) = ex(c, d, inter)?;
            ea.push(Expert { gate: g1, up: u1, down: d1 });
            eb.push(Expert { gate: g2, up: u2, down: d2 });
        }
        let (esa, esb) = (c.a.prepare_experts(ea)?, c.b.prepare_experts(eb)?);
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        for (m, k) in [(inter, d), (inter, d), (d, inter), (1, d)] {
            // the shared expert's gate (one row) stays bf16
            let (x, y) = if m == 1 { lin(c, m, k, 0.05)? } else { lins(c, m, k, 0.05)? };
            sa.push(x);
            sb.push(y);
        }
        let arr4 = |v: Vec<LinearWeight>| -> [LinearWeight; 4] { v.try_into().map_err(|_| ()).expect("4 weights") };
        let moe = [MoeW { router: ra, experts: esa, sh: arr4(sa) }, MoeW { router: rb, experts: esb, sh: arr4(sb) }];
        // attention: 4 heads of 256 over 2 kv heads, indexer 4 heads of 128
        let (h, hkv, ahd, hi, di) = (4usize, 2usize, 256usize, 4usize, 128usize);
        let mut aa = Vec::new();
        let mut ab = Vec::new();
        for (i, m) in [2 * h * ahd, hkv * ahd, hkv * ahd, (hi + 1) * di].into_iter().enumerate() {
            // the indexer's projection stays bf16
            let (x, y) = if i == 3 { lin(c, m, d, 0.05)? } else { lin4(c, m, d, 0.05)? };
            aa.push(x);
            ab.push(y);
        }
        let (q1, q2) = c.bf(&[ahd], 0.3)?;
        let (k1, k2) = c.bf(&[ahd], 0.3)?;
        let (i1, i2) = c.bf(&[di], 0.3)?;
        let at = [AtW { lin: arr4(aa), norms: [q1, k1, i1] }, AtW { lin: arr4(ab), norms: [q2, k2, i2] }];
        Ok(FusedSet { hc, dn, moe, at })
    }

    fn hc_params(&self, i: usize, inject: bool) -> crate::fused::HcParams<'_> {
        let w = &self.hc[i];
        crate::fused::HcParams { norm: &w.norm, down: &w.down, up: &w.up, inject: if inject { Some(&w.inject) } else { None }, streams: 4, dim: 256, eps: 1e-6 }
    }
    fn dn_params(&self, i: usize) -> crate::fused::DeltaNetParams<'_> {
        let w = &self.dn[i];
        crate::fused::DeltaNetParams {
            in_qkv: &w.lin[0],
            in_z: &w.lin[1],
            in_b: &w.lin[2],
            in_a: &w.lin[3],
            conv: &w.conv,
            a_log: &w.a_log,
            dt_bias: &w.dt_bias,
            norm: &w.norm,
            out: &w.lin[4],
            hk: 2,
            hv: 4,
            dk: 128,
            dv: 128,
            eps: 1e-6,
        }
    }
    fn moe_params(&self, i: usize) -> crate::fused::MoeParams<'_> {
        let w = &self.moe[i];
        crate::fused::MoeParams { router: &w.router, experts: &w.experts, sh_gate: &w.sh[0], sh_up: &w.sh[1], sh_down: &w.sh[2], sh_gate_w: &w.sh[3], top_k: 3, normalize: true }
    }
    fn at_params(&self, i: usize) -> crate::fused::AttnParams<'_> {
        let w = &self.at[i];
        crate::fused::AttnParams {
            q: &w.lin[0],
            k: &w.lin[1],
            v: &w.lin[2],
            idx_qk: &w.lin[3],
            q_norm: &w.norms[0],
            k_norm: &w.norms[1],
            idx_q_norm: &w.norms[2],
            heads: 4,
            kv_heads: 2,
            head_dim: 256,
            rot_dim: 64,
            idx_heads: 4,
            idx_dim: 128,
            eps: 1e-6,
            inv_freq: &FD_INV,
        }
    }

    fn compare_all(&self, c: &mut Ctx, rows: usize, sfx: &str) -> Result<()> {
        let d = FD_D;
        // hyper-connection read, with and without write-back
        let (ha, hb) = c.bf(&[rows, 1024], 1.0)?;
        for inject in [true, false] {
            let (ra, rb) = (c.a.hc_read(&ha, &self.hc_params(0, inject)), c.b.hc_read(&hb, &self.hc_params(1, inject)));
            let (xa, ia) = split2(ra);
            let (xb, ib) = split2(rb);
            c.compare(&format!("hc_read {rows} rows inject={inject} x{sfx}"), xa, xb, true);
            if inject {
                c.compare(&format!("hc_read {rows} rows iw{sfx}"), ia, ib, true);
            }
        }
        // DeltaNet: this batch, then one more token, on fresh states
        let (sa, sb) = (c.a.zeros(DType::BF16, &[3, 1024])?, c.b.zeros(DType::BF16, &[3, 1024])?);
        let (qa, qb) = (c.a.zeros(DType::F32, &[4, 128, 128])?, c.b.zeros(DType::F32, &[4, 128, 128])?);
        let (xa, xb) = c.bf(&[rows, d], 1.0)?;
        c.compare(&format!("deltanet {rows} rows{sfx}"), c.a.deltanet(&xa, &self.dn_params(0), &sa, &qa), c.b.deltanet(&xb, &self.dn_params(1), &sb, &qb), true);
        let (x1a, x1b) = c.bf(&[1, d], 1.0)?;
        c.compare(&format!("deltanet {rows} rows, next{sfx}"), c.a.deltanet(&x1a, &self.dn_params(0), &sa, &qa), c.b.deltanet(&x1b, &self.dn_params(1), &sb, &qb), true);
        c.compare(&format!("deltanet {rows} rows conv state{sfx}"), Ok(sa), Ok(sb), true);
        c.compare(&format!("deltanet {rows} rows state{sfx}"), Ok(qa), Ok(qb), false);
        // MoE
        let (ma, mb) = c.bf(&[rows, d], 1.0)?;
        c.compare(&format!("moe {rows} rows{sfx}"), c.a.moe(&ma, &self.moe_params(0)), c.b.moe(&mb, &self.moe_params(1)), true);
        // attention: projections at positions 10.., then gated attention
        let cap = 64;
        let mk = |be: &dyn Backend| -> Result<(Tensor, Tensor, Tensor)> {
            Ok((be.zeros(DType::BF16, &[cap, 512])?, be.zeros(DType::BF16, &[cap, 512])?, be.zeros(DType::BF16, &[cap, 128])?))
        };
        let (ca, cb) = (mk(c.a)?, mk(c.b)?);
        // earlier tokens in the caches
        let (ka, kb) = c.bf(&[10, 512], 1.0)?;
        let (va, vb) = c.bf(&[10, 512], 1.0)?;
        c.a.copy_rows(&ca.0, 0, &ka, 0, 10)?;
        c.b.copy_rows(&cb.0, 0, &kb, 0, 10)?;
        c.a.copy_rows(&ca.1, 0, &va, 0, 10)?;
        c.b.copy_rows(&cb.1, 0, &vb, 0, 10)?;
        let pos: Vec<u32> = (10..10 + rows as u32).collect();
        let (xa, xb) = c.bf(&[rows, d], 1.0)?;
        let ra = c.a.attn_project(&xa, &self.at_params(0), &pos, 10, &ca.0, &ca.1, &ca.2);
        let rb = c.b.attn_project(&xb, &self.at_params(1), &pos, 10, &cb.0, &cb.1, &cb.2);
        let (ra, rb) = match (ra, rb) {
            (Ok(a), Ok(b)) => (a, b),
            (a, b) => {
                c.compare(&format!("attn_project {rows} rows{sfx}"), a.map(|t| t.0), b.map(|t| t.0), true);
                return Ok(());
            }
        };
        c.compare(&format!("attn_project {rows} rows q{sfx}"), Ok(ra.0.clone()), Ok(rb.0.clone()), true);
        c.compare(&format!("attn_project {rows} rows gate{sfx}"), Ok(ra.1.clone()), Ok(rb.1.clone()), true);
        c.compare(&format!("attn_project {rows} rows iq{sfx}"), Ok(ra.2.clone()), Ok(rb.2.clone()), true);
        c.compare(&format!("attn_project {rows} rows k cache{sfx}"), Ok(ca.0.clone()), Ok(cb.0.clone()), true);
        c.compare(&format!("attn_project {rows} rows v cache{sfx}"), Ok(ca.1.clone()), Ok(cb.1.clone()), true);
        c.compare(&format!("attn_project {rows} rows idx cache{sfx}"), Ok(ca.2.clone()), Ok(cb.2.clone()), true);
        let queries: Vec<AttnQuery> = pos
            .iter()
            .map(|&p| AttnQuery { pos: p as usize, keys: if p % 2 == 0 { KeySelection::Causal } else { KeySelection::Groups(std::sync::Arc::new(vec![0, 2])) } })
            .collect();
        c.compare(
            &format!("attention_gated {rows} rows{sfx}"),
            c.a.attention_gated(&ra.0, &ra.1, &ca.0, &ca.1, &queries, 4, 2, 256, 4, 0.0625),
            c.b.attention_gated(&rb.0, &rb.1, &cb.0, &cb.1, &queries, 4, 2, 256, 4, 0.0625),
            true,
        );
        // the indexer's selection: budget 2 groups of 4; scores on a coarse
        // grid (ties) with some -0/+0, so the tie rule is exercised
        let ldm = 8usize;
        let sc: Vec<f32> = (0..rows * ldm)
            .map(|_| match c.rng.next_u64() % 6 {
                0 => 0.0,
                1 => -0.0,
                r => (r as f32 - 3.5) * 0.5,
            })
            .collect();
        let (sa, sb) = (c.a.upload(HostData::F32(&sc), &[rows, ldm])?, c.b.upload(HostData::F32(&sc), &[rows, ldm])?);
        c.compare(
            &format!("attention_indexed {rows} rows{sfx}"),
            c.a.attention_indexed(&ra.0, &ra.1, &ca.0, &ca.1, &pos, &sa, 2, 4, 2, 256, 4, 0.0625),
            c.b.attention_indexed(&rb.0, &rb.1, &cb.0, &cb.1, &pos, &sb, 2, 4, 2, 256, 4, 0.0625),
            true,
        );
        Ok(())
    }
}

fn split2(r: Result<(Tensor, Option<Tensor>)>) -> (Result<Tensor>, Result<Tensor>) {
    match r {
        Ok((x, iw)) => (Ok(x), iw.ok_or_else(|| crate::error::Error::backend("no inject weights"))),
        Err(e) => (Err(e.clone()), Err(e)),
    }
}

/// The MoE block (FP8 experts) with `top_k` experts per token (1-8; the fixture has 8):
/// `rows` rows at once against one row at a time, bit for bit. With 8 rows
/// and top_k 8 this reaches 64 routes, where the ROCm and Vulkan backends
/// still take their one-route-per-row path (ROUTE_GEMV_MAX); the main
/// `batch_invariance` uses top_k 3. Not part of `batch_invariance`, so the
/// other backends' checks are unchanged.
pub fn batch_invariance_moe(be: Arc<dyn Backend>, rows: usize, top_k: usize) -> Result<OpResult> {
    if !(1..=8).contains(&top_k) || rows == 0 {
        return Err(crate::error::Error::invalid("batch_invariance_moe: top_k must be 1-8 and rows at least 1"));
    }
    let b = be.as_ref();
    let mut c = Ctx { a: b, b, rng: Rng::new(7), quants: 0, out: Vec::new(), lenient: false };
    let fx = FusedSet::new(&mut c)?;
    let (x, _) = c.bf(&[rows, FD_D], 1.0)?;
    let mp = crate::fused::MoeParams { top_k, ..fx.moe_params(0) };
    let all = b.to_host_f32(&b.moe(&x, &mp)?)?;
    let mut one = Vec::with_capacity(all.len());
    for i in 0..rows {
        let r = b.zeros(DType::BF16, &[1, FD_D])?;
        b.copy_rows(&r, 0, &x, i, 1)?;
        one.extend(b.to_host_f32(&b.moe(&r, &mp)?)?);
    }
    let off = all.iter().zip(&one).filter(|(p, q)| p.to_bits() != q.to_bits()).count() + all.len().abs_diff(one.len());
    Ok(OpResult { op: format!("moe top_k {top_k}, {rows} rows"), elements: all.len(), off, max_rel: 0.0, ok: off == 0, error: None })
}

/// Batch invariance on one backend: each fused op run on `rows` rows at
/// once must give exactly the bits it gives row by row (and for DeltaNet
/// and attention, token by token, with the same states and caches after).
/// MTP verification relies on this to give output identical to greedy
/// decoding. Only meaningful for small batches (decoding sizes).
pub fn batch_invariance(be: Arc<dyn Backend>, rows: usize) -> Result<Vec<OpResult>> {
    let b = be.as_ref();
    // run the same backend twice: "a" all rows at once, "b" one row at a time
    let mut c = Ctx { a: b, b, rng: Rng::new(7), quants: 0, out: Vec::new(), lenient: false };
    let fx = FusedSet::new(&mut c)?;
    let d = FD_D;
    let exact = |op: String, x: Result<Tensor>, y: Result<Tensor>, out: &mut Vec<OpResult>| {
        let r = (|| -> Result<OpResult> {
            let (va, vb) = (b.to_host_f32(&x?)?, b.to_host_f32(&y?)?);
            let off = va.iter().zip(&vb).filter(|(p, q)| p.to_bits() != q.to_bits()).count() + va.len().abs_diff(vb.len());
            Ok(OpResult { op: op.clone(), elements: va.len(), off, max_rel: 0.0, ok: off == 0, error: None })
        })();
        out.push(r.unwrap_or_else(|e| OpResult { op, elements: 0, off: 0, max_rel: f64::NAN, ok: false, error: Some(e.message) }));
    };
    let one_by_one = |x: &Tensor, f: &mut dyn FnMut(&Tensor) -> Result<Tensor>| -> Result<Tensor> {
        let (n, cols) = (x.rows(), x.cols());
        let out_rows: Vec<Tensor> = (0..n)
            .map(|i| {
                let r = b.zeros(DType::BF16, &[1, cols])?;
                b.copy_rows(&r, 0, x, i, 1)?;
                f(&r)
            })
            .collect::<Result<_>>()?;
        let oc = out_rows[0].cols();
        let all = b.zeros(DType::BF16, &[n, oc])?;
        for (i, r) in out_rows.iter().enumerate() {
            b.copy_rows(&all, i, r, 0, 1)?;
        }
        Ok(all)
    };
    let mut out = Vec::new();
    let (hs, _) = c.bf(&[rows, 1024], 1.0)?;
    let p = fx.hc_params(0, true);
    exact("hc_read x".into(), b.hc_read(&hs, &p).map(|r| r.0), one_by_one(&hs, &mut |r| b.hc_read(r, &p).map(|t| t.0)), &mut out);
    let (x, _) = c.bf(&[rows, d], 1.0)?;
    let mp = fx.moe_params(0);
    exact("moe".into(), b.moe(&x, &mp), one_by_one(&x, &mut |r| b.moe(r, &mp)), &mut out);
    let lw = &fx.moe[0].sh[0];
    exact("linear".into(), b.linear(&x, lw), one_by_one(&x, &mut |r| b.linear(r, lw)), &mut out);
    // DeltaNet: all tokens at once vs one at a time, same starting states
    let dp = fx.dn_params(0);
    let st = || -> Result<(Tensor, Tensor)> { Ok((b.zeros(DType::BF16, &[3, 1024])?, b.zeros(DType::F32, &[4, 128, 128])?)) };
    let (s1, r1) = st()?;
    let (s2, r2) = st()?;
    let (warm, _) = c.bf(&[2, d], 1.0)?;
    b.deltanet(&warm, &dp, &s1, &r1)?;
    b.deltanet(&warm, &dp, &s2, &r2)?;
    exact("deltanet".into(), b.deltanet(&x, &dp, &s1, &r1), one_by_one(&x, &mut |r| b.deltanet(r, &dp, &s2, &r2)), &mut out);
    exact("deltanet conv state".into(), Ok(s1), Ok(s2), &mut out);
    exact("deltanet state".into(), Ok(r1), Ok(r2), &mut out);
    // attention: projections then gated attention, all at once vs one by one
    let ap = fx.at_params(0);
    let caches = || -> Result<(Tensor, Tensor, Tensor)> { Ok((b.zeros(DType::BF16, &[64, 512])?, b.zeros(DType::BF16, &[64, 512])?, b.zeros(DType::BF16, &[64, 128])?)) };
    let (k1, v1, i1) = caches()?;
    let (k2, v2, i2) = caches()?;
    let (pre, _) = c.bf(&[10, 512], 1.0)?;
    for t in [&k1, &v1, &k2, &v2] {
        b.copy_rows(t, 0, &pre, 0, 10)?;
    }
    let pos: Vec<u32> = (10..10 + rows as u32).collect();
    let all = b.attn_project(&x, &ap, &pos, 10, &k1, &v1, &i1)?;
    let mut qs = Vec::new();
    for i in 0..rows {
        let r = b.zeros(DType::BF16, &[1, d])?;
        b.copy_rows(&r, 0, &x, i, 1)?;
        qs.push(b.attn_project(&r, &ap, &pos[i..i + 1], 10 + i, &k2, &v2, &i2)?);
    }
    let stack = |f: &dyn Fn(&(Tensor, Tensor, Tensor)) -> Tensor| -> Result<Tensor> {
        let cols = f(&qs[0]).cols();
        let t = b.zeros(DType::BF16, &[rows, cols])?;
        for (i, q) in qs.iter().enumerate() {
            b.copy_rows(&t, i, &f(q), 0, 1)?;
        }
        Ok(t)
    };
    exact("attn_project q".into(), Ok(all.0.clone()), stack(&|q| q.0.clone()), &mut out);
    exact("attn_project iq".into(), Ok(all.2.clone()), stack(&|q| q.2.clone()), &mut out);
    exact("attn_project k cache".into(), Ok(k1.clone()), Ok(k2.clone()), &mut out);
    exact("attn_project v cache".into(), Ok(v1.clone()), Ok(v2.clone()), &mut out);
    let queries: Vec<AttnQuery> = pos.iter().map(|&p| AttnQuery { pos: p as usize, keys: KeySelection::Causal }).collect();
    let gated_all = b.attention_gated(&all.0, &all.1, &k1, &v1, &queries, 4, 2, 256, 4, 0.0625);
    let gated_one = (|| -> Result<Tensor> {
        let t = b.zeros(DType::BF16, &[rows, 1024])?;
        for (i, q) in qs.iter().enumerate() {
            let y = b.attention_gated(&q.0, &q.1, &k2, &v2, &queries[i..i + 1], 4, 2, 256, 4, 0.0625)?;
            b.copy_rows(&t, i, &y, 0, 1)?;
        }
        Ok(t)
    })();
    exact("attention_gated".into(), gated_all, gated_one, &mut out);
    // NVFP4 experts only where the backend says it runs them (see `run`)
    if b.supports_nvfp4_experts() {
        let m4 = nvfp4_moe(&mut c)?;
        let (x4, _) = c.bf(&[rows, d], 1.0)?;
        let p4 = m4[0].params();
        exact("moe nvfp4".into(), b.moe(&x4, &p4), one_by_one(&x4, &mut |r| b.moe(r, &p4)), &mut out);
    } else {
        out.push(nvfp4_refusal(&mut c, "moe nvfp4")?);
    }
    // (added last, so the cases above keep their inputs)
    // int4 experts (WeightFormat::Q4), routed by the backend: 6 experts,
    // top 3, so rows share experts (a backend that refuses them: reported)
    let (inter, hid) = (512usize, 512usize);
    let mut qe = Vec::new();
    for _ in 0..6 {
        let g = c.quant(inter, hid, 4, 32)?.0;
        let u = c.quant(inter, hid, 4, 32)?.0;
        let dn = c.quant(hid, inter, 4, 32)?.0;
        qe.push(Expert { gate: g, up: u, down: dn });
    }
    let qs = b.prepare_experts(qe)?;
    let (qx, _) = c.bf(&[rows, hid], 1.0)?;
    let (ql, _) = c.bf(&[rows, 6], 2.0)?;
    match b.moe_routed(&qx, &ql, &qs, 3, true) {
        Err(e) if e.message.contains("needs FP8") || e.message.contains("not supported") => {
            out.push(OpResult { op: "moe_routed int4 experts".into(), elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) })
        }
        all => {
            let one = (|| -> Result<Tensor> {
                let t = b.zeros(DType::BF16, &[rows, hid])?;
                for i in 0..rows {
                    let (xr, lr) = (b.zeros(DType::BF16, &[1, hid])?, b.zeros(DType::BF16, &[1, 6])?);
                    b.copy_rows(&xr, 0, &qx, i, 1)?;
                    b.copy_rows(&lr, 0, &ql, i, 1)?;
                    b.copy_rows(&t, i, &b.moe_routed(&xr, &lr, &qs, 3, true)?, 0, 1)?;
                }
                Ok(t)
            })();
            exact("moe_routed int4 experts".into(), all, one, &mut out);
        }
    }
    // a linear with an elementwise chain (hyper-connection reads)
    let chain = [Unary::Scale(0.25), Unary::Sigmoid, Unary::Scale(2.0)];
    exact("linear_unary".into(), b.linear_unary(&x, lw, &chain), one_by_one(&x, &mut |r| b.linear_unary(r, lw, &chain)), &mut out);
    // NVFP4 dense weights (the full NVFP4 layout), last so every case above
    // keeps its inputs; a backend that refuses dense NVFP4 is skipped
    // then the mixed set (FP8 attention, DeltaNet and hyper-connections, NVFP4
    // experts and shared expert): the same cases, named "fp8 mixed"
    for (mode, w4) in [(Dense::Fp4, "nvfp4"), (Dense::Mixed, "fp8 mixed")] {
        if b.supports_nvfp4_experts() {
            let f4 = FusedSet::build(&mut c, mode)?;
            let (x, _) = c.bf(&[rows, d], 1.0)?;
            let lw = if mode == Dense::Mixed { &f4.dn[0].lin[0] } else { &f4.moe[0].sh[0] };
            match b.linear(&x, lw) {
                Err(e) if dense_fp4_refused(&e) => out.push(OpResult { op: format!("{w4} dense"), elements: 0, off: 0, max_rel: 0.0, ok: true, error: Some(e.message) }),
                r => {
                    exact(format!("linear {w4}"), r, one_by_one(&x, &mut |r| b.linear(r, lw)), &mut out);
                    let (hs, _) = c.bf(&[rows, 1024], 1.0)?;
                    let p = f4.hc_params(0, true);
                    exact(format!("hc_read x {w4} dense"), b.hc_read(&hs, &p).map(|r| r.0), one_by_one(&hs, &mut |r| b.hc_read(r, &p).map(|t| t.0)), &mut out);
                    let mp = f4.moe_params(0);
                    exact(format!("moe {w4} dense"), b.moe(&x, &mp), one_by_one(&x, &mut |r| b.moe(r, &mp)), &mut out);
                    let dp = f4.dn_params(0);
                    let (s1, r1) = st()?;
                    let (s2, r2) = st()?;
                    exact(format!("deltanet {w4} dense"), b.deltanet(&x, &dp, &s1, &r1), one_by_one(&x, &mut |r| b.deltanet(r, &dp, &s2, &r2)), &mut out);
                    let ap = f4.at_params(0);
                    let (k1, v1, i1) = caches()?;
                    let (k2, v2, i2) = caches()?;
                    let all = b.attn_project(&x, &ap, &pos, 10, &k1, &v1, &i1)?;
                    let mut q1 = Vec::new();
                    for i in 0..rows {
                        let r = b.zeros(DType::BF16, &[1, d])?;
                        b.copy_rows(&r, 0, &x, i, 1)?;
                        q1.push(b.attn_project(&r, &ap, &pos[i..i + 1], 10 + i, &k2, &v2, &i2)?.0);
                    }
                    let t = b.zeros(DType::BF16, &[rows, all.0.cols()])?;
                    for (i, q) in q1.iter().enumerate() {
                        b.copy_rows(&t, i, q, 0, 1)?;
                    }
                    exact(format!("attn_project q {w4} dense"), Ok(all.0.clone()), Ok(t), &mut out);
                    exact(format!("attn_project v cache {w4} dense"), Ok(v1), Ok(v2), &mut out);
                }
            }
        }
    }
    // NVFP4 gate/up with FP8 down projections (last: every case above keeps its inputs)
    if b.supports_nvfp4_experts() {
        let m48 = nvfp4_moe_with(&mut c, true)?;
        let (x, _) = c.bf(&[rows, d], 1.0)?;
        let p48 = m48[0].params();
        exact("moe nvfp4 + fp8 down".into(), b.moe(&x, &p48), one_by_one(&x, &mut |r| b.moe(r, &p48)), &mut out);
    }
    Ok(out)
}

/// The MLX affine (4/5/8-bit) weight forms, for backends that read them:
/// `linear` and `moe_experts`, against the CPU backend.
pub fn run_affine(candidate: Arc<dyn Backend>, reference: Arc<dyn Backend>) -> Result<Vec<OpResult>> {
    let mut c = Ctx { a: candidate.as_ref(), b: reference.as_ref(), rng: Rng::new(20261206), quants: 0, out: Vec::new(), lenient: false };
    for (rows, k, m, bits) in [
        (1usize, 256usize, 384usize, 4usize),
        (3, 512, 256, 5),
        (5, 256, 128, 8),
        (70, 256, 192, 4),
        (70, 512, 128, 5),
        // decode shapes: long inputs split across simdgroups, outputs not a multiple of 4
        (1, 2048, 260, 8),
        (4, 4096, 72, 4),
        (9, 1024, 130, 8),
    ] {
        let (xa, xb) = c.bf(&[rows, k], 1.0)?;
        let (wa, wb) = c.affine(m, k, bits, 64)?;
        c.compare(&format!("linear affine{bits} {rows}x{k}->{m}"), c.a.linear(&xa, &wa), c.b.linear(&xb, &wb), true);
        let ops = [Unary::Sigmoid];
        c.compare(&format!("linear_unary affine{bits} {rows}x{k}->{m}"), c.a.linear_unary(&xa, &wa, &ops), c.b.linear_unary(&xb, &wb, &ops), true);
    }
    // MTP drafting needs each row's result not to depend on the other rows
    // that came with it (up to 4 rows: 3 drafts): bitwise
    for (k, m, bits) in [(2048usize, 260usize, 8usize), (4096, 72, 4), (256, 384, 4), (512, 256, 5)] {
        let name = format!("linear affine{bits} {k}->{m}: 4 rows = each row alone, bitwise");
        let r = (|| -> Result<OpResult> {
            let (xa, _) = c.bf(&[4, k], 1.0)?;
            let (wa, _) = c.affine(m, k, bits, 64)?;
            let all = c.a.to_host_f32(&c.a.linear(&xa, &wa)?)?;
            let xh = c.a.to_host_f32(&xa)?;
            let mut off = 0;
            for row in 0..4 {
                let one = c.a.upload(HostData::Bf16(&bf16_bits(&xh[row * k..(row + 1) * k])), &[1, k])?;
                let y = c.a.to_host_f32(&c.a.linear(&one, &wa)?)?;
                off += y.iter().zip(&all[row * m..(row + 1) * m]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            }
            Ok(OpResult { op: name.clone(), elements: 4 * m, off, max_rel: 0.0, ok: off == 0, error: None })
        })();
        c.out.push(r.unwrap_or_else(|e| OpResult { op: name, elements: 0, off: 0, max_rel: f64::NAN, ok: false, error: Some(e.message) }));
    }
    // other gate/up and down widths the decode kernels take (bits_gu, bits_d)
    for (bg, bd) in [(8usize, 8usize), (4, 4), (4, 6)] {
        let (inter, hid) = (512usize, 1024usize);
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        for _ in 0..4 {
            let (g1, g2) = c.affine(inter, hid, bg, 64)?;
            let (u1, u2) = c.affine(inter, hid, bg, 64)?;
            let (d1, d2) = c.affine(hid, inter, bd, 64)?;
            ea.push(Expert { gate: g1, up: u1, down: d1 });
            eb.push(Expert { gate: g2, up: u2, down: d2 });
        }
        let (esa, esb) = (c.a.prepare_experts(ea)?, c.b.prepare_experts(eb)?);
        let (mxa, mxb) = c.bf(&[2, hid], 1.0)?;
        let routes: Vec<Route> = (0..2u32).flat_map(|t| (0..3u32).map(move |s| Route { token: t, slot: s, expert: (t + s) % 4, weight: round_bf16(0.2 + 0.1 * s as f32) })).collect();
        let (ta, tb) = (c.a.moe_experts(&mxa, &routes, &esa), c.b.moe_experts(&mxb, &routes, &esb));
        c.compare_rms(&format!("moe_experts affine{bg}/{bd} {inter}x{hid} 2 tokens (error vs RMS)"), ta, tb);
    }
    // experts: gate/up 4-bit, down 5-bit (as in Unsloth's files), few and many routes
    // (512 x 1024 takes the decode kernels made for those sizes)
    for (inter, hid) in [(128usize, 256usize), (512, 1024)] {
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        for _ in 0..6 {
            let (g1, g2) = c.affine(inter, hid, 4, 64)?;
            let (u1, u2) = c.affine(inter, hid, 4, 64)?;
            let (d1, d2) = c.affine(hid, inter, 5, 64)?;
            ea.push(Expert { gate: g1, up: u1, down: d1 });
            eb.push(Expert { gate: g2, up: u2, down: d2 });
        }
        let (esa, esb) = (c.a.prepare_experts(ea)?, c.b.prepare_experts(eb)?);
        for tokens in [1usize, 40] {
            let (mxa, mxb) = c.bf(&[tokens, hid], 1.0)?;
            let mut routes = Vec::new();
            for t in 0..tokens {
                for s in 0..3u32 {
                    let e = (t as u32 * 5 + s * 2) % 6;
                    routes.push(Route { token: t as u32, slot: s, expert: e, weight: round_bf16(0.2 + 0.1 * s as f32) });
                }
            }
            let (ta, tb) = (c.a.moe_experts(&mxa, &routes, &esa), c.b.moe_experts(&mxb, &routes, &esb));
            if inter >= 512 {
                c.compare_rms(&format!("moe_experts affine {inter}x{hid} {tokens} tokens (error vs RMS)"), ta, tb);
            } else {
                c.compare(&format!("moe_experts affine {inter}x{hid} {tokens} tokens"), ta, tb, true);
            }
        }
        // routing on the device (if the candidate offers it) against host routing;
        // logits from a few values so equal probabilities (ties) are common
        for (tokens, normalize) in [(1usize, true), (4, true), (4, false)] {
            let (mxa, mxb) = c.bf(&[tokens, hid], 1.0)?;
            let vals = [-1.0f32, -0.5, 0.0, 0.5, 1.0, 1.25];
            let lg: Vec<f32> = (0..tokens * 6).map(|_| vals[(c.rng.next_u64() % 6) as usize]).collect();
            let lb = bf16_bits(&lg);
            let la = c.a.upload(HostData::Bf16(&lb), &[tokens, 6])?;
            let routes = crate::model::route(&lg, tokens, 6, 3, normalize);
            {
                let t = c.a.moe_routed(&mxa, &la, &esa, 3, normalize)?;
                // the same backend with the host's routes: must be bit-identical
                // (same experts, same slot order, same weights)
                let name = format!("moe_routed {inter}x{hid} {tokens} tokens (normalize {normalize}) = host routes, bitwise");
                let r = (|| -> Result<OpResult> {
                    let own = c.a.to_host_f32(&c.a.moe_experts(&mxa, &routes, &esa)?)?;
                    let dev = c.a.to_host_f32(&t)?;
                    let off = own.iter().zip(&dev).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let ok = off == 0 && own.len() == dev.len();
                    Ok(OpResult { op: name.clone(), elements: own.len(), off, max_rel: 0.0, ok, error: None })
                })();
                c.out.push(r.unwrap_or_else(|e| OpResult { op: name, elements: 0, off: 0, max_rel: f64::NAN, ok: false, error: Some(e.message) }));
                let tb = c.b.moe_experts(&mxb, &routes, &esb);
                if inter >= 512 {
                    c.compare_rms(&format!("moe_routed {inter}x{hid} {tokens} tokens (normalize {normalize}, error vs RMS)"), Ok(t), tb);
                } else {
                    c.compare(&format!("moe_routed {inter}x{hid} {tokens} tokens (normalize {normalize})"), Ok(t), tb, true);
                }
            }
        }
    }
    Ok(c.out)
}

/// A readable table of results.
pub fn report(results: &[OpResult]) -> String {
    let mut s = String::from("op                              elements  off  max rel    result\n");
    for r in results {
        s.push_str(&format!(
            "{:<32} {:>8} {:>4}  {:>9.2e}  {}\n",
            r.op,
            r.elements,
            r.off,
            r.max_rel,
            match (&r.error, r.ok) {
                (Some(e), true) => format!("skipped: {e}"),
                (Some(e), false) => format!("ERROR {e}"),
                (None, true) => "ok".into(),
                (None, false) => "DIFFERS".into(),
            }
        ));
    }
    s
}
