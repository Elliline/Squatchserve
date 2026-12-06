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
    out: Vec<OpResult>,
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
            Ok(diff(op, &va, &vb, bf16))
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
    let mut c = Ctx { a: candidate.as_ref(), b: reference.as_ref(), rng: Rng::new(20261205), out: Vec::new() };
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

    // PLE gate
    let (pka, pkb) = c.bf(&[n, 4 * 256], 1.0)?;
    let (pqa, pqb) = c.bf(&[n, 4 * 256], 1.0)?;
    let (pva, pvb) = c.bf(&[n, 256], 1.0)?;
    c.compare("ple_gate", c.a.ple_gate(&pka, &pqa, &pva, 4), c.b.ple_gate(&pkb, &pqb, &pvb, 4), true);
    let _ = c.f32s(&[0.0], &[1]);
    Ok(c.out)
}

/// The MLX affine (4/5/8-bit) weight forms, for backends that read them:
/// `linear` and `moe_experts`, against the CPU backend.
pub fn run_affine(candidate: Arc<dyn Backend>, reference: Arc<dyn Backend>) -> Result<Vec<OpResult>> {
    let mut c = Ctx { a: candidate.as_ref(), b: reference.as_ref(), rng: Rng::new(20261206), out: Vec::new() };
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
            if let Some(t) = c.a.moe_routed(&mxa, &la, 3, normalize, &esa)? {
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
                (Some(e), _) => format!("ERROR {e}"),
                (None, true) => "ok".into(),
                (None, false) => "DIFFERS".into(),
            }
        ));
    }
    s
}
