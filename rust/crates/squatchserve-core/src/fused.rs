//! Fused block ops: the bigger steps of the Qwen4 graph, as single
//! `Backend` calls.
//!
//! Each fused op is defined by the composition of primitive ops written
//! here (the default implementation every backend gets for free). A backend
//! may override one with its own kernels to cut launches and host round
//! trips, as long as it follows the same rounding points; the composition
//! below is the specification. Nothing changes for a backend that doesn't
//! override them: it computes exactly what the model computed before these
//! ops existed.
//!
//! The functions here are public so an overriding backend can fall back to
//! the composition (the CUDA backend does for long prompts).

use crate::backend::*;
use crate::error::{Error, Result};

/// One hyper-connection read (`Backend::hc_read`).
pub struct HcParams<'a> {
    /// RMS-norm weight `[S·D]` (unit offset).
    pub norm: &'a Tensor,
    /// `[R, S·D]`
    pub down: &'a LinearWeight,
    /// `[S·D, R]`
    pub up: &'a LinearWeight,
    /// `[S, S·D]`; None for the final mixer (no write-back).
    pub inject: Option<&'a LinearWeight>,
    pub streams: usize,
    /// One stream's width D.
    pub dim: usize,
    pub eps: f32,
}

/// Gated residual read. `hs [n, S·D]` ->
/// - `x [n, D]`: `normed = rms_norm(hs, norm, D, unit offset)`,
///   `m = rb(silu(rb(rb(normed·downᵀ) / S)))` (the division is `Scale(1/S)`),
///   `u = rb(sigmoid(rb(m·upᵀ)))`, `x = hc_mix(normed, u)`;
/// - `iw [n, S]` (if `inject`): `rb(2 · rb(sigmoid(rb(rb(normed·injectᵀ) / S))))`.
/// Runs `f`, a run of linears on one shared input, between
/// `Backend::independent_linears(true)` and `(false)` (switched off again
/// whatever `f` returns). The linears are issued in the same order as
/// written; only the backend's ordering between them may relax.
fn independent<B: Backend + ?Sized, T>(be: &B, f: impl FnOnce() -> Result<T>) -> Result<T> {
    /// Closes the run however `f` ends (also on a panic).
    struct Close<'a, B: Backend + ?Sized>(&'a B);
    impl<B: Backend + ?Sized> Drop for Close<'_, B> {
        fn drop(&mut self) {
            self.0.independent_linears(false);
        }
    }
    be.independent_linears(true);
    let _close = Close(be);
    f()
}

pub fn hc_read<B: Backend + ?Sized>(be: &B, hs: &Tensor, p: &HcParams) -> Result<(Tensor, Option<Tensor>)> {
    let normed = be.rms_norm(hs, p.norm, p.dim, p.eps, true)?;
    hc_read_normed(be, &normed, p)
}

/// `hc_inject` then `hc_read` of its result (`Backend::hc_inject_read`):
/// `(hs, x, iw)`.
pub fn hc_inject_read<B: Backend + ?Sized>(be: &B, hyper: &Tensor, h: &Tensor, iw: &Tensor, p: &HcParams) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let hs = be.hc_inject(hyper, h, iw)?;
    let (x, iw) = be.hc_read(&hs, p)?;
    Ok((hs, x, iw))
}

/// `hc_read` after its first step: `normed = rms_norm(hs, norm, D, unit offset)`.
pub fn hc_read_normed<B: Backend + ?Sized>(be: &B, normed: &Tensor, p: &HcParams) -> Result<(Tensor, Option<Tensor>)> {
    let s = p.streams as f32;
    let normed = normed.clone();
    // inject weights next to `down` (both read only `normed`, so a device
    // that overlaps independent work runs them together)
    let (iw, m) = independent(be, || {
        let iw = match p.inject {
            Some(inj) => Some(be.linear_unary(&normed, inj, &[Unary::Scale(1.0 / s), Unary::Sigmoid, Unary::Scale(2.0)])?),
            None => None,
        };
        Ok((iw, be.linear_unary(&normed, p.down, &[Unary::Scale(1.0 / s), Unary::Silu])?))
    })?;
    let u = be.linear_unary(&m, p.up, &[Unary::Sigmoid])?;
    let x = be.hc_mix(&normed, &u, p.streams)?;
    Ok((x, iw))
}

/// One Gated DeltaNet mixer (`Backend::deltanet`).
pub struct DeltaNetParams<'a> {
    pub in_qkv: &'a LinearWeight,
    pub in_z: &'a LinearWeight,
    pub in_b: &'a LinearWeight,
    pub in_a: &'a LinearWeight,
    /// `[C, K]` depthwise conv weight (C = 2·Hk·dk + Hv·dv).
    pub conv: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    /// `[dv]` gated-norm weight.
    pub norm: &'a Tensor,
    pub out: &'a LinearWeight,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub eps: f32,
}

/// Gated DeltaNet: `qkv = conv1d_causal(x·in_qkvᵀ, conv, silu)`, gates from
/// `x·in_aᵀ`, `x·in_bᵀ`, the delta rule over the recurrent state, the gated
/// norm with `z = x·in_zᵀ`, then `out`. Updates both states.
pub fn deltanet<B: Backend + ?Sized>(be: &B, x: &Tensor, p: &DeltaNetParams, conv_state: &Tensor, rec: &Tensor) -> Result<Tensor> {
    let (qkv, z, b, a) = independent(be, || Ok((be.linear(x, p.in_qkv)?, be.linear(x, p.in_z)?, be.linear(x, p.in_b)?, be.linear(x, p.in_a)?)))?;
    let (g, beta) = be.deltanet_gates(&a, &b, p.a_log, p.dt_bias)?;
    let qkv = be.conv1d_causal(&qkv, p.conv, conv_state, 1, true)?;
    let o = be.delta_rule(&qkv, &g, &beta, rec, p.hk, p.hv, p.dk, p.dv)?;
    let o = be.gated_rms_norm(&o, &z, p.norm, p.dv, p.eps)?;
    be.linear(&o, p.out)
}

/// `deltanet`, one token at a time, keeping each state after every token
/// but the last (`Backend::deltanet_ckpt`). One token at a time is exactly
/// what plain decoding computes, so a backend that keeps this default stays
/// identical to it.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_ckpt<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    p: &DeltaNetParams,
    conv_state: &Tensor,
    rec: &Tensor,
    conv_ck: &Tensor,
    rec_ck: &Tensor,
) -> Result<Tensor> {
    let (n, d) = (x.rows(), x.cols());
    let hist = conv_state.rows();
    let rec1 = rec.view(&[1, rec.numel()]);
    let mut out: Option<Tensor> = None;
    for t in 0..n {
        let xt = be.empty(x.dtype, &[1, d])?;
        be.copy_rows(&xt, 0, x, t, 1)?;
        let y = be.deltanet(&xt, p, conv_state, rec)?;
        let o = match &out {
            Some(o) => o.clone(),
            None => {
                let o = be.empty(y.dtype, &[n, y.cols()])?;
                out = Some(o.clone());
                o
            }
        };
        be.copy_rows(&o, t, &y, 0, 1)?;
        if t + 1 < n {
            be.copy_rows(conv_ck, t * hist, conv_state, 0, hist)?;
            be.copy_rows(rec_ck, t, &rec1, 0, 1)?;
        }
    }
    out.ok_or_else(|| crate::error::Error::invalid("deltanet_ckpt needs at least one token"))
}

/// One MoE block (`Backend::moe`).
pub struct MoeParams<'a> {
    pub router: &'a LinearWeight,
    pub experts: &'a ExpertSet,
    pub sh_gate: &'a LinearWeight,
    pub sh_up: &'a LinearWeight,
    pub sh_down: &'a LinearWeight,
    /// `[1, D]` shared-expert gate.
    pub sh_gate_w: &'a LinearWeight,
    pub top_k: usize,
    pub normalize: bool,
}

/// MoE: routing as `route` does it on the router's bf16 logits, the routed
/// experts (`moe_experts`), the shared expert
/// `sh = rb(rb(down(swiglu(gate·x, up·x))) · rb(sigmoid(rb(x·sh_gate_wᵀ))))`
/// and `y = rb(routed + sh)`.
pub fn moe<B: Backend + ?Sized>(be: &B, x: &Tensor, p: &MoeParams) -> Result<Tensor> {
    // the shared expert's input projections first, next to the router (all
    // read only x; a device that overlaps independent work runs them together)
    let (sg, sh_g, sh_u, logits) = independent(be, || {
        Ok((be.linear_unary(x, p.sh_gate_w, &[Unary::Sigmoid])?, be.linear(x, p.sh_gate)?, be.linear(x, p.sh_up)?, be.linear(x, p.router)?))
    })?;
    // routing on the host or the device (`Backend::moe_routed`), then the experts
    if logits.rows() != x.rows() {
        return Err(crate::error::Error::backend("router output has the wrong shape"));
    }
    let routed = be.moe_routed(x, &logits, p.experts, p.top_k, p.normalize)?;
    let sh = be.linear(&be.swiglu(&sh_g, &sh_u)?, p.sh_down)?;
    let sh = be.binary(&sh, &sg, Binary::Mul, Broadcast::RowScalar)?;
    be.binary(&routed, &sh, Binary::Add, Broadcast::Same)
}

/// The shared-expert half of `moe`, added to the routed output.
pub fn moe_shared_add<B: Backend + ?Sized>(be: &B, x: &Tensor, p: &MoeParams, routed: &Tensor) -> Result<Tensor> {
    let sg = be.linear_unary(x, p.sh_gate_w, &[Unary::Sigmoid])?;
    let sh = be.swiglu(&be.linear(x, p.sh_gate)?, &be.linear(x, p.sh_up)?)?;
    let sh = be.linear(&sh, p.sh_down)?;
    let sh = be.binary(&sh, &sg, Binary::Mul, Broadcast::RowScalar)?;
    be.binary(routed, &sh, Binary::Add, Broadcast::Same)
}

/// MoE routing as the reference does it: softmax (float32) over the bf16
/// router logits, top-k (ties: lower expert index kept, as the reference
/// does), renormalize (float32), round to bf16.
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
        // by index. (Within the chosen k its order varies; that only changes the
        // order of a k-term float32 sum.)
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

/// One sparse-attention layer's projections (`Backend::attn_project`).
pub struct AttnParams<'a> {
    /// `[2·H·hd, D]`: per head, hd query columns then hd gate columns.
    pub q: &'a LinearWeight,
    pub k: &'a LinearWeight,
    pub v: &'a LinearWeight,
    /// `[(Hi + 1)·di, D]`: Hi indexer query heads, then one indexer key.
    pub idx_qk: &'a LinearWeight,
    pub q_norm: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub idx_q_norm: &'a Tensor,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub eps: f32,
    pub inv_freq: &'a [f32],
}

/// Sparse attention's projections for new tokens at `positions` (the
/// first is `p0`): writes roped keys, values and raw indexer keys into the
/// caches at rows `p0..p0+n`, and returns `(q, gate, iq)`:
/// `q = rope(rms_norm(q part, q_norm, unit))`, `gate` the raw gate columns
/// `[n, H·hd]`, `iq = rope(rms_norm(indexer query, idx_q_norm, unit))`.
#[allow(clippy::too_many_arguments)]
pub fn attn_project<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    p: &AttnParams,
    positions: &[u32],
    p0: usize,
    kc: &Tensor,
    vc: &Tensor,
    idx_raw: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (h, hd, rot, eps) = (p.heads, p.head_dim, p.rot_dim, p.eps);
    let n = positions.len();
    // all four projections first: they only read x, so a device that
    // overlaps independent work runs them together
    let (qg, kl, v, qk) = independent(be, || Ok((be.linear(x, p.q)?, be.linear(x, p.k)?, be.linear(x, p.v)?, be.linear(x, p.idx_qk)?)))?;
    let q = be.strided_cols(&qg, h, 2 * hd, 0, hd)?;
    let gate = be.strided_cols(&qg, h, 2 * hd, hd, hd)?;
    let q = be.rms_norm(&q, p.q_norm, hd, eps, true)?;
    let k = be.rms_norm(&kl, p.k_norm, hd, eps, true)?;
    let q = be.rope(&q, positions, hd, rot, p.inv_freq)?;
    let k = be.rope(&k, positions, hd, rot, p.inv_freq)?;
    be.copy_rows(kc, p0, &k, 0, n)?;
    be.copy_rows(vc, p0, &v, 0, n)?;
    let (hi, di) = (p.idx_heads, p.idx_dim);
    let width = (hi + 1) * di;
    let iq = be.strided_cols(&qk, 1, width, 0, hi * di)?;
    let ik = be.strided_cols(&qk, 1, width, hi * di, di)?;
    let iq = be.rms_norm(&iq, p.idx_q_norm, di, eps, true)?;
    let iq = be.rope(&iq, positions, di, rot, p.inv_freq)?;
    be.copy_rows(idx_raw, p0, &ik, 0, n)?;
    Ok((q, gate, iq))
}

/// Apply `f` to each row of `x` alone (as a `[1, cols]` tensor) and stack
/// the results. `n` must be `x.rows()`.
pub fn per_row<B: Backend + ?Sized>(be: &B, x: &Tensor, n: usize, f: &mut dyn FnMut(usize, &Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if n != x.rows() || n == 0 {
        return Err(Error::backend("one state per row"));
    }
    let mut outs = Vec::with_capacity(n);
    for i in 0..n {
        let r = be.empty(x.dtype, &[1, x.cols()])?;
        be.copy_rows(&r, 0, x, i, 1)?;
        outs.push(f(i, &r)?);
    }
    stack_rows(be, &outs.iter().collect::<Vec<_>>())
}

/// Rows of several tensors (same columns), one after another.
pub fn stack_rows<B: Backend + ?Sized>(be: &B, parts: &[&Tensor]) -> Result<Tensor> {
    let first = parts.first().ok_or_else(|| Error::backend("nothing to stack"))?;
    let rows: usize = parts.iter().map(|t| t.rows()).sum();
    let out = be.empty(first.dtype, &[rows, first.cols()])?;
    let mut at = 0;
    for t in parts {
        be.copy_rows(&out, at, t, 0, t.rows())?;
        at += t.rows();
    }
    Ok(out)
}

/// The indexer's choice of keys (see `Backend::attention_indexed`):
/// `scores` is `[n, ldm]` on the host.
pub fn select_groups(scores: &[f32], ldm: usize, positions: &[u32], budget_groups: usize, group_size: usize) -> Result<Vec<AttnQuery>> {
    let complete = |p: usize| (p + 1) / group_size;
    if group_size == 0 || budget_groups == 0 || scores.len() != positions.len() * ldm || positions.iter().any(|&p| complete(p as usize) > ldm) {
        return Err(Error::backend("attention_indexed: scores don't cover the queries"));
    }
    Ok(positions
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let cg = complete(p as usize);
            if cg <= budget_groups {
                return AttnQuery { pos: p as usize, keys: KeySelection::Causal };
            }
            let row = &scores[i * ldm..i * ldm + cg];
            let mut order: Vec<u32> = (0..cg as u32).collect();
            // highest score first; equal scores: lower group first
            order.select_nth_unstable_by(budget_groups - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            order.truncate(budget_groups);
            AttnQuery { pos: p as usize, keys: KeySelection::Groups(std::sync::Arc::new(order)) }
        })
        .collect())
}

/// `rb(attention(..) · rb(sigmoid(gate)))`.
#[allow(clippy::too_many_arguments)]
pub fn attention_gated<B: Backend + ?Sized>(
    be: &B,
    q: &Tensor,
    gate: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    queries: &[AttnQuery],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    group_size: usize,
    scale: f32,
) -> Result<Tensor> {
    let att = be.attention(q, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale)?;
    let gate = be.unary(gate, Unary::Sigmoid)?;
    be.binary(&att, &gate, Binary::Mul, Broadcast::Same)
}
