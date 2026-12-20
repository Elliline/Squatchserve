//! Time per backend op, on any backend: `ProfiledBackend` wraps another
//! backend, passes every call through unchanged, and (while switched on)
//! waits for the device after each op and adds the wall time to a table
//! keyed by the op and its shape. For speed work only: waiting after every
//! op removes the overlap between ops, so the parts add up to a little more
//! than the real time.

use crate::backend::*;
use crate::error::Result;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct ProfiledBackend {
    inner: Arc<dyn Backend>,
    on: AtomicBool,
    table: Mutex<HashMap<String, (u64, f64)>>,
}

/// One line of the profile: op (with shape), calls, seconds.
pub type ProfileLine = (String, u64, f64);

impl ProfiledBackend {
    pub fn new(inner: Arc<dyn Backend>) -> ProfiledBackend {
        ProfiledBackend { inner, on: AtomicBool::new(false), table: Mutex::new(HashMap::new()) }
    }

    /// Start or stop timing (off at first, so loading runs at full speed).
    pub fn enable(&self, on: bool) {
        if on {
            self.inner.synchronize().ok();
        }
        self.on.store(on, Ordering::SeqCst);
    }

    /// The table so far, largest first, and clear it.
    pub fn take(&self) -> Vec<ProfileLine> {
        let mut t = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<ProfileLine> = t.drain().map(|(k, (n, s))| (k, n, s)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    fn timed<T>(&self, key: impl FnOnce() -> String, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !self.on.load(Ordering::Relaxed) {
            return f();
        }
        let t = Instant::now();
        let r = f()?;
        self.inner.synchronize()?;
        let dt = t.elapsed().as_secs_f64();
        let mut tab = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let e = tab.entry(key()).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += dt;
        Ok(r)
    }
}

/// Rows of a tensor in buckets (1, 2-8, 9-64, 65-512, >512) so decode and
/// prompt calls land on different lines without one line per length.
fn rows(t: &Tensor) -> &'static str {
    match t.rows() {
        1 => "n=1",
        2..=8 => "n<=8",
        9..=64 => "n<=64",
        65..=512 => "n<=512",
        _ => "n>512",
    }
}

fn weight_kind(w: &LinearWeight) -> String {
    match w {
        LinearWeight::Bf16(_) => "bf16".into(),
        LinearWeight::Fp8Block { .. } => "fp8".into(),
        LinearWeight::Nvfp4 { .. } => "nvfp4".into(),
        LinearWeight::Quant { bits, .. } => format!("q{bits}"),
        LinearWeight::Affine { bits, .. } => format!("affine{bits}"),
        LinearWeight::Gguf { ty, .. } => ty.name().to_lowercase(),
    }
}

impl Backend for ProfiledBackend {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn info(&self) -> BackendInfo {
        self.inner.info()
    }
    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        self.timed(|| "upload".into(), || self.inner.upload(data, shape))
    }
    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        self.inner.load_weight(w, dtype)
    }
    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        self.timed(|| "zeros".into(), || self.inner.zeros(dtype, shape))
    }
    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        self.timed(|| "to_host_f32".into(), || self.inner.to_host_f32(t))
    }
    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        self.timed(|| "copy_rows".into(), || self.inner.copy_rows(dst, dst_row, src, src_row, n))
    }
    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        self.inner.prepare_experts(experts)
    }
    fn supports_nvfp4_experts(&self) -> bool {
        self.inner.supports_nvfp4_experts()
    }
    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }
    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        self.timed(|| "embedding".into(), || self.inner.embedding(table, ids))
    }
    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        self.timed(|| format!("linear {} {}x{} {}", rows(x), w.out_features(), w.in_features(), weight_kind(w)), || self.inner.linear(x, w))
    }
    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        self.timed(|| format!("linear_unary {} {}x{} {}", rows(x), w.out_features(), w.in_features(), weight_kind(w)), || self.inner.linear_unary(x, w, ops))
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_topk(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, positions: &[usize], scores: &Tensor, budget: usize, heads: usize, kv_heads: usize, head_dim: usize, group_size: usize, scale: f32) -> Result<Option<Tensor>> {
        self.timed(|| format!("attention_topk {}", rows(q)), || self.inner.attention_topk(q, k_cache, v_cache, positions, scores, budget, heads, kv_heads, head_dim, group_size, scale))
    }
    fn take_gpu_time(&self) -> Option<f64> {
        self.inner.take_gpu_time()
    }
    fn independent_linears(&self, on: bool) {
        self.inner.independent_linears(on)
    }
    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        self.timed(|| format!("rms_norm {}", rows(x)), || self.inner.rms_norm(x, w, group, eps, unit_offset))
    }
    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        self.timed(|| format!("gated_rms_norm {}", rows(x)), || self.inner.gated_rms_norm(x, z, w, group, eps))
    }
    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        self.timed(|| format!("unary {}", rows(x)), || self.inner.unary(x, op))
    }
    fn unary_chain(&self, x: &Tensor, ops: &[Unary]) -> Result<Tensor> {
        self.timed(|| format!("unary_chain {}", rows(x)), || self.inner.unary_chain(x, ops))
    }
    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        self.timed(|| format!("binary {}", rows(a)), || self.inner.binary(a, b, op, bc))
    }
    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        self.timed(|| format!("swiglu {}", rows(gate)), || self.inner.swiglu(gate, up))
    }
    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        self.timed(|| format!("strided_cols {}", rows(x)), || self.inner.strided_cols(x, groups, stride, offset, len))
    }
    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        self.timed(|| format!("tile_cols {}", rows(x)), || self.inner.tile_cols(x, times))
    }
    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        self.timed(|| format!("hc_mix {}", rows(x)), || self.inner.hc_mix(x, w, streams))
    }
    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        self.timed(|| format!("hc_inject {}", rows(h)), || self.inner.hc_inject(hyper, h, iw))
    }
    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> {
        self.timed(|| format!("conv1d_causal {}", rows(x)), || self.inner.conv1d_causal(x, w, state, dilation, silu))
    }
    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        self.timed(|| format!("deltanet_gates {}", rows(a)), || self.inner.deltanet_gates(a, b, a_log, dt_bias))
    }
    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        self.timed(|| format!("delta_rule {}", rows(qkv)), || self.inner.delta_rule(qkv, g, beta, state, hk, hv, dk, dv))
    }
    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        self.timed(|| format!("rope {}", rows(x)), || self.inner.rope(x, positions, head_dim, rot_dim, inv_freq))
    }
    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        self.timed(|| "mean_rows".into(), || self.inner.mean_rows(x, group))
    }
    fn attention(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, head_dim: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        self.timed(|| format!("attention {}", rows(q)), || self.inner.attention(q, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale))
    }
    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        self.timed(|| format!("index_scores {}", rows(q)), || self.inner.index_scores(q, keys, num_groups, heads, head_dim))
    }
    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        self.timed(|| format!("moe_experts {}", rows(x)), || self.inner.moe_experts(x, routes, experts))
    }
    fn empty(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        self.timed(|| "empty".into(), || self.inner.empty(dtype, shape))
    }
    fn native_deltanet_ckpt(&self) -> bool {
        self.inner.native_deltanet_ckpt()
    }
    fn batch_invariant(&self) -> bool {
        self.inner.batch_invariant()
    }
    fn invariant_rows(&self) -> usize {
        self.inner.invariant_rows()
    }
    fn argmax_rows(&self, x: &Tensor) -> Result<Vec<u32>> {
        self.timed(|| format!("argmax_rows {}", rows(x)), || self.inner.argmax_rows(x))
    }
    fn hc_read(&self, hs: &Tensor, p: &crate::fused::HcParams) -> Result<(Tensor, Option<Tensor>)> {
        self.timed(|| format!("hc_read {}", rows(hs)), || self.inner.hc_read(hs, p))
    }
    fn hc_inject_read(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor, p: &crate::fused::HcParams) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        self.timed(|| format!("hc_inject_read {}", rows(h)), || self.inner.hc_inject_read(hyper, h, iw, p))
    }
    fn deltanet(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor) -> Result<Tensor> {
        self.timed(|| format!("deltanet {}", rows(x)), || self.inner.deltanet(x, p, conv_state, rec_state))
    }
    fn deltanet_ckpt(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor, conv_ck: &Tensor, rec_ck: &Tensor) -> Result<Tensor> {
        self.timed(|| format!("deltanet_ckpt {}", rows(x)), || self.inner.deltanet_ckpt(x, p, conv_state, rec_state, conv_ck, rec_ck))
    }
    fn deltanet_rows(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, states: &[(&Tensor, &Tensor)]) -> Result<Tensor> {
        self.timed(|| format!("deltanet_rows {}", rows(x)), || self.inner.deltanet_rows(x, p, states))
    }
    fn moe(&self, x: &Tensor, p: &crate::fused::MoeParams) -> Result<Tensor> {
        self.timed(|| format!("moe {}", rows(x)), || self.inner.moe(x, p))
    }
    #[allow(clippy::too_many_arguments)]
    fn attn_project(&self, x: &Tensor, p: &crate::fused::AttnParams, positions: &[u32], p0: usize, k_cache: &Tensor, v_cache: &Tensor, idx_raw: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        self.timed(|| format!("attn_project {}", rows(x)), || self.inner.attn_project(x, p, positions, p0, k_cache, v_cache, idx_raw))
    }
    fn attn_project_rows(&self, x: &Tensor, p: &crate::fused::AttnParams, positions: &[u32], caches: &[(&Tensor, &Tensor, &Tensor)]) -> Result<(Tensor, Tensor, Tensor)> {
        self.timed(|| format!("attn_project_rows {}", rows(x)), || self.inner.attn_project_rows(x, p, positions, caches))
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_gated(&self, q: &Tensor, gate: &Tensor, k_cache: &Tensor, v_cache: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, head_dim: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        self.timed(|| format!("attention_gated {}", rows(q)), || self.inner.attention_gated(q, gate, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale))
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_indexed(&self, q: &Tensor, gate: &Tensor, k_cache: &Tensor, v_cache: &Tensor, positions: &[u32], scores: &Tensor, budget_groups: usize, heads: usize, kv_heads: usize, head_dim: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        self.timed(|| format!("attention_indexed {}", rows(q)), || self.inner.attention_indexed(q, gate, k_cache, v_cache, positions, scores, budget_groups, heads, kv_heads, head_dim, group_size, scale))
    }
    fn moe_routed(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
        self.timed(|| format!("moe_routed {}", rows(x)), || self.inner.moe_routed(x, logits, experts, top_k, normalize))
    }
    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        self.timed(|| format!("ple_gate {}", rows(k)), || self.inner.ple_gate(k, q, value, streams))
    }
}
