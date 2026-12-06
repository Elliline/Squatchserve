//! The hardware boundary.
//!
//! The core decides *what* to compute (the Qwen4 graph in `model.rs`); a
//! `Backend` decides *how* on its hardware (CPU, CUDA, ROCm, Vulkan, Metal).
//! Every hardware-specific piece of maths lives behind this trait, so a new
//! backend is a new crate implementing it, and nothing in the core changes.
//!
//! # Numbers: the contract every backend must follow
//!
//! Activations are bfloat16 ("bf16"). Each op below says where its result is
//! rounded to bf16 (written `rb(..)`: round to nearest, ties to even) and
//! where float32 is kept. Sums (matrix products, norms, softmax, means) are
//! accumulated in float32 at least. Following these rounding points is what
//! makes greedy output match the PyTorch reference word for word; the order
//! of additions inside a sum is free (that only causes rounding noise).
//!
//! A backend may hold bf16 values in wider storage (the CPU backend keeps
//! them in f32) as long as every value it stores is exactly what `rb`
//! produces. `numerics.rs` has the reference implementations of `rb`, FP8
//! decoding, SiLU and friends.
//!
//! # Shapes
//!
//! Tensors are row-major. Activations are 2-D `[rows, cols]` where rows are
//! tokens. "Groups" split a row into equal consecutive pieces (heads, or the
//! hyper-connection streams).
//!
//! # Tensors
//!
//! `Tensor` is an opaque handle: shape, dtype and a backend-owned buffer.
//! Backends downcast the buffer to their own type. Clones share the buffer.
//! Ops that update state in place (caches, recurrent state) take the state
//! tensor by shared reference; backends use interior mutability.

use crate::error::{Error, Result};
use std::any::Any;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// bfloat16 activations and weights.
    BF16,
    /// float32 (recurrent state, scales, gates).
    F32,
    /// raw bytes (FP8 E4M3 weights).
    U8,
}

#[derive(Clone)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub buf: Arc<dyn Any + Send + Sync>,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor({:?}, {:?})", self.dtype, self.shape)
    }
}

impl Tensor {
    pub fn new(dtype: DType, shape: Vec<usize>, buf: Arc<dyn Any + Send + Sync>) -> Self {
        Tensor { dtype, shape, buf }
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// The same data seen with another shape (same element count; tensors are
    /// dense and row-major on every backend).
    pub fn reshaped(&self, shape: &[usize]) -> Result<Tensor> {
        if shape.iter().product::<usize>() != self.numel() {
            return Err(Error::backend(format!("reshape {:?} to {shape:?}: sizes differ", self.shape)));
        }
        Ok(Tensor { dtype: self.dtype, shape: shape.to_vec(), buf: self.buf.clone() })
    }
    pub fn rows(&self) -> usize {
        if self.shape.len() == 1 { 1 } else { self.shape[..self.shape.len() - 1].iter().product() }
    }
    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&1)
    }
    /// The backend's own buffer type, or an error naming the mismatch.
    pub fn downcast<T: 'static>(&self) -> Result<&T> {
        self.buf
            .downcast_ref::<T>()
            .ok_or_else(|| Error::backend(format!("tensor {:?} {:?} belongs to a different backend", self.dtype, self.shape)))
    }
}

/// Host data to upload.
pub enum HostData<'a> {
    /// bf16 bit patterns.
    Bf16(&'a [u16]),
    F32(&'a [f32]),
    U8(&'a [u8]),
}

/// A weight read from a memory-mapped checkpoint. Backends that can read the
/// mapping directly (CPU) keep a reference instead of copying.
pub struct MappedWeight {
    pub view: crate::safetensors::TensorView,
}

/// A linear layer's weight `W [out, in]`; the op computes `y = x · Wᵀ`.
#[derive(Clone, Debug)]
pub enum LinearWeight {
    /// bf16 `[out, in]`.
    Bf16(Tensor),
    /// FP8 E4M3 `[out, in]` with float32 block scales
    /// `[ceil(out/block[0]), ceil(in/block[1])]`. The effective weight is
    /// `rb(fp8_to_f32(w[o,i]) * scale[o/b0, i/b1])` — exactly the bf16 value
    /// the reference gets when it dequantizes the checkpoint at load time.
    Fp8Block { w: Tensor, scale: Tensor, block: [usize; 2] },
    /// MLX "affine" quantization (the Unsloth / mlx-community 4-bit files):
    /// `bits` per value (2..=8), packed least-significant-bit first into
    /// little-endian 32-bit words, row by row; `w` holds those bytes as U8
    /// `[out, in·bits/8]`. Every `group` consecutive inputs of a row share a
    /// bf16 `scales[o, i/group]` and `biases[o, i/group]`. The effective
    /// weight is `rb(scale · q + bias)` (float32 product and sum, one
    /// rounding): the bf16 matrix MLX's `dequantize` gives.
    Affine { w: Tensor, scales: Tensor, biases: Tensor, bits: usize, group: usize, out: usize, inp: usize },
}

impl LinearWeight {
    pub fn out_features(&self) -> usize {
        match self {
            LinearWeight::Bf16(t) => t.shape[0],
            LinearWeight::Fp8Block { w, .. } => w.shape[0],
            LinearWeight::Affine { out, .. } => *out,
        }
    }
    pub fn in_features(&self) -> usize {
        match self {
            LinearWeight::Bf16(t) => t.shape[1],
            LinearWeight::Fp8Block { w, .. } => w.shape[1],
            LinearWeight::Affine { inp, .. } => *inp,
        }
    }
}

/// The value of an affine-quantized weight element (see
/// `LinearWeight::Affine`): `rb(scale · q + bias)`. `packed` is one row's bytes.
#[inline(always)]
pub fn affine_value(packed: &[u8], col: usize, bits: usize, scale: f32, bias: f32) -> f32 {
    let bit = col * bits;
    let byte = bit / 8;
    let mut v: u32 = 0;
    for (i, &b) in packed.iter().skip(byte).take(3).enumerate() {
        v |= (b as u32) << (8 * i);
    }
    let q = (v >> (bit % 8)) & ((1u32 << bits) - 1);
    crate::numerics::round_bf16(scale * q as f32 + bias)
}

/// One routed expert: three linears (FP8 in the official checkpoint).
#[derive(Clone, Debug)]
pub struct Expert {
    pub gate: LinearWeight,
    pub up: LinearWeight,
    pub down: LinearWeight,
}

/// All routed experts of one MoE layer. Backends may pack these however they
/// like at load time (`Backend::prepare_experts`); the core only hands this
/// value back to `moe_experts`.
#[derive(Clone)]
pub struct ExpertSet {
    pub experts: Arc<Vec<Expert>>,
    /// Backend-private packed form (e.g. one contiguous buffer per layer).
    pub packed: Option<Arc<dyn Any + Send + Sync>>,
}

/// Which keys one attention query looks at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeySelection {
    /// Every key at positions `0..=pos` (causal).
    Causal,
    /// The tokens of these indexer groups (group g = positions g*G..g*G+G-1,
    /// G = `group_size` of the call) plus the unfinished tail
    /// `complete_groups*G ..= pos`. The list holds distinct complete groups.
    Groups(Arc<Vec<u32>>),
}

#[derive(Clone, Debug)]
pub struct AttnQuery {
    /// Absolute position of the query token.
    pub pos: usize,
    pub keys: KeySelection,
}

/// One (token, expert) pair of the MoE routing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    /// Row of the token in the MoE input.
    pub token: u32,
    /// Its k-th choice (0..experts_per_token): fixes the summation slot.
    pub slot: u32,
    pub expert: u32,
    /// Routing weight, already a bf16 value (held as f32).
    pub weight: f32,
}

/// Elementwise ops with one input. Each result is `rb(f(x))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    Silu,
    Sigmoid,
    /// x * c (c is float32; the product is formed in float32 then rounded).
    Scale(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broadcast {
    /// a and b have the same shape.
    Same,
    /// b is `[rows, 1]`: one value per row, applied to every column of a.
    RowScalar,
}

#[derive(Clone, Debug)]
pub struct BackendInfo {
    pub name: String,
    pub device: String,
    /// Bytes of memory the device can use, if known.
    pub memory_total: Option<u64>,
    pub memory_free: Option<u64>,
}

/// The hardware layer. All methods are called from one thread at a time per
/// model (the scheduler serializes forward passes), but implementations
/// must be `Send + Sync` so a model can move between threads.
pub trait Backend: Send + Sync {
    /// Short name used in settings: "cpu", "cuda", "rocm", "vulkan", "metal".
    fn name(&self) -> &'static str;

    fn info(&self) -> BackendInfo;

    // ------------------------------------------------------------ memory

    /// Copy host data to a new device tensor.
    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor>;

    /// Make a weight from a memory-mapped checkpoint tensor (bf16, f32 or
    /// FP8 bytes). The default uploads a copy; the CPU backend reads the
    /// mapping in place.
    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        use crate::safetensors::StDtype;
        let v = &w.view;
        match (v.dtype, dtype) {
            (StDtype::BF16, DType::BF16) => self.upload(HostData::Bf16(&v.to_u16()), &v.shape),
            (StDtype::F32, DType::F32) => self.upload(HostData::F32(&v.to_f32()?), &v.shape),
            (StDtype::BF16, DType::F32) => self.upload(HostData::F32(&v.to_f32()?), &v.shape),
            (StDtype::F8E4M3 | StDtype::U8 | StDtype::U32, DType::U8) => self.upload(HostData::U8(v.bytes()), &v.shape),
            (from, to) => Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        }
    }

    /// A zero-filled tensor (used for caches and recurrent state).
    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor>;

    /// Read a tensor back as float32 (bf16 values convert exactly).
    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>>;

    /// Copy rows `src[src_row .. src_row+n]` into `dst[dst_row .. dst_row+n]`
    /// (same column count and dtype). Used for cache writes.
    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()>;

    /// Let a backend pack a layer's experts once at load time.
    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        Ok(ExpertSet { experts: Arc::new(experts), packed: None })
    }

    /// Wait for queued device work to finish (for timing). Default: nothing to wait for.
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    /// Device busy time since the last call, in seconds, if the backend
    /// measures it (for the per-part breakdown). Default: not measured.
    fn take_gpu_time(&self) -> Option<f64> {
        None
    }

    // ------------------------------------------------------------ ops

    /// `table [V, D]` bf16, rows `ids` -> `[n, D]` (exact copy).
    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor>;

    /// `x [n, in]` bf16 times `Wᵀ` -> `[n, out]`, `y = rb(Σ x·w)` with a
    /// float32 (or wider) sum.
    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor>;

    /// RMS norm over groups of `group` consecutive columns:
    /// `y = rb(x · rsqrt(mean(x²) + eps) · (w + 1 if unit_offset else w))`,
    /// all in float32, one rounding. The weight index is `col % w.len()`
    /// (so a `[group]` weight is shared by every group, and a full-row weight
    /// gives each group its own slice).
    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor>;

    /// DeltaNet's gated output norm, per group of `group` columns:
    /// `n = rb(x · rsqrt(mean(x²) + eps))`, `y = rb(rb(w · n) · sigmoid_f32(z))`.
    /// (`sigmoid_f32(z)` is computed in float32 from the bf16 z and NOT rounded
    /// before the product; Qwen4's config sets output_gate_type = "sigmoid".)
    /// Weight index `col % w.len()`, no unit offset.
    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor>;

    /// `rb(op(x))` elementwise.
    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor>;

    /// `linear` followed by `unary` with each of `ops` in turn (same results;
    /// a backend may do it in one step).
    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        let mut y = self.linear(x, w)?;
        for &op in ops {
            y = self.unary(&y, op)?;
        }
        Ok(y)
    }

    /// `rb(a op b)` elementwise, with b broadcast per `bc`.
    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor>;

    /// SwiGLU: `rb(rb(silu(gate)) · up)`.
    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor>;

    /// Copy columns: for each of `groups` groups g, take `len` columns
    /// starting at `g * stride + offset`. `[n, *] -> [n, groups*len]`.
    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor>;

    /// Repeat each row `times` times along the columns: `[n, D] -> [n, times*D]`.
    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor>;

    /// Hyper-connection read: `x [n, S*D]` (normed streams), `w [n, S*D]`
    /// (mix weights) -> `[n, D]` with `y = rb(Σ_s rb(w_s · x_s) / S)`
    /// (float32 sum, one division, one rounding).
    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor>;

    /// Hyper-connection write: `y_s = rb(hyper_s + rb(h · iw[s]))` for each of
    /// the S streams; `hyper [n, S*D]`, `h [n, D]`, `iw [n, S]`.
    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor>;

    /// Causal depthwise convolution along the rows (time), with state.
    /// `x [n, C]`, `w [C, K]`, `state [(K-1)·dilation, C]` holds the previous
    /// inputs (zeros at the start). With u = state rows followed by x rows,
    /// `y[t, c] = rb(Σ_j w[c, j] · u[t + (K-1)·d - (K-1-j)·d, c])` (float32
    /// sum), then if `silu`: `y = rb(silu(y))`. Afterwards the state holds the
    /// last `(K-1)·d` rows of u.
    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor>;

    /// DeltaNet gates: `beta = rb(sigmoid(b))` (bf16 `[n, H]`) and
    /// `g = -exp(a_log) · softplus(a + dt_bias)` in float32 (`[n, H]` F32;
    /// softplus threshold 20). `a_log`, `dt_bias` are bf16 `[H]`.
    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)>;

    /// The gated delta rule, token by token, all in float32:
    /// `qkv [n, 2·Hk·dk + Hv·dv]` bf16 (q | k | v), `g [n, Hv]` F32,
    /// `beta [n, Hv]` bf16, `state [Hv, dk, dv]` F32 (updated).
    /// Value head h uses key head `h / (Hv/Hk)`. Per token and head:
    /// `q = l2norm(q)/sqrt(dk)`, `k = l2norm(k)` (l2norm: `x·rsqrt(Σx² + 1e-6)`),
    /// `S *= exp(g)`, `m = Sᵀk`, `δ = (v - m)·β`, `S += k δᵀ`, `o = Sᵀq`.
    /// Output `[n, Hv·dv]`, `rb(o)`.
    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor>;

    /// Rotary embedding on the first `rot_dim` columns of each head of `x
    /// [n, H·head_dim]`. For row i, angle_j = `f32(positions[i]) · inv_freq[j]`
    /// (float32 product), `c = rb(cos(angle))`, `s = rb(sin(angle))` (cos/sin
    /// accurate to float32), shared by dims j and j + rot_dim/2. Then
    /// `x1' = rb(rb(x1·c) + rb(-x2·s))`, `x2' = rb(rb(x2·c) + rb(x1·s))`.
    /// Other columns pass through.
    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor>;

    /// Mean of each block of `group` consecutive rows: `[n·group, C] -> [n, C]`,
    /// `rb(Σ/group)` (float32 sum).
    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor>;

    /// Sparse attention. `q [n, Hq·hd]` (after norm and rope), caches
    /// `k_cache, v_cache [cap, Hkv·hd]`. Query i attends to the keys its
    /// `AttnQuery` selects (`group_size` explains `KeySelection::Groups`).
    /// Scores `= (q·k)·scale` in float32, softmax in float32, output
    /// `rb(Σ p·v)`. Query head h uses KV head `h / (Hq/Hkv)`.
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
    ) -> Result<Tensor>;

    /// Optional: sparse attention with each query's groups chosen on the
    /// device. Query i is at `positions[i]` and has `cg = (pos+1)/group_size`
    /// complete groups; if `cg <= budget` it attends causally, else to the
    /// `budget` groups with the highest `scores[i, g]` (g < cg, float32
    /// total order, equal scores: lower g first) plus its unfinished tail —
    /// exactly `attention` with `KeySelection::Groups` of that choice.
    /// `scores [n, ≥ max cg]` F32 from `index_scores`. `Ok(None)`: not offered
    /// for this call (the default); the caller chooses on the host.
    #[allow(clippy::too_many_arguments)]
    fn attention_topk(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        positions: &[usize],
        scores: &Tensor,
        budget: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        group_size: usize,
        scale: f32,
    ) -> Result<Option<Tensor>> {
        let _ = (q, k_cache, v_cache, positions, scores, budget, heads, kv_heads, head_dim, group_size, scale);
        Ok(None)
    }

    /// Indexer scores: `q [n, H·d]`, `keys [G, d]` (rows `0..num_groups` are
    /// used) -> F32 `[n, num_groups]` with
    /// `s[i, g] = Σ_h relu(q_ih · k_g) / sqrt(d)` in float32.
    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor>;

    /// Routed experts. For each token t: `out[t] = rb(Σ_k rb(e_k(x[t]) · w_k))`
    /// (float32 sum over its routes), where for expert e:
    /// `e(x) = rb(down(rb(rb(silu(rb(gate·x))) · rb(up·x))))` — i.e. three
    /// `linear`s and a `swiglu`. Tokens with no routes get zeros.
    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor>;

    /// Optional: routing and experts in one step, without reading the router
    /// logits back to the host. `router_logits [n, experts]` (bf16). Must give
    /// exactly what `model::route` (softmax in float32 with the sum in expert
    /// order, top-`k` with ties to the lower expert index, optional
    /// renormalization summed in slot order, weights rounded to bf16) followed
    /// by `moe_experts` gives, with one allowance: `exp` may differ from the
    /// host's `expf` in the last bit (the host's is not correctly rounded
    /// either; Metal uses a float-float one with a single final rounding). `Ok(None)`: not offered
    /// for this call, and the model routes on the host instead (the default).
    fn moe_routed(&self, x: &Tensor, router_logits: &Tensor, k: usize, normalize: bool, experts: &ExpertSet) -> Result<Option<Tensor>> {
        let _ = (x, router_logits, k, normalize, experts);
        Ok(None)
    }

    /// PLE gate (see `ple.rs`): `k, q [n, S·D]` (normed), `value [n, D]` ->
    /// `[n, S·D]`. Per stream s:
    /// `d = rb(rb(Σ_c rb(k·q)) / sqrt(D))` (float32 sum, then divide in float32),
    /// `a = rb(sqrt(max(|d|, 1e-6)))·sign(d)`, `y_s = rb(rb(sigmoid(a)) · value)`.
    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor>;
}

/// Checks shared by backends.
pub fn check_same_shape(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
    if a.shape != b.shape {
        return Err(Error::backend(format!("{what}: shapes {:?} and {:?} differ", a.shape, b.shape)));
    }
    Ok(())
}

/// The keys a query selects, in increasing position order. Shared by
/// backends so they all expand `KeySelection` the same way.
pub fn selected_keys(q: &AttnQuery, group_size: usize) -> Vec<usize> {
    match &q.keys {
        KeySelection::Causal => (0..=q.pos).collect(),
        KeySelection::Groups(groups) => {
            let complete = (q.pos + 1) / group_size;
            let mut g: Vec<u32> = groups.iter().copied().filter(|&g| (g as usize) < complete).collect();
            g.sort_unstable();
            g.dedup();
            let mut keys = Vec::with_capacity(g.len() * group_size + group_size);
            for gi in g {
                let s = gi as usize * group_size;
                keys.extend(s..s + group_size);
            }
            keys.extend(complete * group_size..=q.pos);
            keys
        }
    }
}
