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
    /// The same buffer seen with another shape of the same size.
    pub fn view(&self, shape: &[usize]) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), self.numel(), "view must keep the size");
        Tensor { dtype: self.dtype, shape: shape.to_vec(), buf: self.buf.clone() }
    }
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
    /// NVFP4 (NVIDIA ModelOpt): `w [out, in/2]` packs two E2M1 values per
    /// byte (low nibble = even column), `scale [out, in/16]` holds FP8 E4M3
    /// scales for each 16 columns, `global` is the matrix's float32 scale.
    /// The effective weight is
    /// `rb(e2m1(w[o,i]) * (fp8_to_f32(scale[o, i/16]) * global))` — the
    /// bf16 value of ModelOpt's dequantization. Activations stay bf16
    /// (weight-only: no activation quantization).
    Nvfp4 { w: Tensor, scale: Tensor, global: f32 },
    /// Signed integers of `bits` (8 or 4) with one float32 scale per `group`
    /// columns of a row: `y[r, o] = rb(Σ_i x[r, i] · q[o, i] · scale[o, i / group])`
    /// in float32, with the sums in any order and the scale applied per
    /// weight or once per group's partial sum (both are float32-close). A lossy format chosen at load
    /// (`model::WeightFormat::Q8` / `Q4`), or int8 stored in the checkpoint
    /// (`weight` I8 + F32 `weight_scale`, e.g. SAIT's `nvfp4-mixed-halo-q8`,
    /// Q8_0's arithmetic); either way the weight `q · scale` is not rounded to bf16. `w` is U8 `[out, cols·bits/8]`:
    /// int8 two's complement, or int4 two's complement two per byte (low
    /// nibble first); `scale` is F32 `[out, cols/group]`. `cols % group == 0`,
    /// `group % 32 == 0`.
    Quant { w: Tensor, scale: Tensor, bits: u32, group: usize, cols: usize },
    /// MLX "affine" quantization (the Unsloth / mlx-community 4-bit files):
    /// `bits` per value (2..=8), packed least-significant-bit first into
    /// little-endian 32-bit words, row by row; `w` holds those bytes as U8
    /// `[out, in·bits/8]`. Every `group` consecutive inputs of a row share a
    /// bf16 `scales[o, i/group]` and `biases[o, i/group]`. The effective
    /// weight is `rb(scale · q + bias)` (float32 product and sum, one
    /// rounding): the bf16 matrix MLX's `dequantize` gives.
    Affine { w: Tensor, scales: Tensor, biases: Tensor, bits: usize, group: usize, out: usize, inp: usize },
    /// GGUF quantized blocks as stored (`crate::gguf`): `w` is U8
    /// `[out, row bytes]`, each row `inp / block` blocks of `ty`. The
    /// effective weight is the block's float32 dequantization
    /// (`gguf::dequantize`), not rounded to bf16; `y[r, o] = rb(Σ_i x[r, i] ·
    /// w[o, i])` in float32 with the sums in any order (float32-close).
    Gguf { w: Tensor, ty: crate::gguf::GgmlType, out: usize, inp: usize },
}

impl LinearWeight {
    pub fn out_features(&self) -> usize {
        match self {
            LinearWeight::Bf16(t) => t.shape[0],
            LinearWeight::Fp8Block { w, .. } => w.shape[0],
            LinearWeight::Nvfp4 { w, .. } => w.shape[0],
            LinearWeight::Quant { w, .. } => w.shape[0],
            LinearWeight::Affine { out, .. } => *out,
            LinearWeight::Gguf { out, .. } => *out,
        }
    }
    pub fn in_features(&self) -> usize {
        match self {
            LinearWeight::Bf16(t) => t.shape[1],
            LinearWeight::Fp8Block { w, .. } => w.shape[1],
            LinearWeight::Nvfp4 { w, .. } => 2 * w.shape[1],
            LinearWeight::Quant { cols, .. } => *cols,
            LinearWeight::Affine { inp, .. } => *inp,
            LinearWeight::Gguf { inp, .. } => *inp,
        }
    }

    /// The value of quantized weight `q` (a `Quant`'s byte array) at (row, col).
    pub fn quant_value(bytes: &[u8], bits: u32, cols: usize, row: usize, col: usize) -> i32 {
        match bits {
            8 => bytes[row * cols + col] as i8 as i32,
            _ => {
                let b = bytes[row * (cols / 2) + col / 2];
                let nib = if col.is_multiple_of(2) { b & 0x0F } else { b >> 4 };
                ((nib << 4) as i8 >> 4) as i32
            }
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

/// `Backend::moe_routed` on the host: read the router logits back, route
/// with `model::route`, run `moe_experts`.
pub fn moe_routed_host<B: Backend + ?Sized>(be: &B, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
    let l = be.to_host_f32(logits)?;
    let routes = crate::model::route(&l, x.rows(), logits.cols(), top_k, normalize);
    be.moe_experts(x, &routes, experts)
}

/// True if any weight of these experts is NVFP4.
pub fn has_nvfp4_experts(experts: &[Expert]) -> bool {
    experts.iter().any(|e| [&e.gate, &e.up, &e.down].iter().any(|w| matches!(w, LinearWeight::Nvfp4 { .. })))
}

/// The one refusal of NVFP4 experts: an error if `be` doesn't support them
/// (`Backend::supports_nvfp4_experts`) and any of these weights is NVFP4.
pub fn refuse_unsupported_nvfp4<B: Backend + ?Sized>(be: &B, experts: &[Expert]) -> Result<()> {
    if !be.supports_nvfp4_experts() && has_nvfp4_experts(experts) {
        return Err(Error::backend(format!("the {} backend doesn't support NVFP4 experts (CUDA runs them)", be.name())));
    }
    Ok(())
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
    /// A short-lived tensor whose contents the caller overwrites completely
    /// before reading (a backend may hand out unzeroed, recycled memory).
    fn empty(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        self.zeros(dtype, shape)
    }
    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor>;

    /// Read a tensor back as float32 (bf16 values convert exactly).
    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>>;

    /// Copy rows `src[src_row .. src_row+n]` into `dst[dst_row .. dst_row+n]`
    /// (same column count and dtype). Used for cache writes.
    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()>;

    /// Let a backend pack a layer's experts once at load time. A backend
    /// that overrides this starts with `refuse_unsupported_nvfp4(self, &experts)?`.
    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        refuse_unsupported_nvfp4(self, &experts)?;
        Ok(ExpertSet { experts: Arc::new(experts), packed: None })
    }

    /// Whether this backend runs NVFP4 MoE experts. A backend that says no
    /// refuses them in `prepare_experts` (through `refuse_unsupported_nvfp4`,
    /// so the answer and the refusal can't disagree); the op conformance
    /// test skips the NVFP4 comparison on it and checks that refusal.
    fn supports_nvfp4_experts(&self) -> bool {
        false
    }

    /// Wait for queued device work to finish (for timing). Default: nothing to wait for.
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    /// Speed hint, no effect on any result: from `independent_linears(true)`
    /// to `(false)` the caller issues only `linear` / `linear_unary` calls
    /// that all read the same input, which none of them writes. A backend
    /// may let them run without ordering among themselves (Vulkan skips the
    /// barrier between such matrix-vector dispatches). Default: ignored.
    fn independent_linears(&self, on: bool) {
        let _ = on;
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

    /// `unary` applied for each op in turn (rounded after each), in as few
    /// launches as the backend can manage. 1 to 3 ops.
    fn unary_chain(&self, x: &Tensor, ops: &[Unary]) -> Result<Tensor> {
        let (first, rest) = ops.split_first().ok_or_else(|| Error::backend("unary_chain: no ops"))?;
        let mut t = self.unary(x, *first)?;
        for &op in rest {
            t = self.unary(&t, op)?;
        }
        Ok(t)
    }

    /// `linear` followed by `unary` with each of `ops` in turn (same results;
    /// a backend may do it in one step).
    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        let y = self.linear(x, w)?;
        if ops.is_empty() { Ok(y) } else { self.unary_chain(&y, ops) }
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

    /// The routed half of a MoE block in one call: route every token on its
    /// router logits, then run its experts like `moe_experts`.
    /// `logits [n, E]` are the router's (bf16) outputs for the rows of `x`.
    /// Routing is exactly `model::route`: softmax in float32 over the bf16
    /// logits (exp of `l - max`, summed in expert order), the `top_k` largest
    /// probabilities (equal ones: lower expert first; slot j is the j-th
    /// largest), divided by their sum (in slot order) when `normalize`, each
    /// weight rounded to bf16.
    ///
    /// The default reads the logits back and routes on the host
    /// (`moe_routed_host`). A GPU backend can route on the device instead and
    /// skip that read-back (one per layer per token when decoding). Its `exp`
    /// may differ from the host's `expf` in the last bit (the host's is not
    /// correctly rounded either); the conformance test compares routing on
    /// the device with routing on the host. A backend that routes on the
    /// device only for some calls falls back to `moe_routed_host` for the rest.
    fn moe_routed(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
        moe_routed_host(self, x, logits, experts, top_k, normalize)
    }

    /// PLE gate (see `ple.rs`): `k, q [n, S·D]` (normed), `value [n, D]` ->
    /// `[n, S·D]`. Per stream s:
    /// `d = rb(rb(Σ_c rb(k·q)) / sqrt(D))` (float32 sum, then divide in float32),
    /// `a = rb(sqrt(max(|d|, 1e-6)))·sign(d)`, `y_s = rb(rb(sigmoid(a)) · value)`.
    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor>;

    // ------------------------------------------------------------ fused block ops
    //
    // Bigger steps of the graph as one call each. The default composes the
    // primitive ops above, and that composition (in `fused.rs`) is the
    // specification: an override must follow the same rounding points. A
    // backend gains speed by overriding them (fewer launches, no host
    // round trips); it loses nothing by not doing so.

    /// Hyper-connection read: see `fused::hc_read`.
    fn hc_read(&self, hs: &Tensor, p: &crate::fused::HcParams) -> Result<(Tensor, Option<Tensor>)> {
        crate::fused::hc_read(self, hs, p)
    }

    /// `hc_inject` and then `hc_read` of the new streams: `(hs, x, iw)`;
    /// see `fused::hc_inject_read`.
    fn hc_inject_read(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor, p: &crate::fused::HcParams) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        crate::fused::hc_inject_read(self, hyper, h, iw, p)
    }

    /// Gated DeltaNet mixer, updating both states: see `fused::deltanet`.
    fn deltanet(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor) -> Result<Tensor> {
        crate::fused::deltanet(self, x, p, conv_state, rec_state)
    }

    /// `deltanet` that also records, for every token t but the last, both
    /// states as they stand after token t (for undoing rejected draft
    /// tokens): `conv_ck [(n-1)·hist, C]`, `rec_ck [n-1, Hv·dk·dv]` (f32).
    /// See `fused::deltanet_ckpt`.
    #[allow(clippy::too_many_arguments)]
    fn deltanet_ckpt(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor, conv_ck: &Tensor, rec_ck: &Tensor) -> Result<Tensor> {
        crate::fused::deltanet_ckpt(self, x, p, conv_state, rec_state, conv_ck, rec_ck)
    }

    /// True if `deltanet_ckpt` is the backend's own (one pass that records
    /// each token's states). Otherwise a verify step saves the states before
    /// it and `Model::rollback` replays the kept tokens through the delta
    /// rule, which is cheaper than the default `deltanet_ckpt` (one token at
    /// a time).
    fn native_deltanet_ckpt(&self) -> bool {
        false
    }

    /// True if a batch of up to 8 rows computes every row bit for bit as a
    /// batch of one would (all ops, at decode shapes). The scheduler only
    /// decodes several requests together when it holds.
    fn batch_invariant(&self) -> bool {
        false
    }

    /// The most rows (tokens of one sequence, or sequences) a step may have
    /// and still give every row bit for bit what it gets alone. MTP drafting
    /// checks `drafts + 1` rows at once, so the engine drafts at most
    /// `invariant_rows() - 1` tokens per step (none at 1): that is what
    /// keeps drafted greedy output identical to plain greedy. Default: 8 on
    /// a batch-invariant backend, else 1.
    fn invariant_rows(&self) -> usize {
        if self.batch_invariant() {
            8
        } else {
            1
        }
    }

    /// Index of the largest value in each row (ties: the lowest index), as
    /// `sampling::argmax` picks it on the host.
    fn argmax_rows(&self, x: &Tensor) -> Result<Vec<u32>> {
        let v = self.to_host_f32(x)?;
        let c = x.cols();
        Ok((0..x.rows()).map(|r| crate::sampling::argmax(&v[r * c..(r + 1) * c])).collect())
    }

    /// bf16 tensors with the same rows side by side: `[n, c1], [n, c2], ..
    /// -> [n, c1 + c2 + ..]`, an exact copy. The default goes through the
    /// host (correct on every backend, slow on a GPU).
    fn concat_cols(&self, parts: &[&Tensor]) -> Result<Tensor> {
        crate::dflash::host_concat_cols(self, parts)
    }

    /// The DFlash2 drafter's two-tap grouped convolution over the rows of
    /// one block (see dflash.rs): `x [n, C]` bf16, `base [2, C]` bf16 (row 0
    /// the tap on the row itself, row 1 the tap on the row before), `dk [n,
    /// *]` bf16 whose columns `col .. col + 2G` hold each row's corrections
    /// (G = C / group: tap 0's G groups, then tap 1's; group g covers columns
    /// g·group .. g·group + group). `y[t, c] = rb(Σ_o (base[o, c] + dk[t,
    /// col + o·G + c/group]) · x[t - o, c])` in float32, with `x[-1] = 0`
    /// (the convolution never looks outside the block). The default goes
    /// through the host.
    fn block_conv2(&self, x: &Tensor, base: &Tensor, dk: &Tensor, col: usize, group: usize) -> Result<Tensor> {
        crate::dflash::host_block_conv2(self, x, base, dk, col, group)
    }

    /// MoE block (routing, routed experts, shared expert): see `fused::moe`.
    fn moe(&self, x: &Tensor, p: &crate::fused::MoeParams) -> Result<Tensor> {
        crate::fused::moe(self, x, p)
    }

    /// Sparse attention's projections and cache writes: see `fused::attn_project`.
    #[allow(clippy::too_many_arguments)]
    fn attn_project(
        &self,
        x: &Tensor,
        p: &crate::fused::AttnParams,
        positions: &[u32],
        p0: usize,
        k_cache: &Tensor,
        v_cache: &Tensor,
        idx_raw: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        crate::fused::attn_project(self, x, p, positions, p0, k_cache, v_cache, idx_raw)
    }

    /// Attention with the output gate: see `fused::attention_gated`.
    #[allow(clippy::too_many_arguments)]
    fn attention_gated(
        &self,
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
        crate::fused::attention_gated(self, q, gate, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale)
    }

    /// `deltanet` for several sequences at one token each: row i of `x`
    /// uses and updates `states[i]` (conv state, recurrent state). Row i of
    /// the result is what `deltanet` gives for that row alone.
    fn deltanet_rows(&self, x: &Tensor, p: &crate::fused::DeltaNetParams, states: &[(&Tensor, &Tensor)]) -> Result<Tensor> {
        crate::fused::per_row(self, x, states.len(), &mut |i, r| self.deltanet(r, p, states[i].0, states[i].1))
    }

    /// `attn_project` for several sequences at one token each: row i is at
    /// `positions[i]` and writes into `caches[i]` (k, v, raw indexer keys).
    /// Row i of each result is what `attn_project` gives for that row alone.
    #[allow(clippy::type_complexity)]
    fn attn_project_rows(&self, x: &Tensor, p: &crate::fused::AttnParams, positions: &[u32], caches: &[(&Tensor, &Tensor, &Tensor)]) -> Result<(Tensor, Tensor, Tensor)> {
        self.attn_project_rows_default(x, p, positions, caches)
    }

    /// The default `attn_project_rows`: each row through `attn_project`.
    #[allow(clippy::type_complexity)]
    fn attn_project_rows_default(&self, x: &Tensor, p: &crate::fused::AttnParams, positions: &[u32], caches: &[(&Tensor, &Tensor, &Tensor)]) -> Result<(Tensor, Tensor, Tensor)> {
        if positions.len() != x.rows() || caches.len() != x.rows() {
            return Err(crate::error::Error::backend("attn_project_rows: one position and cache per row"));
        }
        let mut parts = Vec::with_capacity(x.rows());
        for (i, c) in caches.iter().enumerate() {
            let r = self.empty(x.dtype, &[1, x.cols()])?;
            self.copy_rows(&r, 0, x, i, 1)?;
            parts.push(self.attn_project(&r, p, &positions[i..i + 1], positions[i] as usize, c.0, c.1, c.2)?);
        }
        let q = crate::fused::stack_rows(self, &parts.iter().map(|t| &t.0).collect::<Vec<_>>())?;
        let g = crate::fused::stack_rows(self, &parts.iter().map(|t| &t.1).collect::<Vec<_>>())?;
        let iq = crate::fused::stack_rows(self, &parts.iter().map(|t| &t.2).collect::<Vec<_>>())?;
        Ok((q, g, iq))
    }

    /// Sparse gated attention: query i (at `positions[i]`) keeps the
    /// `budget_groups` finished groups with the highest `scores[i]` (from
    /// `index_scores`, `[n, ldm]`; equal scores: lower group first, by
    /// `f32::total_cmp`), or every finished group if it has no more than
    /// that, plus its unfinished tail; then `attention_gated`. See
    /// `fused::select_groups` (the default, on the host).
    #[allow(clippy::too_many_arguments)]
    fn attention_indexed(
        &self,
        q: &Tensor,
        gate: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        positions: &[u32],
        scores: &Tensor,
        budget_groups: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        group_size: usize,
        scale: f32,
    ) -> Result<Tensor> {
        // the backend may choose the groups itself (no round trip to the host)
        let pos: Vec<usize> = positions.iter().map(|&p| p as usize).collect();
        if let Some(att) = self.attention_topk(q, k_cache, v_cache, &pos, scores, budget_groups, heads, kv_heads, head_dim, group_size, scale)? {
            let gate = self.unary(gate, Unary::Sigmoid)?;
            return self.binary(&att, &gate, Binary::Mul, Broadcast::Same);
        }
        let queries = crate::fused::select_groups(&self.to_host_f32(scores)?, scores.cols(), positions, budget_groups, group_size)?;
        self.attention_gated(q, gate, k_cache, v_cache, &queries, heads, kv_heads, head_dim, group_size, scale)
    }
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
