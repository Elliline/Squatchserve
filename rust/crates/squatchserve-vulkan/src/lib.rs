//! SquatchServe's Vulkan backend (any GPU with Vulkan 1.3 compute; written
//! and checked on Halo's Radeon 8060S with Mesa's RADV driver).
//!
//! - Kernels: `shaders/kernels.comp` (GLSL), one SPIR-V module per op, a
//!   port of the CUDA backend's kernels. Buffers are passed as 64-bit device
//!   addresses in push constants (no descriptor sets).
//! - Ops are recorded into one command stream and submitted only when the
//!   host needs a result (see `device.rs`), so a forward pass costs a handful
//!   of submits instead of one per op.
//! - bf16 matrix products: our own GEMV (decoding) and tiled GEMM (prompts),
//!   float32 accumulation. FP8 experts stay FP8 and are expanded to their
//!   exact bf16 values inside the kernels.
//! - MoE prompt reading is grouped: routes are sorted by expert on the host
//!   and one dispatch per projection covers every used expert; unused
//!   experts cost nothing.
//! - Memory: on unified-memory chips (Halo) everything sits in memory the
//!   host can map, so weights load without a staging copy.

mod device;

use device::{Arg, Gpu, VkBuf};
use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::bf16_to_f32;
use squatchserve_core::gguf::GgmlType;
use squatchserve_core::safetensors::StDtype;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

/// Rows up to which `linear` uses the GEMV kernel (it holds 8 accumulators).
const GEMV_MAX_ROWS: usize = 8;
/// Routes up to which `moe_experts` reads the experts one route at a time.
const ROUTE_GEMV_MAX: usize = 64;
// moe_groups and the `_routeg` kernels hold a whole verify call's routes in 64 slots
const _: () = assert!(ROUTE_GEMV_MAX <= 64);

pub struct VulkanBackend {
    gpu: Gpu,
    /// Per bf16 weight (keyed by its buffer, held weakly so a freed weight's
    /// address can't be mistaken for a new one): the row exponents for the
    /// matrix-unit kernel, or None when the weight's rows don't fit f16.
    wexp: Mutex<HashMap<usize, (Weak<dyn std::any::Any + Send + Sync>, Option<WeightExp>)>>,
    /// An open `independent_linears` run, see `gemv_skip`.
    indep: Mutex<Option<Indep>>,
}

/// A run of matrix-vector products on one input (`independent_linears`).
struct Indep {
    /// The thread that opened it (others' work is always ordered).
    thread: std::thread::ThreadId,
    /// `Gpu::pool_gives` when it opened.
    gives: u64,
    /// The last matrix-vector dispatch recorded in the run: its input
    /// (address, rows) and `Gpu::recordings` just after it.
    last: Option<((u64, usize), u64)>,
    /// int8 forms of the run's inputs (`quant_x`), kept to the run's end
    /// (handing one back mid-run would change `gives`).
    xq: Vec<((u64, usize, usize), Tensor)>,
}

/// How a bf16 weight is held exactly in f16 for the matrix units.
#[derive(Clone)]
enum WeightExp {
    /// one exponent per row (kind 0)
    Row(Arc<VkBuf>),
    /// one exponent per row and block of 128 columns (kind 2)
    Block(Arc<VkBuf>),
}

/// Matrix-unit kernels from this many rows on (fewer rows: gemm_t128).
const CM_MIN_ROWS: usize = 32;
/// A bf16 weight row (or block) whose nonzero values span more than this
/// many binades can't be held exactly in f16 with one scale (its largest
/// value goes to [2^14, 2^15); a bf16 value is exact in f16 down to 2^-14,
/// or 2^-17 with subnormals); such weights use gemm_t128.
fn cm_weight_span(f16_denorms: bool) -> u32 {
    if f16_denorms { 31 } else { 28 }
}

/// What `moe_routed_parts` leaves: a finished result, or the expert
/// outputs still to be summed.
enum Routed {
    Done(Tensor),
    Experts(RoutedExperts),
}

/// The decoding path's expert outputs `y [n·top_k, d]` (slot order) and
/// their f32 weights at `weights`, which lie in the route table `_rt`
/// (kept alive until the sum is recorded).
struct RoutedExperts {
    y: VkBuf,
    weights: u64,
    _rt: VkBuf,
    n: usize,
    d: usize,
    top_k: usize,
}

/// Packed expert pointers for one MoE layer.
struct PackedExperts {
    /// device addresses: gate, up, down weights and their scales, one u64 per expert each
    gate_w: VkBuf,
    gate_s: VkBuf,
    up_w: VkBuf,
    up_s: VkBuf,
    down_w: VkBuf,
    down_s: VkBuf,
    /// gate then up (2E each), for `gemm_t64d`
    gu_w: VkBuf,
    gu_s: VkBuf,
    inter: usize,
    hidden: usize,
    block: [usize; 2],
    /// (bits, group) of the gate and up projections if integer, (0, 0) for FP8
    quant: (u32, usize),
    /// the same for down (the 4-bit format keeps down in FP8)
    down_quant: (u32, usize),
    /// GGUF block types of gate, up and down, when the experts are GGUF
    /// (then `quant`/`down_quant` are unused and the scale tables hold
    /// copies of the weight pointers)
    gguf: [Option<GgmlType>; 3],
}

impl PackedExperts {
    /// (bits, group) of projection `which` (0 gate, 1 up, 2 down)
    fn quant_of(&self, which: usize) -> (u32, usize) {
        if which == 2 { self.down_quant } else { self.quant }
    }
    /// (kind, scale group) for gemm_cm: FP8 blocks or integers
    fn cm_kind(&self, q: (u32, usize)) -> (u32, usize) {
        if q.0 == 0 { (1, self.block[1]) } else { q }
    }
    /// sizes fit the tiled kernels (k % 16, FP8 blocks / scale groups of whole steps)
    fn tiled_ok(&self, q: (u32, usize)) -> bool {
        if self.gguf[0].is_some() {
            return false;
        }
        if q.0 == 0 { self.block[1].is_multiple_of(16) } else { q.1.is_multiple_of(16) }
    }
}

fn dsize(d: DType) -> usize {
    match d {
        DType::BF16 => 2,
        DType::F32 => 4,
        DType::U8 => 1,
    }
}

fn shape2(t: &Tensor) -> (usize, usize) {
    (t.rows(), t.cols())
}

/// Threads per output row of the GGUF kernels: one per 32-value piece up
/// to a whole workgroup (short rows share subgroups; see kernels.comp).
fn gguf_threads_per_row(k: usize) -> usize {
    // SQUATCHSERVE_GGUF_TPR_DIV=d: d pieces per thread (an experiment knob; read once)
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let d = *D.get_or_init(|| std::env::var("SQUATCHSERVE_GGUF_TPR_DIV").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1));
    (k / 32 / d).next_power_of_two().clamp(1, 256)
}

/// The verify step's DeltaNet states recorded in the pass (`deltanet_ckpt`)
/// instead of a replay at rollback; off with SQUATCHSERVE_VK_NATIVE_CKPT=0.
fn native_ckpt() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("SQUATCHSERVE_VK_NATIVE_CKPT").map_or(true, |v| v != "0"))
}

/// Fused small kernels (fewer launches, the same results): on unless
/// SQUATCHSERVE_VK_FUSE is 0, false, off or no.
fn fuse_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("SQUATCHSERVE_VK_FUSE").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")))
}

/// Sparse attention's group choice on the GPU past the indexer's budget
/// (no wait for the host in each attention layer; the same results): on
/// unless SQUATCHSERVE_VK_TOPK is 0, false, off or no.
fn gpu_topk() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("SQUATCHSERVE_VK_TOPK").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")))
}

/// Routes per workgroup of the `_routep` kernels (RPG in kernels.comp).
const ROUTES_PER_GROUP: usize = 32;

/// A prompt's GGUF experts grouped by expert (`_routep`; the same
/// results): on unless SQUATCHSERVE_VK_PROMPT_EXPERTS is 0, false, off or no.
fn prompt_experts() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("SQUATCHSERVE_VK_PROMPT_EXPERTS").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")))
}

/// The prompt's Q8_0 products by `ggq80_p8` (two output rows a thread,
/// each piece of x read once for both; all rows in one dispatch), or by
/// `_n8` 8 rows at a time when SQUATCHSERVE_VK_PROMPT_PAIRS is 0, false,
/// off or no (the same results either way).
fn prompt_pairs() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("SQUATCHSERVE_VK_PROMPT_PAIRS").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")))
}

/// Grouped expert kernels for short verify calls (`_routeg`); off with
/// SQUATCHSERVE_GROUPED_EXPERTS=0 (for comparisons).
fn grouped_experts() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("SQUATCHSERVE_GROUPED_EXPERTS").map_or(true, |v| v != "0"))
}

/// Where the GGUF matrix products take x as int8 (8-bit levels, one scale
/// per 32 values, `quant_x8`) and multiply in int8 (packed dot products):
/// SQUATCHSERVE_VK_INT8 = a comma list of `q80` (dense Q8_0 linears),
/// `kdense` (dense K-quant and IQ4_XS linears), `experts` (routed experts),
/// or `all` / `off`. The stored weights are the same either way.
#[derive(Clone, Copy, Debug, Default)]
struct Int8Parts {
    q80: bool,
    kdense: bool,
    experts: bool,
}

fn int8_parts() -> Int8Parts {
    static P: std::sync::OnceLock<Int8Parts> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("SQUATCHSERVE_VK_INT8").unwrap_or_default();
        let mut p = Int8Parts::default();
        for w in v.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match w {
                "all" => p = Int8Parts { q80: true, kdense: true, experts: true },
                "off" | "none" => p = Int8Parts::default(),
                "q80" => p.q80 = true,
                "kdense" => p.kdense = true,
                "experts" => p.experts = true,
                other => eprintln!("squatchserve: SQUATCHSERVE_VK_INT8: unknown part {other:?} (q80, kdense, experts, all, off): ignored"),
            }
        }
        p
    })
}

/// The int8-activation kernels (need shaderIntegerDotProduct).
pub(crate) fn is_int8_kernel(name: &str) -> bool {
    name == "quant_x8" || ["ggq80x_", "ggq4kx_", "ggq5kx_", "ggq6kx_", "ggiq4xsx_"].iter().any(|p| name.starts_with(p))
}

/// The kernel-name stem of a GGUF block type with GPU kernels.
fn gguf_kernel(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "ggq80",
        GgmlType::Q4K => "ggq4k",
        GgmlType::Q5K => "ggq5k",
        GgmlType::Q6K => "ggq6k",
        GgmlType::Iq4Xs => "ggiq4xs",
        _ => return None,
    })
}

/// Bytes per row of `k` values of a GGUF type with kernels; None unless
/// rows are whole blocks and a whole number of the words the kernels read
/// (4 bytes for Q8_0, 2 for the others).
fn gguf_row_bytes(ty: GgmlType, k: usize) -> Option<usize> {
    gguf_kernel(ty)?;
    let rb = ty.row_bytes(k as u64)? as usize;
    // Q8_0 rows are read as 4-byte words
    (rb.is_multiple_of(if ty == GgmlType::Q8_0 { 4 } else { 2 }) && k.is_multiple_of(32)).then_some(rb)
}

/// Rows per workgroup of the integer GEMVs: enough that a row's 16-byte
/// chunks (`chunks`) roughly fill the 256/R threads it gets.
fn quant_rows_per_group(chunks: usize) -> usize {
    let mut r = 1;
    while r < 8 && 256 / (2 * r) >= chunks {
        r *= 2;
    }
    r
}

/// Output rows per FP8 GEMV workgroup (the rest of the 8 subgroups split
/// each row's k range); measured on Halo with the model's expert shapes.
fn fp8_rows_per_group(m: usize) -> usize {
    match m {
        0..=511 => 1,
        512..=1023 => 2,
        1024..=2047 => 4,
        _ => 8,
    }
}

/// Output rows per workgroup for the bf16 matrix-vector kernels (`gemv_n*`).
/// A row's k range is split over the 8 / R subgroups that share it, 32 lanes
/// each, 8 values (16 bytes) a lane a step. With one row per workgroup a row
/// of k <= 1024 leaves most subgroups idle (k = 256, the hyper-connection
/// mixes' up matrix: 7 of 8; Halo read it at 83 GB/s). So short rows get
/// R = 8 / S, S = the subgroups the row actually fills. Each lane still
/// reads exactly the same values as with R = 1 (with S * 32 * 8 >= k every
/// lane does at most one step either way), and the parts are added in the
/// same order with only the idle parts' +0.0 left out. So every row's
/// result is what R = 1 gives, bit for bit, except that a result below the
/// float32 range (|sum| < 2^-126, flushed to zero) may keep a -0.0 that R = 1
/// turned into +0.0. R depends on k only, never on the number of input
/// rows, so 1-8 rows still give each row exactly the same bits (what
/// drafting needs).
fn gemv_rows_per_group(k: usize) -> usize {
    match k {
        0..=256 => 8,
        257..=512 => 4,
        513..=1024 => 2,
        _ => 1,
    }
}

/// `n` workgroups as a 2-D grid (Vulkan guarantees 65,535 per dimension);
/// the kernel numbers them `y * width + x` and skips the extra ones.
fn grid2(n: usize) -> (u32, u32, u32) {
    if n <= 65535 { (n.max(1) as u32, 1, 1) } else { (65535, n.div_ceil(65535) as u32, 1) }
}

fn grid_for(n: usize) -> (u32, u32, u32) {
    (n.div_ceil(256).clamp(1, 65535) as u32, 1, 1)
}

fn bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl VulkanBackend {
    /// Open the first Vulkan 1.3 GPU (or `SQUATCHSERVE_VULKAN_DEVICE=<index>`).
    pub fn new() -> Result<VulkanBackend> {
        Ok(VulkanBackend { gpu: Gpu::new(SHADERS)?, wexp: Mutex::new(HashMap::new()), indep: Mutex::new(None) })
    }

    /// The device and memory in use, for logs.
    pub fn describe(&self) -> String {
        self.gpu.describe()
    }

    /// GPU time per kernel since the last call, biggest first: (kernel,
    /// launches, milliseconds). Only with SQUATCHSERVE_VK_PROFILE=1 (every
    /// dispatch is then timed with GPU timestamps); empty otherwise.
    pub fn take_profile(&self) -> Vec<(&'static str, u64, f64)> {
        self.gpu.take_profile()
    }

    /// Full waits for the GPU so far (for profiling).
    pub fn waits(&self) -> u64 {
        self.gpu.waits()
    }

    /// Kernel launches recorded so far (for profiling).
    pub fn launches(&self) -> u64 {
        self.gpu.launches()
    }

    fn buf<'a>(&self, t: &'a Tensor) -> Result<&'a VkBuf> {
        t.downcast::<VkBuf>()
    }

    fn ptr(&self, t: &Tensor) -> Result<u64> {
        Ok(self.buf(t)?.addr())
    }

    fn new_tensor(&self, dtype: DType, shape: &[usize], pooled: bool) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let b = self.gpu.alloc(numel * dsize(dtype), pooled)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    /// `delta_rule`, optionally recording the state after each token but
    /// the last into `ck` (f32 `[n-1, hv·dk·dv]`).
    #[allow(clippy::too_many_arguments)]
    fn delta_rule_ck(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize, ck: Option<&Tensor>) -> Result<Tensor> {
        let (n, c) = shape2(qkv);
        if dk != 128 || dv > 128 || dv == 0 {
            return Err(Error::backend(format!("the Vulkan delta-rule kernel supports key head size 128 and value heads up to 128 (got {dk}, {dv})")));
        }
        if hk == 0 || hv == 0 || !hv.is_multiple_of(hk) || c != 2 * hk * dk + hv * dv || state.numel() != hv * dk * dv {
            return Err(Error::backend("delta_rule: shapes don't fit"));
        }
        if let Some(t) = ck {
            if n == 0 || t.dtype != DType::F32 || t.numel() != (n - 1) * state.numel() {
                return Err(Error::backend("delta_rule: checkpoint shape doesn't fit"));
            }
        }
        let out = self.act(&[n, hv * dv])?;
        self.launch(
            "delta_rule_128",
            (hv as u32, 1, 1),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(qkv)?), Arg::P(self.ptr(g)?), Arg::P(self.ptr(beta)?), Arg::P(self.ptr(state)?), Arg::U(n as u32), Arg::U(hk as u32), Arg::U(hv as u32), Arg::U(dv as u32), match ck { Some(t) => Arg::P(self.ptr(t)?), None => Arg::U(0) }],
        )?;
        Ok(out)
    }

    fn act(&self, shape: &[usize]) -> Result<Tensor> {
        self.new_tensor(DType::BF16, shape, true)
    }

    /// Small host arrays for one op (ids, offsets, tables): staged, valid
    /// until the next full wait, which is after every op that reads them.
    fn stage(&self, bytes: &[u8]) -> Result<u64> {
        Ok(self.gpu.stage(bytes)?.2)
    }

    fn launch(&self, name: &str, groups: (u32, u32, u32), args: &[Arg]) -> Result<()> {
        self.gpu.dispatch(name, groups, args)
    }

    /// Whether a matrix-vector dispatch reading `x` (`n` rows) and weights,
    /// and writing only its own output, may go without the barrier before
    /// it. Only when all of these hold:
    /// - an `independent_linears` run is open, on this thread;
    /// - the last thing recorded (nothing else since: `Gpu::recordings`
    ///   unchanged) was a matrix-vector dispatch of this run reading the
    ///   same `x` with the same rows;
    /// - no pooled buffer has been handed back since the run opened.
    ///
    /// Then that earlier dispatch's barrier (or its own predecessor's, back
    /// to the run's first, which always keeps its barrier) already orders
    /// everything this one reads: `x`, written before that barrier, and the
    /// weights, never written. Its output is fresh memory or a pooled buffer
    /// handed back before the run opened, whose last users that barrier also
    /// orders; the dispatches it may overlap only read `x` and weights and
    /// write their own outputs. `gemv_recorded` notes a dispatch once it is
    /// recorded.
    fn gemv_skip(&self, x: u64, n: usize) -> bool {
        let Ok(g) = self.indep.lock() else { return false };
        let Some(r) = g.as_ref() else { return false };
        r.thread == std::thread::current().id()
            && self.gpu.pool_gives() == r.gives
            && r.last == Some(((x, n), self.gpu.recordings()))
    }

    /// After a matrix-vector dispatch reading `x` was recorded (Ok).
    fn gemv_recorded(&self, x: u64, n: usize) {
        let Ok(mut g) = self.indep.lock() else { return };
        if let Some(r) = g.as_mut().filter(|r| r.thread == std::thread::current().id()) {
            r.last = Some(((x, n), self.gpu.recordings()));
        }
    }

    /// A matrix-vector dispatch reading `x` (`n` rows), with the barrier
    /// skipped when `gemv_skip` allows.
    fn dispatch_gemv(&self, name: &str, groups: (u32, u32, u32), args: &[Arg], x: u64, n: usize) -> Result<()> {
        let skip = self.gemv_skip(x, n);
        self.gpu.dispatch_ordered(name, groups, args, !skip)?;
        self.gemv_recorded(x, n);
        Ok(())
    }

    /// The push constants of an elementwise chain fused into a
    /// matrix-vector kernel (`epi_chain` in kernels.comp): count, then
    /// (op, constant) for 3 slots. None if the chain can't be fused.
    fn epi_args(epi: &[Unary]) -> Option<[Arg; 7]> {
        if epi.len() > 3 {
            return None;
        }
        let mut a = [Arg::U(epi.len() as u32), Arg::U(0), Arg::F(0.0), Arg::U(0), Arg::F(0.0), Arg::U(0), Arg::F(0.0)];
        for (i, op) in epi.iter().enumerate() {
            let (code, c) = match op {
                Unary::Silu => (0, 0.0),
                Unary::Sigmoid => (1, 0.0),
                Unary::Scale(c) => (2, *c),
            };
            a[1 + 2 * i] = Arg::U(code);
            a[2 + 2 * i] = Arg::F(c);
        }
        Some(a)
    }

    /// `epi_args` of `epi`, or of no chain when it can't be fused; and
    /// whether a non-empty chain was fused.
    fn epi_or_none(epi: &[Unary]) -> ([Arg; 7], bool) {
        match Self::epi_args(epi) {
            Some(e) => (e, !epi.is_empty()),
            None => (Self::epi_args(&[]).expect("an empty chain"), false),
        }
    }

    /// y[n, m] = x[n, k] · w[m, k]ᵀ for bf16 weights, then the chain `epi`
    /// if the matrix-vector kernel runs (returns whether it did).
    fn linear_bf16(&self, x: u64, n: usize, k: usize, w: u64, m: usize, y: u64, epi: &[Unary]) -> Result<bool> {
        if n <= GEMV_MAX_ROWS && k.is_multiple_of(8) {
            let name = match n {
                1 => "gemv_n1",
                2 => "gemv_n2",
                3 | 4 => "gemv_n4",
                _ => "gemv_n8",
            };
            // One output row per workgroup, its k range split over all 8
            // subgroups: measured fastest for long rows (226-239 GB/s from
            // memory on Halo). Short rows pack more rows per workgroup.
            let r = gemv_rows_per_group(k);
            let (e, fused) = Self::epi_or_none(epi);
            let mut args = vec![Arg::P(y), Arg::P(x), Arg::P(w), Arg::U(n as u32), Arg::U(m as u32), Arg::U(k as u32), Arg::U(r as u32)];
            args.extend(e);
            self.dispatch_gemv(name, grid2(m.div_ceil(r)), &args, x, n)?;
            return Ok(fused);
        }
        self.gemm(y, x, w, 0, n, m, k, [1, 1], None, false, (0, 0))?;
        Ok(false)
    }

    /// FP8 matrix-vector products, one per route: `out[r] = W_{experts[r]} · x[rows[r]]`.
    /// `rows`/`experts` are staged u32 arrays; `wtab`/`stab` per-expert pointer tables.
    #[allow(clippy::too_many_arguments)]
    fn fp8_gemv(&self, out: u64, x: u64, x_cols: usize, rows: u64, experts: u64, routes: usize, wtab: u64, stab: u64, m: usize, k: usize, block: [usize; 2], ordered: bool) -> Result<()> {
        if routes == 0 {
            return Ok(());
        }
        if k.is_multiple_of(16) && block[1].is_multiple_of(16) && x_cols.is_multiple_of(8) {
            let r = fp8_rows_per_group(m);
            return self.gpu.dispatch_ordered(
                "fp8_gemv",
                (m.div_ceil(r) as u32, routes as u32, 1),
                &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wtab), Arg::P(stab), Arg::U(m as u32), Arg::U(k as u32), Arg::U(block[0] as u32), Arg::U(block[1] as u32), Arg::U(x_cols as u32), Arg::U(r as u32)],
                ordered,
            );
        }
        self.gpu.dispatch_ordered(
            "fp8_route_gemv",
            (m.div_ceil(8) as u32, routes as u32, 1),
            &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wtab), Arg::P(stab), Arg::U(m as u32), Arg::U(k as u32), Arg::U(block[0] as u32), Arg::U(block[1] as u32), Arg::U(x_cols as u32)],
            ordered,
        )
    }

    /// x (bf16 [n, cols], cols % 32 == 0) as int8 pieces for the `*x_*`
    /// kernels: (address, the buffer, which the caller keeps alive to the
    /// dispatch, whether it was just written (the next reader needs a
    /// barrier)). In an `independent_linears` run on this thread, while the
    /// last dispatch was a matrix product reading x (`gemv_skip`), an earlier
    /// form of the same x is reused: nothing wrote x since, and its writer is
    /// ordered by that dispatch's barrier.
    fn quant_x(&self, x: u64, n: usize, cols: usize) -> Result<(u64, Option<Tensor>, bool)> {
        if n == 0 {
            return Err(Error::backend("quant_x: no rows"));
        }
        if !cols.is_multiple_of(32) {
            return Err(Error::backend("quant_x: rows must be a multiple of 32 wide"));
        }
        if (n * cols / 32).checked_mul(40).is_none_or(|b| b > u32::MAX as usize) {
            return Err(Error::backend("quant_x: input too large for the kernel's 32-bit offsets"));
        }
        let key = (x, n, cols);
        let skip = self.gemv_skip(x, n);
        if skip && let Ok(g) = self.indep.lock() && let Some(r) = g.as_ref() && let Some((_, t)) = r.xq.iter().find(|(k, _)| *k == key) {
            return Ok((self.ptr(t)?, Some(t.clone()), false));
        }
        let pieces = n * cols / 32;
        let t = self.new_tensor(DType::F32, &[pieces * 10], true)?;
        let tp = self.ptr(&t)?;
        self.gpu.dispatch_ordered("quant_x8", grid2(pieces.div_ceil(64)), &[Arg::P(tp), Arg::P(x), Arg::U(n as u32), Arg::U(cols as u32)], !skip)?;
        let mut g = self.indep.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = g.as_mut().filter(|r| r.thread == std::thread::current().id()) {
            r.xq.push((key, t.clone()));
        }
        Ok((tp, Some(t), true))
    }

    /// Whether these GGUF experts take int8 input (SQUATCHSERVE_VK_INT8 has
    /// `experts`): the same on every path (decode, verify, prompt), so a row
    /// gets the same result alone or in a batch.
    fn experts_int8(&self, pe: &PackedExperts) -> bool {
        int8_parts().experts && self.gpu.sh.int_dot && pe.gguf.iter().all(|t| t.is_some()) && pe.hidden.is_multiple_of(32) && pe.inter.is_multiple_of(32)
    }

    /// `expert_gemv` for a prompt's routes with GGUF experts, grouped by
    /// expert (`_routep`): `plan` holds per group its route count and
    /// ROUTES_PER_GROUP route indices; the same sums as one per route.
    #[allow(clippy::too_many_arguments)]
    fn expert_gemv_grouped(&self, pe: &PackedExperts, which: usize, out: u64, x: u64, x_cols: usize, rows: u64, experts: u64, plan: u64, groups: usize, ordered: bool) -> Result<()> {
        let (wt, m, k) = match which {
            0 => (&pe.gate_w, pe.inter, pe.hidden),
            1 => (&pe.up_w, pe.inter, pe.hidden),
            _ => (&pe.down_w, pe.hidden, pe.inter),
        };
        let ty = pe.gguf[which].ok_or_else(|| Error::backend("expert_gemv_grouped: GGUF experts only"))?;
        let stem = gguf_kernel(ty).expect("packed GGUF experts have kernels");
        let rb = gguf_row_bytes(ty, k).ok_or_else(|| Error::backend("expert_gemv_grouped: GGUF rows of this size have no kernel"))?;
        if !x_cols.is_multiple_of(8) {
            return Err(Error::backend("expert_gemv_grouped: input rows must be a multiple of 8 wide"));
        }
        if groups == 0 {
            return Ok(());
        }
        if groups > 65535 {
            return Err(Error::backend("expert_gemv_grouped: too many route groups for one dispatch"));
        }
        let tpr = gguf_threads_per_row(k);
        // two output rows a thread: 2 * 256 / T rows a workgroup
        let r = 2 * (256 / tpr);
        self.gpu.dispatch_ordered(
            &format!("{stem}_routep"),
            (m.div_ceil(r) as u32, groups as u32, 1),
            &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wt.addr()), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(x_cols as u32), Arg::U(tpr as u32), Arg::P(plan)],
            ordered,
        )
    }

    /// One matrix-vector product per route with packed experts (FP8 or int4):
    /// `which` 0 gate, 1 up, 2 down.
    #[allow(clippy::too_many_arguments)]
    /// With `int8`, `x` is `quant_x`'s form of the input (x_cols wide).
    fn expert_gemv(&self, pe: &PackedExperts, which: usize, out: u64, x: u64, x_cols: usize, rows: u64, experts: u64, routes: usize, ordered: bool, plan: Option<u64>, int8: bool) -> Result<()> {
        if routes == 0 {
            return Ok(());
        }
        let (wt, st, m, k) = match which {
            0 => (&pe.gate_w, &pe.gate_s, pe.inter, pe.hidden),
            1 => (&pe.up_w, &pe.up_s, pe.inter, pe.hidden),
            _ => (&pe.down_w, &pe.down_s, pe.hidden, pe.inter),
        };
        if let Some(ty) = pe.gguf[which] {
            let stem = gguf_kernel(ty).expect("packed GGUF experts have kernels");
            if int8 && (!x_cols.is_multiple_of(32) || k > x_cols) {
                return Err(Error::backend("expert_gemv: int8 input rows must be a multiple of 32 wide and hold k values"));
            }
            let stem = if int8 { format!("{stem}x") } else { stem.to_string() };
            let rb = gguf_row_bytes(ty, k).ok_or_else(|| Error::backend("expert_gemv: GGUF rows of this size have no kernel"))?;
            if !x_cols.is_multiple_of(8) {
                return Err(Error::backend("expert_gemv: input rows must be a multiple of 8 wide"));
            }
            let tpr = gguf_threads_per_row(k);
            let r = 256 / tpr;
            // A short verify call (routes of 2..8 tokens): one workgroup per
            // expert in use, reading its weights once for every row routed
            // to it (the `_routeg` kernels; same sums as one per route).
            if let Some(plan) = plan.filter(|_| routes <= ROUTE_GEMV_MAX) {
                return self.gpu.dispatch_ordered(
                    &format!("{stem}_routeg"),
                    (m.div_ceil(r) as u32, routes as u32, 1),
                    &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wt.addr()), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(x_cols as u32), Arg::U(tpr as u32), Arg::P(plan)],
                    ordered,
                );
            }
            // at most 65535 routes a dispatch (the grid's y limit); later
            // chunks write other rows of `out`: no barrier between them
            let mut s = 0;
            while s < routes {
                let c = (routes - s).min(65535);
                self.gpu.dispatch_ordered(
                    &format!("{stem}_route"),
                    (m.div_ceil(r) as u32, c as u32, 1),
                    &[Arg::P(out + (s * m * 2) as u64), Arg::P(x), Arg::P(rows + (s * 4) as u64), Arg::P(experts + (s * 4) as u64), Arg::P(wt.addr()), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(x_cols as u32), Arg::U(tpr as u32)],
                    ordered && s == 0,
                )?;
                s += c;
            }
            return Ok(());
        }
        if int8 {
            return Err(Error::backend("expert_gemv: int8 input is for GGUF experts only"));
        }
        let q = pe.quant_of(which);
        if q.0 == 0 {
            return self.fp8_gemv(out, x, x_cols, rows, experts, routes, wt.addr(), st.addr(), m, k, pe.block, ordered);
        }
        if q.0 != 4 || q.1 != 32 {
            return Err(Error::backend(format!("expert_gemv: no kernel for {}-bit experts with groups of {}", q.0, q.1)));
        }
        if !x_cols.is_multiple_of(8) {
            return Err(Error::backend("expert_gemv: input rows must be a multiple of 8 wide"));
        }
        let r = quant_rows_per_group(k / 32);
        self.gpu.dispatch_ordered(
            "qgemv4_route",
            (m.div_ceil(r) as u32, routes as u32, 1),
            &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wt.addr()), Arg::P(st.addr()), Arg::U(m as u32), Arg::U(k as u32), Arg::U(q.1 as u32), Arg::U(x_cols as u32), Arg::U(r as u32)],
            ordered,
        )
    }

    /// The tiled GEMM kernel (see kernels.comp). `grouped`: (tiles, xrows, yrows, tile count).
    /// `quant`: (bits, group) for integer weights, (0, 0) otherwise.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, y: u64, x: u64, w: u64, s: u64, n: usize, m: usize, k: usize, block: [usize; 2], grouped: Option<(u64, u64, u64, usize)>, fp8: bool, quant: (u32, usize)) -> Result<()> {
        self.gemm_n(y, x, w, s, n, m, k, block, grouped, fp8, quant, 0)
    }

    /// `gemm` with the tile count read on the GPU from `ntiles` (a device
    /// u32; 0 = all `grouped.3` tiles are real).
    #[allow(clippy::too_many_arguments)]
    fn gemm_n(&self, y: u64, x: u64, w: u64, s: u64, n: usize, m: usize, k: usize, block: [usize; 2], grouped: Option<(u64, u64, u64, usize)>, fp8: bool, quant: (u32, usize), ntiles: u64) -> Result<()> {
        let (tiles, xr, yr, ty) = grouped.unwrap_or((0, 0, 0, n.div_ceil(64)));
        if ty == 0 {
            return Ok(());
        }
        // The 128-wide kernels need k % 16 == 0 (and FP8 blocks of whole
        // steps); integer weights exist only there.
        let fast = k.is_multiple_of(16) && (!fp8 || block[1].is_multiple_of(16));
        if quant.0 != 0 && !(fast && quant.1.is_multiple_of(16)) {
            return Err(Error::backend("gemm: integer weights need k and the group to be multiples of 16"));
        }
        let (name, gx, gy) = match (fast, grouped.is_some()) {
            (true, false) => ("gemm_t128", m.div_ceil(128), n.div_ceil(128)),
            (true, true) => ("gemm_t64", m.div_ceil(128), ty),
            (false, _) => ("gemm", m.div_ceil(64), ty),
        };
        if gy > 65535 {
            return Err(Error::backend("gemm: too many rows for one dispatch"));
        }
        self.launch(
            name,
            (gx as u32, gy as u32, 1),
            &[
                Arg::P(y),
                Arg::P(x),
                Arg::P(w),
                Arg::P(s),
                Arg::U(n as u32),
                Arg::U(m as u32),
                Arg::U(k as u32),
                Arg::U(block[0] as u32),
                Arg::U(block[1] as u32),
                Arg::P(tiles),
                Arg::P(xr),
                Arg::P(yr),
                Arg::U(fp8 as u32),
                Arg::U(quant.0),
                Arg::U(quant.1 as u32),
                Arg::P(ntiles),
            ],
        )
    }

    /// Each query's key list for sparse attention, chosen on the GPU
    /// (`index_select`): query i reads `keys[off[i] .. off[i+1])`, exactly
    /// `select_groups` + `selected_keys` of the same scores (F32 `[n, ≥ cg]`).
    /// Returns the keys buffer, the staged offsets' address and the key count.
    /// Every position must be below `cache_rows`.
    fn group_keys(&self, positions: &[usize], scores: &Tensor, budget: usize, group_size: usize, cache_rows: usize) -> Result<(VkBuf, u64, usize)> {
        let n = positions.len();
        let ncols = scores.cols();
        if n == 0 || group_size == 0 || budget == 0 || scores.dtype != DType::F32 || scores.shape.len() != 2 || scores.rows() != n {
            return Err(Error::backend("attention_indexed: scores don't cover the queries"));
        }
        let too_big = || Error::backend("attention_indexed: sizes too large");
        if n.checked_mul(ncols).is_none_or(|c| c > u32::MAX as usize) || budget.checked_mul(group_size).is_none_or(|c| c > u32::MAX as usize) {
            return Err(too_big());
        }
        // each query's key count follows from its position alone
        let mut qinfo: Vec<u32> = Vec::with_capacity(3 * n);
        let mut off: Vec<u32> = Vec::with_capacity(n + 1);
        off.push(0);
        for &pos in positions {
            if pos >= cache_rows {
                return Err(Error::backend("attention: key outside the cache"));
            }
            let cg = (pos + 1) / group_size;
            if cg > ncols {
                return Err(Error::backend("attention_indexed: scores don't cover the queries"));
            }
            let count = if cg <= budget { pos + 1 } else { budget * group_size + (pos + 1 - cg * group_size) };
            let o = *off.last().expect("offsets");
            qinfo.extend([u32::try_from(pos).map_err(|_| too_big())?, u32::try_from(cg).map_err(|_| too_big())?, o]);
            off.push(o.checked_add(u32::try_from(count).map_err(|_| too_big())?).ok_or_else(too_big)?);
        }
        let total = *off.last().expect("offsets") as usize;
        let keys = self.gpu.alloc(total.max(1) * 4, true)?;
        let qb = self.stage(&bytes_u32(&qinfo))?;
        let ob = self.stage(&bytes_u32(&off))?;
        self.launch(
            "index_select",
            (n as u32, 1, 1),
            &[Arg::P(keys.addr()), Arg::P(self.ptr(scores)?), Arg::P(qb), Arg::U(ncols as u32), Arg::U(budget as u32), Arg::U(group_size as u32)],
        )?;
        Ok((keys, ob, total))
    }

    /// For tests: the key lists `group_keys` makes, read back (all queries'
    /// keys in order; query i's count is its position's, as the host's).
    #[doc(hidden)]
    pub fn group_keys_for_test(&self, positions: &[usize], scores: &Tensor, budget: usize, group_size: usize, cache_rows: usize) -> Result<Vec<u32>> {
        let (keys, _, total) = self.group_keys(positions, scores, budget, group_size, cache_rows)?;
        let raw = self.gpu.read(&keys, total * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// The split attention kernel on staged or device key lists: query i
    /// reads `keys[off[i] .. off[i+1])` (device addresses `kb`, `ob`).
    #[allow(clippy::too_many_arguments)]
    fn attention_lists(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, n: usize, kb: u64, ob: u64, heads: usize, kv_heads: usize, head_dim: usize, scale: f32) -> Result<Tensor> {
        let out = self.act(&[n, heads * head_dim])?;
        // Few queries (decoding, MTP verification): split each query's keys
        // into a fixed number of slices so the whole GPU works, then merge
        // them in a fixed order. The count depends only on `heads`, and each
        // query's slices only on its own keys, so a query gets exactly the
        // same result alone or in a batch of up to 16 (MTP's output then
        // equals plain decoding's).
        let nchunk = if n <= 16 { (256 / heads.max(1)).max(1) } else { 1 };
        let partial = if nchunk > 1 { Some(self.gpu.alloc(n * heads * nchunk * (head_dim + 2) * 4, true)?) } else { None };
        self.launch(
            "attention",
            ((n * heads) as u32, nchunk as u32, 1),
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(q)?),
                Arg::P(self.ptr(k_cache)?),
                Arg::P(self.ptr(v_cache)?),
                Arg::P(kb),
                Arg::P(ob),
                Arg::U(heads as u32),
                Arg::U(kv_heads as u32),
                Arg::U(head_dim as u32),
                Arg::F(scale),
                Arg::U(nchunk as u32),
                Arg::P(partial.as_ref().map_or(0, |p| p.addr())),
            ],
        )?;
        if let Some(p) = &partial {
            self.launch(
                "attention_combine",
                ((n * heads) as u32, 1, 1),
                &[Arg::P(self.ptr(&out)?), Arg::P(p.addr()), Arg::U(n as u32), Arg::U(heads as u32), Arg::U(head_dim as u32), Arg::U(nchunk as u32)],
            )?;
        }
        Ok(out)
    }

    /// Prompt attention (`flash_attn`, head size 256): tiles of 64 query
    /// rows, each with the sorted union of its queries' keys (padded to a
    /// multiple of 64) and a 64-bit mask of which queries see each key.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        let ntiles = n.div_ceil(64);
        if ntiles > 65535 || heads > 65535 {
            return Err(Error::backend("attention: too many rows for one dispatch"));
        }
        let mut toff: Vec<u32> = Vec::with_capacity(ntiles + 1);
        let mut keys: Vec<u32> = Vec::new();
        let mut masks: Vec<u64> = Vec::new();
        let mut dense: Vec<u64> = Vec::new();
        toff.push(0);
        for t in 0..ntiles {
            let tq = &queries[64 * t..(64 * t + 64).min(n)];
            let top = tq.iter().map(|qr| qr.pos).max().unwrap_or(0);
            dense.clear();
            dense.resize(top + 1, 0);
            for (i, qr) in tq.iter().enumerate() {
                let bit = 1u64 << i;
                match &qr.keys {
                    KeySelection::Causal => dense[..=qr.pos].iter_mut().for_each(|m| *m |= bit),
                    KeySelection::Groups(_) => {
                        for p in selected_keys(qr, group_size) {
                            dense[p] |= bit;
                        }
                    }
                }
            }
            let first = keys.len();
            for (p, &m) in dense.iter().enumerate() {
                if m != 0 {
                    keys.push(p as u32);
                    masks.push(m);
                }
            }
            let pad = (keys.len() - first).next_multiple_of(64) - (keys.len() - first);
            let fill = keys.get(first).copied().unwrap_or(0);
            keys.extend(std::iter::repeat_n(fill, pad));
            masks.extend(std::iter::repeat_n(0u64, pad));
            toff.push(keys.len() as u32);
        }
        if keys.len() > u32::MAX as usize {
            return Err(Error::backend("attention: too many keys"));
        }
        let kb = self.stage(&bytes_u32(&keys))?;
        let ob = self.stage(&bytes_u32(&toff))?;
        let mbytes: Vec<u8> = masks.iter().flat_map(|m| m.to_le_bytes()).collect();
        let mb = self.stage(&mbytes)?;
        let out = self.act(&[n, qc])?;
        self.launch(
            "flash_attn",
            (ntiles as u32, heads as u32, 1),
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(q)?),
                Arg::P(self.ptr(k_cache)?),
                Arg::P(self.ptr(v_cache)?),
                Arg::P(ob),
                Arg::P(kb),
                Arg::P(mb),
                Arg::U(n as u32),
                Arg::U(heads as u32),
                Arg::U(kv_heads as u32),
                Arg::F(scale),
            ],
        )?;
        Ok(out)
    }

    /// Prompt-sized MoE without a read-back: route on the GPU, group the
    /// routes by expert on the GPU (moe_count / moe_plan / moe_scatter),
    /// gate+up+swiglu in one grouped dispatch (`gemm_t64d`), then down, and
    /// add each token's routes in slot order.
    /// `moe_routed` up to the weighted sum of the expert outputs: on the
    /// decoding path (routes on the GPU, one route at a time) the expert
    /// outputs and their weights, for `moe_combine_fixed` or `moe_tail`;
    /// any other path's finished result.
    fn moe_routed_parts(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Routed> {
        let (n, d) = shape2(x);
        let ne = logits.cols();
        let packed = experts.packed.as_ref().and_then(|p| p.downcast_ref::<PackedExperts>());
        let gpu_ok = logits.rows() == n && ne == experts.experts.len() && (1..=1024).contains(&ne) && (1..=64.min(ne)).contains(&top_k) && n > 0;
        let Some(pe) = packed.filter(|_| gpu_ok) else {
            // anything unusual: the host routing of the default
            let l = self.to_host_f32(logits)?;
            let routes = squatchserve_core::model::route(&l, n, ne, top_k, normalize);
            return Ok(Routed::Done(self.moe_experts(x, &routes, experts)?));
        };
        if pe.hidden != d {
            return Err(Error::backend("moe: hidden size doesn't match the experts"));
        }
        // Route on the GPU: experts | weights | rows, one entry per (token, slot).
        let r = n * top_k;
        let rt = self.gpu.alloc(r * 12, true)?;
        self.launch(
            "moe_route",
            (n as u32, 1, 1),
            &[Arg::P(self.ptr(logits)?), Arg::P(rt.addr()), Arg::U(n as u32), Arg::U(ne as u32), Arg::U(top_k as u32), Arg::U(normalize as u32)],
        )?;
        let fast = pe.gguf[0].is_none() && d.is_multiple_of(16) && pe.inter.is_multiple_of(16) && pe.tiled_ok(pe.quant) && pe.tiled_ok(pe.down_quant);
        if r > ROUTE_GEMV_MAX && fast && ne <= 1024 {
            // Prompt reading: group the routes by expert on the GPU too.
            return Ok(Routed::Done(self.moe_prompt_gpu(x, &rt, n, ne, top_k, pe)?));
        }
        if r > ROUTE_GEMV_MAX {
            // Prompt reading: bring the compact routes back (8 bytes each) and
            // group them by expert on the host.
            let raw = self.gpu.read(&rt, r * 8)?;
            let word = |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
            let routes: Vec<Route> = (0..r)
                .map(|i| Route { token: (i / top_k) as u32, slot: (i % top_k) as u32, expert: word(i), weight: f32::from_bits(word(r + i)) })
                .collect();
            return Ok(Routed::Done(self.moe_experts(x, &routes, experts)?));
        }
        // Decoding: everything stays on the GPU, no read-back.
        let inter = pe.inter;
        let (experts_p, weights_p, rows_p) = (rt.addr(), rt.addr() + (r * 4) as u64, rt.addr() + (r * 8) as u64);
        let a = self.gpu.alloc(r * inter * 2, true)?;
        let y = self.gpu.alloc(r * d * 2, true)?;
        let ident: Vec<u32> = (0..r as u32).collect();
        let identb = self.stage(&bytes_u32(&ident))?;
        let xp = self.ptr(x)?;
        // A short verify call (2..8 tokens) with GGUF experts: group the
        // routes by expert once (moe_groups), for all three products.
        let plan = if grouped_experts() && r > top_k && r <= ROUTE_GEMV_MAX && pe.gguf.iter().all(|t| t.is_some()) {
            let pl = self.gpu.alloc(r * 9 * 4, true)?;
            self.launch("moe_groups", (1, 1, 1), &[Arg::P(pl.addr()), Arg::P(experts_p), Arg::U(r as u32)])?;
            Some(pl)
        } else {
            None
        };
        let plan_p = plan.as_ref().map(|p| p.addr());
        // int8 activations (SQUATCHSERVE_VK_INT8 has `experts`): the separate
        // gate / up / swiglu / down below, as the fused kernel has no int8 form
        let int8 = self.experts_int8(pe);
        if !int8 && let Some(stem) = self.swiglu_route_stem(pe, plan_p.is_some(), r) {
            // gate, up and swiglu in one dispatch (the same sums and rounding)
            let k = pe.hidden;
            let ty = pe.gguf[0].expect("GGUF experts");
            let rbytes = gguf_row_bytes(ty, k).ok_or_else(|| Error::backend("expert_gemv: GGUF rows of this size have no kernel"))?;
            if !d.is_multiple_of(8) {
                return Err(Error::backend("expert_gemv: input rows must be a multiple of 8 wide"));
            }
            let tpr = gguf_threads_per_row(k);
            self.launch(
                &format!("{stem}_routesw"),
                (inter.div_ceil(256 / tpr) as u32, r as u32, 1),
                &[
                    Arg::P(a.addr()),
                    Arg::P(xp),
                    Arg::P(rows_p),
                    Arg::P(experts_p),
                    Arg::P(pe.gate_w.addr()),
                    Arg::U(inter as u32),
                    Arg::U(k as u32),
                    Arg::U(rbytes as u32),
                    Arg::U(d as u32),
                    Arg::U(tpr as u32),
                    Arg::P(pe.up_w.addr()),
                ],
            )?;
            self.expert_gemv(pe, 2, y.addr(), a.addr(), inter, identb, experts_p, r, true, plan_p, false)?;
            return Ok(Routed::Experts(RoutedExperts { y, weights: weights_p, _rt: rt, n, d, top_k }));
        }
        let g = self.gpu.alloc(r * inter * 2, true)?;
        let u = self.gpu.alloc(r * inter * 2, true)?;
        // int8 activations: x and the swiglu output as quant_x8 pieces (each
        // written behind a barrier, read by gate / down behind theirs)
        let xq = if int8 { Some(self.quant_x(xp, n, d)?) } else { None };
        let xp = xq.as_ref().map_or(xp, |q| q.0);
        self.expert_gemv(pe, 0, g.addr(), xp, d, rows_p, experts_p, r, true, plan_p, int8)?;
        // No barrier before up: it reads what gate reads (x and the route
        // table, both written before gate's barrier; the weights) and writes
        // only u, allocated before gate's barrier; gate writes only g. Its
        // safety rests on gate's barrier and on nothing between these two
        // lines writing u, x or rt (keep it so: no fill of u, no route
        // fix-up here, and gate and up on the same kernel path).
        // (Another thread's work recorded in between is ordered by its own
        // barrier and touches none of these.)
        self.expert_gemv(pe, 1, u.addr(), xp, d, rows_p, experts_p, r, false, plan_p, int8)?;
        self.launch("swiglu", grid_for(r * inter), &[Arg::P(a.addr()), Arg::P(g.addr()), Arg::P(u.addr()), Arg::U((r * inter) as u32)])?;
        let aq = if int8 { Some(self.quant_x(a.addr(), r, inter)?) } else { None };
        self.expert_gemv(pe, 2, y.addr(), aq.as_ref().map_or(a.addr(), |q| q.0), inter, identb, experts_p, r, true, plan_p, int8)?;
        drop((xq, aq));
        Ok(Routed::Experts(RoutedExperts { y, weights: weights_p, _rt: rt, n, d, top_k }))
    }


    /// The kernel stem for `_routesw` (gate, up and swiglu in one
    /// dispatch): GGUF gate and up of one block type, one route at a time
    /// (no grouping plan), routes within one dispatch.
    fn swiglu_route_stem(&self, pe: &PackedExperts, planned: bool, routes: usize) -> Option<&'static str> {
        if !fuse_on() || planned || routes == 0 || routes > 65535 || pe.gguf[0] != pe.gguf[1] {
            return None;
        }
        gguf_kernel(pe.gguf[0]?)
    }

    /// `swiglu(linear(x, gate), linear(x, up))` for one row of x in one
    /// dispatch (`{stem}_n1sw`), when both are GGUF weights of one block type
    /// and shape: the same sums and rounding. None: not this case.
    fn linear_swiglu_n1(&self, x: &Tensor, gate: &LinearWeight, up: &LinearWeight) -> Result<Option<Tensor>> {
        let (LinearWeight::Gguf { w: gw, ty: gt, inp: gi, .. }, LinearWeight::Gguf { w: uw, ty: ut, inp: ui, .. }) = (gate, up) else { return Ok(None) };
        let (m, k) = (gate.out_features(), gate.in_features());
        if !fuse_on() || x.rows() != 1 || x.cols() != k || gt != ut || gi != ui || up.out_features() != m || up.in_features() != k || *gi != k || !k.is_multiple_of(8) || x.dtype != DType::BF16 {
            return Ok(None);
        }
        // int8 activations for this weight type (SQUATCHSERVE_VK_INT8): the
        // separate linears, which take them (the fused kernel has no int8 form)
        let parts = int8_parts();
        if self.gpu.sh.int_dot && k.is_multiple_of(32) && if *gt == GgmlType::Q8_0 { parts.q80 } else { parts.kdense } {
            return Ok(None);
        }
        let Some(stem) = gguf_kernel(*gt) else { return Ok(None) };
        let Some(rb) = gguf_row_bytes(*gt, k) else { return Ok(None) };
        let (gp, up_p) = (self.ptr(gw)?, self.ptr(uw)?);
        if !gp.is_multiple_of(16) || !up_p.is_multiple_of(16) {
            return Ok(None);
        }
        let tpr = gguf_threads_per_row(k);
        let out = self.act(&[1, m])?;
        let xp = self.ptr(x)?;
        let (e, _) = Self::epi_or_none(&[]);
        let mut args = vec![Arg::P(self.ptr(&out)?), Arg::P(xp), Arg::P(gp), Arg::U(1), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(tpr as u32)];
        args.extend(e);
        args.push(Arg::P(up_p));
        self.dispatch_gemv(&format!("{stem}_n1sw"), grid2(m.div_ceil(256 / tpr)), &args, xp, 1)?;
        Ok(Some(out))
    }

    /// Runs `f`, a run of linears on one input, inside an
    /// `independent_linears` run (closed again however `f` ends), as
    /// `fused`'s helper does.
    fn indep<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        /// Closes the run however `f` ends (also on a panic).
        struct Close<'a>(&'a VulkanBackend);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.independent_linears(false);
            }
        }
        self.independent_linears(true);
        let _close = Close(self);
        f()
    }

    fn moe_prompt_gpu(&self, x: &Tensor, rt: &VkBuf, n: usize, ne: usize, top_k: usize, pe: &PackedExperts) -> Result<Tensor> {
        const TILE: usize = 64;
        let d = pe.hidden;
        let inter = pe.inter;
        let r = n * top_k;
        let max_tiles = r.div_ceil(TILE) + ne;
        if max_tiles > 65535 || ne > 1024 {
            return Err(Error::backend("moe: too many routes for one dispatch"));
        }
        let rank = self.gpu.alloc(r * 4, true)?;
        let order = self.gpu.alloc(r * 4, true)?;
        let toks = self.gpu.alloc(r * 4, true)?;
        let plan = self.gpu.alloc((2 * ne + 1 + 3 * max_tiles) * 4, true)?;
        self.gpu.zero(&plan)?;
        let rb = (r.div_ceil(256) as u32, 1, 1);
        self.launch("moe_count", rb, &[Arg::P(rt.addr()), Arg::P(plan.addr()), Arg::P(rank.addr()), Arg::U(r as u32)])?;
        self.launch("moe_plan", (1, 1, 1), &[Arg::P(plan.addr()), Arg::U(ne as u32), Arg::U(TILE as u32), Arg::U(max_tiles as u32)])?;
        self.launch(
            "moe_scatter",
            rb,
            &[Arg::P(rt.addr()), Arg::P(rank.addr()), Arg::P(plan.addr()), Arg::P(order.addr()), Arg::P(toks.addr()), Arg::U(r as u32), Arg::U(ne as u32)],
        )?;
        let ntiles = plan.addr() + (2 * ne * 4) as u64;
        let tiles = ntiles + 4;
        let a = self.gpu.alloc(r * inter * 2, true)?;
        let y = self.gpu.alloc(r * d * 2, true)?;
        let fp8 = pe.quant.0 == 0;
        let b = pe.block;
        let (kind, grp) = pe.cm_kind(pe.quant);
        let (dkind, dgrp) = pe.cm_kind(pe.down_quant);
        let cm_ok = |g: usize| g > 0 && g.is_multiple_of(32);
        if self.gpu.sh.coopmat && d.is_multiple_of(32) && inter.is_multiple_of(32) && cm_ok(grp) && cm_ok(dgrp) {
            let xe = self.row_scale(self.ptr(x)?, n, d)?;
            self.gemm_cm(true, a.addr(), self.ptr(x)?, xe.addr(), pe.gu_w.addr(), pe.gu_s.addr(), r, inter, d, kind, grp, b[0], 0, Some((tiles, toks.addr(), ne as u64, max_tiles)), ntiles)?;
            let ae = self.row_scale(a.addr(), r, inter)?;
            self.gemm_cm(false, y.addr(), a.addr(), ae.addr(), pe.down_w.addr(), pe.down_s.addr(), r, d, inter, dkind, dgrp, b[0], 0, Some((tiles, 0, order.addr(), max_tiles)), ntiles)?;
        } else {
        // gate + up + swiglu: 64 output columns per workgroup
        self.launch(
            "gemm_t64d",
            (inter.div_ceil(64) as u32, max_tiles as u32, 1),
            &[
                Arg::P(a.addr()),
                Arg::P(self.ptr(x)?),
                Arg::P(pe.gu_w.addr()),
                Arg::P(pe.gu_s.addr()),
                Arg::U(r as u32),
                Arg::U(inter as u32),
                Arg::U(d as u32),
                Arg::U(b[0] as u32),
                Arg::U(b[1] as u32),
                Arg::P(tiles),
                Arg::P(toks.addr()),
                Arg::U(ne as u32),
                Arg::U(fp8 as u32),
                Arg::U(pe.quant.0),
                Arg::U(pe.quant.1 as u32),
                Arg::P(ntiles),
            ],
        )?;
        self.gemm_n(y.addr(), a.addr(), pe.down_w.addr(), pe.down_s.addr(), r, d, inter, b, Some((tiles, 0, order.addr(), max_tiles)), pe.down_quant.0 == 0, pe.down_quant, ntiles)?;
        }
        let out = self.act(&[n, d])?;
        self.launch(
            "moe_combine_fixed",
            grid_for(n * d),
            &[Arg::P(self.ptr(&out)?), Arg::P(y.addr()), Arg::P(rt.addr() + (r * 4) as u64), Arg::U(n as u32), Arg::U(d as u32), Arg::U(top_k as u32)],
        )?;
        Ok(out)
    }

    /// Row exponents of a bf16 matrix for the matrix-unit kernels (see
    /// `row_scale` in kernels.comp), in a pooled buffer.
    fn row_scale(&self, x: u64, n: usize, k: usize) -> Result<VkBuf> {
        if !k.is_multiple_of(8) {
            return Err(Error::backend("row_scale: k must be a multiple of 8"));
        }
        let out = self.gpu.alloc(n.max(1) * 4, true)?;
        self.launch("row_scale", (n.div_ceil(8) as u32, 1, 1), &[Arg::P(x), Arg::U(n as u32), Arg::U(k as u32), Arg::P(out.addr()), Arg::P(0), Arg::U(0)])?;
        Ok(out)
    }

    /// The weight's exponents, worked out (and checked) on first use: per
    /// row if every row fits f16 with one scale, else per row and block of
    /// 128 columns if every block does, else None (gemm_t128).
    fn weight_exp(&self, t: &Tensor) -> Result<Option<WeightExp>> {
        let key = Arc::as_ptr(&t.buf) as *const () as usize;
        {
            let map = self.wexp.lock().map_err(|_| Error::backend("weight table lock poisoned"))?;
            if let Some((weak, v)) = map.get(&key)
                && weak.upgrade().is_some_and(|b| Arc::ptr_eq(&b, &t.buf))
            {
                return Ok(v.clone());
            }
        }
        let (m, k) = (t.rows(), t.cols());
        let flag = self.gpu.alloc(4, false)?;
        let check = |name: &str, units: usize| -> Result<Option<Arc<VkBuf>>> {
            let out = self.gpu.alloc(units.max(1) * 4, false)?;
            self.gpu.zero(&flag)?;
            self.launch(
                name,
                (units.div_ceil(8) as u32, 1, 1),
                &[Arg::P(self.ptr(t)?), Arg::U(m as u32), Arg::U(k as u32), Arg::P(out.addr()), Arg::P(flag.addr()), Arg::U(cm_weight_span(self.gpu.sh.f16_denorms))],
            )?;
            let f = self.gpu.read(&flag, 4)?;
            Ok((u32::from_le_bytes([f[0], f[1], f[2], f[3]]) == 0).then(|| Arc::new(out)))
        };
        let mut v = check("row_scale", m)?.map(WeightExp::Row);
        if v.is_none() && k.is_multiple_of(128) {
            v = check("block_scale", m * (k / 128))?.map(WeightExp::Block);
        }
        if v.is_none() && std::env::var("SQUATCHSERVE_VK_DEBUG").is_ok() {
            eprintln!("vulkan: weight {m}x{k} doesn't fit f16 with one scale per row or block; using gemm_t128");
        }
        let mut map = self.wexp.lock().map_err(|_| Error::backend("weight table lock poisoned"))?;
        map.retain(|_, (w, _)| w.strong_count() > 0);
        map.insert(key, (Arc::downgrade(&t.buf), v.clone()));
        Ok(v)
    }

    /// The matrix-unit product (`gemm_cm` / `gemm_cmd` in kernels.comp).
    /// kind: 0 bf16 (wexp needed), 1 FP8 blocks (group = block[1], b0 =
    /// block[0]), 8 / 4 integer (group = the scale group).
    #[allow(clippy::too_many_arguments)]
    fn gemm_cm(&self, dual: bool, y: u64, x: u64, xexp: u64, w: u64, s: u64, n: usize, m: usize, k: usize, kind: u32, group: usize, b0: usize, wexp: u64, grouped: Option<(u64, u64, u64, usize)>, ntiles: u64) -> Result<()> {
        // (kernel, tile rows, tile W rows)
        let (name, bn, bm) = match (dual, grouped.is_some(), kind) {
            (true, _, _) => ("gemm_cmd", 64, 256),
            (false, true, _) => ("gemm_cmg", 64, 256),
            (false, false, 0) => ("gemm_cm", 128, 128),
            _ => ("gemm_cmq", 128, 128),
        };
        if grouped.is_some() && kind == 0 {
            return Err(Error::backend("gemm_cm: grouped products need scale groups"));
        }
        let (tiles, xr, yr, ty) = grouped.unwrap_or((0, 0, 0, n.div_ceil(bn)));
        let gx = if dual { m.div_ceil(bm / 2) } else { m.div_ceil(bm) };
        if ty == 0 || gx == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(32) || (kind != 0 && (group == 0 || !group.is_multiple_of(32))) {
            return Err(Error::backend("gemm_cm: k and the scale group must be multiples of 32"));
        }
        if ty > 65535 {
            return Err(Error::backend("gemm: too many rows for one dispatch"));
        }
        self.launch(
            name,
            (gx as u32, ty as u32, 1),
            &[
                Arg::P(y),
                Arg::P(x),
                Arg::P(w),
                Arg::P(s),
                Arg::U(n as u32),
                Arg::U(m as u32),
                Arg::U(k as u32),
                Arg::U(kind),
                Arg::U(group as u32),
                Arg::P(tiles),
                Arg::P(xr),
                Arg::P(yr),
                Arg::P(xexp),
                Arg::P(wexp),
                Arg::P(ntiles),
                Arg::U(b0 as u32),
            ],
        )
    }

    /// `y = x · wᵀ`; with a non-empty `epi`, also the chain `epi` applied
    /// in place when the kernel can (returns whether it did; if not, the
    /// caller applies it).
    fn linear_into(&self, x: u64, n: usize, w: &LinearWeight, y: u64, epi: &[Unary]) -> Result<bool> {
        let (m, k) = (w.out_features(), w.in_features());
        let cm = self.gpu.sh.coopmat && n >= CM_MIN_ROWS && k.is_multiple_of(32);
        match w {
            LinearWeight::Nvfp4 { .. } => Err(Error::backend("NVFP4 weights are only supported by the CUDA backend")),
            LinearWeight::Affine { .. } => Err(Error::backend("MLX affine weights are only supported by the Metal and CPU backends")),
            LinearWeight::Gguf { w, ty, inp, .. } => {
                let stem = gguf_kernel(*ty).ok_or_else(|| Error::backend(format!("no Vulkan kernel for GGUF {} weights", ty.name())))?;
                let rb = gguf_row_bytes(*ty, *inp).ok_or_else(|| Error::backend("linear: GGUF rows of this size have no kernel"))?;
                if *inp != k || !k.is_multiple_of(8) {
                    return Err(Error::backend("linear: GGUF weight doesn't match the input"));
                }
                let tpr = gguf_threads_per_row(k);
                let r = 256 / tpr;
                let wp = self.ptr(w)?;
                if !wp.is_multiple_of(16) {
                    return Err(Error::backend("linear: GGUF weight not 16-byte aligned"));
                }
                // int8 activations (SQUATCHSERVE_VK_INT8): x as quant_x8 pieces
                let parts = int8_parts();
                let int8 = self.gpu.sh.int_dot && n > 0 && k.is_multiple_of(32) && if *ty == GgmlType::Q8_0 { parts.q80 } else { parts.kdense };
                let xq = if int8 { Some(self.quant_x(x, n, k)?) } else { None };
                let stem = if int8 { format!("{stem}x") } else { stem.to_string() };
                // up to 8 rows per dispatch; the prompt with Q8_0 weights:
                // two output rows a thread (ggq80_p8: each piece of x read
                // once for both; the same sums as _n8, so the same results;
                // bf16 x only, so not with int8 activations)
                let (e, fused) = Self::epi_or_none(epi);
                // (one dispatch for all rows: workgroup z does rows 8z .. 8z + 7;
                // past the grid's z limit or a 31-bit output index, 8 rows at a time)
                let z = n.div_ceil(GEMV_MAX_ROWS);
                let pairs = !int8 && n > GEMV_MAX_ROWS && *ty == GgmlType::Q8_0 && prompt_pairs() && z <= 65535 && n * m < i32::MAX as usize;
                if pairs {
                    let (gx, gy, _) = grid2(m.div_ceil(2 * r));
                    let mut args = vec![Arg::P(y), Arg::P(x), Arg::P(wp), Arg::U(n as u32), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(tpr as u32)];
                    args.extend(e);
                    self.gpu.dispatch_ordered(&format!("{stem}_p8"), (gx, gy, z as u32), &args, true)?;
                    return Ok(fused);
                }
                let mut t = 0;
                while t < n {
                    let c = (n - t).min(GEMV_MAX_ROWS);
                    let name = match c {
                        1 => "n1",
                        2 => "n2",
                        3 | 4 => "n4",
                        _ => "n8",
                    };
                    let xc = match &xq {
                        Some(q) => q.0 + (t * k / 32 * 40) as u64,
                        None => x + (t * k * 2) as u64,
                    };
                    let yc = y + (t * m * 2) as u64;
                    let mut args = vec![Arg::P(yc), Arg::P(xc), Arg::P(wp), Arg::U(c as u32), Arg::U(m as u32), Arg::U(k as u32), Arg::U(rb as u32), Arg::U(tpr as u32)];
                    args.extend(e);
                    if xq.as_ref().is_some_and(|q| q.2) {
                        // x's int8 form was just written: a barrier first,
                        // then (one dispatch, or the first of the prompt's
                        // chunks) recorded as a product reading x, so later
                        // products on x in the run may skip theirs
                        self.gpu.dispatch_ordered(&format!("{stem}_{name}"), grid2(m.div_ceil(r)), &args, t == 0)?;
                        if n <= GEMV_MAX_ROWS {
                            self.gemv_recorded(x, n);
                        }
                    } else if n <= GEMV_MAX_ROWS {
                        self.dispatch_gemv(&format!("{stem}_{name}"), grid2(m.div_ceil(r)), &args, x, n)?;
                    } else {
                        // chunks after the first touch other rows: no barrier
                        self.gpu.dispatch_ordered(&format!("{stem}_{name}"), grid2(m.div_ceil(r)), &args, t == 0)?;
                    }
                    t += c;
                }
                Ok(fused)
            }
            LinearWeight::Bf16(t) => {
                if cm && let Some(we) = self.weight_exp(t)? {
                    let xe = self.row_scale(x, n, k)?;
                    let (kind, group, wb) = match &we {
                        WeightExp::Row(b) => (0, 0, b),
                        WeightExp::Block(b) => (2, 128, b),
                    };
                    return self.gemm_cm(false, y, x, xe.addr(), self.ptr(t)?, 0, n, m, k, kind, group, 1, wb.addr(), None, 0).map(|_| false);
                }
                self.linear_bf16(x, n, k, self.ptr(t)?, m, y, epi)
            }
            LinearWeight::Fp8Block { w, scale, block } if cm && block[1].is_multiple_of(32) && block[0] > 0 => {
                let xe = self.row_scale(x, n, k)?;
                self.gemm_cm(false, y, x, xe.addr(), self.ptr(w)?, self.ptr(scale)?, n, m, k, 1, block[1], block[0], 0, None, 0).map(|_| false)
            }
            LinearWeight::Quant { w, scale, bits, group, cols } if cm && (*bits == 8 || *bits == 4) && *cols == k && group.is_multiple_of(32) && k.is_multiple_of(*group) => {
                let xe = self.row_scale(x, n, k)?;
                self.gemm_cm(false, y, x, xe.addr(), self.ptr(w)?, self.ptr(scale)?, n, m, k, *bits, *group, 1, 0, None, 0).map(|_| false)
            }
            LinearWeight::Fp8Block { w, scale, block } => {
                if n <= ROUTE_GEMV_MAX && k % 4 == 0 && block[1] % 4 == 0 {
                    // one "route" per row, all with expert 0 = this weight
                    let wp = self.stage(&self.ptr(w)?.to_le_bytes())?;
                    let sp = self.stage(&self.ptr(scale)?.to_le_bytes())?;
                    let rows: Vec<u32> = (0..n as u32).collect();
                    let rowb = self.stage(&bytes_u32(&rows))?;
                    let expb = self.stage(&bytes_u32(&vec![0u32; n]))?;
                    return self.fp8_gemv(y, x, k, rowb, expb, n, wp, sp, m, k, *block, true).map(|_| false);
                }
                self.gemm(y, x, self.ptr(w)?, self.ptr(scale)?, n, m, k, *block, None, true, (0, 0)).map(|_| false)
            }
            LinearWeight::Quant { w, scale, bits, group, cols } => {
                let per = if *bits == 8 { 16 } else { 32 };
                if *cols != k || !(*bits == 8 || *bits == 4) || !k.is_multiple_of(*group) || !group.is_multiple_of(per) {
                    return Err(Error::backend("linear: unsupported integer weight layout"));
                }
                if n <= GEMV_MAX_ROWS {
                    let name = match (bits, n) {
                        (8, 1) => "qgemv8_n1",
                        (8, 2) => "qgemv8_n2",
                        (8, 3 | 4) => "qgemv8_n4",
                        (8, _) => "qgemv8_n8",
                        (_, 1) => "qgemv4_n1",
                        (_, 2) => "qgemv4_n2",
                        (_, 3 | 4) => "qgemv4_n4",
                        _ => "qgemv4_n8",
                    };
                    let r = quant_rows_per_group(k / per);
                    let (e, fused) = Self::epi_or_none(epi);
                    let mut args = vec![Arg::P(y), Arg::P(x), Arg::P(self.ptr(w)?), Arg::P(self.ptr(scale)?), Arg::U(n as u32), Arg::U(m as u32), Arg::U(k as u32), Arg::U(*group as u32), Arg::U(r as u32)];
                    args.extend(e);
                    self.dispatch_gemv(name, grid2(m.div_ceil(r)), &args, x, n)?;
                    return Ok(fused);
                }
                self.gemm(y, x, self.ptr(w)?, self.ptr(scale)?, n, m, k, [1, 1], None, false, (*bits, *group)).map(|_| false)
            }
        }
    }
}

impl Backend for VulkanBackend {
    /// Opens or closes a run of matrix-vector products whose barriers may
    /// be skipped (see `gemv_skip`). Closing always forgets the run.
    fn independent_linears(&self, on: bool) {
        let mut g = self.indep.lock().unwrap_or_else(|e| e.into_inner());
        *g = on.then(|| Indep { thread: std::thread::current().id(), gives: self.gpu.pool_gives(), last: None, xq: Vec::new() });
    }

    /// GPU time inside kernels since the last call (and since the last
    /// `take_profile`), only while dispatches are timed
    /// (SQUATCHSERVE_VK_PROFILE=1): for the per-part breakdown. Clears the
    /// kernel table.
    fn take_gpu_time(&self) -> Option<f64> {
        if !self.gpu.profiling() {
            return None;
        }
        Some(self.gpu.take_profile().iter().map(|p| p.2).sum::<f64>() / 1e3)
    }

    /// 1-8 rows give each row exactly what it gets alone (8 since
    /// 2026-12-15, for DFlash2 blocks of 6 and 8; before that 4).
    /// 5-8 rows, checked on the Halo on 2026-12-15: the linears use the
    /// 8-row kernels (`gemv_n8`, `qgemv8_n8`/`qgemv4_n8`), the experts one
    /// route per row (8 rows x top_k 8 = ROUTE_GEMV_MAX), and
    /// `small_batches_are_batch_invariant` is bit for bit for 2-8 rows;
    /// DFlash2 greedy text at blocks 3, 4, 6 and 8 is token-identical to
    /// plain (dflash2_drafting_matches_plain_greedy). MTP is still checked
    /// for 1-3 drafts only (its defaults draft 1); asking for 4-7 MTP drafts
    /// now runs them (before, they were capped at 3).
    ///
    /// The 8-row promise assumes top_k <= 8 (8 rows x 8 routes =
    /// ROUTE_GEMV_MAX; more routes take the grouped prompt path, which is
    /// not row-invariant) and k % 8 == 0 for bf16 weights (else the tiled
    /// GEMM). Qwen4-35B-A3B has top_k 8 (checked bit for bit with FP8
    /// experts by `batch_invariance_moe` in small_batches_are_batch_invariant;
    /// q8/q4 experts at 64 routes by the DFlash2 text test only); a model
    /// with more experts per token needs this lowered to 64 / top_k.
    ///
    /// Earlier, 1-4 rows: Checked on the
    /// Halo (merge-dec6, 2026-12-06): greedy text with 1, 2 and 3 MTP
    /// drafts was token-identical to plain decoding with bf16 and q4
    /// weights (server bench `--mtp 1,2,3`; `mtp_drafting_matches_plain_greedy`
    /// on bf16), the rollback test was exact for 1-3 drafts, and the sampled
    /// drafting test passed for 1-3 drafts. For 3-4 rows the linears use the
    /// 4-row kernels (`gemv_n4` for bf16, `qgemv8_n4`/`qgemv4_n4` for q8/q4),
    /// fp8 and the experts one route per row (checked bit for bit by
    /// `small_batches_are_batch_invariant`); q8 and fp8 match by reading
    /// the kernels, not by a run (then: top_k * 4 <= ROUTE_GEMV_MAX).
    fn invariant_rows(&self) -> usize {
        8
    }

    fn name(&self) -> &'static str {
        "vulkan"
    }
    /// NVFP4 experts: FP8 or int4 experts only.
    fn supports_nvfp4_experts(&self) -> bool {
        false
    }

    fn info(&self) -> BackendInfo {
        BackendInfo { name: "vulkan".into(), device: self.gpu.sh.name.clone(), memory_total: Some(self.gpu.sh.heap_size), memory_free: None }
    }

    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let (dtype, bytes): (DType, Vec<u8>) = match data {
            HostData::Bf16(v) => (DType::BF16, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            HostData::F32(v) => (DType::F32, bytes_f32(v)),
            HostData::U8(v) => (DType::U8, v.to_vec()),
        };
        if bytes.len() != numel * dsize(dtype) {
            return Err(Error::backend("upload: data doesn't match the shape"));
        }
        let b = self.gpu.alloc(bytes.len(), true)?;
        self.gpu.write(&b, &bytes)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        let v = &w.view;
        let bytes: std::borrow::Cow<[u8]> = match (v.dtype, dtype) {
            (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3, DType::U8) | (StDtype::U8, DType::U8) => std::borrow::Cow::Borrowed(v.bytes()),
            (StDtype::BF16, DType::F32) => std::borrow::Cow::Owned(bytes_f32(&v.to_f32()?)),
            (from, to) => return Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        };
        // weights live for the model's lifetime: not pooled
        let b = self.gpu.alloc(bytes.len(), false)?;
        self.gpu.write(&b, &bytes)?;
        Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(b)))
    }

    /// Uninitialized (the trait's contract, as on CUDA): every caller writes
    /// all of it before reading. Pooled like `zeros`' small buffers.
    fn empty(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let bytes = numel * dsize(dtype);
        let b = self.gpu.alloc(bytes, bytes < (64 << 20))?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        // Big buffers (caches) get their own place; small ones (the per-step
        // undo snapshots of MTP) come from the pool, so drafting doesn't
        // churn through fresh memory every step.
        let bytes = numel * dsize(dtype);
        let b = self.gpu.alloc(bytes, bytes < (64 << 20))?;
        self.gpu.zero(&b)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let n = t.numel();
        let raw = self.gpu.read(self.buf(t)?, n * dsize(t.dtype))?;
        Ok(match t.dtype {
            DType::BF16 => raw.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F32 => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::U8 => raw.iter().map(|&b| b as f32).collect(),
        })
    }

    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        if dst.cols() != src.cols() || dst.dtype != src.dtype || dst_row + n > dst.rows() || src_row + n > src.rows() {
            return Err(Error::backend("copy_rows: rows out of range or shapes differ"));
        }
        let rb = (dst.cols() * dsize(dst.dtype)) as u64;
        let (d, s) = (self.buf(dst)?, self.buf(src)?);
        self.gpu.copy((s.chunk.buf, s.off + src_row as u64 * rb), (d.chunk.buf, d.off + dst_row as u64 * rb), n as u64 * rb)
    }

    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        refuse_unsupported_nvfp4(self, &experts)?;
        let mut cols: [Vec<u64>; 6] = Default::default();
        let mut meta: Option<(usize, usize, [usize; 2])> = None;
        // gate and up: both FP8 or both int4 with the same group, in every
        // expert; down likewise (it may differ from gate and up)
        let mut kind: [Option<(u32, usize)>; 2] = [None, None];
        let mut fp8_block: Option<[usize; 2]> = None;
        let mut packable = true;
        let mut gguf: [Option<GgmlType>; 3] = [None, None, None];
        let mut gguf_seen = false;
        for e in &experts {
            for (i, lw) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                let (k, wt, sc) = match lw {
                    LinearWeight::Fp8Block { w, scale, block } => {
                        if i == 0 && meta.is_none() {
                            meta = Some((w.shape[0], w.shape[1], *block));
                        }
                        if *fp8_block.get_or_insert(*block) != *block {
                            packable = false;
                        }
                        ((0, 0), w, scale)
                    }
                    LinearWeight::Quant { w, scale, bits: 4, group, cols: c } if group % 32 == 0 && c % 32 == 0 => {
                        if i == 0 && meta.is_none() {
                            meta = Some((w.shape[0], *c, [1, 1]));
                        }
                        ((4, *group), w, scale)
                    }
                    LinearWeight::Gguf { w, ty, out, inp } if gguf_kernel(*ty).is_some() => {
                        if i == 0 && meta.is_none() {
                            meta = Some((*out, *inp, [1, 1]));
                        }
                        gguf_seen = true;
                        // the kernels read Q4_K/Q5_K/IQ4_XS rows in 16- and 8-byte pieces
                        if *gguf[i].get_or_insert(*ty) != *ty || !self.ptr(w)?.is_multiple_of(16) {
                            packable = false;
                        }
                        // the weight pointer stands in for the scale table
                        ((0, 0), w, w)
                    }
                    _ => {
                        packable = false;
                        continue;
                    }
                };
                if *kind[(i == 2) as usize].get_or_insert(k) != k {
                    packable = false;
                }
                cols[2 * i].push(self.ptr(wt)?);
                cols[2 * i + 1].push(self.ptr(sc)?);
            }
        }
        let quant = kind[0].unwrap_or((0, 0));
        let down_quant = kind[1].unwrap_or((0, 0));
        let meta = meta.map(|(i, h, b)| (i, h, fp8_block.unwrap_or(b)));
        // all GGUF or none (and a GGUF set has all three types)
        let all_gguf = gguf.iter().all(Option::is_some);
        if gguf_seen && (!all_gguf || experts.iter().any(|e| [&e.gate, &e.up, &e.down].iter().any(|w| !matches!(w, LinearWeight::Gguf { .. })))) {
            packable = false;
        }
        if all_gguf && packable {
            let (i, h, _) = meta.expect("seen");
            if gguf_row_bytes(gguf[0].unwrap(), h).is_none() || gguf_row_bytes(gguf[1].unwrap(), h).is_none() || gguf_row_bytes(gguf[2].unwrap(), i).is_none() {
                packable = false;
            }
        }
        let packed = match (packable, meta) {
            (true, Some((inter, hidden, block))) if hidden % 32 == 0 && inter % 32 == 0 && (all_gguf || (quant.0 != 0 && down_quant.0 != 0) || block[1] % 4 == 0) => {
                let up = |v: &Vec<u64>| -> Result<VkBuf> {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let b = self.gpu.alloc(bytes.len(), false)?;
                    self.gpu.write(&b, &bytes)?;
                    Ok(b)
                };
                Some(Arc::new(PackedExperts {
                    gate_w: up(&cols[0])?,
                    gate_s: up(&cols[1])?,
                    up_w: up(&cols[2])?,
                    up_s: up(&cols[3])?,
                    down_w: up(&cols[4])?,
                    down_s: up(&cols[5])?,
                    gu_w: up(&cols[0].iter().chain(&cols[2]).copied().collect())?,
                    gu_s: up(&cols[1].iter().chain(&cols[3]).copied().collect())?,
                    inter,
                    hidden,
                    block,
                    quant,
                    down_quant,
                    gguf,
                }) as Arc<dyn std::any::Any + Send + Sync>)
            }
            _ => None,
        };
        Ok(ExpertSet { experts: Arc::new(experts), packed })
    }

    fn synchronize(&self) -> Result<()> {
        self.gpu.finish()
    }

    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let (v, d) = shape2(table);
        if ids.iter().any(|&i| i as usize >= v) {
            return Err(Error::invalid("token id outside the embedding table"));
        }
        let idb = self.stage(&bytes_u32(ids))?;
        let out = self.act(&[ids.len(), d])?;
        self.launch("embedding", (ids.len() as u32, 1, 1), &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(table)?), Arg::P(idb), Arg::U(ids.len() as u32), Arg::U(d as u32)])?;
        Ok(out)
    }

    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let out = self.act(&[n, w.out_features()])?;
        self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?, &[])?;
        Ok(out)
    }

    /// The chain runs in the matrix-vector kernels' store when they are
    /// used (decoding shapes): one dispatch instead of two, the same bits
    /// (see `epi_chain`). Otherwise a separate `unary_chain`.
    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let out = self.act(&[n, w.out_features()])?;
        if self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?, ops)? || ops.is_empty() {
            return Ok(out);
        }
        self.unary_chain(&out, ops)
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 {
            return Err(Error::backend("rms_norm: columns not a multiple of the group"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "rms_norm",
            ((n * (c / group)) as u32, 1, 1),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::U(c as u32), Arg::U(group as u32), Arg::U(w.numel() as u32), Arg::F(eps), Arg::U(unit_offset as u32)],
        )?;
        Ok(out)
    }

    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        check_same_shape(x, z, "gated_rms_norm")?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 {
            return Err(Error::backend("gated_rms_norm: columns not a multiple of the group"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "gated_rms_norm",
            ((n * (c / group)) as u32, 1, 1),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(z)?), Arg::P(self.ptr(w)?), Arg::U(c as u32), Arg::U(group as u32), Arg::U(w.numel() as u32), Arg::F(eps)],
        )?;
        Ok(out)
    }

    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        self.unary_chain(x, &[op])
    }

    fn unary_chain(&self, x: &Tensor, ops: &[Unary]) -> Result<Tensor> {
        if ops.len() > 3 {
            // the kernel takes 3 ops; a chain rounds between ops exactly as
            // separate calls do, so longer ones run in pieces
            let first = self.unary_chain(x, &ops[..3])?;
            return self.unary_chain(&first, &ops[3..]);
        }
        if ops.is_empty() {
            return Err(Error::backend("unary_chain: at least 1 op"));
        }
        let n = x.numel();
        let out = self.act(&x.shape)?;
        let mut args = vec![Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::U(n as u32), Arg::U(ops.len() as _)];
        for i in 0..3 {
            let (code, c) = match ops.get(i) {
                Some(Unary::Silu) | None => (0, 0.0),
                Some(Unary::Sigmoid) => (1, 0.0),
                Some(Unary::Scale(c)) => (2, *c),
            };
            args.push(Arg::U(code));
            args.push(Arg::F(c));
        }
        self.launch("unary", grid_for(n), &args)?;
        Ok(out)
    }

    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        let (n, c) = shape2(a);
        match bc {
            Broadcast::Same => check_same_shape(a, b, "binary")?,
            Broadcast::RowScalar => {
                if b.numel() != n {
                    return Err(Error::backend("binary: row-scalar operand has the wrong length"));
                }
            }
        }
        let out = self.act(&a.shape)?;
        let total = n * c;
        self.launch(
            "binary",
            grid_for(total),
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(a)?),
                Arg::P(self.ptr(b)?),
                Arg::U(total as u32),
                Arg::U(c as u32),
                Arg::U(if op == Binary::Add { 0 } else { 1 }),
                Arg::U(if bc == Broadcast::Same { 0 } else { 1 }),
            ],
        )?;
        Ok(out)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        check_same_shape(gate, up, "swiglu")?;
        let n = gate.numel();
        let out = self.act(&gate.shape)?;
        self.launch("swiglu", grid_for(n), &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(gate)?), Arg::P(self.ptr(up)?), Arg::U(n as u32)])?;
        Ok(out)
    }

    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if groups == 0 || (groups - 1) * stride + offset + len > c {
            return Err(Error::backend("strided_cols: out of range"));
        }
        let out = self.act(&[n, groups * len])?;
        self.launch(
            "strided_cols",
            grid_for(n * groups * len),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::U(n as u32), Arg::U(c as u32), Arg::U(groups as u32), Arg::U(stride as u32), Arg::U(offset as u32), Arg::U(len as u32)],
        )?;
        Ok(out)
    }

    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let out = self.act(&[n, d * times])?;
        self.launch("tile_cols", grid_for(n * d * times), &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::U(n as u32), Arg::U(d as u32), Arg::U(times as u32)])?;
        Ok(out)
    }

    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        check_same_shape(x, w, "hc_mix")?;
        let (n, c) = shape2(x);
        if streams == 0 || c % streams != 0 {
            return Err(Error::backend("hc_mix: columns not a multiple of the streams"));
        }
        let d = c / streams;
        let out = self.act(&[n, d])?;
        self.launch("hc_mix", grid_for(n * d), &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::U(n as u32), Arg::U(streams as u32), Arg::U(d as u32)])?;
        Ok(out)
    }

    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        let (n, c) = shape2(hyper);
        let (d, s) = (h.cols(), iw.cols());
        if s * d != c || h.rows() != n || iw.rows() != n {
            return Err(Error::backend("hc_inject: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "hc_inject",
            grid_for(n * c),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(hyper)?), Arg::P(self.ptr(h)?), Arg::P(self.ptr(iw)?), Arg::U(n as u32), Arg::U(s as u32), Arg::U(d as u32)],
        )?;
        Ok(out)
    }

    /// `hc_inject` and the first step of `hc_read` (its rms_norm) in one
    /// kernel (`hc_inject_norm`), then the rest of `hc_read`.
    fn hc_inject_read(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor, p: &squatchserve_core::fused::HcParams) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let (n, c) = shape2(hyper);
        let (d, s) = (h.cols(), iw.cols());
        let fits = s > 0 && d > 0 && s * d == c && h.rows() == n && iw.rows() == n && s == p.streams && d == p.dim && n > 0 && p.norm.numel() > 0
            && [hyper, h, iw, p.norm].iter().all(|t| t.dtype == DType::BF16);
        if !fuse_on() || !fits {
            return squatchserve_core::fused::hc_inject_read(self, hyper, h, iw, p);
        }
        let hs = self.act(&[n, c])?;
        let normed = self.act(&[n, c])?;
        self.launch(
            "hc_inject_norm",
            ((n * s) as u32, 1, 1),
            &[
                Arg::P(self.ptr(&hs)?),
                Arg::P(self.ptr(&normed)?),
                Arg::P(self.ptr(hyper)?),
                Arg::P(self.ptr(h)?),
                Arg::P(self.ptr(iw)?),
                Arg::P(self.ptr(p.norm)?),
                Arg::U(n as u32),
                Arg::U(s as u32),
                Arg::U(d as u32),
                Arg::U(p.norm.numel() as u32),
                Arg::F(p.eps),
            ],
        )?;
        let (x, iw) = squatchserve_core::fused::hc_read_normed(self, &normed, p)?;
        Ok((hs, x, iw))
    }

    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> {
        let (n, c) = shape2(x);
        let (wc, k) = shape2(w);
        if k == 0 {
            return Err(Error::backend("conv1d: empty kernel"));
        }
        let hist = (k - 1) * dilation;
        if wc != c || state.cols() != c || state.rows() != hist {
            return Err(Error::backend("conv1d: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "conv1d_causal",
            grid_for(n * c),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::P(self.ptr(state)?), Arg::U(n as u32), Arg::U(c as u32), Arg::U(k as u32), Arg::U(dilation as u32), Arg::U(silu as u32)],
        )?;
        if hist > 0 {
            let next = self.gpu.alloc(hist * c * 2, true)?;
            self.launch(
                "conv_state_next",
                grid_for(hist * c),
                &[Arg::P(next.addr()), Arg::P(self.ptr(x)?), Arg::P(self.ptr(state)?), Arg::U(n as u32), Arg::U(c as u32), Arg::U(hist as u32)],
            )?;
            let sb = self.buf(state)?;
            self.gpu.copy((next.chunk.buf, next.off), (sb.chunk.buf, sb.off), (hist * c * 2) as u64)?;
        }
        Ok(out)
    }

    /// `fused::deltanet` with fewer launches for short steps (up to
    /// GEMV_MAX_ROWS tokens): the convolution, its state update and the
    /// gates in one kernel (`dn_prep`), the delta rule and the gated norm in
    /// another (`delta_rule_norm_128`). The same arithmetic as the separate
    /// kernels.
    fn deltanet(&self, x: &Tensor, p: &squatchserve_core::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor) -> Result<Tensor> {
        let n = x.rows();
        let (wc, k) = shape2(p.conv);
        let hist = k.saturating_sub(1);
        // dn_prep holds up to 8 history rows per channel; other shapes, and
        // anything unusual, take the separate kernels
        let fits = k >= 1 && hist <= 8 && p.conv.dtype == DType::BF16 && conv_state.dtype == DType::BF16 && conv_state.rows() == hist && conv_state.cols() == wc
            && p.hv > 0 && p.a_log.numel() == p.hv && p.dt_bias.numel() == p.hv;
        if !fuse_on() || n == 0 || n > GEMV_MAX_ROWS || !fits {
            return squatchserve_core::fused::deltanet(self, x, p, conv_state, rec_state);
        }
        let (qkv, z, b, a) = self.indep(|| Ok((self.linear(x, p.in_qkv)?, self.linear(x, p.in_z)?, self.linear(x, p.in_b)?, self.linear(x, p.in_a)?)))?;
        // the checks of conv1d_causal, deltanet_gates, delta_rule and gated_rms_norm
        let (qn, c) = shape2(&qkv);
        if qn != n || wc != c {
            return Err(Error::backend("deltanet: convolution shapes don't fit"));
        }
        check_same_shape(&a, &b, "deltanet_gates")?;
        let (an, h) = shape2(&a);
        let (hk, hv, dk, dv) = (p.hk, p.hv, p.dk, p.dv);
        if dk != 128 || dv > 128 || dv == 0 {
            return Err(Error::backend(format!("the Vulkan delta-rule kernel supports key head size 128 and value heads up to 128 (got {dk}, {dv})")));
        }
        if an != n || h != hv || hk == 0 || hv == 0 || !hv.is_multiple_of(hk) || c != 2 * hk * dk + hv * dv || rec_state.numel() != hv * dk * dv || rec_state.dtype != DType::F32 {
            return Err(Error::backend("deltanet: shapes don't fit"));
        }
        if z.rows() != n || z.cols() != hv * dv || p.norm.numel() == 0 {
            return Err(Error::backend("deltanet: gate shapes don't fit"));
        }
        let conv = self.act(&[n, c])?;
        let g = self.new_tensor(DType::F32, &[n, h], true)?;
        let beta = self.act(&[n, h])?;
        self.launch(
            "dn_prep",
            grid_for(c + n * h),
            &[
                Arg::P(self.ptr(&conv)?),
                Arg::P(self.ptr(&qkv)?),
                Arg::P(self.ptr(p.conv)?),
                Arg::P(self.ptr(conv_state)?),
                Arg::U(n as u32),
                Arg::U(c as u32),
                Arg::U(k as u32),
                Arg::P(self.ptr(&g)?),
                Arg::P(self.ptr(&beta)?),
                Arg::P(self.ptr(&a)?),
                Arg::P(self.ptr(&b)?),
                Arg::P(self.ptr(p.a_log)?),
                Arg::P(self.ptr(p.dt_bias)?),
                Arg::U(h as u32),
            ],
        )?;
        let o = self.act(&[n, hv * dv])?;
        self.launch(
            "delta_rule_norm_128",
            (hv as u32, 1, 1),
            &[
                Arg::U(0),
                Arg::P(self.ptr(&conv)?),
                Arg::P(self.ptr(&g)?),
                Arg::P(self.ptr(&beta)?),
                Arg::P(self.ptr(rec_state)?),
                Arg::U(n as u32),
                Arg::U(hk as u32),
                Arg::U(hv as u32),
                Arg::U(dv as u32),
                Arg::U(0),
                Arg::P(self.ptr(&o)?),
                Arg::P(self.ptr(&z)?),
                Arg::P(self.ptr(p.norm)?),
                Arg::U(p.norm.numel() as u32),
                Arg::F(p.eps),
            ],
        )?;
        self.linear(&o, p.out)
    }

    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        check_same_shape(a, b, "deltanet_gates")?;
        let (n, h) = shape2(a);
        let g = self.new_tensor(DType::F32, &[n, h], true)?;
        let beta = self.act(&[n, h])?;
        self.launch(
            "deltanet_gates",
            grid_for(n * h),
            &[Arg::P(self.ptr(&g)?), Arg::P(self.ptr(&beta)?), Arg::P(self.ptr(a)?), Arg::P(self.ptr(b)?), Arg::P(self.ptr(a_log)?), Arg::P(self.ptr(dt_bias)?), Arg::U(n as u32), Arg::U(h as u32)],
        )?;
        Ok((g, beta))
    }

    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        self.delta_rule_ck(qkv, g, beta, state, hk, hv, dk, dv, None)
    }

    /// A DeltaNet verify step that records each token's states in the same
    /// pass (the delta-rule kernel writes them; the conv states are copies
    /// of the old state and the inputs), so a rollback is two copies a
    /// layer instead of a replay. The same ops as `fused::deltanet`.
    fn deltanet_ckpt(&self, x: &Tensor, p: &squatchserve_core::fused::DeltaNetParams, conv_state: &Tensor, rec_state: &Tensor, conv_ck: &Tensor, rec_ck: &Tensor) -> Result<Tensor> {
        let n = x.rows();
        let (hist, c) = (conv_state.rows(), conv_state.cols());
        if n == 0 || rec_ck.rows() + 1 != n || rec_ck.numel() != (n - 1) * rec_state.numel() || conv_ck.rows() != (n - 1) * hist || conv_ck.cols() != c || rec_ck.dtype != DType::F32 || conv_ck.dtype != conv_state.dtype {
            return Err(Error::backend("deltanet_ckpt: checkpoint shapes don't fit"));
        }
        if conv_state.dtype != DType::BF16 || rec_state.dtype != DType::F32 || p.dk != 128 || p.dv == 0 || p.dv > 128 {
            // the Vulkan conv and delta-rule kernels have no other shapes (the generic
            // one-token-at-a-time version would run the same kernels)
            return Err(Error::backend("deltanet_ckpt: the Vulkan kernels need a bf16 conv state, an f32 state and key heads of 128"));
        }
        // the four projections as `fused::deltanet` issues them (ordering
        // between them relaxed; switched back however they end)
        struct Close<'a>(&'a VulkanBackend);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.independent_linears(false);
            }
        }
        self.independent_linears(true);
        let close = Close(self);
        let proj = (|| -> Result<(Tensor, Tensor, Tensor, Tensor)> { Ok((self.linear(x, p.in_qkv)?, self.linear(x, p.in_z)?, self.linear(x, p.in_b)?, self.linear(x, p.in_a)?)) })();
        drop(close);
        let (qkv_in, z, b, a) = proj?;
        let (g, beta) = self.deltanet_gates(&a, &b, p.a_log, p.dt_bias)?;
        if qkv_in.cols() != c {
            return Err(Error::backend("deltanet_ckpt: conv state doesn't match the projection"));
        }
        // the conv state after token t (t < n-1), from the state before the step
        if hist > 0 {
            let ccp = self.ptr(conv_ck)?;
            for t in 0..n - 1 {
                self.launch(
                    "conv_state_next",
                    grid_for(hist * c),
                    &[Arg::P(ccp + (t * hist * c * 2) as u64), Arg::P(self.ptr(&qkv_in)?), Arg::P(self.ptr(conv_state)?), Arg::U((t + 1) as u32), Arg::U(c as u32), Arg::U(hist as u32)],
                )?;
            }
        }
        let qkv = self.conv1d_causal(&qkv_in, p.conv, conv_state, 1, true)?;
        let o = self.delta_rule_ck(&qkv, &g, &beta, rec_state, p.hk, p.hv, p.dk, p.dv, Some(rec_ck))?;
        let o = self.gated_rms_norm(&o, &z, p.norm, p.dv, p.eps)?;
        self.linear(&o, p.out)
    }

    fn native_deltanet_ckpt(&self) -> bool {
        native_ckpt()
    }

    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if positions.len() != n || head_dim == 0 || c % head_dim != 0 || rot_dim > head_dim || inv_freq.len() * 2 != rot_dim {
            return Err(Error::backend("rope: shapes don't fit"));
        }
        // cos/sin on the host, exactly as the contract says (float32 angle,
        // cos/sin accurate to float32, rounded to bf16): shader cos/sin are
        // not accurate enough for large angles.
        let half = rot_dim / 2;
        let mut cs = Vec::with_capacity(n * half * 2);
        for &p in positions {
            for &f in inv_freq {
                let a = (p as f32 * f) as f64;
                cs.push(squatchserve_core::numerics::round_bf16(a.cos() as f32));
                cs.push(squatchserve_core::numerics::round_bf16(a.sin() as f32));
            }
        }
        let csb = self.stage(&bytes_f32(&cs))?;
        let out = self.act(&[n, c])?;
        self.launch(
            "rope",
            grid_for(n * c),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(csb), Arg::U(n as u32), Arg::U((c / head_dim) as u32), Arg::U(head_dim as u32), Arg::U(rot_dim as u32)],
        )?;
        Ok(out)
    }

    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if group == 0 || n % group != 0 {
            return Err(Error::backend("mean_rows: rows not a multiple of the group"));
        }
        let out = self.act(&[n / group, c])?;
        self.launch("mean_rows", grid_for(n / group * c), &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::U((n / group) as u32), Arg::U(c as u32), Arg::U(group as u32)])?;
        Ok(out)
    }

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
    ) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || queries.len() != n || !head_dim.is_multiple_of(32) || head_dim > 512 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::backend("attention: shapes don't fit (head size must be a multiple of 32, at most 512)"));
        }
        if k_cache.cols() != kv_heads * head_dim || v_cache.cols() != kv_heads * head_dim {
            return Err(Error::backend("attention: cache width doesn't fit"));
        }
        if head_dim == 256 && n > 16 && queries.iter().all(|qr| qr.pos < k_cache.rows() && qr.pos < v_cache.rows()) {
            return self.flash_attention(q, k_cache, v_cache, queries, heads, kv_heads, group_size, scale);
        }
        let mut keys: Vec<u32> = Vec::new();
        let mut off: Vec<u32> = vec![0];
        for qr in queries {
            let ks = selected_keys(qr, group_size);
            if ks.iter().any(|&p| p >= k_cache.rows() || p >= v_cache.rows()) {
                return Err(Error::backend("attention: key outside the cache"));
            }
            keys.extend(ks.iter().map(|&p| p as u32));
            off.push(keys.len() as u32);
        }
        let kb = self.stage(&bytes_u32(&keys))?;
        let ob = self.stage(&bytes_u32(&off))?;
        self.attention_lists(q, k_cache, v_cache, n, kb, ob, heads, kv_heads, head_dim, scale)
    }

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
        // Decoding and checking drafts past the indexer's budget: each
        // query's groups are chosen on the GPU (index_select), so the scores
        // never go back to the host (one full wait per attention layer
        // before). The key lists are exactly the host's (select_groups +
        // selected_keys) and the same split kernel reads them, so the result
        // is bit for bit the host path's. Prompts (more than 16 queries of
        // 256-wide heads: the flash kernel) keep the host's choice.
        // The trait's attention_indexed then gates with unary(Sigmoid) and
        // binary(Mul), as fused::attention_gated does; if this backend ever
        // overrides attention_gated, it must give the same bits as that pair.
        let n = positions.len();
        if !gpu_topk() || n == 0 || group_size == 0 || budget == 0 || (head_dim == 256 && n > 16) || scores.dtype != DType::F32 {
            return Ok(None);
        }
        let (qn, qc) = shape2(q);
        if qn != n || qc != heads * head_dim || !head_dim.is_multiple_of(32) || head_dim > 512 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::backend("attention: shapes don't fit (head size must be a multiple of 32, at most 512)"));
        }
        if k_cache.cols() != kv_heads * head_dim || v_cache.cols() != kv_heads * head_dim {
            return Err(Error::backend("attention: cache width doesn't fit"));
        }
        let (keys, ob, _) = self.group_keys(positions, scores, budget, group_size, k_cache.rows().min(v_cache.rows()))?;
        let out = self.attention_lists(q, k_cache, v_cache, n, keys.addr(), ob, heads, kv_heads, head_dim, scale)?;
        drop(keys); // back to the pool: later users are ordered after the dispatches above
        Ok(Some(out))
    }

    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || keys.cols() != head_dim || num_groups > keys.rows() {
            return Err(Error::backend("index_scores: shapes don't fit"));
        }
        let out = self.new_tensor(DType::F32, &[n, num_groups], true)?;
        let warps = n * num_groups;
        if warps > 0 {
            self.launch(
                "index_scores",
                (warps.div_ceil(8) as u32, 1, 1),
                &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(q)?), Arg::P(self.ptr(keys)?), Arg::U(n as u32), Arg::U(num_groups as u32), Arg::U(heads as u32), Arg::U(head_dim as u32)],
            )?;
        }
        Ok(out)
    }

    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let pe = experts
            .packed
            .as_ref()
            .and_then(|p| p.downcast_ref::<PackedExperts>())
            .ok_or_else(|| Error::backend("the Vulkan backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)"))?;
        if pe.hidden != d {
            return Err(Error::backend("moe: hidden size doesn't match the experts"));
        }
        let ne = experts.experts.len();
        if routes.iter().any(|r| r.token as usize >= n || r.expert as usize >= ne) {
            return Err(Error::backend("moe: route out of range"));
        }
        let r = routes.len();
        let inter = pe.inter;
        let out = self.act(&[n, d])?;
        if r == 0 {
            self.gpu.zero(self.buf(&out)?)?;
            return Ok(out);
        }
        // per-token route lists in slot order
        let mut per_tok: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        for (i, rt) in routes.iter().enumerate() {
            per_tok[rt.token as usize].push((rt.slot, i as u32));
        }
        let mut tok_off = vec![0u32];
        let mut tok_routes = Vec::with_capacity(r);
        for t in per_tok.iter_mut() {
            t.sort_unstable();
            tok_routes.extend(t.iter().map(|&(_, i)| i));
            tok_off.push(tok_routes.len() as u32);
        }
        let weights: Vec<f32> = routes.iter().map(|rt| rt.weight).collect();
        let y = self.gpu.alloc(r * d * 2, true)?;
        let b = pe.block;
        let g = self.gpu.alloc(r * inter * 2, true)?;
        let u = self.gpu.alloc(r * inter * 2, true)?;
        let a = self.gpu.alloc(r * inter * 2, true)?;
        // (grouped: at most 65535 groups, and a 31-bit output index)
        if r > ROUTE_GEMV_MAX && r <= 65535 && r * inter.max(d) < i32::MAX as usize && prompt_experts() && pe.gguf.iter().all(|t| t.is_some()) && !self.experts_int8(pe) {
            // Prompt reading with GGUF experts: the routes grouped by expert
            // (up to ROUTES_PER_GROUP a workgroup), each weight block read
            // once for its group; each route's sum as one product per route.
            // (bf16 x only: with int8 experts, SQUATCHSERVE_VK_INT8, the
            // per-route int8 products below, as on every other path.)
            let rows: Vec<u32> = routes.iter().map(|rt| rt.token).collect();
            let exps: Vec<u32> = routes.iter().map(|rt| rt.expert).collect();
            let mut order: Vec<u32> = (0..r as u32).collect();
            order.sort_by_key(|&i| (routes[i as usize].expert, i));
            let mut plan: Vec<u32> = Vec::new();
            let mut s = 0usize;
            while s < r {
                let e = routes[order[s] as usize].expert;
                let mut end = s;
                while end < r && routes[order[end] as usize].expert == e && end - s < ROUTES_PER_GROUP {
                    end += 1;
                }
                plan.push((end - s) as u32);
                for i in 0..ROUTES_PER_GROUP {
                    plan.push(order[(s + i).min(end - 1)]);
                }
                s = end;
            }
            let groups = plan.len() / (ROUTES_PER_GROUP + 1);
            let rowb = self.stage(&bytes_u32(&rows))?;
            let expb = self.stage(&bytes_u32(&exps))?;
            let planb = self.stage(&bytes_u32(&plan))?;
            let ident: Vec<u32> = (0..r as u32).collect();
            let identb = self.stage(&bytes_u32(&ident))?;
            self.expert_gemv_grouped(pe, 0, g.addr(), self.ptr(x)?, d, rowb, expb, planb, groups, true)?;
            self.expert_gemv_grouped(pe, 1, u.addr(), self.ptr(x)?, d, rowb, expb, planb, groups, false)?;
            self.launch("swiglu", grid_for(r * inter), &[Arg::P(a.addr()), Arg::P(g.addr()), Arg::P(u.addr()), Arg::U((r * inter) as u32)])?;
            self.expert_gemv_grouped(pe, 2, y.addr(), a.addr(), inter, identb, expb, planb, groups, true)?;
        } else if r <= ROUTE_GEMV_MAX || pe.gguf[0].is_some() {
            // Decoding (and any GGUF reading): read the experts directly,
            // one product per route.
            let rows: Vec<u32> = routes.iter().map(|rt| rt.token).collect();
            let exps: Vec<u32> = routes.iter().map(|rt| rt.expert).collect();
            let rowb = self.stage(&bytes_u32(&rows))?;
            let expb = self.stage(&bytes_u32(&exps))?;
            let ident: Vec<u32> = (0..r as u32).collect();
            let identb = self.stage(&bytes_u32(&ident))?;
            let int8 = self.experts_int8(pe);
            let xq = if int8 { Some(self.quant_x(self.ptr(x)?, x.rows(), d)?) } else { None };
            let xp = xq.as_ref().map_or(self.ptr(x)?, |q| q.0);
            self.expert_gemv(pe, 0, g.addr(), xp, d, rowb, expb, r, true, None, int8)?;
            self.expert_gemv(pe, 1, u.addr(), xp, d, rowb, expb, r, true, None, int8)?;
            self.launch("swiglu", grid_for(r * inter), &[Arg::P(a.addr()), Arg::P(g.addr()), Arg::P(u.addr()), Arg::U((r * inter) as u32)])?;
            let aq = if int8 { Some(self.quant_x(a.addr(), r, inter)?) } else { None };
            self.expert_gemv(pe, 2, y.addr(), aq.as_ref().map_or(a.addr(), |q| q.0), inter, identb, expb, r, true, None, int8)?;
            drop((xq, aq));
        } else {
            // Prompt reading, grouped: sort the routes by expert; one tiled
            // GEMM dispatch per projection covers every used expert.
            let mut order: Vec<u32> = (0..r as u32).collect();
            order.sort_by_key(|&i| (routes[i as usize].expert, i));
            let mut tiles: Vec<u32> = Vec::new();
            let mut s = 0usize;
            while s < r {
                let e = routes[order[s] as usize].expert;
                let mut end = s;
                while end < r && routes[order[end] as usize].expert == e {
                    end += 1;
                }
                let mut t0 = s;
                while t0 < end {
                    let cnt = (end - t0).min(64);
                    tiles.extend([e, t0 as u32, cnt as u32]);
                    t0 += cnt;
                }
                s = end;
            }
            let nt = tiles.len() / 3;
            let tilesb = self.stage(&bytes_u32(&tiles))?;
            let toks: Vec<u32> = order.iter().map(|&i| routes[i as usize].token).collect();
            let toksb = self.stage(&bytes_u32(&toks))?;
            let orderb = self.stage(&bytes_u32(&order))?;
            let xp = self.ptr(x)?;
            // gate and up: rows in sorted order, read from the token rows of x
            let fp8 = pe.quant.0 == 0;
            self.gemm(g.addr(), xp, pe.gate_w.addr(), pe.gate_s.addr(), r, inter, d, b, Some((tilesb, toksb, 0, nt)), fp8, pe.quant)?;
            self.gemm(u.addr(), xp, pe.up_w.addr(), pe.up_s.addr(), r, inter, d, b, Some((tilesb, toksb, 0, nt)), fp8, pe.quant)?;
            self.launch("swiglu", grid_for(r * inter), &[Arg::P(a.addr()), Arg::P(g.addr()), Arg::P(u.addr()), Arg::U((r * inter) as u32)])?;
            // down: sorted rows of a, written back to each route's own row of y
            self.gemm(y.addr(), a.addr(), pe.down_w.addr(), pe.down_s.addr(), r, d, inter, b, Some((tilesb, 0, orderb, nt)), pe.down_quant.0 == 0, pe.down_quant)?;
        }
        let offb = self.stage(&bytes_u32(&tok_off))?;
        let trb = self.stage(&bytes_u32(&tok_routes))?;
        let wb = self.stage(&bytes_f32(&weights))?;
        self.launch(
            "moe_combine",
            grid_for(n * d),
            &[Arg::P(self.ptr(&out)?), Arg::P(y.addr()), Arg::P(offb), Arg::P(trb), Arg::P(wb), Arg::U(n as u32), Arg::U(d as u32)],
        )?;
        Ok(out)
    }

    /// `fused::moe` with the routed sum, the shared expert's gate and the
    /// final add in one kernel (`moe_tail`) on the decoding path: the same
    /// ops in the same order, with the same rounding points.
    fn moe(&self, x: &Tensor, p: &squatchserve_core::fused::MoeParams) -> Result<Tensor> {
        if !fuse_on() {
            return squatchserve_core::fused::moe(self, x, p);
        }
        let (sg, sh_gu, logits) = self.indep(|| {
            let sg = self.linear_unary(x, p.sh_gate_w, &[Unary::Sigmoid])?;
            let gu = match self.linear_swiglu_n1(x, p.sh_gate, p.sh_up)? {
                Some(a) => Ok(a),
                None => Err((self.linear(x, p.sh_gate)?, self.linear(x, p.sh_up)?)),
            };
            Ok((sg, gu, self.linear(x, p.router)?))
        })?;
        if logits.rows() != x.rows() {
            return Err(Error::backend("router output has the wrong shape"));
        }
        let routed = self.moe_routed_parts(x, &logits, p.experts, p.top_k, p.normalize)?;
        let act = match sh_gu {
            Ok(a) => a,
            Err((sh_g, sh_u)) => self.swiglu(&sh_g, &sh_u)?,
        };
        let sh = self.linear(&act, p.sh_down)?;
        match routed {
            Routed::Done(routed) => {
                let sh = self.binary(&sh, &sg, Binary::Mul, Broadcast::RowScalar)?;
                self.binary(&routed, &sh, Binary::Add, Broadcast::Same)
            }
            Routed::Experts(e) => {
                if sh.rows() != e.n || sh.cols() != e.d || sg.numel() != e.n || sh.dtype != DType::BF16 || sg.dtype != DType::BF16 {
                    return Err(Error::backend("moe: shared expert shapes don't match the routed ones"));
                }
                let out = self.act(&[e.n, e.d])?;
                self.launch(
                    "moe_tail",
                    grid_for(e.n * e.d),
                    &[
                        Arg::P(self.ptr(&out)?),
                        Arg::P(e.y.addr()),
                        Arg::P(e.weights),
                        Arg::P(self.ptr(&sh)?),
                        Arg::P(self.ptr(&sg)?),
                        Arg::U(e.n as u32),
                        Arg::U(e.d as u32),
                        Arg::U(e.top_k as u32),
                    ],
                )?;
                Ok(out)
            }
        }
    }

    fn moe_routed(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
        match self.moe_routed_parts(x, logits, experts, top_k, normalize)? {
            Routed::Done(t) => Ok(t),
            Routed::Experts(e) => {
                let out = self.act(&[e.n, e.d])?;
                self.launch(
                    "moe_combine_fixed",
                    grid_for(e.n * e.d),
                    &[Arg::P(self.ptr(&out)?), Arg::P(e.y.addr()), Arg::P(e.weights), Arg::U(e.n as u32), Arg::U(e.d as u32), Arg::U(e.top_k as u32)],
                )?;
                Ok(out)
            }
        }
    }

    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        check_same_shape(k, q, "ple_gate")?;
        let (n, c) = shape2(k);
        let d = value.cols();
        if d * streams != c || value.rows() != n {
            return Err(Error::backend("ple_gate: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "ple_gate",
            ((n * streams) as u32, 1, 1),
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(k)?), Arg::P(self.ptr(q)?), Arg::P(self.ptr(value)?), Arg::U(streams as u32), Arg::U(d as u32)],
        )?;
        Ok(out)
    }
}
