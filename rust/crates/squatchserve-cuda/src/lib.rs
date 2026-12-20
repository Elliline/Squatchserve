//! SquatchServe's CUDA backend (NVIDIA GPUs; written and checked on
//! Sparky's GB10).
//!
//! - Kernels: `kernels/kernels.cu`, compiled to PTX by build.rs (nvcc) and
//!   loaded with the CUDA driver API at start.
//! - bf16 matrix products: cuBLAS (bf16 in, float32 accumulate, bf16 out).
//! - FP8 experts stay FP8 on the GPU (31 GB instead of 63 GB). Small batches
//!   (decoding) read them directly in `fp8_route_gemv`, turning each value
//!   into the exact bf16 the reference uses; big batches (prompt reading)
//!   expand one expert at a time to bf16 and use cuBLAS.
//! - Memory: a simple caching pool, so the many small activation buffers of
//!   a forward pass are reused instead of allocated each time.
//!
//! All calls are serialized by one lock (the engine runs one forward pass at
//! a time anyway); the CUDA context is made current on whichever thread calls.
//!
//! Speed (branch cuda-speed):
//! - All work goes on one non-blocking stream; uploads go through a pinned
//!   ring with async copies, so nothing waits for the GPU except reading
//!   results back (the logits once per token). The first build drained the
//!   GPU on every small upload, about 320 times per token.
//! - The fused block ops (`squatchserve_core::fused`) are overridden with
//!   kernels from `kernels/fused.cu`: MoE routing runs on the GPU, the
//!   experts' gate/up/SwiGLU and down/combine/shared-expert are one kernel
//!   each, the DeltaNet step is gemv + conv + one fused kernel + gemv, and
//!   so on. For up to `SMALL_N` rows (decoding, MTP verify) every kernel is
//!   batch-invariant: a row's result doesn't depend on how many rows run
//!   together, so drafted and plain greedy decoding give the same bits.

mod ffi;

use ffi::*;
use squatchserve_core::backend::*;
use squatchserve_core::fused;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::bf16_to_f32;
use squatchserve_core::safetensors::StDtype;
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::sync::{Arc, Mutex, MutexGuard};

/// Native code for each target GPU plus compute_80 PTX (see build.rs); the
/// driver loads the code built for this GPU. Aligned because the driver reads
/// the fat binary's header in place.
#[repr(C, align(16))]
struct Align16<B: ?Sized>(B);
static FATBIN: &Align16<[u8]> = &Align16(*include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin")));
/// The portable build alone (compute_80 PTX, JIT-compiled by the driver):
/// today's kernels on every GPU, for checks against the native code.
static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

/// Which kernel image a backend loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelImage {
    /// The fat binary: this GPU's native code if it was built for it (GB10,
    /// RTX 3090), the compute_80 PTX otherwise. The default.
    Native,
    /// compute_80 PTX only, on every GPU (SQUATCHSERVE_CUDA_KERNELS=portable).
    Portable,
}

fn check(r: CUresult, what: &str) -> Result<()> {
    if r == CUDA_SUCCESS {
        return Ok(());
    }
    let mut s: *const std::ffi::c_char = std::ptr::null();
    // SAFETY: cuGetErrorString writes a pointer to a static string (or leaves it null).
    unsafe { cuGetErrorString(r, &mut s) };
    let msg = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(Error::backend(format!("CUDA {what} failed: {msg}")))
}

fn check_blas(r: cublasStatus_t, what: &str) -> Result<()> {
    if r == CUBLAS_STATUS_SUCCESS { Ok(()) } else { Err(Error::backend(format!("cuBLAS {what} failed: status {r}"))) }
}

/// Raw CUDA handles. The driver API is thread-safe once the context is
/// current; cuBLAS is used under the backend's lock only.
struct Handles {
    ctx: CUcontext,
    dev: CUdevice,
    module: CUmodule,
    blas: cublasHandle_t,
    stream: CUstream,
    funcs: HashMap<&'static str, CUfunction>,
}
// SAFETY: see above; every use goes through `CudaBackend::enter`, which holds
// the lock and makes the context current on the calling thread.
unsafe impl Send for Handles {}
unsafe impl Sync for Handles {}

/// Device memory pool: freed buffers are kept by size and reused.
struct Pool {
    free: Mutex<HashMap<usize, Vec<CUdeviceptr>>>,
    cached: Mutex<usize>,
    ctx: usize,
    /// With CUDA graphs on (see `GraphState`): frees of this backend's
    /// buffers wait here for its next stream wait (a free can't wait for the
    /// GPU while a graph is recorded, nor while recorded work hasn't run).
    /// None: graphs off, frees wait for the GPU and happen at once.
    later: Mutex<Option<Vec<CUdeviceptr>>>,
}

const POOL_LIMIT: usize = 8 << 30;

impl Pool {
    fn take(&self, bytes: usize) -> Option<CUdeviceptr> {
        // never hold both locks at once (give() takes them the other way round)
        let p = self.free.lock().ok()?.get_mut(&bytes)?.pop()?;
        if let Ok(mut c) = self.cached.lock() {
            *c -= bytes;
        }
        Some(p)
    }
    fn give(&self, ptr: CUdeviceptr, bytes: usize) {
        let mut c = match self.cached.lock() {
            Ok(c) => c,
            Err(_) => return,
        };
        if *c + bytes > POOL_LIMIT {
            drop(c);
            self.free_device(ptr);
            return;
        }
        *c += bytes;
        if let Ok(mut f) = self.free.lock() {
            f.entry(bytes).or_default().push(ptr);
        }
    }
}

impl Pool {
    /// Free one of this backend's allocations once queued work that may read
    /// it is done: at the backend's next stream wait (graphs on), or now,
    /// waiting for the GPU first (graphs off).
    fn free_device(&self, ptr: CUdeviceptr) {
        let mut later = match self.later.lock() {
            Ok(l) => l,
            Err(_) => return, // poisoned: leak rather than free in use
        };
        if let Some(v) = later.as_mut() {
            v.push(ptr);
            return;
        }
        // SAFETY: ptr came from cuMemAlloc in this context; make it current first,
        // and let queued work that may still use it finish.
        unsafe {
            cuCtxSetCurrent(self.ctx as CUcontext);
            cuCtxSynchronize();
            cuMemFree_v2(ptr);
        }
    }

    /// The frees kept for the next wait: call after this backend's stream is
    /// drained (nothing recorded or queued still reads them).
    fn free_kept(&self) {
        let kept = match self.later.lock() {
            Ok(mut l) => l.as_mut().map(std::mem::take).unwrap_or_default(),
            Err(_) => return,
        };
        if kept.is_empty() {
            return;
        }
        // SAFETY: allocations of this context; the work that read them has finished.
        unsafe { cuCtxSetCurrent(self.ctx as CUcontext) };
        for ptr in kept {
            unsafe { cuMemFree_v2(ptr) };
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // the backend drained its stream before it went (CudaBackend::drop)
        self.free_kept();
        if let Ok(f) = self.free.lock() {
            // SAFETY: all pointers came from cuMemAlloc in this context.
            unsafe { cuCtxSetCurrent(self.ctx as CUcontext) };
            for ptrs in f.values() {
                for &p in ptrs {
                    unsafe { cuMemFree_v2(p) };
                }
            }
        }
    }
}

/// A device buffer. Pooled buffers go back to the pool when dropped.
pub struct CudaBuf {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
    /// the owning backend's pool (also for unpooled buffers: their frees go through it)
    pool: Arc<Pool>,
    pooled: bool,
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        if self.pooled {
            self.pool.give(self.ptr, self.bytes)
        } else {
            self.pool.free_device(self.ptr)
        }
    }
}

/// Packed expert pointers for one MoE layer (device arrays of u64).
struct PackedExperts {
    gate_w: CudaBuf,
    gate_s: CudaBuf,
    up_w: CudaBuf,
    up_s: CudaBuf,
    down_w: CudaBuf,
    down_s: CudaBuf,
    inter: usize,
    hidden: usize,
    block: [usize; 2],
}

/// NVFP4 experts: pointer tables like PackedExperts (scales are E4M3
/// bytes, one per 16 columns) plus each matrix's global scale.
///
/// With `down8` set, the down projections are FP8 instead (one block size
/// for the layer, as in PackedExperts): `down_w` / `down_s` then point at
/// FP8 weights and their float32 block scales, and `down_g` is empty. The
/// gate/up and down kernels pass the same bf16 activations, so the FP4
/// gate/up kernel pairs with the FP8 down kernel unchanged (Halo's recipe
/// keeps the down projections at more bits than gate and up).
struct PackedFp4 {
    gate_w: CudaBuf,
    gate_s: CudaBuf,
    up_w: CudaBuf,
    up_s: CudaBuf,
    down_w: CudaBuf,
    down_s: CudaBuf,
    gate_g: CudaBuf,
    up_g: CudaBuf,
    down_g: CudaBuf,
    inter: usize,
    hidden: usize,
    down8: Option<[usize; 2]>,
}

/// Packed experts in either format.
#[derive(Clone, Copy)]
enum Packed<'a> {
    Fp8(&'a PackedExperts),
    Fp4(&'a PackedFp4),
}

impl<'a> Packed<'a> {
    fn of(set: &'a ExpertSet) -> Option<Packed<'a>> {
        let p = set.packed.as_ref()?;
        if let Some(q) = p.downcast_ref::<PackedExperts>() {
            return Some(Packed::Fp8(q));
        }
        p.downcast_ref::<PackedFp4>().map(Packed::Fp4)
    }
    fn inter(&self) -> usize {
        match self {
            Packed::Fp8(q) => q.inter,
            Packed::Fp4(q) => q.inter,
        }
    }
    fn hidden(&self) -> usize {
        match self {
            Packed::Fp8(q) => q.hidden,
            Packed::Fp4(q) => q.hidden,
        }
    }
    /// The decode kernels' shape needs.
    fn small_ok(&self) -> bool {
        match self {
            Packed::Fp8(q) => q.inter % 512 == 0 && q.block[1] % 16 == 0,
            Packed::Fp4(q) => q.inter % 16 == 0 && q.hidden % 32 == 0 && q.down8.map_or(true, |b| q.inter % 512 == 0 && b[1] % 16 == 0),
        }
    }
    /// The grouped kernels' shape needs.
    fn grouped_ok(&self) -> bool {
        let base = self.inter() % 64 == 0 && self.hidden() % 64 == 0;
        match self {
            Packed::Fp8(q) => base && q.block[1] % 16 == 0,
            Packed::Fp4(q) => base && q.down8.map_or(true, |b| b[1] % 16 == 0),
        }
    }
}

/// CUDA graphs (off by default; `SQUATCHSERVE_CUDA_GRAPHS=<n>` turns them
/// on with chunks of up to n launches). After each wait the stream records;
/// every chunk of recorded work is cut off and run as one graph while the
/// next chunk is recorded, and the next wait runs the rest. The graph of a
/// chunk is updated in place from the same chunk of the last segment when
/// its shape is the same (otherwise built anew). The same kernels run with
/// the same arguments in the same order, so results are bit for bit the
/// same; only the gaps between kernels shrink. A call that can't be
/// recorded (a blocking copy or free) breaks the recording, and the next
/// cut or wait reports an error rather than lose work silently.
struct GraphState {
    max: usize,
    /// a recording was lost: every call fails until the next wait reports it
    broken: bool,
    /// work was lost since the last wait: that wait fails, whoever calls it
    /// (the call that lost it may not be the one whose results it held)
    lost: bool,
    armed: bool,
    /// a cuBLAS call since the last wait: nothing more is recorded until the next one
    paused: bool,
    capturing: bool,
    chunk: usize,
    in_chunk: usize,
    execs: Vec<CUgraphExec>,
    graphs: u64,
    updated: u64,
}
// SAFETY: the exec handles are only used under the backend's graph mutex.
unsafe impl Send for GraphState {}

/// Pinned host memory for uploads: each upload is copied here and sent with
/// an async copy on the stream. When the ring wraps, the stream is drained
/// first, so a region is never rewritten while its copy is still queued.
struct Ring {
    host: *mut u8,
    size: usize,
    pos: usize,
}
// SAFETY: the pinned buffer is only touched under the ring's mutex.
unsafe impl Send for Ring {}

const RING_BYTES: usize = 64 << 20;

pub struct CudaBackend {
    h: Handles,
    pool: Arc<Pool>,
    lock: Mutex<()>,
    ring: Mutex<Ring>,
    /// CUDA graphs (`SQUATCHSERVE_CUDA_GRAPHS`, off by default): see `GraphState`.
    graph: Mutex<GraphState>,
    /// Small constant tables uploaded once (rotary frequencies), by content.
    consts: Mutex<HashMap<Vec<u32>, Arc<CudaBuf>>>,
    device_name: String,
    kernels: KernelInfo,
}

#[derive(Clone)]
enum Arg {
    P(u64),
    I(i32),
    F(f32),
    Z(u64),
    /// A struct passed by value (its bytes, laid out as in kernels/fused.cu).
    B(Vec<u8>),
}

/// Rows handled by the batch-invariant small-batch kernels.
const SMALL_N: usize = 8;

/// `GvSeg` / `GvArgs` of kernels/fused.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GvSeg {
    w: u64,
    y: u64,
    rows: i32,
    ldy: i32,
    epi: i32,
    c: f32,
    /// NVFP4 scales (0 for bf16 weights) and global scale; FP8: float32 block scales
    s: u64,
    g: f32,
    /// 0, or FP8 weights: 1 | log2(block rows) << 8 | log2(block cols) << 16 (kernels/fused.cu)
    f8: i32,
}
const _: () = assert!(std::mem::size_of::<GvSeg>() == 48);
const GV_SEGS: usize = 6;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GvArgs {
    seg: [GvSeg; GV_SEGS],
    row_start: [i32; GV_SEGS + 1],
    nseg: i32,
    x: u64,
    ldx: i32,
    k: i32,
    n: i32,
    ksplit: i32,
}
const _: () = assert!(std::mem::size_of::<GvArgs>() == 344);

/// gemv epilogues (kernels/fused.cu `gv_epilogue`).
const EPI_NONE: i32 = 0;
const EPI_HC_DOWN: i32 = 1;
const EPI_HC_INJECT: i32 = 2;
const EPI_SIGMOID: i32 = 3;

/// One output block of a small-batch gemv: weight `[rows, K]` (bf16, NVFP4
/// packed `[rows, K/2]` with E4M3 scales `s` and global `g`, or FP8 E4M3 with
/// float32 block scales `s` described by `f8`), output pointer and its row
/// stride, epilogue.
struct Seg {
    w: u64,
    s: u64,
    g: f32,
    f8: i32,
    /// the weight's input columns (gemv checks them against its K)
    cols: usize,
    rows: usize,
    y: u64,
    ldy: usize,
    epi: i32,
    c: f32,
}

/// A weight the small-batch gemv (and the fused ops built on it) reads
/// directly: bf16, NVFP4 straight from its 4-bit data, or FP8 straight from
/// its 8-bit data (`LinearWeight::Fp8Block` whose block is a power of two at
/// least 8 columns wide, or covers the whole matrix; `f8` as `GvSeg::f8`).
/// `Fp8` with `F8_INT8` in `f8` is an int8 `LinearWeight::Quant` (bits 8,
/// a power-of-two group, a multiple of 32): the same byte layout and scale grid
/// (blocks of 1 row x `group` columns), each weight `q * scale` in float32.
#[derive(Clone, Copy)]
enum GvW<'a> {
    Bf16(&'a Tensor),
    Fp4 { w: &'a Tensor, s: &'a Tensor, g: f32 },
    Fp8 { w: &'a Tensor, s: &'a Tensor, f8: i32 },
}

/// `GvSeg::f8` bit: the weight bytes are int8 (two's complement) and each
/// weight is `q * scale` in float32 (not rounded to bf16), as
/// `LinearWeight::Quant` defines it; without it they are E4M3 and each weight
/// is `rb(e4m3 * scale)`.
const F8_INT8: i32 = 2;

/// The block shift the FP8 gemv uses for a block side `b` of a matrix side
/// `len`: log2(b) for a power of two (columns: at least 8, so a lane's 8
/// columns share a scale), 24 for a block that covers the whole side.
fn f8_shift(b: usize, len: usize, min: usize) -> Option<i32> {
    if b >= len && len < (1 << 24) {
        Some(24)
    } else if b.is_power_of_two() && b >= min && b < (1 << 24) {
        Some(b.trailing_zeros() as i32)
    } else {
        None
    }
}

impl GvW<'_> {
    /// output rows and input columns
    fn rows(&self) -> usize {
        match self {
            GvW::Bf16(t) => t.shape[0],
            GvW::Fp4 { w, .. } => w.shape[0],
            GvW::Fp8 { w, .. } => w.shape[0],
        }
    }
    fn cols(&self) -> usize {
        match self {
            GvW::Bf16(t) => t.shape[1],
            GvW::Fp4 { w, .. } => 2 * w.shape[1],
            GvW::Fp8 { w, .. } => w.shape[1],
        }
    }
}

fn gv_weight(w: &LinearWeight) -> Option<GvW<'_>> {
    match w {
        LinearWeight::Bf16(t) => Some(GvW::Bf16(t)),
        LinearWeight::Nvfp4 { w, scale, global } => Some(GvW::Fp4 { w, s: scale, g: *global }),
        LinearWeight::Fp8Block { w, scale, block } => {
            let (m, k) = (w.shape[0], w.shape[1]);
            let (s0, s1) = (f8_shift(block[0], m, 1)?, f8_shift(block[1], k, 8)?);
            // the kernel reads scale[(r >> s0) * ncb + (c >> s1)]: the scales must be exactly that grid
            let grid = |sh: i32, len: usize| if sh >= 24 { 1 } else { len.div_ceil(1 << sh) };
            (scale.dtype == DType::F32 && scale.shape == [grid(s0, m), grid(s1, k)]).then_some(GvW::Fp8 { w, s: scale, f8: 1 | (s0 << 8) | (s1 << 16) })
        }
        // int8, one scale per `group` columns of a row: the FP8 gemv's scale grid with blocks of
        // 1 x group, the bytes read as int8 (F8_INT8)
        LinearWeight::Quant { w, scale, bits: 8, group, cols } => {
            let m = w.shape[0];
            let ok = w.dtype == DType::U8
                && w.shape == [m, *cols]
                && *group >= 32
                && group.is_power_of_two()
                && *group < (1 << 24)
                && cols % group == 0
                && scale.dtype == DType::F32
                && scale.shape == [m, cols / group];
            ok.then_some(GvW::Fp8 { w, s: scale, f8: 1 | F8_INT8 | ((group.trailing_zeros() as i32) << 16) })
        }
        _ => None,
    }
}

/// Do FP8 scales `s` match a `[rows, cols]` weight with block shifts `f8`?
fn f8_scales_fit(s: &Tensor, f8: i32, rows: usize, cols: usize) -> bool {
    let grid = |sh: i32, len: usize| if sh >= 24 { 1 } else { len.div_ceil(1 << sh) };
    let (s0, s1) = ((f8 >> 8) & 0xFF, (f8 >> 16) & 0xFF);
    f8 & 1 == 1 && s.dtype == DType::F32 && s.shape == [grid(s0, rows), grid(s1, cols)]
}

/// A block size the packed expert kernels can take: each side from 1 to 2^20
/// (they get it as an i32 and divide by it).
fn block_ok(b: [usize; 2]) -> bool {
    (1..=1 << 20).contains(&b[0]) && (1..=1 << 20).contains(&b[1])
}

/// The FP8 block if every expert's gate and up are NVFP4 and every down
/// projection is FP8 with that one block and scales that fit it.
fn fp4_with_fp8_down(experts: &[Expert]) -> Option<[usize; 2]> {
    let mut block = None;
    for e in experts {
        if !matches!(e.gate, LinearWeight::Nvfp4 { .. }) || !matches!(e.up, LinearWeight::Nvfp4 { .. }) {
            return None;
        }
        let LinearWeight::Fp8Block { w, scale, block: b } = &e.down else { return None };
        let (m, k) = (w.shape[0], w.shape[1]);
        if !block_ok(*b) || scale.dtype != DType::F32 || scale.numel() < m.div_ceil(b[0]) * k.div_ceil(b[1]) || block.is_some_and(|x| x != *b) {
            return None;
        }
        block = Some(*b);
    }
    block
}

fn bf16_ptr(w: &LinearWeight) -> Option<&Tensor> {
    match w {
        LinearWeight::Bf16(t) => Some(t),
        _ => None,
    }
}

fn dsize(d: DType) -> usize {
    match d {
        DType::BF16 => 2,
        DType::F32 => 4,
        DType::U8 => 1,
    }
}

const FUNCS: [&str; 56] = [
    "embedding", "strided_cols", "tile_cols", "bf16_to_f32", "gather_rows", "scatter_rows", "rms_norm", "gated_rms_norm", "unary",
    "binary", "swiglu", "hc_mix", "hc_inject", "conv1d_causal", "conv_state_next", "deltanet_gates", "delta_rule_128", "rope",
    "mean_rows", "attention", "index_scores", "fp8_route_gemv", "fp8_dequant", "moe_combine", "ple_gate", "gemv_n1", "gemv_n2",
    "gemv_n4", "gemv_n8", "hc_up_mix", "moe_topk", "moe_gateup_fp8", "moe_down_fp8", "conv_step", "dn_fused_128", "attn_prep",
    "attn_split", "attn_merge", "f32_to_bf16", "moe_sort", "moe_gg_gateup", "moe_gg_down", "moe_combine_k", "argmax_part", "argmax_final", "moe_gateup_fp4", "moe_down_fp4", "moe_gg_gateup_fp4", "moe_gg_down_fp4", "idx_select",
    "concat_part", "block_conv2", "hc_up_mix_fp4", "gemm_fp4", "hc_up_mix_fp8", "gemm_i8",
];

/// The kernel code a backend loaded, as the driver reports it.
#[derive(Clone, Copy, Debug)]
pub struct KernelInfo {
    pub image: KernelImage,
    /// the GPU's compute capability, major * 10 + minor (GB10: 121, RTX 3090: 86)
    pub device_cc: i32,
    /// the PTX architecture the loaded code came from (121 on GB10's native
    /// code, 86 on a 3090's, 80 when the compute_80 PTX was JIT-compiled)
    pub ptx_version: i32,
    /// the SASS architecture of the loaded code (the GPU's own, or a lower
    /// minor version of it whose code it can run, e.g. sm_86 on an RTX 4090)
    pub binary_version: i32,
}

/// The PTX architecture both images carry (build.rs, SQUATCHSERVE_CUDA_ARCH).
const PTX_ARCH: &str = env!("SQUATCHSERVE_CUDA_PTX_ARCH");

impl KernelInfo {
    /// True when the GPU runs native code from the fat binary rather than the
    /// JIT-compiled PTX.
    pub fn native(&self) -> bool {
        self.image == KernelImage::Native && PTX_ARCH.parse::<i32>().map_or(true, |p| self.ptx_version != p)
    }

    pub fn describe(&self) -> String {
        let cc = |v: i32| format!("{}.{}", v / 10, v % 10);
        if self.native() {
            format!("kernels: native sm_{} code on compute capability {}", self.binary_version, cc(self.device_cc))
        } else {
            format!(
                "kernels: compute_{} PTX JIT-compiled for compute capability {} ({} image)",
                self.ptx_version,
                cc(self.device_cc),
                if self.image == KernelImage::Portable { "portable" } else { "no native code for this GPU in the" }
            )
        }
    }
}

impl CudaBackend {
    /// Open GPU `ordinal` and load the kernels: the native image, or the
    /// portable one if SQUATCHSERVE_CUDA_KERNELS=portable.
    pub fn new(ordinal: i32) -> Result<CudaBackend> {
        let image = match std::env::var("SQUATCHSERVE_CUDA_KERNELS").as_deref() {
            Ok("portable") => KernelImage::Portable,
            Ok("native") | Err(_) => KernelImage::Native,
            Ok(v) => return Err(Error::invalid(format!("SQUATCHSERVE_CUDA_KERNELS={v:?}: use native or portable"))),
        };
        Self::with_kernels(ordinal, image)
    }

    /// Open GPU `ordinal` with the given kernel image.
    pub fn with_kernels(ordinal: i32, image: KernelImage) -> Result<CudaBackend> {
        // SAFETY: plain driver API calls with valid out-pointers.
        unsafe {
            check(cuInit(0), "init")?;
            let mut count = 0;
            check(cuDeviceGetCount(&mut count), "device count")?;
            if ordinal >= count {
                return Err(Error::backend(format!("no CUDA GPU number {ordinal} (found {count})")));
            }
            let mut dev = 0;
            check(cuDeviceGet(&mut dev, ordinal), "get device")?;
            let mut ctx = std::ptr::null_mut();
            check(cuDevicePrimaryCtxRetain(&mut ctx, dev), "context")?;
            check(cuCtxSetCurrent(ctx), "set context")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(cuDeviceGetName(name.as_mut_ptr(), 256, dev), "device name")?;
            let device_name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let (mut major, mut minor) = (0, 0);
            check(cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "compute capability")?;
            check(cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "compute capability")?;
            let mut module = std::ptr::null_mut();
            match image {
                KernelImage::Native => check(cuModuleLoadData(&mut module, FATBIN.0.as_ptr() as *const c_void), "load kernels")?,
                KernelImage::Portable => {
                    let ptx = CString::new(PTX).map_err(|_| Error::backend("PTX contains a NUL byte"))?;
                    check(cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void), "load kernels")?
                }
            }
            let mut funcs = HashMap::new();
            for f in FUNCS {
                let cname = CString::new(f).unwrap();
                let mut func = std::ptr::null_mut();
                check(cuModuleGetFunction(&mut func, module, cname.as_ptr()), f)?;
                funcs.insert(f, func);
            }
            // what the driver actually loaded (any kernel: one image)
            let (mut ptxv, mut binv) = (0, 0);
            check(cuFuncGetAttribute(&mut ptxv, CU_FUNC_ATTRIBUTE_PTX_VERSION, funcs["moe_gateup_fp4"]), "kernel attributes")?;
            check(cuFuncGetAttribute(&mut binv, CU_FUNC_ATTRIBUTE_BINARY_VERSION, funcs["moe_gateup_fp4"]), "kernel attributes")?;
            let kernels = KernelInfo { image, device_cc: major * 10 + minor, ptx_version: ptxv, binary_version: binv };
            if std::env::var_os("SQUATCHSERVE_QUIET").is_none() {
                eprintln!("cuda: {device_name}, {}", kernels.describe());
            }
            let mut stream = std::ptr::null_mut();
            check(cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING), "create stream")?;
            let mut blas = std::ptr::null_mut();
            check_blas(cublasCreate_v2(&mut blas), "create")?;
            check_blas(cublasSetStream_v2(blas, stream), "set stream")?;
            let mut host = std::ptr::null_mut();
            check(cuMemHostAlloc(&mut host, RING_BYTES, 0), "pinned upload buffer")?;
            let graphs_max: usize = std::env::var("SQUATCHSERVE_CUDA_GRAPHS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
            let pool = Arc::new(Pool {
                free: Mutex::new(HashMap::new()),
                cached: Mutex::new(0),
                ctx: ctx as usize,
                later: Mutex::new((graphs_max > 0).then(Vec::new)),
            });
            Ok(CudaBackend {
                h: Handles { ctx, dev, module, blas, stream, funcs },
                pool,
                lock: Mutex::new(()),
                ring: Mutex::new(Ring { host: host as *mut u8, size: RING_BYTES, pos: 0 }),
                graph: Mutex::new(GraphState {
                    max: graphs_max,
                    broken: false,
                    lost: false,
                    armed: false,
                    paused: false,
                    capturing: false,
                    chunk: 0,
                    in_chunk: 0,
                    execs: Vec::new(),
                    graphs: 0,
                    updated: 0,
                }),
                consts: Mutex::new(HashMap::new()),
                device_name,
                kernels,
            })
        }
    }

    /// Which kernels this backend runs (see [`KernelInfo`]).
    pub fn kernels(&self) -> KernelInfo {
        self.kernels
    }

    /// Start or stop the CUDA profiler's capture range (nsys
    /// `--capture-range=cudaProfilerApi`), for the speed tools.
    pub fn profiler(&self, on: bool) -> Result<()> {
        let _g = self.enter()?;
        self.sync_stream()?;
        // SAFETY: plain driver calls; harmless without a profiler attached.
        check(unsafe { if on { cuProfilerStart() } else { cuProfilerStop() } }, "profiler")
    }

    fn enter(&self) -> Result<MutexGuard<'_, ()>> {
        let g = self.lock.lock().map_err(|_| Error::backend("CUDA backend lock poisoned"))?;
        // SAFETY: the context handle is valid for the backend's lifetime.
        check(unsafe { cuCtxSetCurrent(self.h.ctx) }, "set context")?;
        Ok(g)
    }

    fn alloc_raw(&self, bytes: usize, pooled: bool) -> Result<CudaBuf> {
        let bytes = bytes.max(1).next_multiple_of(256);
        if pooled {
            if let Some(ptr) = self.pool.take(bytes) {
                return Ok(CudaBuf { ptr, bytes, pool: self.pool.clone(), pooled: true });
            }
        }
        let mut ptr = 0;
        // SAFETY: valid out-pointer; context is current (callers hold `enter`).
        let mut r = unsafe { cuMemAlloc_v2(&mut ptr, bytes) };
        if r != CUDA_SUCCESS && self.pool.later.lock().is_ok_and(|l| l.as_ref().is_some_and(|v| !v.is_empty())) {
            // graphs on: frees waiting for the next wait may make room
            self.drain(false)?;
            r = unsafe { cuMemAlloc_v2(&mut ptr, bytes) };
        }
        if r != CUDA_SUCCESS {
            return Err(Error::backend(format!(
                "out of GPU memory allocating {:.1} MB (CUDA error {r}); free memory or use a shorter context",
                bytes as f64 / 1e6
            )));
        }
        Ok(CudaBuf { ptr, bytes, pool: self.pool.clone(), pooled })
    }

    fn new_tensor(&self, dtype: DType, shape: &[usize], pooled: bool) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let buf = self.alloc_raw(numel * dsize(dtype), pooled)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(buf)))
    }

    fn act(&self, shape: &[usize]) -> Result<Tensor> {
        self.new_tensor(DType::BF16, shape, true)
    }

    fn ptr(&self, t: &Tensor) -> Result<u64> {
        Ok(t.downcast::<CudaBuf>()?.ptr)
    }

    fn upload_bytes(&self, bytes: &[u8], pooled: bool) -> Result<CudaBuf> {
        let b = self.alloc_raw(bytes.len(), pooled)?;
        if !bytes.is_empty() {
            self.h2d(b.ptr, bytes)?;
        }
        Ok(b)
    }

    /// Copy host bytes to the device, in stream order. Small copies go
    /// through the pinned ring asynchronously; big ones (weights) drain the
    /// stream and copy directly.
    fn h2d(&self, dst: u64, bytes: &[u8]) -> Result<()> {
        let mut r = self.ring.lock().map_err(|_| Error::backend("CUDA upload ring lock poisoned"))?;
        let len = bytes.len();
        if len > r.size / 4 {
            drop(r);
            self.sync_stream()?;
            // SAFETY: dst holds at least len bytes (callers allocate it); source is valid.
            return check(unsafe { cuMemcpyHtoD_v2(dst, bytes.as_ptr() as *const c_void, len) }, "copy to GPU");
        }
        let mut off = r.pos.next_multiple_of(256);
        if off + len > r.size {
            self.sync_stream()?;
            off = 0;
        }
        self.graph_arm()?;
        // SAFETY: off + len <= size; the region's previous copy has finished
        // (regions are used once between wraps, and a wrap drains the stream).
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), r.host.add(off), len);
            check(cuMemcpyHtoDAsync_v2(dst, r.host.add(off) as *const c_void, len, self.h.stream), "copy to GPU")?;
        }
        r.pos = off + len;
        Ok(())
    }

    fn sync_stream(&self) -> Result<()> {
        self.drain(true)
    }

    /// Run what is recorded, wait for the stream, free what waited, start a
    /// new segment; `report`: return lost work's error (a wait). Without it
    /// (the out-of-memory retry in `alloc_raw`) the loss stays for the next
    /// wait, the read-back of the step that it belongs to.
    fn drain(&self, report: bool) -> Result<()> {
        let mut g = self.graph.lock().map_err(|_| Error::backend("CUDA graph lock poisoned"))?;
        if g.capturing {
            // the rest queued since the last cut runs now, as the segment's last
            // graph (a failure marks the work lost, reported below)
            let _ = self.graph_cut(&mut g);
        }
        // SAFETY: the stream lives as long as the backend.
        check(unsafe { cuStreamSynchronize(self.h.stream) }, "synchronize")?;
        self.pool.free_kept();
        g.broken = false;
        g.armed = g.max > 0;
        g.paused = false;
        g.chunk = 0;
        g.in_chunk = 0;
        if report && std::mem::take(&mut g.lost) {
            // the work of a broken recording never ran: this wait's caller must not read its results
            return Err(Error::backend("CUDA graph recording was lost (broken, or could not be built or run); work since the last wait did not run"));
        }
        Ok(())
    }

    /// Graphs: before a call that can't be recorded (cuBLAS), run what is
    /// recorded so far and record nothing more until the next wait.
    fn graph_pause(&self) -> Result<()> {
        let mut g = self.graph.lock().map_err(|_| Error::backend("CUDA graph lock poisoned"))?;
        if g.capturing {
            self.graph_cut(&mut g)?;
        }
        g.armed = false;
        g.paused = true;
        Ok(())
    }

    /// Graphs: end the recording, run it as one graph (updating this chunk's
    /// graph from the last segment when it has the same shape), stop recording.
    fn graph_cut(&self, g: &mut GraphState) -> Result<()> {
        g.capturing = false;
        let mut graph: CUgraph = std::ptr::null_mut();
        // SAFETY: the stream is recording (graph_arm); the graph is ours to destroy; an
        // exec is replaced only after the last wait, so none of them is running.
        unsafe {
            let r = cuStreamEndCapture(self.h.stream, &mut graph);
            if r != CUDA_SUCCESS {
                // the next launch starts clean; the next wait reports the loss
                g.broken = true;
                g.lost = true;
                return check(r, "graph capture (a call broke it: the recorded work is lost)");
            }
            if g.execs.len() <= g.chunk {
                g.execs.push(std::ptr::null_mut());
            }
            let slot = g.chunk;
            let mut info = CUgraphExecUpdateResultInfo { result: 0, error_node: std::ptr::null_mut(), error_from_node: std::ptr::null_mut() };
            if !g.execs[slot].is_null() && cuGraphExecUpdate_v2(g.execs[slot], graph, &mut info) == 0 {
                g.updated += 1;
            } else {
                if !g.execs[slot].is_null() {
                    cuGraphExecDestroy(g.execs[slot]);
                    g.execs[slot] = std::ptr::null_mut();
                }
                let mut exec: CUgraphExec = std::ptr::null_mut();
                let r = cuGraphInstantiateWithFlags(&mut exec, graph, 0);
                if r != 0 {
                    cuGraphDestroy(graph);
                    g.broken = true;
                    g.lost = true;
                    return check(r, "graph instantiate");
                }
                g.execs[slot] = exec;
            }
            g.graphs += 1;
            let r = cuGraphLaunch(g.execs[slot], self.h.stream);
            cuGraphDestroy(graph);
            if r != 0 {
                g.broken = true;
                g.lost = true;
            }
            check(r, "graph launch")?;
        }
        g.chunk += 1;
        g.in_chunk = 0;
        Ok(())
    }

    /// Graphs: before work is queued, start recording after a wait, or cut
    /// the recording when the chunk is full (the GPU runs it while the next
    /// one is recorded). Chunks grow 8, 16, 32, ... up to the set size.
    fn graph_arm(&self) -> Result<()> {
        let mut g = self.graph.lock().map_err(|_| Error::backend("CUDA graph lock poisoned"))?;
        if g.max == 0 {
            return Ok(());
        }
        if g.broken {
            // the call that lost the recording returned its error (and nothing
            // swallows a wait's error); start clean: drain, free what waited
            // SAFETY: this backend's stream, context current (callers hold `enter`).
            check(unsafe { cuStreamSynchronize(self.h.stream) }, "stream synchronize")?;
            self.pool.free_kept();
            g.broken = false;
            g.armed = false;
            g.paused = true; // eager until the next wait
            return Ok(());
        }
        if g.capturing && g.in_chunk >= (8usize << g.chunk.min(20)).min(g.max) {
            self.graph_cut(&mut g)?;
            g.armed = !g.paused;
        }
        if g.armed && !g.capturing {
            // SAFETY: the stream belongs to this backend; work queued before (a running
            // graph) stays ahead of what is recorded; relaxed mode lets the pool allocate.
            check(unsafe { cuStreamBeginCapture_v2(self.h.stream, CU_STREAM_CAPTURE_MODE_RELAXED) }, "graph capture start")?;
            g.capturing = true;
        }
        g.armed = false;
        if g.capturing {
            g.in_chunk += 1;
        }
        Ok(())
    }

    /// Graph counts: (graphs run, of them by updating an earlier one).
    pub fn graph_counts(&self) -> (u64, u64) {
        self.graph.lock().map(|g| (g.graphs, g.updated)).unwrap_or((0, 0))
    }

    fn upload_i32_raw(&self, v: &[i32]) -> Result<CudaBuf> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload_bytes(&bytes, true)
    }

    /// A small table uploaded once and kept (keyed by its exact contents).
    fn const_f32(&self, v: &[f32]) -> Result<Arc<CudaBuf>> {
        let key: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        let mut c = self.consts.lock().map_err(|_| Error::backend("CUDA constants lock poisoned"))?;
        if let Some(b) = c.get(&key) {
            return Ok(b.clone());
        }
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b = Arc::new(self.upload_bytes(&bytes, false)?);
        c.insert(key, b.clone());
        Ok(b)
    }

    fn upload_u32(&self, v: &[u32]) -> Result<CudaBuf> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload_bytes(&bytes, true)
    }

    fn upload_f32(&self, v: &[f32]) -> Result<CudaBuf> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload_bytes(&bytes, true)
    }

    fn launch(&self, name: &'static str, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.launch3(name, (grid.0, grid.1, 1), block, args)
    }

    fn launch3(&self, name: &'static str, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.graph_arm()?;
        let f = *self.h.funcs.get(name).ok_or_else(|| Error::backend(format!("no kernel {name}")))?;
        let mut vals: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match a {
                    Arg::P(p) | Arg::Z(p) => b.copy_from_slice(&p.to_ne_bytes()),
                    Arg::I(i) => b[..4].copy_from_slice(&i.to_ne_bytes()),
                    Arg::F(x) => b[..4].copy_from_slice(&x.to_ne_bytes()),
                    Arg::B(_) => {}
                }
                b
            })
            .collect();
        let mut blobs: Vec<Vec<u8>> = args.iter().map(|a| if let Arg::B(b) = a { b.clone() } else { Vec::new() }).collect();
        let mut ptrs: Vec<*mut c_void> = vals
            .iter_mut()
            .zip(blobs.iter_mut())
            .zip(args)
            .map(|((v, b), a)| if matches!(a, Arg::B(_)) { b.as_mut_ptr() as *mut c_void } else { v.as_mut_ptr() as *mut c_void })
            .collect();
        // SAFETY: argument types match the kernel signature (see kernels.cu); every
        // pointer argument is a live device allocation held by the caller.
        check(
            unsafe { cuLaunchKernel(f, grid.0.max(1), grid.1.max(1), grid.2.max(1), block, 1, 1, 0, self.h.stream, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            name,
        )
    }

    fn grid_for(n: usize) -> (u32, u32) {
        (n.div_ceil(256).clamp(1, 16384) as u32, 1)
    }

    /// y[n, m] = x[n, k] · w[m, k]ᵀ, bf16 in/out, float32 accumulation.
    ///
    /// cuBLAS writes float32 and one kernel rounds to bf16: with a bf16
    /// output cuBLAS's split-K algorithms (chosen for few rows and long
    /// rows) add the partial sums in bf16, several roundings instead of the
    /// contract's one (seen as errors up to 150% on near-zero outputs).
    fn gemm(&self, x: u64, n: usize, k: usize, w: u64, m: usize, y: u64) -> Result<()> {
        let tmp = self.alloc_raw(n * m * 4, true)?;
        self.gemm_f32(x, n, k, w, m, tmp.ptr)?;
        let total = n * m;
        self.launch("f32_to_bf16", Self::grid_for(total), 256, &[Arg::P(y), Arg::P(tmp.ptr), Arg::Z(total as u64)])
    }

    /// y[n, m] (float32) = x[n, k] · w[m, k]ᵀ, bf16 inputs.
    fn gemm_f32(&self, x: u64, n: usize, k: usize, w: u64, m: usize, y: u64) -> Result<()> {
        // cuBLAS may allocate or wait inside: never while a graph is being recorded
        self.graph_pause()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        // SAFETY: device pointers sized n*k, m*k and n*m bf16 by the callers.
        check_blas(
            unsafe {
                cublasGemmEx(
                    self.h.blas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m as i32,
                    n as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    w as *const c_void,
                    CUDA_R_16BF,
                    k as i32,
                    x as *const c_void,
                    CUDA_R_16BF,
                    k as i32,
                    &beta as *const f32 as *const c_void,
                    y as *mut c_void,
                    CUDA_R_32F,
                    m as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            },
            "gemm",
        )
    }

    fn dequant(&self, w: &Tensor, scale: &Tensor, block: [usize; 2], out: u64) -> Result<()> {
        let (m, k) = (w.shape[0], w.shape[1]);
        self.launch(
            "fp8_dequant",
            Self::grid_for(m * k),
            256,
            &[Arg::P(out), Arg::P(self.ptr(w)?), Arg::P(self.ptr(scale)?), Arg::I(m as i32), Arg::I(k as i32), Arg::I(block[0] as i32), Arg::I(block[1] as i32)],
        )
    }

    fn linear_into(&self, x: u64, n: usize, w: &LinearWeight, y: u64) -> Result<()> {
        let (m, k) = (w.out_features(), w.in_features());
        match w {
            LinearWeight::Bf16(t) => self.gemm(x, n, k, self.ptr(t)?, m, y),
            LinearWeight::Fp8Block { w, scale, block } => {
                let tmp = self.alloc_raw(m * k * 2, true)?;
                self.dequant(w, scale, *block, tmp.ptr)?;
                self.gemm(x, n, k, tmp.ptr, m, y)
            }
            LinearWeight::Nvfp4 { w, scale, global } => {
                // straight from the 4-bit data (kernels/fused.cu gemm_fp4); k is a multiple of 32
                if k % 32 != 0 {
                    return Err(Error::backend("NVFP4 linear: the input size must be a multiple of 32"));
                }
                self.launch(
                    "gemm_fp4",
                    (m.div_ceil(64) as u32, n.div_ceil(32) as u32),
                    128,
                    &[Arg::P(y), Arg::P(x), Arg::P(self.ptr(w)?), Arg::P(self.ptr(scale)?), Arg::F(*global), Arg::I(n as i32), Arg::I(m as i32), Arg::I(k as i32)],
                )
            }
            // int8 with one scale per `group` columns (checkpoints that store it, e.g. SAIT's
            // nvfp4-mixed-halo-q8), straight from the bytes (kernels/fused.cu gemm_i8: the
            // scale applied to each 32 columns' partial sum, as the small-batch gemv applies it
            // per weight; both q * scale in float32, never rounded to bf16)
            LinearWeight::Quant { w, scale, bits: 8, group, cols } => {
                let ok = w.dtype == DType::U8
                    && w.shape == [m, *cols]
                    && *group > 0
                    && group % 32 == 0
                    && cols % group == 0
                    && scale.dtype == DType::F32
                    && scale.shape == [m, cols / group];
                if !ok || m > i32::MAX as usize || k > i32::MAX as usize || n > i32::MAX as usize {
                    return Err(Error::backend("int8 linear: the weight, its scales and the group (a multiple of 32) don't fit together"));
                }
                self.launch(
                    "gemm_i8",
                    (m.div_ceil(64) as u32, n.div_ceil(32) as u32),
                    128,
                    &[Arg::P(y), Arg::P(x), Arg::P(self.ptr(w)?), Arg::P(self.ptr(scale)?), Arg::I(n as i32), Arg::I(m as i32), Arg::I(k as i32), Arg::I(*group as i32)],
                )
            }
            LinearWeight::Quant { .. } => Err(Error::backend("4-bit integer weights (--weights q4) are not supported by the CUDA backend yet; use --weights bf16 or fp8")),
            LinearWeight::Gguf { .. } => Err(Error::backend("GGUF weights are supported by the Vulkan, ROCm and CPU backends, not CUDA")),
            LinearWeight::Affine { .. } => Err(Error::backend("the CUDA backend doesn't read MLX-quantized weights (use the FP8 checkpoint)")),
        }
    }

    /// Batch-invariant matrix-vector products for up to SMALL_N rows of x
    /// (`[n, ldx]` bf16, K columns used): every segment's rows in one launch.
    /// K must be a multiple of 256.
    fn gemv(&self, x: u64, ldx: usize, n: usize, k: usize, segs: &[Seg]) -> Result<()> {
        if n == 0 || n > SMALL_N || k % 256 != 0 || segs.is_empty() || segs.len() > GV_SEGS {
            return Err(Error::backend("gemv: unsupported shape"));
        }
        if segs.iter().any(|sg| sg.cols != k) {
            return Err(Error::backend("gemv: a weight's input size differs from K"));
        }
        let mut a = GvArgs { x, ldx: ldx as i32, k: k as i32, n: n as i32, nseg: segs.len() as i32, ..Default::default() };
        let mut total = 0usize;
        for (i, sg) in segs.iter().enumerate() {
            a.seg[i] = GvSeg { w: sg.w, y: sg.y, rows: sg.rows as i32, ldy: sg.ldy as i32, epi: sg.epi, c: sg.c, s: sg.s, g: sg.g, f8: sg.f8 };
            a.row_start[i] = total as i32;
            total += sg.rows;
        }
        for i in segs.len()..=GV_SEGS {
            a.row_start[i] = total as i32;
        }
        // Warps per row: chosen from the shape only (never from n), so the
        // sum order of a row is the same for every batch size.
        let mut ks = 1usize;
        while ks < 8 && total * ks < 3072 && (k / (ks * 2)) % 256 == 0 {
            ks *= 2;
        }
        a.ksplit = ks as i32;
        let rows_per_block = 8 / ks;
        let blocks = total.div_ceil(rows_per_block);
        let name = match n {
            1 => "gemv_n1",
            2 => "gemv_n2",
            3 | 4 => "gemv_n4",
            _ => "gemv_n8",
        };
        // SAFETY: GvArgs is repr(C) plain data (pointers and numbers).
        let bytes = unsafe { std::slice::from_raw_parts(&a as *const GvArgs as *const u8, std::mem::size_of::<GvArgs>()) }.to_vec();
        self.launch(name, (blocks as u32, 1), 256, &[Arg::B(bytes)])
    }

    /// A gemv segment for a weight of either form gv_weight accepts.
    fn wseg(&self, w: GvW, rows: usize, y: u64, ldy: usize, epi: i32, c: f32) -> Result<Seg> {
        // the kernel reads `rows` rows of the weight (and of its scales)
        if rows != w.rows() {
            return Err(Error::backend(format!("gemv: {rows} rows asked of a weight with {}", w.rows())));
        }
        if let GvW::Fp4 { s, .. } = w {
            if s.shape != [w.rows(), w.cols() / 16] {
                return Err(Error::backend("gemv: NVFP4 scales don't match the weight"));
            }
        }
        if let GvW::Fp8 { s, f8, .. } = w {
            if !f8_scales_fit(s, f8, w.rows(), w.cols()) {
                return Err(Error::backend("gemv: FP8 scales don't match the weight"));
            }
        }
        let cols = w.cols();
        Ok(match w {
            GvW::Bf16(t) => Seg { w: self.ptr(t)?, s: 0, g: 0.0, f8: 0, cols, rows, y, ldy, epi, c },
            GvW::Fp4 { w, s, g } => Seg { w: self.ptr(w)?, s: self.ptr(s)?, g, f8: 0, cols, rows, y, ldy, epi, c },
            GvW::Fp8 { w, s, f8 } => Seg { w: self.ptr(w)?, s: self.ptr(s)?, g: 0.0, f8, cols, rows, y, ldy, epi, c },
        })
    }

    /// conv_step kernel: causal depthwise conv over `n` rows of x (row stride
    /// `ldx`), state updated in place, optional per-token state checkpoints.
    #[allow(clippy::too_many_arguments)]
    /// copy_rows for callers that already hold the backend lock.
    fn copy_rows_locked(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        if dst.cols() != src.cols() || dst.dtype != src.dtype || dst_row + n > dst.rows() || src_row + n > src.rows() {
            return Err(Error::backend("copy_rows: rows out of range or shapes differ"));
        }
        let rb = dst.cols() * dsize(dst.dtype);
        if n == 0 {
            return Ok(());
        }
        check(
            unsafe { cuMemcpyDtoDAsync_v2(self.ptr(dst)? + (dst_row * rb) as u64, self.ptr(src)? + (src_row * rb) as u64, n * rb, self.h.stream) },
            "copy rows",
        )
    }

    fn conv_step(&self, out: u64, x: u64, ldx: usize, w: u64, state: u64, ckpt: u64, n: usize, c: usize, k: usize, dil: usize, silu: bool) -> Result<()> {
        self.launch(
            "conv_step",
            (c.div_ceil(128) as u32, 1),
            128,
            &[Arg::P(out), Arg::P(x), Arg::I(ldx as i32), Arg::P(w), Arg::P(state), Arg::P(ckpt), Arg::I(n as i32), Arg::I(c as i32), Arg::I(k as i32), Arg::I(dil as i32), Arg::I(silu as i32)],
        )
    }

    /// Split ("flash-decoding") attention plus the optional output gate.
    #[allow(clippy::too_many_arguments)]
    fn attn_into(&self, out: u64, q: u64, gate: u64, kc: &Tensor, vc: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, hd: usize, group_size: usize, scale: f32) -> Result<()> {
        let n = queries.len();
        if hd % 32 != 0 || hd > 512 || heads % kv_heads != 0 || heads / kv_heads > 32 {
            return Err(Error::backend("attention: head size must be a multiple of 32 (at most 512), at most 32 query heads per key head"));
        }
        let pos: Vec<u32> = queries.iter().map(|q| q.pos as u32).collect();
        if pos.iter().any(|&p| p as usize >= kc.rows()) {
            return Err(Error::backend("attention: key outside the cache"));
        }
        let all_causal = queries.iter().all(|q| q.keys == KeySelection::Causal);
        let mut lens: Vec<usize> = Vec::with_capacity(n);
        let (kb, ob) = if all_causal {
            lens.extend(pos.iter().map(|&p| p as usize + 1));
            (None, None)
        } else {
            let mut keys: Vec<u32> = Vec::new();
            let mut off: Vec<u32> = vec![0];
            for qr in queries {
                let ks = selected_keys(qr, group_size);
                if ks.iter().any(|&p| p >= kc.rows()) {
                    return Err(Error::backend("attention: key outside the cache"));
                }
                lens.push(ks.len());
                keys.extend(ks.iter().map(|&p| p as u32));
                off.push(keys.len() as u32);
            }
            (Some(self.upload_u32(&keys)?), Some(self.upload_u32(&off)?))
        };
        self.attn_launch(out, q, gate, kc, vc, &pos, &lens, kb.as_ref(), ob.as_ref(), heads, kv_heads, hd, scale)
    }

    /// attn_split + attn_merge over the keys each query sees: `lens[i]` of
    /// them, listed in `kb` from `ob[i]` (or all of 0..=pos when `kb` is None).
    #[allow(clippy::too_many_arguments)]
    fn attn_launch(&self, out: u64, q: u64, gate: u64, kc: &Tensor, vc: &Tensor, pos: &[u32], lens: &[usize], kb: Option<&CudaBuf>, ob: Option<&CudaBuf>, heads: usize, kv_heads: usize, hd: usize, scale: f32) -> Result<()> {
        let n = pos.len();
        // keys per split: fixed for small batches (batch invariance), bigger for prompts
        let chunk = if n <= SMALL_N { 64 } else { 512 };
        let splits = lens.iter().map(|l| l.div_ceil(chunk)).max().unwrap_or(1).max(1);
        let pb = self.upload_u32(pos)?;
        let part = self.alloc_raw(n * heads * splits * (hd + 2) * 4, true)?;
        let (kp, op) = (kb.map_or(0, |b| b.ptr), ob.map_or(0, |b| b.ptr));
        self.launch3(
            "attn_split",
            (kv_heads as u32, splits as u32, n as u32),
            (32 * (heads / kv_heads)) as u32,
            &[
                Arg::P(part.ptr),
                Arg::P(q),
                Arg::P(self.ptr(kc)?),
                Arg::P(self.ptr(vc)?),
                Arg::P(kp),
                Arg::P(op),
                Arg::P(pb.ptr),
                Arg::I(heads as i32),
                Arg::I(kv_heads as i32),
                Arg::I(hd as i32),
                Arg::F(scale),
                Arg::I(chunk as i32),
                Arg::I(splits as i32),
            ],
        )?;
        self.launch(
            "attn_merge",
            ((n * heads * 32).div_ceil(256) as u32, 1),
            256,
            &[Arg::P(out), Arg::P(part.ptr), Arg::P(gate), Arg::P(kp), Arg::P(op), Arg::P(pb.ptr), Arg::I(n as i32), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(chunk as i32), Arg::I(splits as i32)],
        )
    }

    /// Routed experts for prompts: GPU routing, routes sorted by expert on
    /// the GPU, two grouped tensor-core GEMMs (kernels/fused.cu), combine.
    fn moe_grouped(&self, x: &Tensor, p: &fused::MoeParams, pe: Packed) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let (ne, k, inter) = (p.router.out_features(), p.top_k, pe.inter());
        let r = n * k;
        let logits = self.act(&[n, ne])?;
        self.linear_into(self.ptr(x)?, n, p.router, self.ptr(&logits)?)?;
        let eb = self.alloc_raw(r * 4, true)?;
        let wb = self.alloc_raw(r * 4, true)?;
        self.launch(
            "moe_topk",
            (n.div_ceil(8) as u32, 1),
            256,
            &[Arg::P(eb.ptr), Arg::P(wb.ptr), Arg::P(self.ptr(&logits)?), Arg::I(ne as i32), Arg::I(n as i32), Arg::I(ne as i32), Arg::I(k as i32), Arg::I(p.normalize as i32)],
        )?;
        const BM: usize = 32;
        let max_tiles = r / BM + ne + 1;
        let sorted = self.alloc_raw(r * 4, true)?;
        let te = self.alloc_raw(max_tiles * 4, true)?;
        let t0 = self.alloc_raw(max_tiles * 4, true)?;
        let tr = self.alloc_raw(max_tiles * 4, true)?;
        let nt = self.alloc_raw(4, true)?;
        self.launch(
            "moe_sort",
            (1, 1),
            1024,
            &[Arg::P(sorted.ptr), Arg::P(te.ptr), Arg::P(t0.ptr), Arg::P(tr.ptr), Arg::P(nt.ptr), Arg::P(eb.ptr), Arg::I(r as i32), Arg::I(ne as i32)],
        )?;
        let a = self.alloc_raw(r * inter * 2, true)?;
        let head = [Arg::P(a.ptr), Arg::P(self.ptr(x)?), Arg::I(d as i32), Arg::P(sorted.ptr), Arg::I(k as i32), Arg::P(te.ptr), Arg::P(t0.ptr), Arg::P(tr.ptr), Arg::P(nt.ptr)];
        let (gname, gtail): (&'static str, Vec<Arg>) = match pe {
            Packed::Fp8(q) => (
                "moe_gg_gateup",
                vec![Arg::P(q.gate_w.ptr), Arg::P(q.gate_s.ptr), Arg::P(q.up_w.ptr), Arg::P(q.up_s.ptr), Arg::I(inter as i32), Arg::I(d as i32), Arg::I(q.block[0] as i32), Arg::I(q.block[1] as i32)],
            ),
            Packed::Fp4(q) => (
                "moe_gg_gateup_fp4",
                vec![Arg::P(q.gate_w.ptr), Arg::P(q.gate_s.ptr), Arg::P(q.up_w.ptr), Arg::P(q.up_s.ptr), Arg::P(q.gate_g.ptr), Arg::P(q.up_g.ptr), Arg::I(inter as i32), Arg::I(d as i32)],
            ),
        };
        let gargs: Vec<Arg> = head.into_iter().chain(gtail).collect();
        self.launch(gname, ((inter / 64) as u32, max_tiles as u32), 128, &gargs)?;
        let y = self.alloc_raw(r * d * 2, true)?;
        let dhead = [Arg::P(y.ptr), Arg::P(a.ptr), Arg::P(sorted.ptr), Arg::P(te.ptr), Arg::P(t0.ptr), Arg::P(tr.ptr), Arg::P(nt.ptr)];
        let (dname, dtail): (&'static str, Vec<Arg>) = match pe {
            Packed::Fp8(q) => ("moe_gg_down", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(q.block[0] as i32), Arg::I(q.block[1] as i32)]),
            Packed::Fp4(q) if q.down8.is_some() => {
                let b = q.down8.unwrap();
                ("moe_gg_down", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(b[0] as i32), Arg::I(b[1] as i32)])
            }
            Packed::Fp4(q) => ("moe_gg_down_fp4", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::P(q.down_g.ptr), Arg::I(d as i32), Arg::I(inter as i32)]),
        };
        let dargs: Vec<Arg> = dhead.into_iter().chain(dtail).collect();
        self.launch(dname, ((d / 64) as u32, max_tiles as u32), 128, &dargs)?;
        let out = self.act(&[n, d])?;
        self.launch("moe_combine_k", Self::grid_for(n * d), 256, &[Arg::P(self.ptr(&out)?), Arg::P(y.ptr), Arg::P(wb.ptr), Arg::I(n as i32), Arg::I(d as i32), Arg::I(k as i32)])?;
        Ok(out)
    }

    /// The fused DeltaNet, optionally keeping per-token checkpoints.
    fn deltanet_impl(&self, x: &Tensor, p: &fused::DeltaNetParams, conv_state: &Tensor, rec: &Tensor, ck: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let cdim = 2 * p.hk * p.dk + p.hv * p.dv;
        let vd = p.hv * p.dv;
        let ws = [p.in_qkv, p.in_z, p.in_b, p.in_a].map(gv_weight);
        let shapes_ok = p.dk == 128
            && p.dv == 128
            && p.hv % p.hk == 0
            && p.conv.shape == [cdim, p.conv.shape[1]]
            && conv_state.rows() == p.conv.shape[1] - 1
            && rec.numel() == p.hv * p.dk * p.dv
            && p.norm.numel() == p.dv;
        if !shapes_ok {
            return match ck {
                None => fused::deltanet(self, x, p, conv_state, rec),
                Some((cc, rc)) => fused::deltanet_ckpt(self, x, p, conv_state, rec, cc, rc),
            };
        }
        let _g = self.enter()?;
        let (ck_conv, ck_rec) = match ck {
            Some((cc, rc)) => (self.ptr(cc)?, self.ptr(rc)?),
            None => (0, 0),
        };
        let qkv = self.act(&[n, cdim])?;
        let z = self.act(&[n, vd])?;
        let b = self.act(&[n, p.hv])?;
        let a = self.act(&[n, p.hv])?;
        if n <= SMALL_N && d % 256 == 0 && ws.iter().all(Option::is_some) {
            let segs = [
                self.wseg(ws[0].unwrap(), cdim, self.ptr(&qkv)?, cdim, EPI_NONE, 0.0)?,
                self.wseg(ws[1].unwrap(), vd, self.ptr(&z)?, vd, EPI_NONE, 0.0)?,
                self.wseg(ws[2].unwrap(), p.hv, self.ptr(&b)?, p.hv, EPI_NONE, 0.0)?,
                self.wseg(ws[3].unwrap(), p.hv, self.ptr(&a)?, p.hv, EPI_NONE, 0.0)?,
            ];
            self.gemv(self.ptr(x)?, d, n, d, &segs)?;
        } else {
            for (w, t) in [(p.in_qkv, &qkv), (p.in_z, &z), (p.in_b, &b), (p.in_a, &a)] {
                self.linear_into(self.ptr(x)?, n, w, self.ptr(t)?)?;
            }
        }
        let qc = self.act(&[n, cdim])?;
        self.conv_step(self.ptr(&qc)?, self.ptr(&qkv)?, cdim, self.ptr(p.conv)?, self.ptr(conv_state)?, ck_conv, n, cdim, p.conv.shape[1], 1, true)?;
        let o = self.act(&[n, vd])?;
        self.launch(
            "dn_fused_128",
            (p.hv as u32, 1),
            128,
            &[
                Arg::P(self.ptr(&o)?),
                Arg::P(self.ptr(&qc)?),
                Arg::I(cdim as i32),
                Arg::P(self.ptr(&z)?),
                Arg::I(vd as i32),
                Arg::P(self.ptr(&a)?),
                Arg::P(self.ptr(&b)?),
                Arg::I(p.hv as i32),
                Arg::P(self.ptr(p.a_log)?),
                Arg::P(self.ptr(p.dt_bias)?),
                Arg::P(self.ptr(p.norm)?),
                Arg::P(self.ptr(rec)?),
                Arg::P(ck_rec),
                Arg::I(n as i32),
                Arg::I(p.hk as i32),
                Arg::I(p.hv as i32),
                Arg::F(p.eps),
            ],
        )?;
        let out = self.act(&[n, p.out.out_features()])?;
        match gv_weight(p.out) {
            Some(t) if n <= SMALL_N && vd % 256 == 0 => {
                self.gemv(self.ptr(&o)?, vd, n, vd, &[self.wseg(t, t.rows(), self.ptr(&out)?, t.rows(), EPI_NONE, 0.0)?])?
            }
            _ => self.linear_into(self.ptr(&o)?, n, p.out, self.ptr(&out)?)?,
        }
        Ok(out)
    }

    /// Pointer tables for NVFP4 experts (see PackedFp4). `down8`: the down
    /// projections are FP8 with this block (checked by the caller).
    fn prepare_fp4(&self, experts: Vec<Expert>, down8: Option<[usize; 2]>) -> Result<ExpertSet> {
        let mut cols: [Vec<u64>; 6] = Default::default();
        let mut glob: [Vec<f32>; 3] = Default::default();
        let (inter, hidden) = (experts[0].gate.out_features(), experts[0].gate.in_features());
        for e in &experts {
            if e.gate.out_features() != inter || e.up.out_features() != inter || e.gate.in_features() != hidden || e.down.in_features() != inter || e.down.out_features() != hidden {
                return Err(Error::backend("NVFP4 experts of different shapes"));
            }
            for (i, lw) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                match lw {
                    LinearWeight::Nvfp4 { w, scale, global } if i < 2 || down8.is_none() => {
                        cols[2 * i].push(self.ptr(w)?);
                        cols[2 * i + 1].push(self.ptr(scale)?);
                        glob[i].push(*global);
                    }
                    LinearWeight::Fp8Block { w, scale, block } if i == 2 && down8 == Some(*block) => {
                        cols[4].push(self.ptr(w)?);
                        cols[5].push(self.ptr(scale)?);
                    }
                    _ => return Err(Error::backend("NVFP4 experts: a projection in an unexpected format")),
                }
            }
        }
        let up = |v: &Vec<u64>| -> Result<CudaBuf> { self.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), false) };
        let upf = |v: &Vec<f32>| -> Result<CudaBuf> { self.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), false) };
        let packed = PackedFp4 {
            gate_w: up(&cols[0])?,
            gate_s: up(&cols[1])?,
            up_w: up(&cols[2])?,
            up_s: up(&cols[3])?,
            down_w: up(&cols[4])?,
            down_s: up(&cols[5])?,
            gate_g: upf(&glob[0])?,
            up_g: upf(&glob[1])?,
            down_g: upf(&glob[2])?,
            inter,
            hidden,
            down8,
        };
        Ok(ExpertSet { experts: Arc::new(experts), packed: Some(Arc::new(packed) as Arc<dyn std::any::Any + Send + Sync>) })
    }

    /// Small-batch hyper-connection read (see fused::hc_read).
    fn hc_read_small(&self, hs: &Tensor, p: &squatchserve_core::fused::HcParams, down: GvW, up: GvW, inject: Option<GvW>) -> Result<(Tensor, Option<Tensor>)> {
        let (n, c) = shape2(hs);
        let (s, d) = (p.streams, p.dim);
        let r = down.rows();
        let normed = self.act(&[n, c])?;
        self.launch(
            "rms_norm",
            ((n * s) as u32, 1),
            256,
            &[Arg::P(self.ptr(&normed)?), Arg::P(self.ptr(hs)?), Arg::P(self.ptr(p.norm)?), Arg::I(c as i32), Arg::I(d as i32), Arg::I(p.norm.numel() as i32), Arg::F(p.eps), Arg::I(1)],
        )?;
        let m = self.act(&[n, r])?;
        let iw = match inject {
            Some(_) => Some(self.act(&[n, s])?),
            None => None,
        };
        let mut segs = vec![self.wseg(down, r, self.ptr(&m)?, r, EPI_HC_DOWN, 1.0 / s as f32)?];
        if let (Some(inj), Some(iw)) = (inject, iw.as_ref()) {
            segs.push(self.wseg(inj, s, self.ptr(iw)?, s, EPI_HC_INJECT, 1.0 / s as f32)?);
        }
        self.gemv(self.ptr(&normed)?, c, n, c, &segs)?;
        let x = self.act(&[n, d])?;
        let grid = ((n * d * 32).div_ceil(256) as u32, 1);
        let (out, mp, xn) = (Arg::P(self.ptr(&x)?), Arg::P(self.ptr(&m)?), Arg::P(self.ptr(&normed)?));
        let dims = [Arg::I(n as i32), Arg::I(d as i32), Arg::I(s as i32), Arg::I(r as i32)];
        match up {
            GvW::Bf16(t) => self.launch("hc_up_mix", grid, 256, &[[out, mp, Arg::P(self.ptr(t)?), xn].as_slice(), &dims].concat())?,
            GvW::Fp4 { w, s: sc, g } => self.launch("hc_up_mix_fp4", grid, 256, &[[out, mp, Arg::P(self.ptr(w)?), Arg::P(self.ptr(sc)?), Arg::F(g), xn].as_slice(), &dims].concat())?,
            GvW::Fp8 { w, s: sc, f8 } => {
                if !f8_scales_fit(sc, f8, up.rows(), up.cols()) {
                    return Err(Error::backend("hc_read: FP8 scales don't match the weight"));
                }
                self.launch("hc_up_mix_fp8", grid, 256, &[[out, mp, Arg::P(self.ptr(w)?), Arg::P(self.ptr(sc)?), Arg::I(f8), xn].as_slice(), &dims].concat())?
            }
        }
        Ok((x, iw))
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // graphs: run or drop what is recorded, drain the stream, then free
        // what waited for it and the cached graphs
        {
            let mut g = self.graph.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: handles created in `new`; nothing else uses this backend now.
            unsafe {
                cuCtxSetCurrent(self.h.ctx);
                if g.capturing {
                    let mut graph: CUgraph = std::ptr::null_mut();
                    if cuStreamEndCapture(self.h.stream, &mut graph) == CUDA_SUCCESS && !graph.is_null() {
                        cuGraphDestroy(graph);
                    }
                    g.capturing = false;
                }
                cuStreamSynchronize(self.h.stream);
                for e in g.execs.drain(..) {
                    if !e.is_null() {
                        cuGraphExecDestroy(e);
                    }
                }
            }
        }
        self.pool.free_kept();
        // SAFETY: handles created in `new`.
        unsafe {
            cuCtxSetCurrent(self.h.ctx);
            cublasDestroy_v2(self.h.blas);
        }
    }
}

fn shape2(t: &Tensor) -> (usize, usize) {
    (t.rows(), t.cols())
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }
    /// NVFP4 experts: the fused MoE op runs NVFP4 experts (prepare_fp4).
    fn supports_nvfp4_experts(&self) -> bool {
        true
    }

    fn info(&self) -> BackendInfo {
        let (mut free, mut total) = (0usize, 0usize);
        if let Ok(_g) = self.enter() {
            // SAFETY: valid out-pointers.
            unsafe { cuMemGetInfo_v2(&mut free, &mut total) };
        }
        BackendInfo { name: "cuda".into(), device: self.device_name.clone(), memory_total: Some(total as u64), memory_free: Some(free as u64) }
    }

    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        let _g = self.enter()?;
        let numel: usize = shape.iter().product();
        let (dtype, bytes): (DType, Vec<u8>) = match data {
            HostData::Bf16(v) => (DType::BF16, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            HostData::F32(v) => (DType::F32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            HostData::U8(v) => (DType::U8, v.to_vec()),
        };
        if bytes.len() != numel * dsize(dtype) {
            return Err(Error::backend("upload: data doesn't match the shape"));
        }
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(self.upload_bytes(&bytes, true)?)))
    }

    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        let _g = self.enter()?;
        let v = &w.view;
        let bytes: std::borrow::Cow<[u8]> = match (v.dtype, dtype) {
            (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3 | StDtype::U8 | StDtype::U32, DType::U8) => std::borrow::Cow::Borrowed(v.bytes()),
            (StDtype::BF16, DType::F32) => std::borrow::Cow::Owned(v.to_f32()?.iter().flat_map(|x| x.to_le_bytes()).collect()),
            (from, to) => return Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        };
        // weights live for the model's lifetime: not pooled
        Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(self.upload_bytes(&bytes, false)?)))
    }

    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let _g = self.enter()?;
        let numel: usize = shape.iter().product();
        // caches are long-lived: not pooled
        let b = self.alloc_raw(numel * dsize(dtype), false)?;
        // SAFETY: b holds b.bytes bytes.
        check(unsafe { cuMemsetD8Async(b.ptr, 0, b.bytes, self.h.stream) }, "memset")?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn empty(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let _g = self.enter()?;
        self.new_tensor(dtype, shape, true)
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let _g = self.enter()?;
        let n = t.numel();
        let mut raw = vec![0u8; n * dsize(t.dtype)];
        if n > 0 {
            self.sync_stream()?;
            // SAFETY: the tensor holds at least that many bytes; the stream is drained.
            check(unsafe { cuMemcpyDtoH_v2(raw.as_mut_ptr() as *mut c_void, self.ptr(t)?, raw.len()) }, "copy from GPU")?;
        }
        Ok(match t.dtype {
            DType::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::U8 => raw.iter().map(|&b| b as f32).collect(),
        })
    }

    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        let _g = self.enter()?;
        self.copy_rows_locked(dst, dst_row, src, src_row, n)
    }

    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        refuse_unsupported_nvfp4(self, &experts)?;
        let _g = self.enter()?;
        if !experts.is_empty() && experts.iter().all(|e| [&e.gate, &e.up, &e.down].iter().all(|w| matches!(w, LinearWeight::Nvfp4 { .. }))) {
            return self.prepare_fp4(experts, None);
        }
        // NVFP4 gate/up with FP8 down projections: one block for every down
        // projection, its scales the size that block needs
        if let Some(b) = fp4_with_fp8_down(&experts) {
            return self.prepare_fp4(experts, Some(b));
        }
        let mut cols: [Vec<u64>; 6] = Default::default();
        let mut meta: Option<(usize, usize, [usize; 2])> = None;
        let mut all_fp8 = true;
        for e in &experts {
            for (i, lw) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                match lw {
                    LinearWeight::Fp8Block { w, scale, block } => {
                        cols[2 * i].push(self.ptr(w)?);
                        cols[2 * i + 1].push(self.ptr(scale)?);
                        if i == 0 && meta.is_none() {
                            meta = Some((w.shape[0], w.shape[1], *block));
                        }
                        // the packed kernels use one block for every
                        // projection: anything else (e.g. MXFP8 [1, 32]
                        // next to 128x128) runs unpacked, each weight with
                        // its own block
                        let (m, k) = (w.shape[0], w.shape[1]);
                        let fits = |b: [usize; 2]| block_ok(b) && scale.numel() >= m.div_ceil(b[0]) * k.div_ceil(b[1]);
                        if meta.is_some_and(|(_, _, b)| b != *block) || !fits(*block) {
                            all_fp8 = false;
                        }
                    }
                    _ => all_fp8 = false,
                }
            }
        }
        let packed = match (all_fp8, meta) {
            (true, Some((inter, hidden, block))) if hidden % 4 == 0 && inter % 4 == 0 && block[1] % 4 == 0 => {
                let up = |v: &Vec<u64>| -> Result<CudaBuf> {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    self.upload_bytes(&bytes, false)
                };
                Some(Arc::new(PackedExperts {
                    gate_w: up(&cols[0])?,
                    gate_s: up(&cols[1])?,
                    up_w: up(&cols[2])?,
                    up_s: up(&cols[3])?,
                    down_w: up(&cols[4])?,
                    down_s: up(&cols[5])?,
                    inter,
                    hidden,
                    block,
                }) as Arc<dyn std::any::Any + Send + Sync>)
            }
            _ => None,
        };
        Ok(ExpertSet { experts: Arc::new(experts), packed })
    }

    fn synchronize(&self) -> Result<()> {
        let _g = self.enter()?;
        self.sync_stream()
    }

    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let _g = self.enter()?;
        let (v, d) = shape2(table);
        if ids.iter().any(|&i| i as usize >= v) {
            return Err(Error::invalid("token id outside the embedding table"));
        }
        let idb = self.upload_u32(ids)?;
        let out = self.act(&[ids.len(), d])?;
        self.launch("embedding", (ids.len() as u32, 1), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(table)?), Arg::P(idb.ptr), Arg::I(ids.len() as i32), Arg::I(d as i32)])?;
        Ok(out)
    }

    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let out = self.act(&[n, w.out_features()])?;
        match gv_weight(w) {
            Some(t) if n <= SMALL_N && k % 256 == 0 => {
                self.gemv(self.ptr(x)?, k, n, k, &[self.wseg(t, w.out_features(), self.ptr(&out)?, w.out_features(), EPI_NONE, 0.0)?])?
            }
            _ => self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?)?,
        }
        Ok(out)
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 {
            return Err(Error::backend("rms_norm: columns not a multiple of the group"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "rms_norm",
            ((n * (c / group)) as u32, 1),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::I(c as i32), Arg::I(group as i32), Arg::I(w.numel() as i32), Arg::F(eps), Arg::I(unit_offset as i32)],
        )?;
        Ok(out)
    }

    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        let _g = self.enter()?;
        check_same_shape(x, z, "gated_rms_norm")?;
        let (n, c) = shape2(x);
        let out = self.act(&[n, c])?;
        self.launch(
            "gated_rms_norm",
            ((n * (c / group)) as u32, 1),
            128,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(z)?), Arg::P(self.ptr(w)?), Arg::I(c as i32), Arg::I(group as i32), Arg::I(w.numel() as i32), Arg::F(eps)],
        )?;
        Ok(out)
    }

    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        let _g = self.enter()?;
        let n = x.numel();
        let out = self.act(&x.shape)?;
        let (code, c) = match op {
            Unary::Silu => (0, 0.0),
            Unary::Sigmoid => (1, 0.0),
            Unary::Scale(c) => (2, c),
        };
        self.launch("unary", Self::grid_for(n), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::Z(n as u64), Arg::I(code), Arg::F(c)])?;
        Ok(out)
    }

    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        let _g = self.enter()?;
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
            Self::grid_for(total),
            256,
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(a)?),
                Arg::P(self.ptr(b)?),
                Arg::Z(total as u64),
                Arg::I(c as i32),
                Arg::I(if op == Binary::Add { 0 } else { 1 }),
                Arg::I(if bc == Broadcast::Same { 0 } else { 1 }),
            ],
        )?;
        Ok(out)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        let _g = self.enter()?;
        check_same_shape(gate, up, "swiglu")?;
        let n = gate.numel();
        let out = self.act(&gate.shape)?;
        self.launch("swiglu", Self::grid_for(n), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(gate)?), Arg::P(self.ptr(up)?), Arg::Z(n as u64)])?;
        Ok(out)
    }

    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if groups == 0 || (groups - 1) * stride + offset + len > c {
            return Err(Error::backend("strided_cols: out of range"));
        }
        let out = self.act(&[n, groups * len])?;
        self.launch(
            "strided_cols",
            Self::grid_for(n * groups * len),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::I(n as i32), Arg::I(c as i32), Arg::I(groups as i32), Arg::I(stride as i32), Arg::I(offset as i32), Arg::I(len as i32)],
        )?;
        Ok(out)
    }

    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, d) = shape2(x);
        let out = self.act(&[n, d * times])?;
        self.launch("tile_cols", Self::grid_for(n * d * times), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::I(n as i32), Arg::I(d as i32), Arg::I(times as i32)])?;
        Ok(out)
    }

    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        check_same_shape(x, w, "hc_mix")?;
        let (n, c) = shape2(x);
        let d = c / streams;
        let out = self.act(&[n, d])?;
        self.launch("hc_mix", Self::grid_for(n * d), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::I(n as i32), Arg::I(streams as i32), Arg::I(d as i32)])?;
        Ok(out)
    }

    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(hyper);
        let (d, s) = (h.cols(), iw.cols());
        if s * d != c || h.rows() != n || iw.rows() != n {
            return Err(Error::backend("hc_inject: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "hc_inject",
            Self::grid_for(n * c),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(hyper)?), Arg::P(self.ptr(h)?), Arg::P(self.ptr(iw)?), Arg::I(n as i32), Arg::I(s as i32), Arg::I(d as i32)],
        )?;
        Ok(out)
    }

    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        let (wc, k) = shape2(w);
        let hist = (k - 1) * dilation;
        if wc != c || state.cols() != c || state.rows() != hist {
            return Err(Error::backend("conv1d: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.conv_step(self.ptr(&out)?, self.ptr(x)?, c, self.ptr(w)?, self.ptr(state)?, 0, n, c, k, dilation, silu)?;
        Ok(out)
    }

    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        let _g = self.enter()?;
        check_same_shape(a, b, "deltanet_gates")?;
        let (n, h) = shape2(a);
        let g = self.new_tensor(DType::F32, &[n, h], true)?;
        let beta = self.act(&[n, h])?;
        self.launch(
            "deltanet_gates",
            Self::grid_for(n * h),
            256,
            &[Arg::P(self.ptr(&g)?), Arg::P(self.ptr(&beta)?), Arg::P(self.ptr(a)?), Arg::P(self.ptr(b)?), Arg::P(self.ptr(a_log)?), Arg::P(self.ptr(dt_bias)?), Arg::I(n as i32), Arg::I(h as i32)],
        )?;
        Ok((g, beta))
    }

    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(qkv);
        if dk != 128 || dv != 128 {
            return Err(Error::backend(format!("the CUDA delta-rule kernel supports head size 128 (got key {dk}, value {dv})")));
        }
        if c != 2 * hk * dk + hv * dv || state.numel() != hv * dk * dv {
            return Err(Error::backend("delta_rule: shapes don't fit"));
        }
        let out = self.act(&[n, hv * dv])?;
        self.launch(
            "delta_rule_128",
            (hv as u32, 1),
            128,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(qkv)?), Arg::P(self.ptr(g)?), Arg::P(self.ptr(beta)?), Arg::P(self.ptr(state)?), Arg::I(n as i32), Arg::I(hk as i32), Arg::I(hv as i32), Arg::I(dv as i32)],
        )?;
        Ok(out)
    }

    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if positions.len() != n || c % head_dim != 0 || inv_freq.len() * 2 != rot_dim {
            return Err(Error::backend("rope: shapes don't fit"));
        }
        let pb = self.upload_u32(positions)?;
        let fb = self.const_f32(inv_freq)?;
        let out = self.act(&[n, c])?;
        self.launch(
            "rope",
            Self::grid_for(n * c),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(pb.ptr), Arg::P(fb.ptr), Arg::I(n as i32), Arg::I((c / head_dim) as i32), Arg::I(head_dim as i32), Arg::I(rot_dim as i32)],
        )?;
        Ok(out)
    }

    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if group == 0 || n % group != 0 {
            return Err(Error::backend("mean_rows: rows not a multiple of the group"));
        }
        let out = self.act(&[n / group, c])?;
        self.launch("mean_rows", Self::grid_for(n / group * c), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::I((n / group) as i32), Arg::I(c as i32), Arg::I(group as i32)])?;
        Ok(out)
    }

    fn concat_cols(&self, parts: &[&Tensor]) -> Result<Tensor> {
        let _g = self.enter()?;
        let first = parts.first().ok_or_else(|| Error::backend("concat_cols: nothing to join"))?;
        let n = first.rows();
        if parts.iter().any(|t| t.rows() != n || t.dtype != DType::BF16) {
            return Err(Error::backend("concat_cols: parts need the same rows, bf16"));
        }
        let total: usize = parts.iter().map(|t| t.cols()).sum();
        let out = self.act(&[n, total])?;
        let mut col = 0;
        for t in parts {
            let c = t.cols();
            self.launch("concat_part", Self::grid_for(n * c), 256, &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(t)?), Arg::I(n as i32), Arg::I(c as i32), Arg::I(total as i32), Arg::I(col as i32)])?;
            col += c;
        }
        Ok(out)
    }

    fn block_conv2(&self, x: &Tensor, base: &Tensor, dk: &Tensor, col: usize, group: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 || base.numel() != 2 * c || dk.rows() != n || dk.cols() < col + 2 * (c / group) {
            return Err(Error::backend("block_conv2: shapes don't fit"));
        }
        if [x.dtype, base.dtype, dk.dtype].iter().any(|&d| d != DType::BF16) {
            return Err(Error::backend("block_conv2: bf16 only"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "block_conv2",
            Self::grid_for(n * c),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(base)?), Arg::P(self.ptr(dk)?), Arg::I(n as i32), Arg::I(c as i32), Arg::I(dk.cols() as i32), Arg::I(col as i32), Arg::I(group as i32)],
        )?;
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
        let _g = self.enter()?;
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || queries.len() != n {
            return Err(Error::backend("attention: shapes don't fit"));
        }
        let out = self.act(&[n, qc])?;
        self.attn_into(self.ptr(&out)?, self.ptr(q)?, 0, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale)?;
        Ok(out)
    }

    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || keys.cols() != head_dim || num_groups > keys.rows() {
            return Err(Error::backend("index_scores: shapes don't fit"));
        }
        let out = self.new_tensor(DType::F32, &[n, num_groups], true)?;
        let warps = n * num_groups;
        self.launch(
            "index_scores",
            ((warps * 32).div_ceil(256) as u32, 1),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(q)?), Arg::P(self.ptr(keys)?), Arg::I(n as i32), Arg::I(num_groups as i32), Arg::I(heads as i32), Arg::I(head_dim as i32)],
        )?;
        Ok(out)
    }

    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, d) = shape2(x);
        let pe = experts
            .packed
            .as_ref()
            .and_then(|p| p.downcast_ref::<PackedExperts>())
            .ok_or_else(|| Error::backend("this CUDA path needs FP8 experts (Qwen's official FP8 checkpoint); NVFP4 experts run through the fused MoE op"))?;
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
            check(unsafe { cuMemsetD8Async(self.ptr(&out)?, 0, n * d * 2, self.h.stream) }, "memset")?;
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
        let y = self.alloc_raw(r * d * 2, true)?;
        if r <= 64 {
            // Decoding: read the FP8 experts directly, one warp per output row.
            let rows: Vec<u32> = routes.iter().map(|rt| rt.token).collect();
            let exps: Vec<u32> = routes.iter().map(|rt| rt.expert).collect();
            let rowb = self.upload_u32(&rows)?;
            let expb = self.upload_u32(&exps)?;
            let ident: Vec<u32> = (0..r as u32).collect();
            let identb = self.upload_u32(&ident)?;
            let g = self.alloc_raw(r * inter * 2, true)?;
            let u = self.alloc_raw(r * inter * 2, true)?;
            let a = self.alloc_raw(r * inter * 2, true)?;
            let b = pe.block;
            let gemv = |out: u64, xp: u64, rowp: u64, wp: &CudaBuf, sp: &CudaBuf, m: usize, k: usize| {
                self.launch(
                    "fp8_route_gemv",
                    (m.div_ceil(8) as u32, r as u32),
                    256,
                    &[Arg::P(out), Arg::P(xp), Arg::P(rowp), Arg::P(expb.ptr), Arg::P(wp.ptr), Arg::P(sp.ptr), Arg::I(m as i32), Arg::I(k as i32), Arg::I(b[0] as i32), Arg::I(b[1] as i32), Arg::I(k as i32)],
                )
            };
            gemv(g.ptr, self.ptr(x)?, rowb.ptr, &pe.gate_w, &pe.gate_s, inter, d)?;
            gemv(u.ptr, self.ptr(x)?, rowb.ptr, &pe.up_w, &pe.up_s, inter, d)?;
            self.launch("swiglu", Self::grid_for(r * inter), 256, &[Arg::P(a.ptr), Arg::P(g.ptr), Arg::P(u.ptr), Arg::Z((r * inter) as u64)])?;
            gemv(y.ptr, a.ptr, identb.ptr, &pe.down_w, &pe.down_s, d, inter)?;
        } else {
            // Prompt reading: one expert at a time, expanded to bf16, cuBLAS.
            let mut by_expert: Vec<Vec<u32>> = vec![Vec::new(); ne];
            for (i, rt) in routes.iter().enumerate() {
                by_expert[rt.expert as usize].push(i as u32);
            }
            let wg = self.alloc_raw(inter * d * 2, true)?;
            let wu = self.alloc_raw(inter * d * 2, true)?;
            let wd = self.alloc_raw(inter * d * 2, true)?;
            for (e, rs) in by_expert.iter().enumerate() {
                if rs.is_empty() {
                    continue;
                }
                let te = rs.len();
                let toks: Vec<u32> = rs.iter().map(|&ri| routes[ri as usize].token).collect();
                let tb = self.upload_u32(&toks)?;
                let rb = self.upload_u32(rs)?;
                let xe = self.alloc_raw(te * d * 2, true)?;
                self.launch("gather_rows", (te as u32, 1), 256, &[Arg::P(xe.ptr), Arg::P(self.ptr(x)?), Arg::P(tb.ptr), Arg::I(te as i32), Arg::I(d as i32)])?;
                let ex = &experts.experts[e];
                for (lw, buf) in [(&ex.gate, &wg), (&ex.up, &wu), (&ex.down, &wd)] {
                    if let LinearWeight::Fp8Block { w, scale, block } = lw {
                        self.dequant(w, scale, *block, buf.ptr)?;
                    }
                }
                let g = self.alloc_raw(te * inter * 2, true)?;
                let u = self.alloc_raw(te * inter * 2, true)?;
                let a = self.alloc_raw(te * inter * 2, true)?;
                let ye = self.alloc_raw(te * d * 2, true)?;
                self.gemm(xe.ptr, te, d, wg.ptr, inter, g.ptr)?;
                self.gemm(xe.ptr, te, d, wu.ptr, inter, u.ptr)?;
                self.launch("swiglu", Self::grid_for(te * inter), 256, &[Arg::P(a.ptr), Arg::P(g.ptr), Arg::P(u.ptr), Arg::Z((te * inter) as u64)])?;
                self.gemm(a.ptr, te, inter, wd.ptr, d, ye.ptr)?;
                self.launch("scatter_rows", (te as u32, 1), 256, &[Arg::P(y.ptr), Arg::P(ye.ptr), Arg::P(rb.ptr), Arg::I(te as i32), Arg::I(d as i32)])?;
            }
        }
        let offb = self.upload_u32(&tok_off)?;
        let trb = self.upload_u32(&tok_routes)?;
        let wb = self.upload_f32(&weights)?;
        self.launch(
            "moe_combine",
            Self::grid_for(n * d),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(y.ptr), Arg::P(offb.ptr), Arg::P(trb.ptr), Arg::P(wb.ptr), Arg::I(n as i32), Arg::I(d as i32)],
        )?;
        Ok(out)
    }

    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        let _g = self.enter()?;
        check_same_shape(k, q, "ple_gate")?;
        let (n, c) = shape2(k);
        let d = value.cols();
        if d * streams != c || value.rows() != n {
            return Err(Error::backend("ple_gate: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        self.launch(
            "ple_gate",
            ((n * streams) as u32, 1),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(k)?), Arg::P(self.ptr(q)?), Arg::P(self.ptr(value)?), Arg::I(streams as i32), Arg::I(d as i32)],
        )?;
        Ok(out)
    }

    // ------------------------------------------------------------ fused block ops

    fn hc_read(&self, hs: &Tensor, p: &fused::HcParams) -> Result<(Tensor, Option<Tensor>)> {
        let n = hs.rows();
        let (down, up) = (gv_weight(p.down), gv_weight(p.up));
        let inject = p.inject.map(gv_weight);
        let c = p.streams * p.dim;
        let fits = n <= SMALL_N
            && hs.cols() == c
            && c % 256 == 0
            && down.is_some_and(|t| t.cols() == c)
            && up.is_some_and(|t| t.cols() % 256 == 0 && t.rows() == c && down.is_some_and(|d| d.rows() == t.cols()))
            && inject.is_none_or(|i| i.is_some());
        if !fits {
            return fused::hc_read(self, hs, p);
        }
        let _g = self.enter()?;
        self.hc_read_small(hs, p, down.unwrap(), up.unwrap(), inject.flatten())
    }

    fn deltanet(&self, x: &Tensor, p: &fused::DeltaNetParams, conv_state: &Tensor, rec: &Tensor) -> Result<Tensor> {
        self.deltanet_impl(x, p, conv_state, rec, None)
    }

    /// One token per sequence: projections and the output projection over
    /// all rows at once (each weight read once), the conv and recurrence per
    /// row with that sequence's states. The kernels are the ones a single
    /// row takes, so each row's result is the same as decoding it alone.
    fn deltanet_rows(&self, x: &Tensor, p: &fused::DeltaNetParams, states: &[(&Tensor, &Tensor)]) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let cdim = 2 * p.hk * p.dk + p.hv * p.dv;
        let vd = p.hv * p.dv;
        let ws = [p.in_qkv, p.in_z, p.in_b, p.in_a].map(gv_weight);
        let ok = states.len() == n
            && n <= SMALL_N
            && d % 256 == 0
            && vd % 256 == 0
            && ws.iter().all(Option::is_some)
            && gv_weight(p.out).is_some()
            && p.dk == 128
            && p.dv == 128
            && p.hv % p.hk == 0
            && p.conv.shape == [cdim, p.conv.shape[1]]
            && p.norm.numel() == p.dv
            && states.iter().all(|(c, r)| c.rows() == p.conv.shape[1] - 1 && c.cols() == cdim && r.numel() == p.hv * p.dk * p.dv && r.dtype == DType::F32);
        if !ok {
            return fused::per_row(self, x, states.len(), &mut |i, r| self.deltanet(r, p, states[i].0, states[i].1));
        }
        let _g = self.enter()?;
        let qkv = self.act(&[n, cdim])?;
        let z = self.act(&[n, vd])?;
        let b = self.act(&[n, p.hv])?;
        let a = self.act(&[n, p.hv])?;
        let segs = [
            self.wseg(ws[0].unwrap(), cdim, self.ptr(&qkv)?, cdim, EPI_NONE, 0.0)?,
            self.wseg(ws[1].unwrap(), vd, self.ptr(&z)?, vd, EPI_NONE, 0.0)?,
            self.wseg(ws[2].unwrap(), p.hv, self.ptr(&b)?, p.hv, EPI_NONE, 0.0)?,
            self.wseg(ws[3].unwrap(), p.hv, self.ptr(&a)?, p.hv, EPI_NONE, 0.0)?,
        ];
        self.gemv(self.ptr(x)?, d, n, d, &segs)?;
        let qc = self.act(&[n, cdim])?;
        let o = self.act(&[n, vd])?;
        let row = |t: &Tensor, i: usize, cols: usize| -> Result<u64> { Ok(self.ptr(t)? + (i * cols * 2) as u64) };
        for (i, (conv_state, rec)) in states.iter().enumerate() {
            self.conv_step(row(&qc, i, cdim)?, row(&qkv, i, cdim)?, cdim, self.ptr(p.conv)?, self.ptr(conv_state)?, 0, 1, cdim, p.conv.shape[1], 1, true)?;
            self.launch(
                "dn_fused_128",
                (p.hv as u32, 1),
                128,
                &[
                    Arg::P(row(&o, i, vd)?),
                    Arg::P(row(&qc, i, cdim)?),
                    Arg::I(cdim as i32),
                    Arg::P(row(&z, i, vd)?),
                    Arg::I(vd as i32),
                    Arg::P(row(&a, i, p.hv)?),
                    Arg::P(row(&b, i, p.hv)?),
                    Arg::I(p.hv as i32),
                    Arg::P(self.ptr(p.a_log)?),
                    Arg::P(self.ptr(p.dt_bias)?),
                    Arg::P(self.ptr(p.norm)?),
                    Arg::P(self.ptr(rec)?),
                    Arg::P(0),
                    Arg::I(1),
                    Arg::I(p.hk as i32),
                    Arg::I(p.hv as i32),
                    Arg::F(p.eps),
                ],
            )?;
        }
        let t = gv_weight(p.out).unwrap();
        let out = self.act(&[n, t.rows()])?;
        self.gemv(self.ptr(&o)?, vd, n, vd, &[self.wseg(t, t.rows(), self.ptr(&out)?, t.rows(), EPI_NONE, 0.0)?])?;
        Ok(out)
    }

    fn deltanet_ckpt(&self, x: &Tensor, p: &fused::DeltaNetParams, conv_state: &Tensor, rec: &Tensor, conv_ck: &Tensor, rec_ck: &Tensor) -> Result<Tensor> {
        let (n, hist) = (x.rows(), conv_state.rows());
        if n < 2 || conv_ck.shape != [(n - 1) * hist, conv_state.cols()] || rec_ck.dtype != DType::F32 || rec_ck.numel() != (n - 1) * rec.numel() || conv_ck.dtype != conv_state.dtype {
            return fused::deltanet_ckpt(self, x, p, conv_state, rec, conv_ck, rec_ck);
        }
        self.deltanet_impl(x, p, conv_state, rec, Some((conv_ck, rec_ck)))
    }

    fn native_deltanet_ckpt(&self) -> bool {
        true
    }

    /// Decode-sized batches (up to SMALL_N rows) use the small-batch
    /// kernels, whose per-row arithmetic doesn't depend on the batch
    /// (tests/reference.rs: small_batches_are_batch_invariant and
    /// mtp_matches_greedy).
    fn batch_invariant(&self) -> bool {
        true
    }

    fn argmax_rows(&self, x: &Tensor) -> Result<Vec<u32>> {
        let (n, c) = shape2(x);
        if x.dtype != DType::BF16 {
            let v = self.to_host_f32(x)?;
            return Ok((0..n).map(|r| squatchserve_core::sampling::argmax(&v[r * c..(r + 1) * c])).collect());
        }
        let _g = self.enter()?;
        let out = self.alloc_raw(n * 4, true)?;
        let parts = c.div_ceil(4096).clamp(1, 128);
        let per = c.div_ceil(parts);
        let pv = self.alloc_raw(n * parts * 4, true)?;
        let pi = self.alloc_raw(n * parts * 4, true)?;
        self.launch3("argmax_part", (parts as u32, n as u32, 1), 256, &[Arg::P(pv.ptr), Arg::P(pi.ptr), Arg::P(self.ptr(x)?), Arg::I(c as i32), Arg::I(per as i32)])?;
        self.launch("argmax_final", (n as u32, 1), 32, &[Arg::P(out.ptr), Arg::P(pv.ptr), Arg::P(pi.ptr), Arg::I(parts as i32)])?;
        let mut v = vec![0i32; n];
        self.sync_stream()?;
        // SAFETY: `out` holds n i32 written by the kernel above; the stream is drained.
        check(unsafe { cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut std::ffi::c_void, out.ptr, n * 4) }, "argmax copy")?;
        Ok(v.into_iter().map(|i| i as u32).collect())
    }

    fn moe(&self, x: &Tensor, p: &fused::MoeParams) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let pe = Packed::of(p.experts);
        let ne = p.router.out_features();
        let k = p.top_k;
        let shared = [p.router, p.sh_gate, p.sh_up, p.sh_gate_w, p.sh_down].map(gv_weight);
        // the shared down projection is read by the routed down kernel: bf16 always,
        // NVFP4 only by moe_down_fp4
        let sh_down_ok = match shared[4] {
            Some(GvW::Bf16(_)) => true,
            Some(GvW::Fp4 { .. }) => matches!(pe, Some(Packed::Fp4(q)) if q.down8.is_none()) && p.sh_down.in_features() % 256 == 0,
            // the routed down kernels have no FP8 shared-expert read
            Some(GvW::Fp8 { .. }) | None => false,
        };
        let small_ok = n <= SMALL_N
            && d % 512 == 0
            && ne <= 1024
            && (1..=32).contains(&k)
            && shared.iter().all(Option::is_some)
            && sh_down_ok
            && p.sh_down.in_features() == p.sh_gate.out_features()
            && p.sh_down.out_features() == d
            && pe.is_some_and(|pe| pe.hidden() == d && pe.small_ok() && pe.inter() == p.sh_gate.out_features())
            && p.experts.experts.len() == ne;
        if !small_ok {
            let grouped_ok = n > SMALL_N
                && ne <= 1024
                && (1..=32).contains(&k)
                && bf16_ptr(p.router).is_some()
                && p.experts.experts.len() == ne
                && pe.is_some_and(|pe| pe.hidden() == d && pe.grouped_ok());
            if grouped_ok {
                let routed = {
                    let _g = self.enter()?;
                    self.moe_grouped(x, p, pe.unwrap())?
                };
                return fused::moe_shared_add(self, x, p, &routed);
            }
            // NVFP4 + FP8 down layers run only in the two packed paths above (the
            // generic path below needs FP8 experts): say why, not "needs FP8 experts"
            if matches!(pe, Some(Packed::Fp4(q)) if q.down8.is_some()) {
                return Err(Error::backend(
                    "moe: this layer's NVFP4 gate/up + FP8 down experts need a bf16 shared-expert down projection, a gemv-readable router and shared gate/up, and sizes that are multiples of 512 (decode) / 64 (prompt)",
                ));
            }
            return fused::moe(self, x, p);
        }
        let pe = pe.unwrap();
        let _g = self.enter()?;
        let si = p.sh_gate.out_features();
        let logits = self.act(&[n, ne])?;
        let gsh = self.act(&[n, si])?;
        let ush = self.act(&[n, si])?;
        let sg = self.act(&[n, 1])?;
        let segs = [
            self.wseg(shared[0].unwrap(), ne, self.ptr(&logits)?, ne, EPI_NONE, 0.0)?,
            self.wseg(shared[1].unwrap(), si, self.ptr(&gsh)?, si, EPI_NONE, 0.0)?,
            self.wseg(shared[2].unwrap(), si, self.ptr(&ush)?, si, EPI_NONE, 0.0)?,
            self.wseg(shared[3].unwrap(), 1, self.ptr(&sg)?, 1, EPI_SIGMOID, 0.0)?,
        ];
        self.gemv(self.ptr(x)?, d, n, d, &segs)?;
        let eb = self.alloc_raw(n * k * 4, true)?;
        let wb = self.alloc_raw(n * k * 4, true)?;
        self.launch(
            "moe_topk",
            (n.div_ceil(8) as u32, 1),
            256,
            &[Arg::P(eb.ptr), Arg::P(wb.ptr), Arg::P(self.ptr(&logits)?), Arg::I(ne as i32), Arg::I(n as i32), Arg::I(ne as i32), Arg::I(k as i32), Arg::I(p.normalize as i32)],
        )?;
        let inter = pe.inter();
        let a = self.alloc_raw(n * k * inter * 2, true)?;
        let head = [Arg::P(a.ptr), Arg::P(self.ptr(x)?), Arg::I(d as i32), Arg::P(eb.ptr), Arg::I(k as i32)];
        let (gu_name, gu_tail): (&'static str, Vec<Arg>) = match pe {
            Packed::Fp8(q) => (
                "moe_gateup_fp8",
                vec![Arg::P(q.gate_w.ptr), Arg::P(q.gate_s.ptr), Arg::P(q.up_w.ptr), Arg::P(q.up_s.ptr), Arg::I(inter as i32), Arg::I(d as i32), Arg::I(q.block[0] as i32), Arg::I(q.block[1] as i32)],
            ),
            Packed::Fp4(q) => (
                "moe_gateup_fp4",
                vec![Arg::P(q.gate_w.ptr), Arg::P(q.gate_s.ptr), Arg::P(q.up_w.ptr), Arg::P(q.up_s.ptr), Arg::P(q.gate_g.ptr), Arg::P(q.up_g.ptr), Arg::I(inter as i32), Arg::I(d as i32)],
            ),
        };
        let gu_args: Vec<Arg> = head.into_iter().chain(gu_tail).collect();
        self.launch(gu_name, (inter.div_ceil(8) as u32, (n * k) as u32), 256, &gu_args)?;
        let y = self.act(&[n, d])?;
        let (dn_name, dn_w): (&'static str, Vec<Arg>) = match pe {
            Packed::Fp8(q) => ("moe_down_fp8", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(q.block[0] as i32), Arg::I(q.block[1] as i32)]),
            Packed::Fp4(q) if q.down8.is_some() => {
                let b = q.down8.unwrap();
                ("moe_down_fp8", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::I(d as i32), Arg::I(inter as i32), Arg::I(b[0] as i32), Arg::I(b[1] as i32)])
            }
            Packed::Fp4(q) => ("moe_down_fp4", vec![Arg::P(q.down_w.ptr), Arg::P(q.down_s.ptr), Arg::P(q.down_g.ptr), Arg::I(d as i32), Arg::I(inter as i32)]),
        };
        let (sh_w, sh_tail) = match shared[4].unwrap() {
            GvW::Bf16(t) => (self.ptr(t)?, vec![]),
            GvW::Fp4 { w, s, g } => (self.ptr(w)?, vec![Arg::P(self.ptr(s)?), Arg::F(g)]),
            GvW::Fp8 { .. } => return Err(Error::backend("moe: an FP8 shared-expert down projection is not read by the fused MoE op")),
        };
        // moe_down_fp4 always takes the two NVFP4 shared-expert arguments (null: bf16)
        let sh_tail = if dn_name == "moe_down_fp4" && sh_tail.is_empty() { vec![Arg::P(0), Arg::F(0.0)] } else { sh_tail };
        let dn_args: Vec<Arg> = [Arg::P(self.ptr(&y)?), Arg::P(a.ptr), Arg::P(eb.ptr), Arg::P(wb.ptr), Arg::I(k as i32)]
            .into_iter()
            .chain(dn_w)
            .chain([
                Arg::P(sh_w),
                Arg::P(self.ptr(&gsh)?),
                Arg::P(self.ptr(&ush)?),
                Arg::I(si as i32),
                Arg::P(self.ptr(&sg)?),
                Arg::I(1),
                Arg::I(n as i32),
            ])
            .chain(sh_tail)
            .collect();
        self.launch(dn_name, ((n * d * 32).div_ceil(256) as u32, 1), 256, &dn_args)?;
        Ok(y)
    }

    /// One token per sequence: the projections over all rows at once, then
    /// per row (its own caches) the v-cache write and attn_prep, as a
    /// single row would run them.
    fn attn_project_rows(&self, x: &Tensor, p: &fused::AttnParams, positions: &[u32], caches: &[(&Tensor, &Tensor, &Tensor)]) -> Result<(Tensor, Tensor, Tensor)> {
        let (n, d) = shape2(x);
        let (h, hkv, hd, hi, di) = (p.heads, p.kv_heads, p.head_dim, p.idx_heads, p.idx_dim);
        let ws = [p.q, p.k, p.v, p.idx_qk].map(gv_weight);
        let ok = positions.len() == n
            && caches.len() == n
            && n <= SMALL_N
            && d % 256 == 0
            && ws.iter().all(Option::is_some)
            && hd <= 512
            && di <= 512
            && p.rot_dim <= hd.min(di)
            && p.inv_freq.len() * 2 == p.rot_dim
            && p.q.out_features() == 2 * h * hd
            && p.k.out_features() == hkv * hd
            && p.v.out_features() == hkv * hd
            && p.idx_qk.out_features() == (hi + 1) * di
            && caches.iter().zip(positions).all(|((kc, vc, ir), &pos)| {
                kc.cols() == hkv * hd && vc.cols() == hkv * hd && ir.cols() == di && (pos as usize) < kc.rows().min(vc.rows()).min(ir.rows())
            });
        if !ok {
            return Backend::attn_project_rows_default(self, x, p, positions, caches);
        }
        let _g = self.enter()?;
        let (qw, kw, iw) = (2 * h * hd, hkv * hd, (hi + 1) * di);
        let qg = self.act(&[n, qw])?;
        let kraw = self.act(&[n, kw])?;
        let vraw = self.act(&[n, kw])?;
        let qk = self.act(&[n, iw])?;
        let segs = [
            self.wseg(ws[0].unwrap(), qw, self.ptr(&qg)?, qw, EPI_NONE, 0.0)?,
            self.wseg(ws[1].unwrap(), kw, self.ptr(&kraw)?, kw, EPI_NONE, 0.0)?,
            self.wseg(ws[2].unwrap(), kw, self.ptr(&vraw)?, kw, EPI_NONE, 0.0)?,
            self.wseg(ws[3].unwrap(), iw, self.ptr(&qk)?, iw, EPI_NONE, 0.0)?,
        ];
        self.gemv(self.ptr(x)?, d, n, d, &segs)?;
        let q = self.act(&[n, h * hd])?;
        let gate = self.act(&[n, h * hd])?;
        let iq = self.act(&[n, hi * di])?;
        let fb = self.const_f32(p.inv_freq)?;
        let pb = self.upload_u32(positions)?;
        let row = |t: &Tensor, i: usize, cols: usize| -> Result<u64> { Ok(self.ptr(t)? + (i * cols * 2) as u64) };
        for (i, (kc, vc, ir)) in caches.iter().enumerate() {
            let pos = positions[i] as usize;
            self.copy_rows_locked(vc, pos, &vraw, i, 1)?;
            self.launch(
                "attn_prep",
                ((h + hkv + hi + 1) as u32, 1),
                128,
                &[
                    Arg::P(row(&q, i, h * hd)?),
                    Arg::P(row(&gate, i, h * hd)?),
                    Arg::P(row(&iq, i, hi * di)?),
                    Arg::P(row(&qg, i, qw)?),
                    Arg::I(qw as i32),
                    Arg::P(row(&kraw, i, kw)?),
                    Arg::I(kw as i32),
                    Arg::P(row(&qk, i, iw)?),
                    Arg::I(iw as i32),
                    Arg::P(self.ptr(kc)?),
                    Arg::P(self.ptr(ir)?),
                    Arg::P(self.ptr(p.q_norm)?),
                    Arg::P(self.ptr(p.k_norm)?),
                    Arg::P(self.ptr(p.idx_q_norm)?),
                    Arg::P(pb.ptr + (i * 4) as u64),
                    Arg::P(fb.ptr),
                    Arg::I(pos as i32),
                    Arg::I(h as i32),
                    Arg::I(hkv as i32),
                    Arg::I(hd as i32),
                    Arg::I(hi as i32),
                    Arg::I(di as i32),
                    Arg::I(p.rot_dim as i32),
                    Arg::F(p.eps),
                ],
            )?;
        }
        Ok((q, gate, iq))
    }

    fn attn_project(&self, x: &Tensor, p: &fused::AttnParams, positions: &[u32], p0: usize, kc: &Tensor, vc: &Tensor, idx_raw: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (n, d) = shape2(x);
        let (h, hkv, hd, hi, di) = (p.heads, p.kv_heads, p.head_dim, p.idx_heads, p.idx_dim);
        let fits = positions.len() == n
            && hd <= 512
            && di <= 512
            && p.rot_dim <= hd.min(di)
            && p.inv_freq.len() * 2 == p.rot_dim
            && p.q.out_features() == 2 * h * hd
            && p.k.out_features() == hkv * hd
            && p.v.out_features() == hkv * hd
            && p.idx_qk.out_features() == (hi + 1) * di
            && kc.cols() == hkv * hd
            && vc.cols() == hkv * hd
            && idx_raw.cols() == di
            && p0 + n <= kc.rows().min(vc.rows()).min(idx_raw.rows());
        if !fits {
            return fused::attn_project(self, x, p, positions, p0, kc, vc, idx_raw);
        }
        let _g = self.enter()?;
        let qg = self.act(&[n, 2 * h * hd])?;
        let kraw = self.act(&[n, hkv * hd])?;
        let qk = self.act(&[n, (hi + 1) * di])?;
        let vdst = self.ptr(vc)? + (p0 * hkv * hd * 2) as u64;
        let ws = [p.q, p.k, p.v, p.idx_qk].map(gv_weight);
        if n <= SMALL_N && d % 256 == 0 && ws.iter().all(Option::is_some) {
            let segs = [
                self.wseg(ws[0].unwrap(), 2 * h * hd, self.ptr(&qg)?, 2 * h * hd, EPI_NONE, 0.0)?,
                self.wseg(ws[1].unwrap(), hkv * hd, self.ptr(&kraw)?, hkv * hd, EPI_NONE, 0.0)?,
                self.wseg(ws[2].unwrap(), hkv * hd, vdst, hkv * hd, EPI_NONE, 0.0)?,
                self.wseg(ws[3].unwrap(), (hi + 1) * di, self.ptr(&qk)?, (hi + 1) * di, EPI_NONE, 0.0)?,
            ];
            self.gemv(self.ptr(x)?, d, n, d, &segs)?;
        } else {
            self.linear_into(self.ptr(x)?, n, p.q, self.ptr(&qg)?)?;
            self.linear_into(self.ptr(x)?, n, p.k, self.ptr(&kraw)?)?;
            self.linear_into(self.ptr(x)?, n, p.v, vdst)?;
            self.linear_into(self.ptr(x)?, n, p.idx_qk, self.ptr(&qk)?)?;
        }
        let q = self.act(&[n, h * hd])?;
        let gate = self.act(&[n, h * hd])?;
        let iq = self.act(&[n, hi * di])?;
        let pb = self.upload_u32(positions)?;
        let fb = self.const_f32(p.inv_freq)?;
        self.launch(
            "attn_prep",
            ((n * (h + hkv + hi + 1)) as u32, 1),
            128,
            &[
                Arg::P(self.ptr(&q)?),
                Arg::P(self.ptr(&gate)?),
                Arg::P(self.ptr(&iq)?),
                Arg::P(self.ptr(&qg)?),
                Arg::I((2 * h * hd) as i32),
                Arg::P(self.ptr(&kraw)?),
                Arg::I((hkv * hd) as i32),
                Arg::P(self.ptr(&qk)?),
                Arg::I(((hi + 1) * di) as i32),
                Arg::P(self.ptr(kc)?),
                Arg::P(self.ptr(idx_raw)?),
                Arg::P(self.ptr(p.q_norm)?),
                Arg::P(self.ptr(p.k_norm)?),
                Arg::P(self.ptr(p.idx_q_norm)?),
                Arg::P(pb.ptr),
                Arg::P(fb.ptr),
                Arg::I(p0 as i32),
                Arg::I(h as i32),
                Arg::I(hkv as i32),
                Arg::I(hd as i32),
                Arg::I(hi as i32),
                Arg::I(di as i32),
                Arg::I(p.rot_dim as i32),
                Arg::F(p.eps),
            ],
        )?;
        Ok((q, gate, iq))
    }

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
        let _g = self.enter()?;
        check_same_shape(q, gate, "attention_gated")?;
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || queries.len() != n {
            return Err(Error::backend("attention: shapes don't fit"));
        }
        let out = self.act(&[n, qc])?;
        self.attn_into(self.ptr(&out)?, self.ptr(q)?, self.ptr(gate)?, k_cache, v_cache, queries, heads, kv_heads, head_dim, group_size, scale)?;
        Ok(out)
    }

    /// The indexer's selection on the GPU (idx_select): the same key lists
    /// as the host default, without copying the scores back.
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
        let _g = self.enter()?;
        check_same_shape(q, gate, "attention_indexed")?;
        let (n, qc) = shape2(q);
        let (sn, ldm) = shape2(scores);
        if qc != heads * head_dim || positions.len() != n || sn != n || scores.dtype != DType::F32 {
            return Err(Error::backend("attention_indexed: shapes don't fit"));
        }
        if hd_ok(head_dim, heads, kv_heads).is_err() || group_size == 0 || budget_groups == 0 {
            return Err(Error::backend("attention_indexed: unsupported sizes"));
        }
        let mut lens = Vec::with_capacity(n);
        let mut off = vec![0u32];
        for &p in positions {
            let p = p as usize;
            let cg = (p + 1) / group_size;
            if p >= k_cache.rows() || cg > ldm {
                return Err(Error::backend("attention_indexed: key outside the cache or the scores"));
            }
            let len = if cg <= budget_groups { p + 1 } else { budget_groups * group_size + (p + 1 - cg * group_size) };
            lens.push(len);
            let next = *off.last().unwrap_or(&0) as usize + len;
            off.push(u32::try_from(next).map_err(|_| Error::backend("attention_indexed: too many keys"))?);
        }
        let total = *off.last().unwrap_or(&0) as usize;
        let ob = self.upload_u32(&off)?;
        let pb = self.upload_u32(positions)?;
        let kb = self.alloc_raw(total.max(1) * 4, true)?;
        self.launch(
            "idx_select",
            (n as u32, 1),
            256,
            &[Arg::P(kb.ptr), Arg::P(ob.ptr), Arg::P(self.ptr(scores)?), Arg::P(pb.ptr), Arg::I(ldm as i32), Arg::I(budget_groups as i32), Arg::I(group_size as i32)],
        )?;
        let out = self.act(&[n, qc])?;
        self.attn_launch(self.ptr(&out)?, self.ptr(q)?, self.ptr(gate)?, k_cache, v_cache, positions, &lens, Some(&kb), Some(&ob), heads, kv_heads, head_dim, scale)?;
        Ok(out)
    }
}

fn hd_ok(hd: usize, heads: usize, kv_heads: usize) -> Result<()> {
    if hd % 32 != 0 || hd > 512 || kv_heads == 0 || heads % kv_heads != 0 || heads / kv_heads > 32 {
        return Err(Error::backend("attention: head size must be a multiple of 32 (at most 512), at most 32 query heads per key head"));
    }
    Ok(())
}
