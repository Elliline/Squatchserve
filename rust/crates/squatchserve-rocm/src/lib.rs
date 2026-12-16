//! SquatchServe's ROCm backend (AMD GPUs through HIP; written and checked on
//! Halo's Strix Halo, gfx1151). Ported from the CUDA backend.
//!
//! - Kernels: `kernels/kernels.hip`, compiled to a code object by build.rs
//!   (hipcc, or the checked-in prebuilt one) and loaded with the HIP module API.
//! - The HIP runtime and rocBLAS are opened at run time (dlopen; see ffi.rs).
//! - Decoding (up to 8 rows): our own GEMV kernels (bf16, FP8, int8/int4).
//! - Prompts: rocBLAS (bf16 in, float32 accumulate, bf16 out) for linears;
//!   the experts use `gemm_t64`, one grouped launch per projection.
//! - FP8 experts stay FP8 on the GPU (31 GB instead of 63 GB); kernels turn
//!   each value into the exact bf16 the reference uses. Routing happens on
//!   the GPU while decoding (`moe_route`).
//! - Memory: a simple caching pool, so the many small activation buffers of
//!   a forward pass are reused instead of allocated each time.
//!
//! All calls are serialized by one lock (the engine runs one forward pass at
//! a time anyway); the device is selected (hipSetDevice) on whichever thread calls.

mod ffi;

use ffi::*;
use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::bf16_to_f32;
use squatchserve_core::gguf::GgmlType;
use squatchserve_core::safetensors::StDtype;
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::sync::{Arc, Mutex, MutexGuard};

static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));

fn check(r: hipError_t, what: &str) -> Result<()> {
    if r == HIP_SUCCESS {
        return Ok(());
    }
    Err(Error::backend(format!("HIP {what} failed: {}", error_string(r))))
}

fn check_blas(r: rocblas_status, what: &str) -> Result<()> {
    if r == ROCBLAS_STATUS_SUCCESS { Ok(()) } else { Err(Error::backend(format!("rocBLAS {what} failed: status {r}"))) }
}

/// Raw HIP handles. The runtime is thread-safe once the device is
/// selected; rocBLAS is used under the backend's lock only.
struct Handles {
    ordinal: i32,
    _module: hipModule_t,
    blas: rocblas_handle,
    funcs: HashMap<&'static str, hipFunction_t>,
}
// SAFETY: see above; every use goes through `RocmBackend::enter`, which holds
// the lock and makes the context current on the calling thread.
unsafe impl Send for Handles {}
unsafe impl Sync for Handles {}

/// Device memory pool: freed buffers are kept by size and reused. One lock
/// for the lists and the byte count (two locks taken in different orders
/// by `take` and `give` could deadlock).
struct Pool {
    inner: Mutex<(HashMap<usize, Vec<u64>>, usize)>,
    ctx: usize,
}

const POOL_LIMIT: usize = 8 << 30;
/// `zeros` buffers below this size come from the pool.
const ZEROS_POOL_MAX: usize = 64 << 20;

impl Pool {
    fn take(&self, bytes: usize) -> Option<u64> {
        let mut g = self.inner.lock().ok()?;
        let p = g.0.get_mut(&bytes)?.pop()?;
        g.1 -= bytes;
        Some(p)
    }
    fn give(&self, ptr: u64, bytes: usize) {
        if let Ok(mut g) = self.inner.lock()
            && g.1 + bytes <= POOL_LIMIT
        {
            g.1 += bytes;
            g.0.entry(bytes).or_default().push(ptr);
            return;
        }
        // SAFETY: ptr came from hipMalloc on this device; select it first.
        unsafe {
            hipSetDevice(self.ctx as i32);
            hipFree(ptr as *mut c_void);
        }
    }
    /// Free every cached buffer (before retrying an allocation that failed).
    fn clear(&self) {
        let ptrs: Vec<u64> = match self.inner.lock() {
            Ok(mut g) => {
                g.1 = 0;
                g.0.drain().flat_map(|(_, v)| v).collect()
            }
            Err(_) => return,
        };
        // SAFETY: as in give.
        unsafe {
            hipSetDevice(self.ctx as i32);
            for p in ptrs {
                hipFree(p as *mut c_void);
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if let Ok(g) = self.inner.lock() {
            // SAFETY: all pointers came from hipMalloc on this device.
            unsafe { hipSetDevice(self.ctx as i32) };
            for ptrs in g.0.values() {
                for &p in ptrs {
                    unsafe { hipFree(p as *mut c_void) };
                }
            }
        }
    }
}

/// A device buffer. Pooled buffers go back to the pool when dropped.
pub struct RocmBuf {
    pub ptr: u64,
    pub bytes: usize,
    pool: Option<Arc<Pool>>,
    ctx: usize,
}

impl Drop for RocmBuf {
    fn drop(&mut self) {
        match &self.pool {
            Some(p) => p.give(self.ptr, self.bytes),
            None => unsafe {
                // SAFETY: owned allocation from hipMalloc on this device
                hipSetDevice(self.ctx as i32);
                hipFree(self.ptr as *mut c_void);
            },
        }
    }
}

/// Packed expert pointers for one MoE layer (device arrays of u64).
struct PackedExperts {
    gate_w: RocmBuf,
    gate_s: RocmBuf,
    up_w: RocmBuf,
    up_s: RocmBuf,
    down_w: RocmBuf,
    down_s: RocmBuf,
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
    /// matrix-core kernel kind (1 FP8, 4 int4) of a (bits, group)
    fn kind(q: (u32, usize)) -> u32 {
        if q.0 == 0 { 1 } else { q.0 }
    }
}

/// Small per-call arrays (token ids, key lists, routes) go into a ring of
/// pinned host memory that kernels read directly (unified memory), instead
/// of a blocking copy that waits for all queued GPU work. Before the ring
/// wraps around, the GPU is synchronized so nothing still reads old data.
struct Staging {
    base: usize,
    cap: usize,
    off: usize,
}

const STAGING_BYTES: usize = 64 << 20;

/// A small array on the GPU: in the staging ring, or (if large) its own buffer.
struct Up {
    ptr: u64,
    _keep: Option<RocmBuf>,
}

pub struct RocmBackend {
    staging: Mutex<Staging>,
    h: Handles,
    pool: Arc<Pool>,
    lock: Mutex<()>,
    device_name: String,
    /// Per-kernel times (SQUATCHSERVE_ROCM_PROFILE=1), see `take_profile`.
    profile: Option<Mutex<HashMap<&'static str, (u64, f64)>>>,
    /// GPU-side kernel times from HIP events (SQUATCHSERVE_ROCM_PROFILE=gpu),
    /// see `take_profile`. For speed work only.
    events: Option<Mutex<EventProf>>,
}

/// Start and stop events stamped by every launch (hipExtModuleLaunchKernel), read
/// back in `take_profile`: nothing waits between launches, so the times are
/// the kernels' own and the gaps between them.
#[derive(Default)]
struct EventProf {
    /// Created events, reused across `take_profile` calls (two per launch).
    pool: Vec<hipEvent_t>,
    /// Kernels launched since the last `take_profile`, in order.
    names: Vec<&'static str>,
    /// The event calls (always Some once created).
    api: Option<&'static ProfApi>,
    /// Launches past `EVENT_LAUNCHES_MAX` since the last `take_profile` (untimed).
    skipped: u64,
}

/// Launches timed between two `take_profile` calls at most (two events
/// each); later ones run untimed, so a long run can't grow the pool forever.
const EVENT_LAUNCHES_MAX: usize = 1 << 18;

// SAFETY: HIP events are process-wide handles, usable from any thread; the
// pool is only touched under its Mutex.
unsafe impl Send for EventProf {}

#[derive(Clone, Copy)]
enum Arg {
    P(u64),
    I(i32),
    F(f32),
    Z(u64),
}

fn dsize(d: DType) -> usize {
    match d {
        DType::BF16 => 2,
        DType::F32 => 4,
        DType::U8 => 1,
    }
}

const FUNCS: &[&str] = &[
    "embedding", "strided_cols", "tile_cols", "bf16_to_f32", "gather_rows", "scatter_rows", "rms_norm", "gated_rms_norm", "unary",
    "binary", "swiglu", "hc_mix", "hc_inject", "conv1d_causal", "conv_state_next", "deltanet_gates", "rope",
    "mean_rows", "attention", "index_scores", "fp8_route_gemv", "fp8_dequant", "moe_combine", "ple_gate", "gemv_n1", "gemv_n2",
    "gemv_n4", "gemv_n8", "fp8_gemv", "moe_route", "moe_combine_fixed", "qgemv8_n1", "qgemv8_n2", "qgemv8_n4", "qgemv8_n8",
    "qgemv4_n1", "qgemv4_n2", "qgemv4_n4", "qgemv4_n8", "gemm_t128", "gemm_t64", "qgemv4_route",
    "wmma_bf16", "wmma_fp8", "wmma_q8", "wmma_q4", "wmma_fp8_dual", "wmma_q4_dual",
    "moe_count", "moe_plan", "moe_scatter", "flash_attn", "dn_qk_norm", "dn_scan",
    "ggq80_n1", "ggq80_n2", "ggq80_n4", "ggq80_n8", "ggq4k_n1", "ggq4k_n2", "ggq4k_n4", "ggq4k_n8", "ggq5k_n1", "ggq5k_n2", "ggq5k_n4", "ggq5k_n8", "ggq6k_n1", "ggq6k_n2", "ggq6k_n4", "ggq6k_n8", "ggiq4xs_n1", "ggiq4xs_n2", "ggiq4xs_n4", "ggiq4xs_n8", "ggq80_route", "ggq4k_route", "ggq5k_route", "ggq6k_route", "ggiq4xs_route",
];

/// The matrix-core (WMMA) kernels exist for RDNA3 targets (gfx11xx; Halo is
/// gfx1151). `SQUATCHSERVE_ROCM_WMMA=0` turns them off (for comparisons).
fn use_wmma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env!("SQUATCHSERVE_ROCM_BUILT_ARCH").starts_with("gfx11") && std::env::var("SQUATCHSERVE_ROCM_WMMA").map_or(true, |v| v != "0"))
}

/// Largest batch the bf16 GEMV handles (more rows: rocBLAS).
const GEMV_MAX_ROWS: usize = 8;
/// Lanes per state column in `dn_scan` (DN_LANES in kernels.hip).
const DN_LANES: usize = 2;
/// Attention with more query rows than this runs on the matrix cores
/// (`flash_attn`); fewer (decoding, MTP verification) use the decoding kernel.
const FLASH_MIN_ROWS: usize = 16;
/// Largest number of routes the FP8 GEMV path handles (more: grouped by expert).
const ROUTE_GEMV_MAX: usize = 64;

/// Output rows per block for the bf16 matrix-vector kernels (`gemv_n*`).
/// A row's k range is split over the 8 / R warps that share it, 32 lanes
/// each, 8 values a lane a step. With one row per block, a row of k <= 1024
/// leaves most warps idle (k = 256, the hyper-connection mixes' up matrix: 7
/// of 8; Halo read it at 67 GB/s). So short rows get R = 8 / S, S = the warps
/// the row actually fills. Each thread still reads exactly the values it
/// reads with R = 1 (every lane does at most one step either way), and the
/// warps' parts are added in the same order with only the idle warps' +0.0
/// left out: every row's result is bit for bit what R = 1 gives (HIP keeps
/// IEEE denormals here, so no part can be a flushed -0.0). R depends on k
/// only, so 1-8 rows still give each row the same bits.
fn gemv_rows_per_block(k: usize) -> usize {
    match k {
        0..=256 => 8,
        257..=512 => 4,
        513..=1024 => 2,
        _ => 1,
    }
}

/// `n` blocks as a 2-D grid (the kernels number them `y * width + x`).
fn grid2(n: usize) -> (u32, u32) {
    if n <= 65535 { (n.max(1) as u32, 1) } else { (65535, n.div_ceil(65535) as u32) }
}

/// `name` as the kernel table's own (static) string; "" (no such kernel:
/// the launch then fails with "no kernel") if it isn't there.
fn kernel_name(name: &str) -> &'static str {
    FUNCS.iter().copied().find(|f| *f == name).unwrap_or("")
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

/// Threads per output row of the GGUF kernels: one per 32-value piece up
/// to a whole block (short rows share waves; see kernels.hip).
fn gguf_threads_per_row(k: usize) -> usize {
    (k / 32).next_power_of_two().clamp(1, 256)
}

/// Rows per block of the integer GEMVs: enough that a row's 16-byte chunks
/// (`chunks`) roughly fill the 256/R threads it gets.
fn quant_rows_per_group(chunks: usize) -> usize {
    let mut r = 1;
    while r < 8 && 256 / (2 * r) >= chunks {
        r *= 2;
    }
    r
}

/// Output rows per block of the FP8 GEMV (measured on Halo with Vulkan's twin).
fn fp8_rows_per_group(m: usize) -> usize {
    match m {
        0..=511 => 1,
        512..=1023 => 2,
        1024..=2047 => 4,
        _ => 8,
    }
}


impl RocmBackend {
    /// Open the first AMD GPU (or `SQUATCHSERVE_ROCM_DEVICE`) and load the kernels.
    pub fn new() -> Result<RocmBackend> {
        let ordinal = std::env::var("SQUATCHSERVE_ROCM_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        Self::open(ordinal)
    }

    /// Open GPU `ordinal` and load the kernels.
    pub fn open(ordinal: i32) -> Result<RocmBackend> {
        load().map_err(|e| Error::backend(format!("ROCm: {e}")))?;
        // SAFETY: plain HIP runtime calls with valid out-pointers.
        unsafe {
            check(hipInit(0), "init")?;
            let mut count = 0;
            check(hipGetDeviceCount(&mut count), "device count")?;
            if ordinal < 0 || ordinal >= count {
                return Err(Error::backend(format!("no ROCm GPU number {ordinal} (found {count})")));
            }
            check(hipSetDevice(ordinal), "select device")?;
            let mut dev = 0;
            check(hipDeviceGet(&mut dev, ordinal), "get device")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(hipDeviceGetName(name.as_mut_ptr(), 256, dev), "device name")?;
            let device_name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            // the code object, copied to an 8-byte aligned buffer
            let mut image = vec![0u64; CODE.len().div_ceil(8)];
            std::ptr::copy_nonoverlapping(CODE.as_ptr(), image.as_mut_ptr() as *mut u8, CODE.len());
            let mut module = std::ptr::null_mut();
            check(hipModuleLoadData(&mut module, image.as_ptr() as *const c_void), "load kernels (built for another GPU? set SQUATCHSERVE_ROCM_ARCH and rebuild)")?;
            let mut funcs = HashMap::new();
            for &f in FUNCS {
                let cname = CString::new(f).unwrap();
                let mut func = std::ptr::null_mut();
                check(hipModuleGetFunction(&mut func, module, cname.as_ptr()), f)?;
                funcs.insert(f, func);
            }
            let mut blas = std::ptr::null_mut();
            check_blas(rocblas_create_handle(&mut blas), "create")?;
            let pool = Arc::new(Pool { inner: Mutex::new((HashMap::new(), 0)), ctx: ordinal as usize });
            let mut ring: *mut c_void = std::ptr::null_mut();
            check(hipHostMalloc(&mut ring, STAGING_BYTES, 0), "pinned staging memory")?;
            let staging = Mutex::new(Staging { base: ring as usize, cap: STAGING_BYTES, off: 0 });
            Ok(RocmBackend { staging, h: Handles { ordinal, _module: module, blas, funcs }, pool, lock: Mutex::new(()), device_name, profile: std::env::var("SQUATCHSERVE_ROCM_PROFILE").is_ok_and(|v| v == "1").then(|| Mutex::new(HashMap::new())), events: (std::env::var("SQUATCHSERVE_ROCM_PROFILE").is_ok_and(|v| v == "gpu"))
                .then(|| match profile_api() {
                    Some(api) => Some(Mutex::new(EventProf { api: Some(api), ..Default::default() })),
                    None => {
                        eprintln!("SQUATCHSERVE_ROCM_PROFILE=gpu: this HIP runtime has no event timing calls; not timing");
                        None
                    }
                })
                .flatten() })
        }
    }

    fn enter(&self) -> Result<MutexGuard<'_, ()>> {
        let g = self.lock.lock().map_err(|_| Error::backend("ROCm backend lock poisoned"))?;
        // SAFETY: selecting a device that exists (checked in `open`).
        check(unsafe { hipSetDevice(self.h.ordinal) }, "select device")?;
        Ok(g)
    }

    fn alloc_raw(&self, bytes: usize, pooled: bool) -> Result<RocmBuf> {
        let bytes = bytes.max(1).next_multiple_of(256);
        if pooled && let Some(ptr) = self.pool.take(bytes) {
            return Ok(RocmBuf { ptr, bytes, pool: Some(self.pool.clone()), ctx: self.h.ordinal as usize });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; the device is selected (callers hold `enter`).
        let mut r = unsafe { hipMalloc(&mut raw, bytes) };
        if r != HIP_SUCCESS || raw.is_null() {
            // out of memory: give back the pool's cached buffers and try once more
            self.pool.clear();
            raw = std::ptr::null_mut();
            // SAFETY: as above.
            r = unsafe { hipMalloc(&mut raw, bytes) };
        }
        let ptr = raw as u64;
        if r != HIP_SUCCESS || raw.is_null() {
            return Err(Error::backend(format!(
                "out of GPU memory allocating {:.1} MB (HIP error {r}); free memory or use a shorter context",
                bytes as f64 / 1e6
            )));
        }
        Ok(RocmBuf { ptr, bytes, pool: if pooled { Some(self.pool.clone()) } else { None }, ctx: self.h.ordinal as usize })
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
        Ok(t.downcast::<RocmBuf>()?.ptr)
    }

    fn upload_bytes(&self, bytes: &[u8], pooled: bool) -> Result<RocmBuf> {
        let b = self.alloc_raw(bytes.len(), pooled)?;
        if !bytes.is_empty() {
            // SAFETY: b has at least bytes.len() bytes; source slice is valid.
            check(unsafe { hipMemcpyHtoD(b.ptr, bytes.as_ptr() as *const c_void, bytes.len()) }, "copy to GPU")?;
        }
        Ok(b)
    }

    /// Put a small array where kernels can read it (see `Staging`).
    fn stage(&self, bytes: &[u8]) -> Result<Up> {
        let mut st = self.staging.lock().map_err(|_| Error::backend("ROCm staging lock poisoned"))?;
        if bytes.len() > st.cap / 4 {
            drop(st);
            let b = self.upload_bytes(bytes, true)?;
            return Ok(Up { ptr: b.ptr, _keep: Some(b) });
        }
        let mut off = st.off.next_multiple_of(256);
        if off + bytes.len() > st.cap {
            // everything queued so far may still read the ring: wait for it
            // SAFETY: plain synchronization on the selected device.
            check(unsafe { hipDeviceSynchronize() }, "synchronize")?;
            off = 0;
        }
        // SAFETY: off + len <= cap inside the pinned allocation; no kernel
        // queued after the last synchronization reads this range yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (st.base + off) as *mut u8, bytes.len()) };
        st.off = off + bytes.len();
        Ok(Up { ptr: (st.base + off) as u64, _keep: None })
    }

    fn upload_u32(&self, v: &[u32]) -> Result<Up> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.stage(&bytes)
    }

    fn upload_f32(&self, v: &[f32]) -> Result<Up> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.stage(&bytes)
    }

    fn launch(&self, name: &'static str, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        let f = *self.h.funcs.get(name).ok_or_else(|| Error::backend(format!("no kernel {name}")))?;
        let mut vals: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match *a {
                    Arg::P(p) | Arg::Z(p) => b.copy_from_slice(&p.to_ne_bytes()),
                    Arg::I(i) => b[..4].copy_from_slice(&i.to_ne_bytes()),
                    Arg::F(x) => b[..4].copy_from_slice(&x.to_ne_bytes()),
                }
                b
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void).collect();
        // SAFETY: argument types match the kernel signature (see kernels.hip); every
        // pointer argument is a live device allocation held by the caller.
        let prof = self.profile.as_ref();
        let t = prof.map(|_| {
            // SAFETY: plain synchronization of this (selected) device.
            unsafe { hipDeviceSynchronize() };
            std::time::Instant::now()
        });
        if let Some(mut ep) = self.events.as_ref().map(|m| m.lock().unwrap_or_else(|e| e.into_inner())).filter(|ep| {
            ep.names.len() < EVENT_LAUNCHES_MAX
        }) {
            let api = ep.api.ok_or_else(|| Error::backend("profile events without the HIP event calls"))?;
            let i = 2 * ep.names.len();
            while ep.pool.len() < i + 2 {
                let mut e = std::ptr::null_mut();
                // SAFETY: creates an event into a local out-pointer.
                check(unsafe { (api.hipEventCreate)(&mut e) }, "profile event")?;
                ep.pool.push(e);
            }
            let gx = grid.0.max(1).checked_mul(block).ok_or_else(|| Error::backend(format!("{name}: grid too large to time")))?;
            // SAFETY: as for hipModuleLaunchKernel below (same function and
            // arguments; the work size is in threads); the two events are
            // live pool events, stamped by the dispatch itself.
            check(
                unsafe { (api.hipExtModuleLaunchKernel)(f, gx, grid.1.max(1), 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut(), ep.pool[i], ep.pool[i + 1], 0) },
                name,
            )?;
            ep.names.push(name);
            return Ok(());
        }
        if let Some(m) = &self.events {
            m.lock().unwrap_or_else(|e| e.into_inner()).skipped += 1;
        }
        check(
            unsafe { hipModuleLaunchKernel(f, grid.0.max(1), grid.1.max(1), 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            name,
        )?;
        if let (Some(p), Some(t)) = (prof, t) {
            // SAFETY: as above.
            unsafe { hipDeviceSynchronize() };
            let mut p = p.lock().unwrap_or_else(|e| e.into_inner());
            let e = p.entry(name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += t.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// GPU time per kernel since the last call (needs
    /// `SQUATCHSERVE_ROCM_PROFILE=1`, which waits after every launch):
    /// (kernel, launches, seconds), largest first.
    ///
    /// With `SQUATCHSERVE_ROCM_PROFILE=gpu` the times come from HIP events
    /// instead (nothing waits between launches), and one extra line is
    /// added: `(gap between kernels)`, the GPU-side time from one kernel's
    /// end to the next one's start. That includes any copy, fill or rocBLAS
    /// call queued in between (those are not launches, so not timed apart).
    pub fn take_profile(&self) -> Vec<(&'static str, u64, f64)> {
        if let Some(m) = &self.events {
            let mut ep = m.lock().unwrap_or_else(|e| e.into_inner());
            let mut tab: HashMap<&'static str, (u64, f64)> = HashMap::new();
            let n = ep.names.len();
            let Some(api) = ep.api else { return Vec::new() };
            if n > 0 {
                // SAFETY: the last recorded event; waits for every launch before it.
                unsafe { (api.hipEventSynchronize)(ep.pool[2 * n - 1]) };
            }
            let mut failed = 0u64;
            let mut secs = |a: hipEvent_t, b: hipEvent_t| {
                let mut t = 0f32;
                // SAFETY: two recorded, completed events from the pool.
                if unsafe { (api.hipEventElapsedTime)(&mut t, a, b) } != 0 {
                    failed += 1;
                }
                t as f64 / 1e3
            };
            for i in 0..n {
                let k = secs(ep.pool[2 * i], ep.pool[2 * i + 1]);
                let e = tab.entry(ep.names[i]).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += k;
                if i > 0 {
                    let g = secs(ep.pool[2 * i - 1], ep.pool[2 * i]);
                    let e = tab.entry("(gap between kernels)").or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += g;
                }
            }
            if ep.skipped > 0 {
                tab.insert("(launches not timed: over the cap)", (ep.skipped, 0.0));
            }
            if failed > 0 {
                tab.insert("(event reads failed, counted as 0)", (failed, 0.0));
            }
            ep.names.clear();
            ep.skipped = 0;
            let mut v: Vec<_> = tab.into_iter().map(|(k, (c, s))| (k, c, s)).collect();
            v.sort_by(|a, b| b.2.total_cmp(&a.2));
            return v;
        }
        let Some(p) = &self.profile else { return Vec::new() };
        let mut p = p.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<_> = p.drain().map(|(k, (n, s))| (k, n, s)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    fn grid_for(n: usize) -> (u32, u32) {
        (n.div_ceil(256).clamp(1, 16384) as u32, 1)
    }

    /// y[n, m] = x[n, k] · w[m, k]ᵀ, bf16 in/out, float32 accumulation.
    fn gemm(&self, x: u64, n: usize, k: usize, w: u64, m: usize, y: u64) -> Result<()> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        // SAFETY: device pointers sized n*k, m*k and n*m bf16 by the callers.
        check_blas(
            unsafe {
                rocblas_gemm_ex(
                    self.h.blas,
                    ROCBLAS_OPERATION_TRANSPOSE,
                    ROCBLAS_OPERATION_NONE,
                    m as i32,
                    n as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    w as *const c_void,
                    ROCBLAS_DATATYPE_BF16_R,
                    k as i32,
                    x as *const c_void,
                    ROCBLAS_DATATYPE_BF16_R,
                    k as i32,
                    &beta as *const f32 as *const c_void,
                    y as *const c_void,
                    ROCBLAS_DATATYPE_BF16_R,
                    m as i32,
                    y as *mut c_void,
                    ROCBLAS_DATATYPE_BF16_R,
                    m as i32,
                    ROCBLAS_DATATYPE_F32_R,
                    ROCBLAS_GEMM_ALGO_STANDARD,
                    0,
                    0,
                )
            },
            "gemm",
        )
    }

    /// The tiled GEMM kernels (`gemm_t128`, or `gemm_t64` when grouped; see
    /// kernels.hip). `fp8`: FP8 blocks; `quant`: (bits, group) of integer
    /// weights, (0, 0) otherwise. `grouped`: (tiles, xrows, yrows, tile count),
    /// with `w` / `s` then tables of per-expert pointers. Needs k % 16 == 0.
    #[allow(clippy::too_many_arguments)]
    fn tile_gemm(&self, y: u64, x: u64, w: u64, s: u64, n: usize, m: usize, k: usize, block: [usize; 2], grouped: Option<(u64, u64, u64, usize)>, fp8: bool, quant: (u32, usize)) -> Result<()> {
        if !k.is_multiple_of(16) || (fp8 && !block[1].is_multiple_of(16)) || (quant.0 != 0 && !quant.1.is_multiple_of(16)) {
            return Err(Error::backend("tiled gemm: k (and the weight's blocks) must be multiples of 16"));
        }
        let (tiles, xr, yr, nt) = grouped.unwrap_or((0, 0, 0, 0));
        let (name, gy) = if grouped.is_some() { ("gemm_t64", nt) } else { ("gemm_t128", n.div_ceil(128)) };
        if gy == 0 {
            return Ok(());
        }
        if gy > 65535 {
            return Err(Error::backend("tiled gemm: too many rows for one launch"));
        }
        self.launch(
            name,
            (m.div_ceil(128) as u32, gy as u32),
            256,
            &[
                Arg::P(y),
                Arg::P(x),
                Arg::P(w),
                Arg::P(s),
                Arg::I(n as i32),
                Arg::I(m as i32),
                Arg::I(k as i32),
                Arg::I(block[0] as i32),
                Arg::I(block[1] as i32),
                Arg::P(tiles),
                Arg::P(xr),
                Arg::P(yr),
                Arg::I(fp8 as i32),
                Arg::I(quant.0 as i32),
                Arg::I(quant.1 as i32),
            ],
        )
    }

    /// The matrix-core GEMM (`wmma_*` in kernels.hip). `kind`: 0 bf16, 1 FP8
    /// blocks, 8 / 4 integers (`qgroup` columns per scale). `dual`: (w2, s2)
    /// of the up projection, for gate+up+swiglu in one launch. `grouped`:
    /// (tiles, xrows, yrows, tile count) with `w`/`s` per-expert pointer tables.
    #[allow(clippy::too_many_arguments)]
    fn wmma_gemm(&self, y: u64, x: u64, w: u64, s: u64, dual: Option<(u64, u64)>, n: usize, m: usize, k: usize, block: [usize; 2], kind: u32, qgroup: usize, grouped: Option<(u64, u64, u64, usize)>) -> Result<()> {
        self.wmma_gemm_n(y, x, w, s, dual, n, m, k, block, kind, qgroup, grouped, 0)
    }

    /// `wmma_gemm` with the tile count read on the GPU from `ntiles` (a
    /// device u32; 0 = all `grouped.3` tiles are real).
    #[allow(clippy::too_many_arguments)]
    fn wmma_gemm_n(&self, y: u64, x: u64, w: u64, s: u64, dual: Option<(u64, u64)>, n: usize, m: usize, k: usize, block: [usize; 2], kind: u32, qgroup: usize, grouped: Option<(u64, u64, u64, usize)>, ntiles: u64) -> Result<()> {
        if !k.is_multiple_of(32) || (kind == 1 && !block[1].is_multiple_of(16)) || ((kind == 4 || kind == 8) && (qgroup == 0 || !qgroup.is_multiple_of(32) || !k.is_multiple_of(qgroup))) {
            return Err(Error::backend("wmma gemm: k (and the weight's groups) must be multiples of 32"));
        }
        let name = match (kind, dual.is_some()) {
            (0, false) => "wmma_bf16",
            (1, false) => "wmma_fp8",
            (8, false) => "wmma_q8",
            (4, false) => "wmma_q4",
            (1, true) => "wmma_fp8_dual",
            (4, true) => "wmma_q4_dual",
            _ => return Err(Error::backend("wmma gemm: no kernel for this weight format")),
        };
        let (tiles, xr, yr, nt) = grouped.unwrap_or((0, 0, 0, 0));
        let gy = if grouped.is_some() { nt } else { n.div_ceil(64) };
        if gy == 0 {
            return Ok(());
        }
        if gy > 65535 {
            return Err(Error::backend("wmma gemm: too many rows for one launch"));
        }
        let (w2, s2) = dual.unwrap_or((0, 0));
        let gx = m.div_ceil(if dual.is_some() { 64 } else { 128 });
        self.launch(
            name,
            (gx as u32, gy as u32),
            256,
            &[
                Arg::P(y),
                Arg::P(x),
                Arg::P(w),
                Arg::P(s),
                Arg::P(w2),
                Arg::P(s2),
                Arg::I(n as i32),
                Arg::I(m as i32),
                Arg::I(k as i32),
                Arg::I(block[0] as i32),
                Arg::I(block[1] as i32),
                Arg::I(qgroup as i32),
                Arg::P(tiles),
                Arg::P(xr),
                Arg::P(yr),
                Arg::P(ntiles),
            ],
        )
    }

    /// Prompt-sized MoE without a read-back: route on the GPU, group the
    /// routes by expert on the GPU (moe_count / moe_plan / moe_scatter), then
    /// gate+up+swiglu and down on the matrix cores over the tile list, and add
    /// each token's routes in slot order.
    fn moe_prompt_gpu(&self, x: &Tensor, logits: &Tensor, pe: &PackedExperts, top_k: usize, normalize: bool) -> Result<Tensor> {
        const TILE: usize = 64;
        let _g = self.enter()?;
        let (n, d) = shape2(x);
        let ne = logits.cols();
        let r = n * top_k;
        let inter = pe.inter;
        let max_tiles = r.div_ceil(TILE) + ne;
        if max_tiles > 65535 || r > i32::MAX as usize / 4 {
            return Err(Error::backend("moe: too many routes for one launch"));
        }
        // routes: experts | weights | rows (r each); rank [r]; order [r]; toks [r]
        let rt = self.alloc_raw(r * 12, true)?;
        let rank = self.alloc_raw(r * 4, true)?;
        let order = self.alloc_raw(r * 4, true)?;
        let toks = self.alloc_raw(r * 4, true)?;
        let plan = self.alloc_raw((2 * ne + 1 + 3 * max_tiles) * 4, true)?;
        self.launch("moe_route", (n as u32, 1), 256, &[Arg::P(self.ptr(logits)?), Arg::P(rt.ptr), Arg::I(n as i32), Arg::I(ne as i32), Arg::I(top_k as i32), Arg::I(normalize as i32)])?;
        // SAFETY: plan holds at least ne u32 counters.
        check(unsafe { hipMemsetD8Async(plan.ptr, 0, ne * 4, std::ptr::null_mut()) }, "memset")?;
        let rb = (r.div_ceil(256) as u32, 1);
        self.launch("moe_count", rb, 256, &[Arg::P(rt.ptr), Arg::P(plan.ptr), Arg::P(rank.ptr), Arg::I(r as i32)])?;
        self.launch("moe_plan", (1, 1), 1024, &[Arg::P(plan.ptr), Arg::I(ne as i32), Arg::I(TILE as i32), Arg::I(max_tiles as i32)])?;
        self.launch("moe_scatter", rb, 256, &[Arg::P(rt.ptr), Arg::P(rank.ptr), Arg::P(plan.ptr), Arg::P(order.ptr), Arg::P(toks.ptr), Arg::I(r as i32), Arg::I(ne as i32)])?;
        let ntiles = plan.ptr + (2 * ne * 4) as u64;
        let tiles = ntiles + 4;
        let a = self.alloc_raw(r * inter * 2, true)?;
        let y = self.alloc_raw(r * d * 2, true)?;
        self.wmma_gemm_n(a.ptr, self.ptr(x)?, pe.gate_w.ptr, pe.gate_s.ptr, Some((pe.up_w.ptr, pe.up_s.ptr)), r, inter, d, pe.block, PackedExperts::kind(pe.quant), pe.quant.1, Some((tiles, toks.ptr, 0, max_tiles)), ntiles)?;
        self.wmma_gemm_n(y.ptr, a.ptr, pe.down_w.ptr, pe.down_s.ptr, None, r, d, inter, pe.block, PackedExperts::kind(pe.down_quant), pe.down_quant.1, Some((tiles, 0, order.ptr, max_tiles)), ntiles)?;
        let out = self.act(&[n, d])?;
        self.launch(
            "moe_combine_fixed",
            Self::grid_for(n * d),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(y.ptr), Arg::P(rt.ptr + (r * 4) as u64), Arg::I(n as i32), Arg::I(d as i32), Arg::I(top_k as i32)],
        )?;
        Ok(out)
    }

    /// Prompt attention on the matrix cores (`flash_attn`, head size 256):
    /// tiles of 16 query rows, each with the sorted union of its queries' keys
    /// (padded to a multiple of 64) and a mask of which queries see each key.
    /// The caller holds `enter` and has checked the shapes.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention(&self, q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, queries: &[AttnQuery], heads: usize, kv_heads: usize, group_size: usize, scale: f32) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        let ntiles = n.div_ceil(16);
        let mut toff: Vec<u32> = Vec::with_capacity(ntiles + 1);
        let mut keys: Vec<u32> = Vec::new();
        let mut masks: Vec<u16> = Vec::new();
        let mut dense: Vec<u16> = Vec::new();
        toff.push(0);
        for t in 0..ntiles {
            let tq = &queries[16 * t..(16 * t + 16).min(n)];
            let top = tq.iter().map(|qr| qr.pos).max().unwrap_or(0);
            dense.clear();
            dense.resize(top + 1, 0);
            for (i, qr) in tq.iter().enumerate() {
                let bit = 1u16 << i;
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
            masks.extend(std::iter::repeat_n(0u16, pad));
            toff.push(keys.len() as u32);
        }
        if keys.len() > u32::MAX as usize {
            return Err(Error::backend("attention: too many keys"));
        }
        let kb = self.upload_u32(&keys)?;
        let ob = self.upload_u32(&toff)?;
        let mbytes: Vec<u8> = masks.iter().flat_map(|m| m.to_le_bytes()).collect();
        let mb = self.stage(&mbytes)?;
        let out = self.act(&[n, qc])?;
        if ntiles > 65535 || heads > 65535 {
            return Err(Error::backend("attention: too many rows for one launch"));
        }
        self.launch(
            "flash_attn",
            (ntiles as u32, heads as u32),
            128,
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(q)?),
                Arg::P(self.ptr(k_cache)?),
                Arg::P(self.ptr(v_cache)?),
                Arg::P(ob.ptr),
                Arg::P(kb.ptr),
                Arg::P(mb.ptr),
                Arg::I(n as i32),
                Arg::I(heads as i32),
                Arg::I(kv_heads as i32),
                Arg::F(scale),
            ],
        )?;
        Ok(out)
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

    /// One matrix-vector product per route with packed experts (FP8 or int4):
    /// `which` 0 gate, 1 up, 2 down.
    #[allow(clippy::too_many_arguments)]
    fn expert_gemv(&self, pe: &PackedExperts, which: usize, out: u64, x: u64, x_cols: usize, rows: u64, experts: u64, routes: usize) -> Result<()> {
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
            let rb = gguf_row_bytes(ty, k).ok_or_else(|| Error::backend("expert_gemv: GGUF rows of this size have no kernel"))?;
            if !x_cols.is_multiple_of(8) {
                return Err(Error::backend("expert_gemv: input rows must be a multiple of 8 wide"));
            }
            let tpr = gguf_threads_per_row(k);
            let r = 256 / tpr;
            // at most 65535 routes a launch (the grid's y limit)
            let mut s = 0;
            while s < routes {
                let c = (routes - s).min(65535);
                self.launch(
                    kernel_name(&format!("{stem}_route")),
                    (m.div_ceil(r) as u32, c as u32),
                    256,
                    &[Arg::P(out + (s * m * 2) as u64), Arg::P(x), Arg::P(rows + (s * 4) as u64), Arg::P(experts + (s * 4) as u64), Arg::P(wt.ptr), Arg::I(m as i32), Arg::I(k as i32), Arg::I(rb as i32), Arg::I(x_cols as i32), Arg::I(tpr as i32)],
                )?;
                s += c;
            }
            return Ok(());
        }
        let q = pe.quant_of(which);
        if q.0 == 0 {
            return self.fp8_gemv(out, x, x_cols, rows, experts, routes, wt.ptr, st.ptr, m, k, pe.block);
        }
        if q.0 != 4 || q.1 != 32 {
            return Err(Error::backend(format!("expert_gemv: no kernel for {}-bit experts with groups of {}", q.0, q.1)));
        }
        if !x_cols.is_multiple_of(8) {
            return Err(Error::backend("expert_gemv: input rows must be a multiple of 8 wide"));
        }
        if routes > 65535 {
            return Err(Error::backend("expert_gemv: too many routes for one launch"));
        }
        let r = quant_rows_per_group(k / 32);
        self.launch(
            "qgemv4_route",
            (m.div_ceil(r) as u32, routes as u32),
            256,
            &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wt.ptr), Arg::P(st.ptr), Arg::I(m as i32), Arg::I(k as i32), Arg::I(q.1 as i32), Arg::I(x_cols as i32), Arg::I(r as i32)],
        )
    }

    /// FP8 matrix-vector products, one per route (see `fp8_gemv` in kernels.hip);
    /// `rows`/`experts` are device u32 arrays, `wtab`/`stab` per-expert pointer tables.
    #[allow(clippy::too_many_arguments)]
    fn fp8_gemv(&self, out: u64, x: u64, x_cols: usize, rows: u64, experts: u64, routes: usize, wtab: u64, stab: u64, m: usize, k: usize, b: [usize; 2]) -> Result<()> {
        if routes == 0 {
            return Ok(());
        }
        if k.is_multiple_of(16) && b[1].is_multiple_of(16) && x_cols.is_multiple_of(8) {
            let r = fp8_rows_per_group(m);
            return self.launch(
                "fp8_gemv",
                (m.div_ceil(r) as u32, routes as u32),
                256,
                &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wtab), Arg::P(stab), Arg::I(m as i32), Arg::I(k as i32), Arg::I(b[0] as i32), Arg::I(b[1] as i32), Arg::I(x_cols as i32), Arg::I(r as i32)],
            );
        }
        self.launch(
            "fp8_route_gemv",
            (m.div_ceil(8) as u32, routes as u32),
            256,
            &[Arg::P(out), Arg::P(x), Arg::P(rows), Arg::P(experts), Arg::P(wtab), Arg::P(stab), Arg::I(m as i32), Arg::I(k as i32), Arg::I(b[0] as i32), Arg::I(b[1] as i32), Arg::I(x_cols as i32)],
        )
    }

    /// The kernel arguments of an elementwise chain fused into a
    /// matrix-vector kernel (`epi_chain` in kernels.hip): count, then
    /// (op, constant) for 3 slots; and whether a non-empty chain is fused
    /// (chains longer than 3 aren't: the caller applies them).
    fn epi_args(epi: &[Unary]) -> ([Arg; 7], bool) {
        let mut a = [Arg::I(0), Arg::I(0), Arg::F(0.0), Arg::I(0), Arg::F(0.0), Arg::I(0), Arg::F(0.0)];
        if epi.is_empty() || epi.len() > 3 {
            return (a, false);
        }
        a[0] = Arg::I(epi.len() as i32);
        for (i, op) in epi.iter().enumerate() {
            let (code, c) = match op {
                Unary::Silu => (0, 0.0),
                Unary::Sigmoid => (1, 0.0),
                Unary::Scale(c) => (2, *c),
            };
            a[1 + 2 * i] = Arg::I(code);
            a[2 + 2 * i] = Arg::F(c);
        }
        (a, true)
    }

    /// `y = x · wᵀ`; with a non-empty `epi`, also the chain `epi` applied
    /// in the matrix-vector kernels when they run (returns whether it was;
    /// if not, the caller applies it).
    fn linear_into(&self, x: u64, n: usize, w: &LinearWeight, y: u64, epi: &[Unary]) -> Result<bool> {
        let (m, k) = (w.out_features(), w.in_features());
        match w {
            LinearWeight::Nvfp4 { .. } => Err(Error::backend("NVFP4 weights are only supported by the CUDA backend")),
            LinearWeight::Affine { .. } => Err(Error::backend("MLX affine weights are only supported by the Metal and CPU backends")),
            LinearWeight::Gguf { w, ty, inp, .. } => {
                let stem = gguf_kernel(*ty).ok_or_else(|| Error::backend(format!("no ROCm kernel for GGUF {} weights", ty.name())))?;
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
                let (e, fused) = Self::epi_args(epi);
                // up to 8 rows per launch (the prompt: chunks of 8)
                let mut t = 0;
                while t < n {
                    let c = (n - t).min(GEMV_MAX_ROWS);
                    let name = match c {
                        1 => "n1",
                        2 => "n2",
                        3 | 4 => "n4",
                        _ => "n8",
                    };
                    let mut args = vec![Arg::P(y + (t * m * 2) as u64), Arg::P(x + (t * k * 2) as u64), Arg::P(wp), Arg::I(c as i32), Arg::I(m as i32), Arg::I(k as i32), Arg::I(rb as i32), Arg::I(tpr as i32)];
                    args.extend(e.clone());
                    self.launch(kernel_name(&format!("{stem}_{name}")), grid2(m.div_ceil(r)), 256, &args)?;
                    t += c;
                }
                Ok(fused)
            }
            LinearWeight::Bf16(t) if n <= GEMV_MAX_ROWS && k.is_multiple_of(8) => {
                let name = match n {
                    1 => "gemv_n1",
                    2 => "gemv_n2",
                    3 | 4 => "gemv_n4",
                    _ => "gemv_n8",
                };
                let (e, fused) = Self::epi_args(epi);
                let r = gemv_rows_per_block(k);
                let mut args = vec![Arg::P(y), Arg::P(x), Arg::P(self.ptr(t)?), Arg::I(n as i32), Arg::I(m as i32), Arg::I(k as i32)];
                args.extend(e);
                args.push(Arg::I(r as i32));
                self.launch(name, grid2(m.div_ceil(r)), 256, &args)?;
                Ok(fused)
            }
            LinearWeight::Bf16(t) => self.gemm(x, n, k, self.ptr(t)?, m, y).map(|_| false),
            LinearWeight::Fp8Block { w, scale, block } if n <= ROUTE_GEMV_MAX && k % 4 == 0 && block[1] % 4 == 0 => {
                // one "route" per row, all with expert 0 = this weight
                let wp = self.stage(&self.ptr(w)?.to_le_bytes())?;
                let sp = self.stage(&self.ptr(scale)?.to_le_bytes())?;
                let rows: Vec<u32> = (0..n as u32).collect();
                let rowb = self.upload_u32(&rows)?;
                let expb = self.upload_u32(&vec![0u32; n])?;
                self.fp8_gemv(y, x, k, rowb.ptr, expb.ptr, n, wp.ptr, sp.ptr, m, k, *block).map(|_| false)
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
                    let (e, fused) = Self::epi_args(epi);
                    let mut args = vec![Arg::P(y), Arg::P(x), Arg::P(self.ptr(w)?), Arg::P(self.ptr(scale)?), Arg::I(n as i32), Arg::I(m as i32), Arg::I(k as i32), Arg::I(*group as i32), Arg::I(r as i32)];
                    args.extend(e);
                    self.launch(name, grid2(m.div_ceil(r)), 256, &args)?;
                    return Ok(fused);
                }
                // prompts: the tiled GEMM reads the integers directly (the
                // layout check above guarantees k % 16 == 0)
                if use_wmma() && k.is_multiple_of(32) {
                    return self.wmma_gemm(y, x, self.ptr(w)?, self.ptr(scale)?, None, n, m, k, [1, 1], *bits, *group, None).map(|_| false);
                }
                self.tile_gemm(y, x, self.ptr(w)?, self.ptr(scale)?, n, m, k, [1, 1], None, false, (*bits, *group)).map(|_| false)
            }
            LinearWeight::Fp8Block { w, scale, block } => {
                let tmp = self.alloc_raw(m * k * 2, true)?;
                self.dequant(w, scale, *block, tmp.ptr)?;
                self.gemm(x, n, k, tmp.ptr, m, y).map(|_| false)
            }
        }
    }
}

impl Drop for RocmBackend {
    fn drop(&mut self) {
        // SAFETY: handles created in `new`.
        unsafe {
            hipSetDevice(self.h.ordinal);
            hipDeviceSynchronize();
            if let Some(m) = &self.events {
                let ep = m.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(api) = ep.api {
                    for &e in &ep.pool {
                        (api.hipEventDestroy)(e);
                    }
                }
            }
            rocblas_destroy_handle(self.h.blas);
            if let Ok(st) = self.staging.lock() {
                hipHostFree(st.base as *mut c_void);
            }
        }
    }
}

fn shape2(t: &Tensor) -> (usize, usize) {
    (t.rows(), t.cols())
}

impl Backend for RocmBackend {
    /// GPU time inside kernels since the last call (and since the last
    /// `take_profile`), only with SQUATCHSERVE_ROCM_PROFILE=gpu: for the
    /// per-part breakdown. Clears the kernel table.
    fn take_gpu_time(&self) -> Option<f64> {
        self.events.as_ref()?;
        Some(self.take_profile().iter().filter(|e| !e.0.starts_with('(')).map(|e| e.2).sum())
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
    /// not row-invariant) and k % 8 == 0 for bf16 weights (else rocBLAS /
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
        "rocm"
    }
    /// NVFP4 experts: FP8 or int4 experts only.
    fn supports_nvfp4_experts(&self) -> bool {
        false
    }

    fn info(&self) -> BackendInfo {
        let (mut free, mut total) = (0usize, 0usize);
        if let Ok(_g) = self.enter() {
            // SAFETY: valid out-pointers.
            unsafe { hipMemGetInfo(&mut free, &mut total) };
        }
        BackendInfo { name: "rocm".into(), device: self.device_name.clone(), memory_total: Some(total as u64), memory_free: Some(free as u64) }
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
            (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3, DType::U8) | (StDtype::U8, DType::U8) => std::borrow::Cow::Borrowed(v.bytes()),
            (StDtype::BF16, DType::F32) => std::borrow::Cow::Owned(v.to_f32()?.iter().flat_map(|x| x.to_le_bytes()).collect()),
            (from, to) => return Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        };
        // weights live for the model's lifetime: not pooled
        Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(self.upload_bytes(&bytes, false)?)))
    }

    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let _g = self.enter()?;
        let numel: usize = shape.iter().product();
        // Big buffers (caches) get their own allocation; small ones (the
        // per-step undo snapshots of MTP) come from the pool: a raw
        // hipMalloc/hipFree pair per step costs time (hipFree synchronizes)
        // and the runtime doesn't hand freed memory back.
        let bytes = numel * dsize(dtype);
        let b = self.alloc_raw(bytes, bytes < ZEROS_POOL_MAX)?;
        check(unsafe { hipMemsetD8Async(b.ptr, 0, b.bytes, std::ptr::null_mut()) }, "memset")?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let _g = self.enter()?;
        let n = t.numel();
        let mut raw = vec![0u8; n * dsize(t.dtype)];
        if n > 0 {
            // SAFETY: the tensor holds at least that many bytes.
            check(unsafe { hipMemcpyDtoH(raw.as_mut_ptr() as *mut c_void, self.ptr(t)?, raw.len()) }, "copy from GPU")?;
        }
        Ok(match t.dtype {
            DType::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::U8 => raw.iter().map(|&b| b as f32).collect(),
        })
    }

    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        let _g = self.enter()?;
        if dst.cols() != src.cols() || dst.dtype != src.dtype || dst_row + n > dst.rows() || src_row + n > src.rows() {
            return Err(Error::backend("copy_rows: rows out of range or shapes differ"));
        }
        let rb = dst.cols() * dsize(dst.dtype);
        if n == 0 {
            return Ok(());
        }
        check(
            unsafe { hipMemcpyDtoDAsync(self.ptr(dst)? + (dst_row * rb) as u64, self.ptr(src)? + (src_row * rb) as u64, n * rb, std::ptr::null_mut()) },
            "copy rows",
        )
    }

    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        refuse_unsupported_nvfp4(self, &experts)?;
        let _g = self.enter()?;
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
                        // the kernels read rows in 16-, 8- and 4-byte pieces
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
                let up = |v: &Vec<u64>| -> Result<RocmBuf> {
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
        let _g = self.enter()?;
        check(unsafe { hipDeviceSynchronize() }, "synchronize")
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
        self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?, &[])?;
        Ok(out)
    }

    /// The chain runs in the matrix-vector kernels' store when they are
    /// used (decoding shapes): one launch instead of two, the same bits
    /// (see `epi_chain`). Otherwise a separate `unary_chain`.
    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        let out = {
            let _g = self.enter()?;
            let (n, k) = shape2(x);
            if k != w.in_features() {
                return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
            }
            let out = self.act(&[n, w.out_features()])?;
            if self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?, ops)? || ops.is_empty() {
                return Ok(out);
            }
            out
        };
        self.unary_chain(&out, ops)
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
        if group == 0 || c % group != 0 {
            return Err(Error::backend("gated_rms_norm: columns not a multiple of the group"));
        }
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
        self.unary_chain(x, &[op])
    }

    fn unary_chain(&self, x: &Tensor, ops: &[Unary]) -> Result<Tensor> {
        if ops.len() > 3 {
            // the kernel takes 3 ops; a chain rounds between ops exactly as
            // separate calls do, so longer ones run in pieces
            let first = self.unary_chain(x, &ops[..3])?;
            return self.unary_chain(&first, &ops[3..]);
        }
        let _g = self.enter()?;
        if ops.is_empty() {
            return Err(Error::backend("unary_chain: at least 1 op"));
        }
        let n = x.numel();
        let out = self.act(&x.shape)?;
        let mut args = vec![Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::Z(n as u64), Arg::I(ops.len() as _)];
        for i in 0..3 {
            let (code, c) = match ops.get(i) {
                Some(Unary::Silu) | None => (0, 0.0),
                Some(Unary::Sigmoid) => (1, 0.0),
                Some(Unary::Scale(c)) => (2, *c),
            };
            args.push(Arg::I(code));
            args.push(Arg::F(c));
        }
        self.launch("unary", Self::grid_for(n), 256, &args)?;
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
        if streams == 0 || c % streams != 0 {
            return Err(Error::backend("hc_mix: columns not a multiple of the streams"));
        }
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
            Self::grid_for(n * c),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(self.ptr(x)?), Arg::P(self.ptr(w)?), Arg::P(self.ptr(state)?), Arg::I(n as i32), Arg::I(c as i32), Arg::I(k as i32), Arg::I(dilation as i32), Arg::I(silu as i32)],
        )?;
        let next = self.alloc_raw(hist * c * 2, true)?;
        self.launch(
            "conv_state_next",
            Self::grid_for(hist * c),
            256,
            &[Arg::P(next.ptr), Arg::P(self.ptr(x)?), Arg::P(self.ptr(state)?), Arg::I(n as i32), Arg::I(c as i32), Arg::I(hist as i32)],
        )?;
        check(unsafe { hipMemcpyDtoDAsync(self.ptr(state)?, next.ptr, hist * c * 2, std::ptr::null_mut()) }, "conv state")?;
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
            return Err(Error::backend(format!("the ROCm delta-rule kernel supports head size 128 (got key {dk}, value {dv})")));
        }
        if hk == 0 || !hv.is_multiple_of(hk) || c != 2 * hk * dk + hv * dv || state.numel() != hv * dk * dv {
            return Err(Error::backend("delta_rule: shapes don't fit"));
        }
        let out = self.act(&[n, hv * dv])?;
        if n == 0 {
            return Ok(out);
        }
        // q and k normalized for every token at once, then the token loop
        // with one wave per (value head, 32 / DN_LANES state columns)
        let qn = self.alloc_raw(n * hk * dk * 4, true)?;
        let kn = self.alloc_raw(n * hk * dk * 4, true)?;
        let waves = n * hk * 2;
        self.launch("dn_qk_norm", (waves.div_ceil(8) as u32, 1), 256, &[Arg::P(qn.ptr), Arg::P(kn.ptr), Arg::P(self.ptr(qkv)?), Arg::I(n as i32), Arg::I(hk as i32), Arg::I(c as i32)])?;
        self.launch(
            "dn_scan",
            (hv as u32, dv.div_ceil(32 / DN_LANES) as u32),
            32,
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(qn.ptr),
                Arg::P(kn.ptr),
                Arg::P(self.ptr(qkv)?),
                Arg::P(self.ptr(g)?),
                Arg::P(self.ptr(beta)?),
                Arg::P(self.ptr(state)?),
                Arg::I(n as i32),
                Arg::I(hk as i32),
                Arg::I(hv as i32),
                Arg::I(dv as i32),
                Arg::I(c as i32),
            ],
        )?;
        Ok(out)
    }

    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        let _g = self.enter()?;
        let (n, c) = shape2(x);
        if positions.len() != n || head_dim == 0 || c % head_dim != 0 || rot_dim > head_dim || inv_freq.len() * 2 != rot_dim {
            return Err(Error::backend("rope: shapes don't fit"));
        }
        let pb = self.upload_u32(positions)?;
        let fb = self.upload_f32(inv_freq)?;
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
        if qc != heads * head_dim || queries.len() != n || head_dim % 32 != 0 || head_dim > 512 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::backend("attention: shapes don't fit (head size must be a multiple of 32, at most 512)"));
        }
        if k_cache.cols() != kv_heads * head_dim || v_cache.cols() != kv_heads * head_dim {
            return Err(Error::backend("attention: cache width doesn't fit"));
        }
        if use_wmma() && head_dim == 256 && n > FLASH_MIN_ROWS && queries.iter().all(|qr| qr.pos < k_cache.rows() && qr.pos < v_cache.rows()) {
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
        let kb = self.upload_u32(&keys)?;
        let ob = self.upload_u32(&off)?;
        let out = self.act(&[n, qc])?;
        self.launch(
            "attention",
            ((n * heads) as u32, 1),
            256,
            &[
                Arg::P(self.ptr(&out)?),
                Arg::P(self.ptr(q)?),
                Arg::P(self.ptr(k_cache)?),
                Arg::P(self.ptr(v_cache)?),
                Arg::P(kb.ptr),
                Arg::P(ob.ptr),
                Arg::I(heads as i32),
                Arg::I(kv_heads as i32),
                Arg::I(head_dim as i32),
                Arg::F(scale),
            ],
        )?;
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
            .ok_or_else(|| Error::backend("the ROCm backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)"))?;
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
            check(unsafe { hipMemsetD8Async(self.ptr(&out)?, 0, n * d * 2, std::ptr::null_mut()) }, "memset")?;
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
        if r <= ROUTE_GEMV_MAX || pe.gguf[0].is_some() {
            // Decoding (and any GGUF reading): read the experts directly.
            let rows: Vec<u32> = routes.iter().map(|rt| rt.token).collect();
            let exps: Vec<u32> = routes.iter().map(|rt| rt.expert).collect();
            let rowb = self.upload_u32(&rows)?;
            let expb = self.upload_u32(&exps)?;
            let ident: Vec<u32> = (0..r as u32).collect();
            let identb = self.upload_u32(&ident)?;
            let g = self.alloc_raw(r * inter * 2, true)?;
            let u = self.alloc_raw(r * inter * 2, true)?;
            let a = self.alloc_raw(r * inter * 2, true)?;
            self.expert_gemv(pe, 0, g.ptr, self.ptr(x)?, d, rowb.ptr, expb.ptr, r)?;
            self.expert_gemv(pe, 1, u.ptr, self.ptr(x)?, d, rowb.ptr, expb.ptr, r)?;
            self.launch("swiglu", Self::grid_for(r * inter), 256, &[Arg::P(a.ptr), Arg::P(g.ptr), Arg::P(u.ptr), Arg::Z((r * inter) as u64)])?;
            self.expert_gemv(pe, 2, y.ptr, a.ptr, inter, identb.ptr, expb.ptr, r)?;
        } else if d.is_multiple_of(16) && inter.is_multiple_of(16) && ((pe.quant.0 != 0 && pe.down_quant.0 != 0) || pe.block[1].is_multiple_of(16)) {
            // Prompt reading, grouped: sort the routes by expert; one tiled
            // GEMM launch per projection covers every used expert.
            let b = pe.block;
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
            let tilesb = self.upload_u32(&tiles)?;
            let toks: Vec<u32> = order.iter().map(|&i| routes[i as usize].token).collect();
            let toksb = self.upload_u32(&toks)?;
            let orderb = self.upload_u32(&order)?;
            let a = self.alloc_raw(r * inter * 2, true)?;
            let xp = self.ptr(x)?;
            let fp8 = pe.quant.0 == 0;
            let fp8_down = pe.down_quant.0 == 0;
            let grouped_in = Some((tilesb.ptr, toksb.ptr, 0, nt));
            let grouped_out = Some((tilesb.ptr, 0, orderb.ptr, nt));
            if use_wmma() && d.is_multiple_of(32) && inter.is_multiple_of(32) {
                // matrix cores: gate, up and swiglu in one launch, then down
                self.wmma_gemm(a.ptr, xp, pe.gate_w.ptr, pe.gate_s.ptr, Some((pe.up_w.ptr, pe.up_s.ptr)), r, inter, d, b, PackedExperts::kind(pe.quant), pe.quant.1, grouped_in)?;
                self.wmma_gemm(y.ptr, a.ptr, pe.down_w.ptr, pe.down_s.ptr, None, r, d, inter, b, PackedExperts::kind(pe.down_quant), pe.down_quant.1, grouped_out)?;
            } else {
                // gate and up: rows in sorted order, read from the token rows of x
                let g = self.alloc_raw(r * inter * 2, true)?;
                let u = self.alloc_raw(r * inter * 2, true)?;
                self.tile_gemm(g.ptr, xp, pe.gate_w.ptr, pe.gate_s.ptr, r, inter, d, b, grouped_in, fp8, pe.quant)?;
                self.tile_gemm(u.ptr, xp, pe.up_w.ptr, pe.up_s.ptr, r, inter, d, b, grouped_in, fp8, pe.quant)?;
                self.launch("swiglu", Self::grid_for(r * inter), 256, &[Arg::P(a.ptr), Arg::P(g.ptr), Arg::P(u.ptr), Arg::Z((r * inter) as u64)])?;
                // down: sorted rows of a, written back to each route's own row of y
                self.tile_gemm(y.ptr, a.ptr, pe.down_w.ptr, pe.down_s.ptr, r, d, inter, b, grouped_out, fp8_down, pe.down_quant)?;
            }
        } else if pe.quant.0 != 0 || pe.down_quant.0 != 0 {
            return Err(Error::backend("moe: int4 experts need sizes that are multiples of 16"));
        } else {
            // Prompt reading: one expert at a time, expanded to bf16, rocBLAS.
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

    fn moe_routed(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let ne = logits.cols();
        let packed = experts.packed.as_ref().and_then(|p| p.downcast_ref::<PackedExperts>());
        let gpu_ok = logits.rows() == n && ne == experts.experts.len() && (1..=1024).contains(&ne) && (1..=64.min(ne)).contains(&top_k) && n > 0;
        let r = n * top_k;
        if let Some(pe) = packed.filter(|pe| {
            gpu_ok && r > ROUTE_GEMV_MAX && use_wmma() && pe.gguf[0].is_none() && pe.hidden == d && d.is_multiple_of(32) && pe.inter.is_multiple_of(32)
        }) {
            return self.moe_prompt_gpu(x, logits, pe, top_k, normalize);
        }
        let Some(pe) = packed.filter(|_| gpu_ok && r <= ROUTE_GEMV_MAX) else {
            // prompts (and anything unusual): host routing, grouped experts
            let l = self.to_host_f32(logits)?;
            let routes = squatchserve_core::model::route(&l, n, ne, top_k, normalize);
            return self.moe_experts(x, &routes, experts);
        };
        let _g = self.enter()?;
        if pe.hidden != d {
            return Err(Error::backend("moe: hidden size doesn't match the experts"));
        }
        // Decoding: route on the GPU (experts | weights | rows), no read-back.
        let rt = self.alloc_raw(r * 12, true)?;
        self.launch("moe_route", (n as u32, 1), 256, &[Arg::P(self.ptr(logits)?), Arg::P(rt.ptr), Arg::I(n as i32), Arg::I(ne as i32), Arg::I(top_k as i32), Arg::I(normalize as i32)])?;
        let (experts_p, weights_p, rows_p) = (rt.ptr, rt.ptr + (r * 4) as u64, rt.ptr + (r * 8) as u64);
        let inter = pe.inter;
        let g = self.alloc_raw(r * inter * 2, true)?;
        let u = self.alloc_raw(r * inter * 2, true)?;
        let a = self.alloc_raw(r * inter * 2, true)?;
        let y = self.alloc_raw(r * d * 2, true)?;
        let ident: Vec<u32> = (0..r as u32).collect();
        let identb = self.upload_u32(&ident)?;
        let xp = self.ptr(x)?;
        self.expert_gemv(pe, 0, g.ptr, xp, d, rows_p, experts_p, r)?;
        self.expert_gemv(pe, 1, u.ptr, xp, d, rows_p, experts_p, r)?;
        self.launch("swiglu", Self::grid_for(r * inter), 256, &[Arg::P(a.ptr), Arg::P(g.ptr), Arg::P(u.ptr), Arg::Z((r * inter) as u64)])?;
        self.expert_gemv(pe, 2, y.ptr, a.ptr, inter, identb.ptr, experts_p, r)?;
        let out = self.act(&[n, d])?;
        self.launch(
            "moe_combine_fixed",
            Self::grid_for(n * d),
            256,
            &[Arg::P(self.ptr(&out)?), Arg::P(y.ptr), Arg::P(weights_p), Arg::I(n as i32), Arg::I(d as i32), Arg::I(top_k as i32)],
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
}
