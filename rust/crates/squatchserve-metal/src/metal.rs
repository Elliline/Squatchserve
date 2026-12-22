//! The Metal backend proper (macOS only). See lib.rs for the design.

use crate::ffi::*;
use crate::msg;
use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::{bf16_to_f32, round_bf16};
use squatchserve_core::safetensors::{MappedFile, StDtype};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

static SOURCE: &str = include_str!("kernels.metal");
/// Kernels for the GPU's matrix units (Metal 4 tensor ops), compiled as a
/// second library after the shared helpers of `kernels.metal`.
static NAX_SOURCE: &str = include_str!("kernels_nax.metal");
const NAX_KERNELS: [&str; 4] = ["gemm_affine_nax", "moe_gemm_aff_nax", "attention_nax", "attention_nax_masked"];
/// The matrix-unit library starts with `kernels.metal` up to this line.
/// Queries per threadgroup of `attention_nax` (AQ in kernels_nax.metal):
/// `key_runs` checks that each such block shares its first key row.
const ATTN_NAX_BLOCK: usize = 32;
const NAX_PRELUDE_END: &str = "// ---------------------------------------------------------------- GEMM";
/// MTLLanguageVersion4_0 (the tensor types need it).
const METAL_LANGUAGE_4_0: usize = 4 << 16;

const KERNELS: [&str; 30] = [
    "gemm_bf16", "gemm_fp8", "gemm_affine", "gemv_bf16", "gemv_fp8", "gemv_affine", "moe_gate_up", "moe_down", "moe_gemm", "moe_combine",
    "fill_zero", "copy_u16", "embedding", "strided_cols", "tile_cols", "rms_norm", "gated_rms_norm", "unary", "binary", "swiglu", "hc_mix",
    "hc_inject", "conv1d_causal", "conv_state_next", "deltanet_gates", "delta_rule_128", "rope", "mean_rows", "attention", "index_scores",
];
const EXTRA_KERNELS: [&str; 36] = [
    "moe_gate_up_aff4_r4",
    "moe_gate_up_aff8_r4",
    "moe_down_comb4_r4",
    "moe_down_comb5_r4",
    "moe_down_comb6_r4",
    "moe_down_comb8_r4",
    "gemv_affv4_2",
    "gemv_affv4_4",
    "gemv_affv8_2",
    "gemv_affv8_4",
    "ple_gate",
    "argmax_rows",
    "attention_part",
    "attention_merge",
    "moe_route",
    "moe_route_scan",
    "attention_gqa8",
    "index_select",
    "gemv_aff4_1",
    "gemv_aff4_8",
    "gemv_aff8_1",
    "gemv_aff8_8",
    "gemv_aff4_2",
    "gemv_aff4_4",
    "gemv_aff8_2",
    "gemv_aff8_4",
    "moe_gate_up_aff4",
    "moe_gate_up_aff8",
    "moe_down_comb4",
    "moe_down_comb5",
    "moe_down_comb6",
    "moe_down_comb8",
    "place_cols",
    "block_conv2",
    "delta_rule_128_wide",
    "index_mask",
];

/// Weight windows: the mapped file is wrapped in buffers of this size.
const CHUNK: usize = 256 << 20;
/// Commit the open command buffer after this many dispatches (the GPU
/// starts on it while the host keeps recording): the first buffer after a
/// wait early, so the GPU isn't idle while a whole decode step (~600
/// dispatches) is recorded, then in steps (Studio: 90.9 -> 93.6 tokens/s
/// plain decode against one buffer of 512; studio-speed-4).
const COMMIT_FIRST: usize = 32;
const COMMIT_EVERY: usize = 128;
/// Freed activation buffers kept for reuse, at most.
const POOL_LIMIT: usize = 4 << 30;
/// Largest host array passed inline with `setBytes` (Metal's limit is 4 KB).
const INLINE_BYTES: usize = 4096;
/// Rows a step may check and still get, row for row, what each row gets
/// alone (`invariant_rows`): attention takes its decode kernels for up to
/// this many queries whatever the head count.
const INVARIANT_ROWS: usize = 8;
/// Rows at or below which `linear` uses the matrix-vector kernels.
const GEMV_MAX_ROWS: usize = 32;
/// MoE routes at or below which experts are read route by route (decoding).
const MOE_GEMV_MAX_ROUTES: usize = 256;

unsafe extern "C" {
    fn getpagesize() -> i32;
}

fn page_size() -> usize {
    // SAFETY: plain libSystem call.
    (unsafe { getpagesize() }).max(4096) as usize
}

fn dsize(d: DType) -> usize {
    match d {
        DType::BF16 => 2,
        DType::F32 => 4,
        DType::U8 => 1,
    }
}

fn i32_of(v: usize, what: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::backend(format!("{what} too large for the Metal kernels ({v})")))
}

// ------------------------------------------------------------------ memory

/// Freed buffers by size, each tagged with the command buffer that may still
/// use it. The GPU may reuse any of them at once (dispatches run in order);
/// the host writes only into buffers whose last command buffer finished.
struct Pool {
    inner: Mutex<PoolInner>,
    /// The command buffer being recorded now (1, 2, ...).
    open_seq: AtomicU64,
    /// Every command buffer up to this one has finished.
    done_seq: AtomicU64,
}

#[derive(Default)]
struct PoolInner {
    free: HashMap<usize, Vec<(Obj, u64)>>,
    cached: usize,
}

impl Pool {
    fn take(&self, bytes: usize, for_host: bool) -> Option<Obj> {
        let mut p = self.inner.lock().ok()?;
        let done = self.done_seq.load(Ordering::Acquire);
        let list = p.free.get_mut(&bytes)?;
        let idx = if for_host { list.iter().position(|(_, tag)| *tag <= done)? } else { list.len().checked_sub(1)? };
        let (o, _) = list.swap_remove(idx);
        p.cached -= bytes;
        Some(o)
    }
    fn give(&self, o: Obj, bytes: usize) {
        let tag = self.open_seq.load(Ordering::Acquire);
        let Ok(mut p) = self.inner.lock() else { return };
        if p.cached + bytes > POOL_LIMIT {
            // Dropping releases our reference; a command buffer that still uses
            // the buffer holds its own (command buffers retain their buffers).
            return;
        }
        p.cached += bytes;
        p.free.entry(bytes).or_default().push((o, tag));
    }
}

/// Pooled buffer sizes: small ones in powers of two, large ones in 64 KB steps
/// (prompt pieces of different lengths still find each other's buffers).
fn bucket(bytes: usize) -> usize {
    let b = bytes.max(16);
    if b <= 65536 { b.next_power_of_two() } else { b.next_multiple_of(65536) }
}

/// A window of a memory-mapped checkpoint file, wrapped as one Metal buffer.
struct Chunk {
    obj: Obj,
    gpu: u64,
    /// Keeps the mapping alive while the GPU may read it.
    _file: Arc<MappedFile>,
}

/// Remember the checkpoint mapping behind `mb` (if any) until the next sync.
fn keep_mapped(list: &mut Vec<Arc<Chunk>>, mb: &MetalBuf) {
    if let Some(c) = &mb.chunk {
        if !list.iter().rev().take(8).any(|k| Arc::ptr_eq(k, c)) {
            list.push(c.clone());
        }
    }
}

/// A device buffer (or a view into one).
pub struct MetalBuf {
    obj: Option<Obj>,
    chunk: Option<Arc<Chunk>>,
    offset: usize,
    bytes: usize,
    pool: Option<Arc<Pool>>,
    gpu: u64,
}

impl MetalBuf {
    fn id(&self) -> Id {
        match (&self.obj, &self.chunk) {
            (Some(o), _) => o.0,
            (None, Some(c)) => c.obj.0,
            _ => NIL,
        }
    }
    fn ptr(&self) -> *mut u8 {
        // SAFETY: `contents` of a shared buffer is its CPU address.
        let base: *mut c_void = unsafe { msg!(self.id(), sel_contents(); *mut c_void) };
        unsafe { (base as *mut u8).add(self.offset) }
    }
}

// `contents` is used from `MetalBuf::ptr`, which has no backend at hand.
fn sel_contents() -> Sel {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| sel("contents") as usize) as Sel
}

impl Drop for MetalBuf {
    fn drop(&mut self) {
        if let (Some(p), Some(o)) = (self.pool.take(), self.obj.take()) {
            p.give(o, self.bytes);
        }
    }
}

/// Recording state: the open command buffer and its encoder.
#[derive(Default)]
struct Rec {
    cb: Option<Obj>,
    enc: Option<Obj>,
    dispatches: usize,
    inflight: Vec<Obj>,
    /// Checkpoint mappings used by recorded or in-flight work: kept alive
    /// until `sync` has waited for it, whatever the caller drops meanwhile.
    mapped: Vec<Arc<Chunk>>,
    /// GPU seconds of finished command buffers (for the speed report).
    gpu_seconds: f64,
    /// Profiling (SQUATCHSERVE_METAL_PROFILE=1): GPU seconds and calls per kernel.
    profile: Option<HashMap<String, (f64, u64)>>,
    /// Concurrent encoder: buffer ranges read and written by the dispatches
    /// since the last barrier (buffer id, start, end).
    pend_r: Vec<(usize, usize, usize)>,
    pend_w: Vec<(usize, usize, usize)>,
    /// Barriers inserted (for the speed report).
    barriers: u64,
    /// The open encoder is concurrent.
    concurrent: bool,
    /// Tracing (`start_trace`): each dispatch's kernel and whether a barrier
    /// came before it.
    trace: Option<Vec<(String, bool)>>,
}

/// Packed per-layer expert table for the MoE kernels.
struct PackedExperts {
    /// ExpertFp8 / ExpertAffine structs (GPU addresses).
    table: MetalBuf,
    /// Buffers the table points into (made resident for each MoE dispatch).
    resources: Vec<Id>,
    kind: i32,
    inter: usize,
    hidden: usize,
    /// b0, b1 (FP8) or bits_gu, bits_d, group (affine)
    q: [i32; 3],
    _keep: Vec<Tensor>,
}
// SAFETY: the raw ids are kept alive by `_keep` and are thread-safe Metal objects.
unsafe impl Send for PackedExperts {}
unsafe impl Sync for PackedExperts {}

pub struct MetalBackend {
    s: Sels,
    device: Obj,
    queue: Obj,
    pipes: HashMap<&'static str, (Obj, usize)>,
    rec: Mutex<Rec>,
    pool: Arc<Pool>,
    chunks: Mutex<HashMap<(usize, usize), Weak<Chunk>>>,
    device_name: String,
    page: usize,
    pub dispatch_count: AtomicU64,
    /// Bytes of mapped checkpoint wrapped as GPU buffers (for the memory report).
    pub mapped_bytes: AtomicU64,
    /// Use the per-head prompt attention kernel instead of `attention_gqa8`
    /// (same results; for tests). Starts from `SQUATCHSERVE_ATTN_SIMPLE`.
    pub attn_simple: std::sync::atomic::AtomicBool,
    /// Testing: use the one-row-per-simdgroup affine decode kernel
    /// (`SQUATCHSERVE_GEMV_SIMPLE`, read once at start).
    pub gemv_simple: std::sync::atomic::AtomicBool,
    /// The wider delta-rule kernel for prompts (`delta_rule_128_wide`); off
    /// with SQUATCHSERVE_METAL_WIDE_DELTA=0.
    pub wide_delta: std::sync::atomic::AtomicBool,
    /// Prompts' sparse-attention key choice on the GPU (`attention_topk`);
    /// off with SQUATCHSERVE_METAL_PROMPT_TOPK=0 (the host chooses).
    pub prompt_topk: std::sync::atomic::AtomicBool,
    /// Prompts' sparse attention on the matrix units (`attention_nax_masked`);
    /// off with SQUATCHSERVE_METAL_SPARSE_NAX=0 (attention_gqa8 instead).
    pub sparse_nax: std::sync::atomic::AtomicBool,
    /// SQUATCHSERVE_METAL_PROFILE=shapes: profile entries per kernel and grid.
    profile_shapes: bool,
    gemv_rows: std::sync::atomic::AtomicUsize,
    /// Several input rows (drafting checks) take the lean matrix-vector
    /// kernels (`gemv_affv`, the same bits); `SQUATCHSERVE_GEMV_LEAN=0`
    /// goes back to `gemv_aff` for them.
    gemv_lean: std::sync::atomic::AtomicBool,
    /// Decode expert kernels with the earlier 4 rows per simdgroup (tests).
    moe_rows4: std::sync::atomic::AtomicBool,
    /// Which buffer arguments each kernel writes (bit i = buffer(i)), read
    /// from the kernel source: the concurrent encoder's dependency tracking.
    writes: HashMap<&'static str, u32>,
    /// Dispatches may overlap when they share no written buffer (default;
    /// `SQUATCHSERVE_METAL_SERIAL=1` runs them one after another). Taken
    /// by each new encoder; `set_concurrent` changes it (tests).
    concurrent: std::sync::atomic::AtomicBool,
    /// Prompt GEMMs on the matrix units (`kernels_nax.metal`): on when that
    /// library compiled on an M5 or later GPU; `SQUATCHSERVE_NAX=0` turns
    /// it off, `=1` on wherever it compiled.
    nax: std::sync::atomic::AtomicBool,
    /// The matrix-unit kernels built (so `set_nax(true)` can take effect).
    nax_built: bool,
}

/// A buffer argument for a dispatch.
#[derive(Clone, Copy)]
enum B<'a> {
    T(&'a Tensor),
    M(&'a MetalBuf),
    /// Host bytes (inline if small, else copied into a staging buffer).
    H(&'a [u8]),
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices (u32, i32, f32, u64) viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl MetalBackend {
    /// Open the default Metal device and compile the kernels.
    pub fn new() -> Result<MetalBackend> {
        let s = Sels::load();
        with_pool(|| {
            // SAFETY: Metal/Objective-C calls with valid receivers and arguments;
            // every returned object we keep is owned (`new...`) or retained.
            unsafe {
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return Err(Error::backend("no Metal GPU found"));
                }
                let device = Obj(device);
                let device_name = nsstring_to_string(&s, msg!(device.0, s.name; Id));
                let queue = Obj(msg!(device.0, s.new_command_queue; Id));
                if queue.0.is_null() {
                    return Err(Error::backend("can't create a Metal command queue"));
                }
                let opts = Obj(msg!(class("MTLCompileOptions"), s.new; Id));
                // exact maths: no fast-math reassociation or approximate exp/div
                msg!(opts.0, s.set_fast_math, false => bool; ());
                let mut err: Id = NIL;
                let lib = msg!(device.0, s.new_library_with_source, nsstring(&s, SOURCE) => Id, opts.0 => Id, &mut err => *mut Id; Id);
                if lib.is_null() {
                    return Err(Error::backend(format!("compiling the Metal kernels failed: {}", error_text(&s, err))));
                }
                let lib = Obj(lib);
                let all = kernel_writes(SOURCE);
                let mut writes = HashMap::new();
                for name in KERNELS.iter().chain(EXTRA_KERNELS.iter()) {
                    match all.get(*name) {
                        Some(&m) if m != 0 => {
                            writes.insert(*name, m);
                        }
                        _ => return Err(Error::backend(format!("kernel {name}: can't tell which buffers it writes"))),
                    }
                }
                let mut pipes = HashMap::new();
                for name in KERNELS.iter().chain(EXTRA_KERNELS.iter()) {
                    let f = msg!(lib.0, s.new_function_with_name, nsstring(&s, name) => Id; Id);
                    if f.is_null() {
                        return Err(Error::backend(format!("kernel {name} missing from the Metal library")));
                    }
                    let f = Obj(f);
                    let mut err: Id = NIL;
                    let p = msg!(device.0, s.new_pipeline_with_function, f.0 => Id, &mut err => *mut Id; Id);
                    if p.is_null() {
                        return Err(Error::backend(format!("Metal pipeline {name}: {}", error_text(&s, err))));
                    }
                    let max = msg!(p, s.max_threads; usize);
                    pipes.insert(*name, (Obj(p), max));
                }
                // the matrix-unit kernels: a separate Metal 4 library, so the
                // main one compiles exactly as before; any failure leaves
                // them off
                let mut nax_ok = false;
                {
                    let prelude = &SOURCE[..SOURCE.find(NAX_PRELUDE_END).unwrap_or(0)];
                    let src = format!("{prelude}{NAX_SOURCE}");
                    let o4 = Obj(msg!(class("MTLCompileOptions"), s.new; Id));
                    msg!(o4.0, s.set_fast_math, false => bool; ());
                    msg!(o4.0, s.set_language_version, METAL_LANGUAGE_4_0 => usize; ());
                    let mut err: Id = NIL;
                    let lib4 = msg!(device.0, s.new_library_with_source, nsstring(&s, &src) => Id, o4.0 => Id, &mut err => *mut Id; Id);
                    if !lib4.is_null() {
                        let lib4 = Obj(lib4);
                        let w4 = kernel_writes(&src);
                        // all or nothing: registered only when every kernel
                        // built and takes the 128 threads it is dispatched with
                        let mut built = Vec::new();
                        for name in NAX_KERNELS {
                            let f = msg!(lib4.0, s.new_function_with_name, nsstring(&s, name) => Id; Id);
                            let wm = w4.get(name).copied().unwrap_or(0);
                            if f.is_null() || wm == 0 {
                                break;
                            }
                            let f = Obj(f);
                            let mut err: Id = NIL;
                            let p = msg!(device.0, s.new_pipeline_with_function, f.0 => Id, &mut err => *mut Id; Id);
                            if p.is_null() {
                                break;
                            }
                            let p = Obj(p);
                            let max = msg!(p.0, s.max_threads; usize);
                            if max < 128 {
                                break;
                            }
                            built.push((name, p, max, wm));
                        }
                        if built.len() == NAX_KERNELS.len() {
                            nax_ok = true;
                            for (name, p, max, wm) in built {
                                pipes.insert(name, (p, max));
                                writes.insert(name, wm);
                            }
                        } else if std::env::var_os("SQUATCHSERVE_NAX_DEBUG").is_some() {
                            eprintln!("matrix-unit kernels: only {} of {} built", built.len(), NAX_KERNELS.len());
                        }
                    } else if std::env::var_os("SQUATCHSERVE_NAX_DEBUG").is_some() {
                        eprintln!("matrix-unit kernels didn't compile: {}", error_text(&s, err));
                    }
                }
                let newer_than_m4 = ["M5", "M6", "M7", "M8", "M9"].iter().any(|g| device_name.contains(&format!("Apple {g}")));
                let nax = nax_ok
                    && match std::env::var("SQUATCHSERVE_NAX").as_deref() {
                        Ok("0") => false,
                        Ok("1") => true,
                        _ => newer_than_m4,
                    };
                let pool = Arc::new(Pool { inner: Mutex::new(PoolInner::default()), open_seq: AtomicU64::new(1), done_seq: AtomicU64::new(0) });
                Ok(MetalBackend {
                    s,
                    device,
                    queue,
                    pipes,
                    rec: Mutex::new(Rec {
                        profile: std::env::var_os("SQUATCHSERVE_METAL_PROFILE").map(|_| HashMap::new()),
                        ..Rec::default()
                    }),
                    pool,
                    chunks: Mutex::new(HashMap::new()),
                    device_name,
                    page: page_size(),
                    dispatch_count: AtomicU64::new(0),
                    mapped_bytes: AtomicU64::new(0),
                    attn_simple: std::sync::atomic::AtomicBool::new(std::env::var_os("SQUATCHSERVE_ATTN_SIMPLE").is_some()),
                    gemv_simple: std::sync::atomic::AtomicBool::new(std::env::var_os("SQUATCHSERVE_GEMV_SIMPLE").is_some()),
                    profile_shapes: std::env::var("SQUATCHSERVE_METAL_PROFILE").is_ok_and(|v| v == "shapes"),
                    sparse_nax: std::sync::atomic::AtomicBool::new(std::env::var("SQUATCHSERVE_METAL_SPARSE_NAX").map_or(true, |v| v.trim() != "0")),
                    prompt_topk: std::sync::atomic::AtomicBool::new(std::env::var("SQUATCHSERVE_METAL_PROMPT_TOPK").map_or(true, |v| v.trim() != "0")),
                    wide_delta: std::sync::atomic::AtomicBool::new(std::env::var("SQUATCHSERVE_METAL_WIDE_DELTA").map_or(true, |v| v.trim() != "0")),
                    gemv_lean: std::sync::atomic::AtomicBool::new(std::env::var("SQUATCHSERVE_GEMV_LEAN").map(|v| v.trim() != "0").unwrap_or(true)),
                    moe_rows4: std::sync::atomic::AtomicBool::new(false),
                    // 1 row group per threadgroup: fastest on the Mac Studio (studio-speed-5:
                    // plain 95.0 -> 96.2 tok/s); every row's arithmetic is the same either way
                    gemv_rows: std::sync::atomic::AtomicUsize::new(std::env::var("SQUATCHSERVE_GEMV_G").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1)),
                    writes,
                    concurrent: std::sync::atomic::AtomicBool::new(std::env::var_os("SQUATCHSERVE_METAL_SERIAL").is_none()),
                    nax: std::sync::atomic::AtomicBool::new(nax),
                    nax_built: nax_ok,
                })
            }
        })
    }

    /// Whether prompt GEMMs and attention use the matrix-unit kernels.
    pub fn nax(&self) -> bool {
        self.nax.load(Ordering::Relaxed)
    }

    /// Turn the matrix-unit kernels on or off (tests, benchmarks). Turning
    /// them on does nothing where they didn't build. Returns the new state.
    pub fn set_nax(&self, on: bool) -> bool {
        let on = on && self.nax_built;
        self.nax.store(on, Ordering::Relaxed);
        on
    }

    /// Whether several input rows take the lean matrix-vector kernels
    /// (tests and benchmarks compare them with `gemv_aff`).
    pub fn set_gemv_lean(&self, on: bool) {
        self.gemv_lean.store(on, Ordering::Relaxed);
    }

    /// Rows per simdgroup in the decode expert kernels: 1 (the default) or
    /// the earlier 4 (tests compare them bit for bit). Other values mean 1.
    pub fn set_moe_rows(&self, rows: usize) {
        self.moe_rows4.store(rows == 4, Ordering::Relaxed);
    }

    /// Row groups per threadgroup in the affine matrix-vector kernels
    /// (`SQUATCHSERVE_GEMV_G`; tests check every row's bits stay the same).
    pub fn set_gemv_rows(&self, g: usize) {
        self.gemv_rows.store(g, Ordering::Relaxed);
    }

    /// Let dispatches overlap (true) or run them one after another (tests:
    /// the results must be identical). Applies from the next command buffer.
    pub fn set_concurrent(&self, on: bool) -> Result<()> {
        let mut r = self.lock()?;
        self.sync(&mut r)?;
        self.concurrent.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// Record the kernels dispatched from now on (for the speed report).
    pub fn start_trace(&self) {
        if let Ok(mut r) = self.rec.lock() {
            r.trace = Some(Vec::new());
        }
    }

    /// The recorded kernels and whether each waited for a barrier; stops recording.
    pub fn take_trace(&self) -> Vec<(String, bool)> {
        self.rec.lock().ok().and_then(|mut r| r.trace.take()).unwrap_or_default()
    }

    /// Memory barriers the concurrent encoder has inserted so far.
    pub fn barrier_count(&self) -> u64 {
        self.rec.lock().map(|r| r.barriers).unwrap_or(0)
    }

    /// The profile (kernel, GPU seconds, calls), largest first, and reset it.
    pub fn take_profile(&self) -> Vec<(String, f64, u64)> {
        let mut v: Vec<(String, f64, u64)> = match self.rec.lock() {
            Ok(mut r) => r.profile.as_mut().map(|p| p.drain().map(|(k, (t, c))| (k, t, c)).collect()).unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// GPU seconds spent in finished command buffers since the last call.
    pub fn take_gpu_seconds(&self) -> f64 {
        self.rec.lock().map(|mut r| std::mem::take(&mut r.gpu_seconds)).unwrap_or(0.0)
    }

    fn lock(&self) -> Result<MutexGuard<'_, Rec>> {
        self.rec.lock().map_err(|_| Error::backend("Metal backend lock poisoned"))
    }

    // -------------------------------------------------------------- buffers

    fn new_buffer(&self, bytes: usize) -> Result<Obj> {
        // SAFETY: valid device; returns an owned buffer or null.
        let o = unsafe { msg!(self.device.0, self.s.new_buffer_with_length, bytes.max(16) => usize, STORAGE_SHARED => usize; Id) };
        if o.is_null() {
            return Err(Error::backend(format!("out of GPU memory allocating {:.1} MB", bytes as f64 / 1e6)));
        }
        Ok(Obj(o))
    }

    fn gpu_address(&self, o: Id) -> u64 {
        // SAFETY: valid buffer.
        unsafe { msg!(o, self.s.gpu_address; u64) }
    }

    /// A pooled buffer. `for_host`: the host will write it before the GPU reads it.
    fn alloc(&self, bytes: usize, for_host: bool) -> Result<MetalBuf> {
        let size = bucket(bytes);
        let obj = match self.pool.take(size, for_host) {
            Some(o) => o,
            None => self.new_buffer(size)?,
        };
        let gpu = self.gpu_address(obj.0);
        Ok(MetalBuf { obj: Some(obj), chunk: None, offset: 0, bytes: size, pool: Some(self.pool.clone()), gpu })
    }

    /// A buffer that is never pooled (weights, caches), zero-filled by the host.
    fn alloc_owned_zeroed(&self, bytes: usize) -> Result<MetalBuf> {
        let obj = self.new_buffer(bytes)?;
        let gpu = self.gpu_address(obj.0);
        let b = MetalBuf { obj: Some(obj), chunk: None, offset: 0, bytes, pool: None, gpu };
        // SAFETY: a fresh shared buffer of at least `bytes` bytes, not yet used by the GPU.
        unsafe { std::ptr::write_bytes(b.ptr(), 0, bytes) };
        Ok(b)
    }

    fn host_buffer(&self, data: &[u8], pooled: bool) -> Result<MetalBuf> {
        let b = if pooled { self.alloc(data.len(), true)? } else { self.alloc_owned_zeroed(data.len())? };
        // SAFETY: the buffer has at least data.len() bytes and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.ptr(), data.len()) };
        Ok(b)
    }

    fn act(&self, shape: &[usize]) -> Result<Tensor> {
        self.tensor(DType::BF16, shape)
    }

    fn tensor(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let b = self.alloc(numel * dsize(dtype), false)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn buf<'a>(&self, t: &'a Tensor) -> Result<&'a MetalBuf> {
        let b = t.downcast::<MetalBuf>()?;
        if b.bytes < t.numel() * dsize(t.dtype) {
            return Err(Error::backend("tensor is larger than its Metal buffer"));
        }
        Ok(b)
    }

    /// Wrap the mapped pages holding `start..end` of `file` (zero-copy).
    fn mapped_view(&self, file: &Arc<MappedFile>, start: usize, end: usize) -> Result<MetalBuf> {
        let base = file.map.as_ptr() as usize;
        let map_end = file.map.len().next_multiple_of(self.page);
        let ci = start / CHUNK;
        let (win_start, win_end) = if end <= (ci + 1) * CHUNK {
            (ci * CHUNK, ((ci + 1) * CHUNK).min(map_end))
        } else {
            // straddles two windows: a buffer of its own
            (start / self.page * self.page, end.next_multiple_of(self.page).min(map_end))
        };
        let key = (base + win_start, win_end - win_start);
        let mut reg = self.chunks.lock().map_err(|_| Error::backend("chunk registry lock poisoned"))?;
        let chunk = match reg.get(&key).and_then(Weak::upgrade) {
            Some(c) => c,
            None => {
                // SAFETY: base + win_start is page-aligned (the mapping is, and
                // windows are page multiples); the range lies inside the mapping,
                // which `_file` keeps alive. No deallocator: the core unmaps.
                let o = unsafe {
                    msg!(self.device.0, self.s.new_buffer_no_copy,
                        (base + win_start) as *mut c_void => *mut c_void,
                        win_end - win_start => usize,
                        STORAGE_SHARED | HAZARD_UNTRACKED => usize,
                        NIL => Id; Id)
                };
                if o.is_null() {
                    return Err(Error::backend("Metal refused to wrap the mapped checkpoint"));
                }
                let gpu = self.gpu_address(o);
                self.mapped_bytes.fetch_add((win_end - win_start) as u64, Ordering::Relaxed);
                let c = Arc::new(Chunk { obj: Obj(o), gpu, _file: file.clone() });
                reg.retain(|_, w| w.strong_count() > 0);
                reg.insert(key, Arc::downgrade(&c));
                c
            }
        };
        let offset = start - win_start;
        let gpu = chunk.gpu + offset as u64;
        Ok(MetalBuf { obj: None, chunk: Some(chunk), offset, bytes: end - start, pool: None, gpu })
    }

    // -------------------------------------------------------------- recording

    fn encoder(&self, r: &mut Rec) -> Id {
        if r.enc.is_none() {
            with_pool(|| {
                // SAFETY: valid queue; the autoreleased command buffer and encoder
                // are retained before the pool ends.
                unsafe {
                    let cb = objc_retain(msg!(self.queue.0, self.s.command_buffer; Id));
                    r.concurrent = self.concurrent.load(Ordering::Relaxed);
                    let enc = if r.concurrent {
                        objc_retain(msg!(cb, self.s.compute_command_encoder_with_type, DISPATCH_CONCURRENT => usize; Id))
                    } else {
                        objc_retain(msg!(cb, self.s.compute_command_encoder; Id))
                    };
                    r.cb = Some(Obj(cb));
                    r.enc = Some(Obj(enc));
                    // a new encoder starts after the previous one (tracked buffers)
                    r.pend_r.clear();
                    r.pend_w.clear();
                }
            });
        }
        r.enc.as_ref().map(|e| e.0).unwrap_or(NIL)
    }

    /// End and commit the open command buffer (without waiting).
    fn commit(&self, r: &mut Rec) {
        if let (Some(enc), Some(cb)) = (r.enc.take(), r.cb.take()) {
            // SAFETY: encoder and command buffer created in `encoder`.
            unsafe {
                msg!(enc.0, self.s.end_encoding; ());
                msg!(cb.0, self.s.commit; ());
            }
            r.inflight.push(cb);
            r.dispatches = 0;
            self.pool.open_seq.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Commit and wait for all GPU work; report GPU errors.
    fn sync(&self, r: &mut Rec) -> Result<()> {
        self.commit(r);
        let mut first_err = None;
        for cb in r.inflight.drain(..) {
            // SAFETY: committed command buffers.
            unsafe {
                msg!(cb.0, self.s.wait_until_completed; ());
                let st = msg!(cb.0, self.s.status; usize);
                if st != CB_COMPLETED && first_err.is_none() {
                    first_err = Some(with_pool(|| error_text(&self.s, msg!(cb.0, self.s.error; Id))));
                }
                let (a, b) = (msg!(cb.0, self.s.gpu_start_time; f64), msg!(cb.0, self.s.gpu_end_time; f64));
                if b > a {
                    r.gpu_seconds += b - a;
                }
            }
        }
        self.pool.done_seq.store(self.pool.open_seq.load(Ordering::Acquire) - 1, Ordering::Release);
        r.mapped.clear();
        match first_err {
            Some(e) => Err(Error::backend(format!("Metal GPU work failed: {e}"))),
            None => Ok(()),
        }
    }

    /// Record one dispatch: buffers at indices 0.., ints at 20, floats at 21.
    #[allow(clippy::too_many_arguments)]
    fn dispatch(&self, r: &mut Rec, name: &str, bufs: &[B<'_>], ints: &[i32], floats: &[f32], grid: (usize, usize), threads: usize, resident: &[Id]) -> Result<()> {
        let (pipe, max) = self.pipes.get(name).ok_or_else(|| Error::backend(format!("no kernel {name}")))?;
        if threads > *max {
            return Err(Error::backend(format!("kernel {name} allows {max} threads per group, {threads} needed")));
        }
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        // checked before the encoder is touched (a panic mid-encoding aborts the process)
        if ints.len() > 16 || floats.len() > 4 {
            return Err(Error::backend(format!("kernel {name}: too many parameters")));
        }
        // the buffer ranges this dispatch reads and writes (weights in mapped
        // chunks and staging copies of host data are only ever read)
        let wmask = *self.writes.get(name).ok_or_else(|| Error::backend(format!("kernel {name}: no write list")))?;
        let mut touch: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(bufs.len());
        for (i, b) in bufs.iter().enumerate() {
            let mb = match b {
                B::T(t) => self.buf(t)?,
                B::M(mb) => mb,
                B::H(_) => continue,
            };
            touch.push((mb.id() as usize, mb.offset, mb.offset + mb.bytes, i < 32 && wmask & (1 << i) != 0));
        }
        let mut staging: Vec<MetalBuf> = Vec::new();
        let enc = self.encoder(r);
        if r.concurrent {
            let hit = |set: &[(usize, usize, usize)], id: usize, a: usize, b: usize| set.iter().any(|&(i, s, e)| i == id && s < b && a < e);
            let conflict = touch.iter().any(|&(id, a, b, w)| hit(&r.pend_w, id, a, b) || (w && hit(&r.pend_r, id, a, b)));
            if conflict {
                // SAFETY: the encoder is open.
                unsafe { msg!(enc, self.s.memory_barrier, BARRIER_BUFFERS => usize; ()) };
                r.pend_r.clear();
                r.pend_w.clear();
                r.barriers += 1;
            }
            if let Some(t) = r.trace.as_mut() {
                t.push((name.to_string(), conflict));
            }
            for &(id, a, b, w) in &touch {
                if w {
                    r.pend_w.push((id, a, b));
                } else {
                    r.pend_r.push((id, a, b));
                }
            }
        }
        // SAFETY: the encoder is open; every bound buffer is alive for this call,
        // and the command buffer retains it until the GPU is done.
        unsafe {
            msg!(enc, self.s.set_pipeline, pipe.0 => Id; ());
            for (i, b) in bufs.iter().enumerate() {
                match b {
                    B::T(t) => {
                        let mb = self.buf(t)?;
                        keep_mapped(&mut r.mapped, mb);
                        msg!(enc, self.s.set_buffer, mb.id() => Id, mb.offset => usize, i => usize; ());
                    }
                    B::M(mb) => {
                        keep_mapped(&mut r.mapped, mb);
                        msg!(enc, self.s.set_buffer, mb.id() => Id, mb.offset => usize, i => usize; ())
                    }
                    B::H(bytes) if bytes.len() <= INLINE_BYTES => {
                        let pad = [0u8; 16];
                        let data: &[u8] = if bytes.is_empty() { &pad } else { bytes };
                        msg!(enc, self.s.set_bytes, data.as_ptr() as *const c_void => *const c_void, data.len() => usize, i => usize; ())
                    }
                    B::H(bytes) => {
                        let sb = self.host_buffer(bytes, true)?;
                        msg!(enc, self.s.set_buffer, sb.id() => Id, sb.offset => usize, i => usize; ());
                        // goes back to the pool right after this call: a later
                        // dispatch may get it as its output while this one still reads it
                        if r.concurrent {
                            r.pend_r.push((sb.id() as usize, sb.offset, sb.offset + sb.bytes));
                        }
                        staging.push(sb);
                    }
                }
            }
            let mut iv = [0i32; 16];
            iv[..ints.len()].copy_from_slice(ints);
            let mut fv = [0f32; 4];
            fv[..floats.len()].copy_from_slice(floats);
            msg!(enc, self.s.set_bytes, iv.as_ptr() as *const c_void => *const c_void, 64usize => usize, 20usize => usize; ());
            msg!(enc, self.s.set_bytes, fv.as_ptr() as *const c_void => *const c_void, 16usize => usize, 21usize => usize; ());
            if !resident.is_empty() {
                msg!(enc, self.s.use_resources, resident.as_ptr() => *const Id, resident.len() => usize, USAGE_READ => usize; ());
            }
            msg!(enc, self.s.dispatch_threadgroups, MTLSize::new(grid.0, grid.1, 1) => MTLSize, MTLSize::new(threads, 1, 1) => MTLSize; ());
        }
        drop(staging); // back to the pool, tagged with this command buffer
        if r.profile.is_some() {
            // one command buffer per dispatch, so its GPU time is this kernel's
            let before = r.gpu_seconds;
            self.sync(r)?;
            let dt = r.gpu_seconds - before;
            let by_shape = self.profile_shapes;
            if let Some(p) = r.profile.as_mut() {
                // (SQUATCHSERVE_METAL_PROFILE=shapes: one entry per kernel and grid)
                let key = if by_shape { format!("{name} {}x{}", grid.0, grid.1) } else { name.to_string() };
                let e = p.entry(key).or_insert((0.0, 0));
                e.0 += dt;
                e.1 += 1;
            }
        }
        r.dispatches += 1;
        self.dispatch_count.fetch_add(1, Ordering::Relaxed);
        let limit = if r.inflight.is_empty() { COMMIT_FIRST } else { COMMIT_EVERY };
        if r.dispatches >= limit {
            self.commit(r);
        }
        Ok(())
    }

    fn elementwise(&self, r: &mut Rec, name: &str, bufs: &[B<'_>], ints: &[i32], floats: &[f32], total: usize) -> Result<()> {
        self.dispatch(r, name, bufs, ints, floats, (total.div_ceil(256), 1), 256, &[])
    }

    fn zero_fill(&self, r: &mut Rec, b: &MetalBuf, bytes: usize) -> Result<()> {
        let words = bytes.div_ceil(4);
        self.elementwise(r, "fill_zero", &[B::M(b)], &[i32_of(words, "fill")?], &[], words)
    }

    /// y[n, out] = x[n, in] · Wᵀ into `y` (a tensor of shape [n, out]).
    /// `y = x·wᵀ`, then `ops` (as `unary` does them) when the matrix-vector
    /// kernels run; returns whether the ops were applied.
    fn linear_into(&self, r: &mut Rec, x: &Tensor, w: &LinearWeight, y: &Tensor, ops: &[Unary]) -> Result<bool> {
        let (n, k) = (x.rows(), x.cols());
        let m = w.out_features();
        let (ni, mi, ki) = (i32_of(n, "rows")?, i32_of(m, "outputs")?, i32_of(k, "inputs")?);
        // the matrix-vector kernels read 8 inputs at a time (and FP8 scales per 8)
        let vec_ok = k % 8 == 0 && match w {
            LinearWeight::Fp8Block { block, .. } => block[1] % 8 == 0,
            // 8 values of 2..=6 or 8 bits always lie within two 32-bit words; 7 bits may not.
            // The 8-wide reader also takes each row as whole 32-bit words.
            LinearWeight::Affine { group, bits, .. } => group % 8 == 0 && *bits != 7 && (k * bits) % 32 == 0,
            LinearWeight::Bf16(_) => true,
            LinearWeight::Nvfp4 { .. } | LinearWeight::Quant { .. } | LinearWeight::Gguf { .. } => false,
        };
        let small = n <= GEMV_MAX_ROWS && vec_ok;
        let grid = if small { (m.div_ceil(8), n.div_ceil(8)) } else { (m.div_ceil(64), n.div_ceil(64)) };
        // I[15]: the tile kernels may read 8 inputs at a time
        let v8 = vec_ok as i32;
        let threads = if small { 256 } else { 128 };
        // I[10..15), F: ops after the product (matrix-vector kernels only)
        let fused = small && !ops.is_empty() && ops.len() <= 4;
        let mut epi = [0i32; 5];
        let mut fl = [0f32; 4];
        if fused {
            epi[0] = ops.len() as i32;
            for (i, op) in ops.iter().enumerate() {
                (epi[1 + i], fl[i]) = match *op {
                    Unary::Silu => (0, 0.0),
                    Unary::Sigmoid => (1, 0.0),
                    Unary::Scale(c) => (2, c),
                };
            }
        }
        let [e0, e1, e2, e3, e4] = epi;
        match w {
            LinearWeight::Nvfp4 { .. } => return Err(Error::backend("NVFP4 weights are only supported by the CUDA backend")),
            LinearWeight::Quant { .. } => return Err(Error::backend("integer (q8/q4) weights are not supported by the Metal backend")),
            LinearWeight::Gguf { .. } => return Err(Error::backend("GGUF weights are supported by the Vulkan, ROCm and CPU backends, not Metal")),
            LinearWeight::Bf16(t) => {
                if t.dtype != DType::BF16 {
                    return Err(Error::backend("linear: bf16 weight has the wrong dtype"));
                }
                self.dispatch(r, if small { "gemv_bf16" } else { "gemm_bf16" }, &[B::T(y), B::T(x), B::T(t)], &[ni, mi, ki, 0, 0, 0, 0, 0, 0, 0, e0, e1, e2, e3, e4, v8], &fl, grid, threads, &[])?
            }
            LinearWeight::Fp8Block { w: wt, scale, block } => {
                if wt.dtype != DType::U8 || scale.dtype != DType::F32 || scale.numel() < m.div_ceil(block[0]) * k.div_ceil(block[1]) || block[0] == 0 || block[1] == 0 {
                    return Err(Error::backend("linear: FP8 weight or scales have the wrong shape"));
                }
                let (b0, b1) = (i32_of(block[0], "block")?, i32_of(block[1], "block")?);
                self.dispatch(r, if small { "gemv_fp8" } else { "gemm_fp8" }, &[B::T(y), B::T(x), B::T(wt), B::T(scale)], &[ni, mi, ki, b0, b1, 0, 0, 0, 0, 0, e0, e1, e2, e3, e4, v8], &fl, grid, threads, &[])?
            }
            LinearWeight::Affine { w: wt, scales, biases, bits, group, .. } => {
                check_affine(wt, scales, biases, *bits, *group, m, k)?;
                self.check_bf16(&[scales, biases], "linear")?;
                if self.buf(wt)?.offset % 4 != 0 {
                    return Err(Error::backend("linear: packed weight is not 4-byte aligned"));
                }
                let (bi, gi) = (i32_of(*bits, "bits")?, i32_of(*group, "group")?);
                // 4- and 8-bit decoding: 4 rows per simdgroup, inputs split
                // across SK simdgroups (enough threads to keep memory busy)
                if small && (*bits == 4 || *bits == 8) && group.is_power_of_two() && *group >= 8 && k % 256 == 0 && !self.gemv_simple.load(Ordering::Relaxed) {
                    let groups = m.div_ceil(4);
                    let mut sk = 1usize;
                    while sk < 16 && groups * sk * 32 < 40960 && sk * 2 <= k / 256 {
                        sk *= 2;
                    }
                    // threads per threadgroup within every variant's limit
                    // (the smallest, so the split `sk` is the same whatever
                    // the row count: rows stay bit-identical)
                    let lim = ["gemv_aff4_1", "gemv_aff4_2", "gemv_aff4_4", "gemv_aff4_8", "gemv_aff8_1", "gemv_aff8_2", "gemv_aff8_4", "gemv_aff8_8"]
                        .iter()
                        .filter_map(|nm| self.pipes.get(nm).map(|p| p.1 / 32))
                        .min()
                        .unwrap_or(1)
                        .max(1);
                    while sk > lim {
                        sk /= 2;
                    }
                    let g = self.gemv_rows.load(Ordering::Relaxed).max(1).min(16 / sk).min(lim / sk).min(groups).max(1);
                    let tgs = groups.div_ceil(g);
                    // rows per threadgroup: the smallest variant that fits (a
                    // wider one keeps registers for rows it doesn't have);
                    // each row's arithmetic is the same in every variant
                    let nt = match n {
                        1 => 1,
                        2 => 2,
                        3 | 4 => 4,
                        _ => 8,
                    };
                    let name = match (*bits, nt) {
                        (4, 1) => "gemv_aff4_1",
                        (4, 2) => "gemv_aff4_2",
                        (4, 4) => "gemv_aff4_4",
                        (4, _) => "gemv_aff4_8",
                        (_, 1) => "gemv_aff8_1",
                        (_, 2) => "gemv_aff8_2",
                        (_, 4) => "gemv_aff8_4",
                        _ => "gemv_aff8_8",
                    };
                    let ints = [ni, mi, ki, bi, gi, sk as i32, g as i32, 0, 0, 0, e0, e1, e2, e3, e4, v8];
                    // several rows: the lean kernels (2 output rows per
                    // simdgroup; 8 rows as two passes of 4), the same split
                    // `sk` and so the same bits
                    if n >= 2 && self.gemv_lean.load(Ordering::Relaxed) && self.buf(x)?.offset % 16 == 0 {
                        let lnt = if n == 2 { 2 } else { 4 };
                        let lname = if *bits == 4 { if lnt == 2 { "gemv_affv4_2" } else { "gemv_affv4_4" } } else if lnt == 2 { "gemv_affv8_2" } else { "gemv_affv8_4" };
                        if self.pipes.get(lname).is_some_and(|p| p.1 >= 32 * sk * g) {
                            self.dispatch(r, lname, &[B::T(y), B::T(x), B::T(wt), B::T(scales), B::T(biases)], &ints, &fl, (m.div_ceil(2).div_ceil(g), n.div_ceil(lnt)), 32 * sk * g, &[])?;
                            return Ok(fused);
                        }
                    }
                    self.dispatch(r, name, &[B::T(y), B::T(x), B::T(wt), B::T(scales), B::T(biases)], &ints, &fl, (tgs, n.div_ceil(nt)), 32 * sk * g, &[])?;
                    return Ok(fused);
                }
                if !small && vec_ok && k % 32 == 0 && self.nax.load(Ordering::Relaxed) {
                    let ints = [ni, mi, ki, bi, gi, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
                    self.dispatch(r, "gemm_affine_nax", &[B::T(y), B::T(x), B::T(wt), B::T(scales), B::T(biases)], &ints, &[], (m.div_ceil(64), n.div_ceil(64)), 128, &[])?;
                    return Ok(false);
                }
                let name = if small { "gemv_affine" } else { "gemm_affine" };
                self.dispatch(r, name, &[B::T(y), B::T(x), B::T(wt), B::T(scales), B::T(biases)], &[ni, mi, ki, bi, gi, 0, 0, 0, 0, 0, e0, e1, e2, e3, e4, v8], &fl, grid, threads, &[])?
            }
        }
        Ok(fused)
    }

    fn check_bf16(&self, ts: &[&Tensor], what: &str) -> Result<()> {
        for t in ts {
            if t.dtype != DType::BF16 {
                return Err(Error::backend(format!("{what}: expected a bf16 tensor, got {:?}", t.dtype)));
            }
            self.buf(t)?;
        }
        Ok(())
    }
}

/// For every kernel in the Metal source, which `[[buffer(i)]]` arguments it
/// may write: the `device` pointers not declared `const`. Template kernels
/// are found under each `host_name` they are instantiated as.
fn kernel_writes(src: &str) -> HashMap<String, u32> {
    let mut out: HashMap<String, u32> = HashMap::new();
    // kernel void NAME( ... ) : parameter lists, by name
    let mut by_name: HashMap<String, u32> = HashMap::new();
    let mut rest = src;
    while let Some(p) = rest.find("kernel void ") {
        let after = &rest[p + "kernel void ".len()..];
        let name_end = after.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(after.len());
        let name = after[..name_end].to_string();
        let tail = &after[name_end..];
        // instantiations (`gemv_aff<4, 1>(device ushort*, ...)`) have no buffer attributes
        if let Some(open) = tail.find('(') {
            let mut depth = 0usize;
            let mut close = None;
            for (i, ch) in tail[open..].char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(close) = close {
                let params = &tail[open + 1..close];
                // a comment could hide or fake a parameter: refuse (no mask,
                // so the backend won't start) rather than guess
                if params.contains("//") || params.contains("/*") {
                    rest = &after[name_end..];
                    continue;
                }
                let mut mask = 0u32;
                let mut has_attr = false;
                for prm in params.split(',') {
                    let prm = prm.trim();
                    if let Some(b) = prm.find("[[buffer(") {
                        has_attr = true;
                        let num: String = prm[b + 9..].chars().take_while(|c| c.is_ascii_digit()).collect();
                        if let Ok(i) = num.parse::<u32>() {
                            // read-only only when plainly `device const` /
                            // `const device` / `constant`; anything else
                            // counts as written (a needless barrier at worst)
                            let ro = prm.starts_with("device const ") || prm.starts_with("const device ") || prm.starts_with("constant ");
                            if !ro && i < 32 {
                                mask |= 1 << i;
                            }
                        }
                    }
                }
                if has_attr {
                    by_name.insert(name.clone(), mask);
                }
            }
        }
        rest = &after[name_end..];
    }
    for (k, v) in &by_name {
        out.insert(k.clone(), *v);
    }
    // template [[host_name("x")]] kernel void base<...>(...)
    let mut rest = src;
    while let Some(p) = rest.find("[[host_name(\"") {
        let after = &rest[p + 13..];
        let Some(q) = after.find('"') else { break };
        let host = after[..q].to_string();
        if let Some(kv) = after.find("kernel void ") {
            let base_start = &after[kv + 12..];
            let base_end = base_start.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(base_start.len());
            if let Some(&m) = by_name.get(&base_start[..base_end]) {
                out.insert(host, m);
            }
        }
        rest = &after[q..];
    }
    out
}

/// Sizes of an MLX affine weight `[m, k]` must fit what the kernels read.
fn check_affine(w: &Tensor, scales: &Tensor, biases: &Tensor, bits: usize, group: usize, m: usize, k: usize) -> Result<()> {
    if !(2..=8).contains(&bits) || group == 0 || k % group != 0 || (k * bits) % 32 != 0 {
        return Err(Error::backend(format!("affine weight: unsupported bits {bits} / group {group} for {k} inputs")));
    }
    if w.dtype != DType::U8 || w.numel() != m * k * bits / 8 || scales.numel() != m * (k / group) || biases.numel() != m * (k / group) {
        return Err(Error::backend("affine weight: sizes don't match its shape"));
    }
    Ok(())
}

impl MetalBackend {
    /// Device routing alone, for the op test: (experts, weights) per token
    /// and slot from `moe_route` or (`scan`) the earlier `moe_route_scan`.
    pub fn route_for_test(&self, logits: &Tensor, k: usize, normalize: bool, scan: bool) -> Result<(Vec<u32>, Vec<f32>)> {
        self.check_bf16(&[logits], "route")?;
        let (n, ne) = shape2(logits);
        if n == 0 || k == 0 || k > 16 || k > ne || ne > 1024 {
            return Err(Error::backend("route_for_test: unsupported sizes"));
        }
        let exps = self.zeros(DType::F32, &[n, k])?;
        let wts = self.zeros(DType::F32, &[n, k])?;
        {
            let mut r = self.lock()?;
            self.dispatch(&mut r, if scan { "moe_route_scan" } else { "moe_route" }, &[B::T(&exps), B::T(&wts), B::T(logits)], &[i32_of(ne, "experts")?, k as i32, normalize as i32], &[], (n, 1), 32, &[])?;
        }
        let e = self.to_host_f32(&exps)?.into_iter().map(f32::to_bits).collect();
        Ok((e, self.to_host_f32(&wts)?))
    }

    /// Decoding: route on the GPU and read the experts route by route, with no
    /// round trip to the host. Prompts (many routes) keep the host routing,
    /// which sorts routes by expert for the grouped GEMM.
    /// None: not handled here (the caller routes on the host).
    fn moe_routed_device(&self, x: &Tensor, router_logits: &Tensor, k: usize, normalize: bool, experts: &ExpertSet) -> Result<Option<Tensor>> {
        self.check_bf16(&[x, router_logits], "moe")?;
        let (n, d) = shape2(x);
        let ne = experts.experts.len();
        let Some(pe) = experts.packed.as_ref().and_then(|p| p.downcast_ref::<PackedExperts>()) else {
            return Ok(None);
        };
        let rn = n * k;
        if rn == 0 || rn > MOE_GEMV_MAX_ROUTES || k > 16 || k > ne || ne > 1024 || shape2(router_logits) != (n, ne) || pe.hidden != d {
            return Ok(None);
        }
        let inter = pe.inter;
        let ne_i = i32_of(ne, "experts")?;
        let (inter_i, d_i) = (i32_of(inter, "inter")?, i32_of(d, "hidden")?);
        let ints = |which: i32| -> [i32; 16] {
            if pe.kind == 0 {
                [inter_i, d_i, pe.q[0], pe.q[1], 0, 0, 0, 0, which, ne_i, 0, 0, 0, 0, 0, 1]
            } else {
                [inter_i, d_i, 0, 0, pe.q[0], pe.q[1], pe.q[2], pe.kind, which, ne_i, 0, 0, 0, 0, 0, 1]
            }
        };
        // route i = token * k + slot: its token, and per-token offsets for the combine
        let toks: Vec<u32> = (0..rn).map(|i| (i / k) as u32).collect();
        let tok_off: Vec<u32> = (0..=n).map(|t| (t * k) as u32).collect();
        let tok_routes: Vec<u32> = (0..rn as u32).collect();
        let out = self.act(&[n, d])?;
        let exps = self.alloc(rn * 4, false)?;
        let wts = self.alloc(rn * 4, false)?;
        let mut r = self.lock()?;
        self.dispatch(
            &mut r,
            "moe_route",
            &[B::M(&exps), B::M(&wts), B::T(router_logits)],
            &[i32_of(ne, "experts")?, k as i32, normalize as i32],
            &[],
            (n, 1),
            32,
            &[],
        )?;
        if self.moe_decode_affine(&mut r, pe, ne, x, &out, (B::H(bytes_of(&toks)), B::M(&exps), B::M(&wts)), &tok_off, &tok_routes, rn)? {
            return Ok(Some(out));
        }
        let a = self.alloc(rn * inter * 2, false)?;
        let y = self.alloc(rn * d * 2, false)?;
        self.dispatch(
            &mut r,
            "moe_gate_up",
            &[B::M(&a), B::T(x), B::H(bytes_of(&toks)), B::M(&exps), B::M(&pe.table), B::M(&pe.table)],
            &ints(0),
            &[],
            (inter.div_ceil(8), rn),
            256,
            &pe.resources,
        )?;
        self.dispatch(
            &mut r,
            "moe_down",
            &[B::M(&y), B::M(&a), B::H(&[]), B::M(&exps), B::M(&pe.table), B::M(&pe.table)],
            &ints(2),
            &[],
            (d.div_ceil(8), rn),
            256,
            &pe.resources,
        )?;
        self.elementwise(
            &mut r,
            "moe_combine",
            &[B::T(&out), B::M(&y), B::H(bytes_of(&tok_off)), B::H(bytes_of(&tok_routes)), B::M(&wts)],
            &[i32_of(n, "rows")?, d_i],
            &[],
            n * d,
        )?;
        Ok(Some(out))
    }

    /// Decoding with MLX affine experts: gate/up, then down with the weighted
    /// combine fused in, 1 row per simdgroup (4 with `set_moe_rows`). Route i reads row `toks[i]` of
    /// x, expert `exps[i]`, weight `wts[i]`; token t's routes in slot order
    /// are `tok_routes[tok_off[t]..tok_off[t+1]]`. Ok(false): shapes these
    /// kernels don't take (the caller uses the general ones).
    #[allow(clippy::too_many_arguments)]
    fn moe_decode_affine(
        &self,
        r: &mut Rec,
        pe: &PackedExperts,
        ne: usize,
        x: &Tensor,
        out: &Tensor,
        (toks, exps, wts): (B<'_>, B<'_>, B<'_>),
        tok_off: &[u32],
        tok_routes: &[u32],
        rn: usize,
    ) -> Result<bool> {
        let (bits_gu, bits_d, gs) = (pe.q[0], pe.q[1], pe.q[2]);
        let max_per_tok = tok_off.windows(2).map(|w| w[1].saturating_sub(w[0])).max().unwrap_or(0);
        let gate_up = match bits_gu {
            4 => "moe_gate_up_aff4",
            8 => "moe_gate_up_aff8",
            _ => return Ok(false),
        };
        let down = match bits_d {
            4 => "moe_down_comb4",
            5 => "moe_down_comb5",
            6 => "moe_down_comb6",
            8 => "moe_down_comb8",
            _ => return Ok(false),
        };
        if pe.kind != 1 || gs < 16 || gs % 16 != 0 || (gs as u32).count_ones() != 1 || pe.inter % 512 != 0 || pe.hidden % 512 != 0 || max_per_tok > 16 || self.gemv_simple.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let n = tok_off.len() - 1;
        let (inter, d) = (pe.inter, pe.hidden);
        let ints = [i32_of(inter, "inter")?, i32_of(d, "hidden")?, gs, i32_of(ne, "experts")?, 4];
        // rows per simdgroup: 1 (faster on the M5 Max), or the earlier 4 for
        // tests (`set_moe_rows`); every row's arithmetic is the same
        let rows = if self.moe_rows4.load(Ordering::Relaxed) { 4 } else { 1 };
        let (gate_up, down) = if rows == 4 { (format!("{gate_up}_r4"), format!("{down}_r4")) } else { (gate_up.to_string(), down.to_string()) };
        let a = self.alloc(rn * inter * 2, false)?;
        self.dispatch(r, &gate_up, &[B::M(&a), B::T(x), toks, exps.clone(), B::M(&pe.table)], &ints, &[], (inter.div_ceil(rows * 4), rn), 128, &pe.resources)?;
        self.dispatch(
            r,
            &down,
            &[B::T(out), B::M(&a), B::H(bytes_of(tok_off)), B::H(bytes_of(tok_routes)), wts, exps, B::M(&pe.table)],
            &ints[..4],
            &[],
            (d.div_ceil(rows), n),
            256,
            &pe.resources,
        )?;
        Ok(true)
    }

    /// One table of GPU addresses per MoE layer: FP8 (ExpertFp8, 6 pointers
    /// per expert) or MLX affine (ExpertAffine, 9 pointers).
    fn pack_experts(&self, experts: &[Expert]) -> Result<PackedExperts> {
        let first = experts.first().ok_or_else(|| Error::backend("no experts"))?;
        let (inter, hidden) = (first.gate.out_features(), first.gate.in_features());
        let mut words: Vec<u64> = Vec::new();
        let mut keep: Vec<Tensor> = Vec::new();
        let mut resources: Vec<Id> = Vec::new();
        let mut add = |t: &Tensor, words: &mut Vec<u64>| -> Result<()> {
            let b = self.buf(t)?;
            words.push(b.gpu);
            if !resources.contains(&b.id()) {
                resources.push(b.id());
            }
            keep.push(t.clone());
            Ok(())
        };
        let bad = || Error::backend("experts of one layer differ in shape or format");
        // the MoE kernels read 8 inputs at a time (and MLX rows as whole 32-bit words)
        if inter % 32 != 0 || hidden % 32 != 0 {
            return Err(Error::backend("expert sizes must be multiples of 32"));
        }
        let (kind, q) = match &first.gate {
            LinearWeight::Fp8Block { block, .. } if block[1] % 8 == 0 && block[0] > 0 => (0, [i32_of(block[0], "block")?, i32_of(block[1], "block")?, 0]),
            LinearWeight::Affine { bits, group, .. } if *group % 8 == 0 && *bits != 7 => {
                let bits_d = match &first.down {
                    LinearWeight::Affine { bits, group: gd, .. } if *bits != 7 && gd == group => *bits,
                    _ => return Err(bad()),
                };
                (1, [i32_of(*bits, "bits")?, i32_of(bits_d, "bits")?, i32_of(*group, "group")?])
            }
            _ => return Err(Error::backend("these experts are not in a form the Metal MoE kernels read")),
        };
        for e in experts {
            for (i, lw) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                let (m, k) = if i == 2 { (hidden, inter) } else { (inter, hidden) };
                if lw.out_features() != m || lw.in_features() != k {
                    return Err(bad());
                }
                match (kind, lw) {
                    (0, LinearWeight::Fp8Block { w, scale, block }) => {
                        if w.dtype != DType::U8 || scale.dtype != DType::F32 || [i32_of(block[0], "block")?, i32_of(block[1], "block")?] != [q[0], q[1]] || scale.numel() < m.div_ceil(block[0]) * k.div_ceil(block[1]) || w.numel() != m * k {
                            return Err(bad());
                        }
                        add(w, &mut words)?;
                        add(scale, &mut words)?;
                    }
                    (1, LinearWeight::Affine { w, scales, biases, bits, group, .. }) => {
                        let want_bits = if i == 2 { q[1] } else { q[0] };
                        check_affine(w, scales, biases, *bits, *group, m, k)?;
                        self.check_bf16(&[scales, biases], "experts")?;
                        if i32_of(*bits, "bits")? != want_bits || i32_of(*group, "group")? != q[2] || self.buf(w)?.offset % 4 != 0 {
                            return Err(bad());
                        }
                        add(w, &mut words)?;
                        add(scales, &mut words)?;
                        add(biases, &mut words)?;
                    }
                    _ => return Err(bad()),
                }
            }
        }
        let table = self.host_buffer(bytes_of(&words), false)?;
        Ok(PackedExperts { table, resources, kind, inter, hidden, q, _keep: keep })
    }
}

fn shape2(t: &Tensor) -> (usize, usize) {
    (t.rows(), t.cols())
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        if let Ok(mut r) = self.rec.lock() {
            let _ = self.sync(&mut r);
        }
    }
}

impl Backend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
    }
    /// NVFP4 experts: FP8 or MLX-quantized experts only.
    fn supports_nvfp4_experts(&self) -> bool {
        false
    }

    fn info(&self) -> BackendInfo {
        // SAFETY: valid device.
        let (total, used) = unsafe { (msg!(self.device.0, self.s.recommended_max; u64), msg!(self.device.0, self.s.current_allocated; usize) as u64) };
        BackendInfo { name: "metal".into(), device: self.device_name.clone(), memory_total: Some(total), memory_free: Some(total.saturating_sub(used)) }
    }

    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let (dtype, bytes): (DType, &[u8]) = match data {
            HostData::Bf16(v) => (DType::BF16, bytes_of(v)),
            HostData::F32(v) => (DType::F32, bytes_of(v)),
            HostData::U8(v) => (DType::U8, v),
        };
        if bytes.len() != numel * dsize(dtype) {
            return Err(Error::backend("upload: data doesn't match the shape"));
        }
        let b = self.host_buffer(bytes, true)?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        let v = &w.view;
        let numel = v.numel();
        let same = matches!((v.dtype, dtype), (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3 | StDtype::U8 | StDtype::U32, DType::U8));
        if same {
            let (file, start, end) = v.mapping();
            // packed MLX weights are read as 32-bit words
            let align = if v.dtype == StDtype::U32 { 4 } else { dsize(dtype) };
            if end - start == numel * dsize(dtype) && (file.map.as_ptr() as usize + start) % align == 0 && end <= file.map.len() {
                let b = self.mapped_view(&file, start, end)?;
                return Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(b)));
            }
        }
        // converted or misaligned: a copy (small tensors only in practice)
        let bytes: Vec<u8> = match (v.dtype, dtype) {
            (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3 | StDtype::U8 | StDtype::U32, DType::U8) => v.bytes().to_vec(),
            (StDtype::BF16, DType::F32) => v.to_f32()?.iter().flat_map(|x| x.to_le_bytes()).collect(),
            (from, to) => return Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        };
        let b = self.host_buffer(&bytes, false)?;
        Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(b)))
    }

    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let b = self.alloc_owned_zeroed(numel * dsize(dtype))?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let b = self.buf(t)?;
        {
            let mut r = self.lock()?;
            self.sync(&mut r)?;
        }
        let n = t.numel();
        // SAFETY: the GPU is idle and the buffer holds at least numel elements.
        Ok(unsafe {
            match t.dtype {
                DType::BF16 => std::slice::from_raw_parts(b.ptr() as *const u16, n).iter().map(|&x| bf16_to_f32(x)).collect(),
                DType::F32 => std::slice::from_raw_parts(b.ptr() as *const f32, n).to_vec(),
                DType::U8 => std::slice::from_raw_parts(b.ptr() as *const u8, n).iter().map(|&x| x as f32).collect(),
            }
        })
    }

    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        if dst.cols() != src.cols() || dst.dtype != src.dtype || dst_row + n > dst.rows() || src_row + n > src.rows() {
            return Err(Error::backend("copy_rows: rows out of range or shapes differ"));
        }
        let row_bytes = dst.cols() * dsize(dst.dtype);
        if n == 0 {
            return Ok(());
        }
        if row_bytes % 2 != 0 {
            return Err(Error::backend("copy_rows: odd row size"));
        }
        let mut r = self.lock()?;
        let count = n * row_bytes / 2;
        self.elementwise(
            &mut r,
            "copy_u16",
            &[B::T(dst), B::T(src)],
            &[i32_of(count, "copy")?, i32_of(dst_row * row_bytes / 2, "copy")?, i32_of(src_row * row_bytes / 2, "copy")?],
            &[],
            count,
        )
    }

    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        refuse_unsupported_nvfp4(self, &experts)?;
        let packed = match self.pack_experts(&experts) {
            Ok(p) => Some(Arc::new(p) as Arc<dyn std::any::Any + Send + Sync>),
            // not a form the kernels read: moe_experts reports it if used
            Err(_) => None,
        };
        Ok(ExpertSet { experts: Arc::new(experts), packed })
    }

    fn synchronize(&self) -> Result<()> {
        let mut r = self.lock()?;
        self.sync(&mut r)
    }

    fn take_gpu_time(&self) -> Option<f64> {
        Some(MetalBackend::take_gpu_seconds(self))
    }

    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        self.check_bf16(&[table], "embedding")?;
        let (v, d) = shape2(table);
        if ids.iter().any(|&i| i as usize >= v) {
            return Err(Error::invalid("token id outside the embedding table"));
        }
        let out = self.act(&[ids.len(), d])?;
        let mut r = self.lock()?;
        self.elementwise(&mut r, "embedding", &[B::T(&out), B::T(table), B::H(bytes_of(ids))], &[i32_of(ids.len(), "ids")?, i32_of(d, "dim")?], &[], ids.len() * d)?;
        Ok(out)
    }

    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        self.check_bf16(&[x], "linear")?;
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let m = w.out_features();
        match w {
            LinearWeight::Bf16(t) | LinearWeight::Fp8Block { w: t, .. } if t.numel() != m * k => {
                return Err(Error::backend("linear: weight size doesn't match its shape"));
            }
            _ => {}
        }
        let out = self.act(&[n, m])?;
        let mut r = self.lock()?;
        self.linear_into(&mut r, x, w, &out, &[])?;
        Ok(out)
    }

    fn linear_unary(&self, x: &Tensor, w: &LinearWeight, ops: &[Unary]) -> Result<Tensor> {
        self.check_bf16(&[x], "linear")?;
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let m = w.out_features();
        match w {
            LinearWeight::Bf16(t) | LinearWeight::Fp8Block { w: t, .. } if t.numel() != m * k => {
                return Err(Error::backend("linear: weight size doesn't match its shape"));
            }
            _ => {}
        }
        let out = self.act(&[n, m])?;
        let fused = {
            let mut r = self.lock()?;
            self.linear_into(&mut r, x, w, &out, ops)?
        };
        if fused {
            return Ok(out);
        }
        let mut y = out;
        for &op in ops {
            y = self.unary(&y, op)?;
        }
        Ok(y)
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        self.check_bf16(&[x, w], "rms_norm")?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 || w.numel() == 0 {
            return Err(Error::backend("rms_norm: columns not a multiple of the group"));
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        self.dispatch(
            &mut r,
            "rms_norm",
            &[B::T(&out), B::T(x), B::T(w)],
            &[i32_of(c, "cols")?, i32_of(group, "group")?, i32_of(w.numel(), "weight")?, unit_offset as i32],
            &[eps],
            (n * (c / group), 1),
            256,
            &[],
        )?;
        Ok(out)
    }

    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        self.check_bf16(&[x, z, w], "gated_rms_norm")?;
        check_same_shape(x, z, "gated_rms_norm")?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 || w.numel() == 0 {
            return Err(Error::backend("gated_rms_norm: columns not a multiple of the group"));
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        self.dispatch(
            &mut r,
            "gated_rms_norm",
            &[B::T(&out), B::T(x), B::T(z), B::T(w)],
            &[i32_of(c, "cols")?, i32_of(group, "group")?, i32_of(w.numel(), "weight")?],
            &[eps],
            (n * (c / group), 1),
            128,
            &[],
        )?;
        Ok(out)
    }

    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        self.check_bf16(&[x], "unary")?;
        let n = x.numel();
        let out = self.act(&x.shape)?;
        let (code, c) = match op {
            Unary::Silu => (0, 0.0),
            Unary::Sigmoid => (1, 0.0),
            Unary::Scale(c) => (2, c),
        };
        let mut r = self.lock()?;
        self.elementwise(&mut r, "unary", &[B::T(&out), B::T(x)], &[i32_of(n, "size")?, code], &[c], n)?;
        Ok(out)
    }

    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        self.check_bf16(&[a, b], "binary")?;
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
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "binary",
            &[B::T(&out), B::T(a), B::T(b)],
            &[i32_of(total, "size")?, i32_of(c.max(1), "cols")?, if op == Binary::Add { 0 } else { 1 }, if bc == Broadcast::Same { 0 } else { 1 }],
            &[],
            total,
        )?;
        Ok(out)
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        self.check_bf16(&[gate, up], "swiglu")?;
        check_same_shape(gate, up, "swiglu")?;
        let n = gate.numel();
        let out = self.act(&gate.shape)?;
        let mut r = self.lock()?;
        self.elementwise(&mut r, "swiglu", &[B::T(&out), B::T(gate), B::T(up)], &[i32_of(n, "size")?], &[], n)?;
        Ok(out)
    }

    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        self.check_bf16(&[x], "strided_cols")?;
        let (n, c) = shape2(x);
        if groups == 0 || (groups - 1) * stride + offset + len > c {
            return Err(Error::backend("strided_cols: out of range"));
        }
        let out = self.act(&[n, groups * len])?;
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "strided_cols",
            &[B::T(&out), B::T(x)],
            &[i32_of(n, "rows")?, i32_of(c, "cols")?, i32_of(groups, "groups")?, i32_of(stride, "stride")?, i32_of(offset, "offset")?, i32_of(len, "len")?],
            &[],
            n * groups * len,
        )?;
        Ok(out)
    }

    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        self.check_bf16(&[x], "tile_cols")?;
        let (n, d) = shape2(x);
        let out = self.act(&[n, d * times])?;
        let mut r = self.lock()?;
        self.elementwise(&mut r, "tile_cols", &[B::T(&out), B::T(x)], &[i32_of(n, "rows")?, i32_of(d, "cols")?, i32_of(times, "times")?], &[], n * d * times)?;
        Ok(out)
    }

    /// The DFlash2 drafter's column join, on the GPU (one copy per part).
    fn concat_cols(&self, parts: &[&Tensor]) -> Result<Tensor> {
        let first = parts.first().ok_or_else(|| Error::backend("concat_cols: nothing to join"))?;
        let n = first.rows();
        if parts.iter().any(|t| t.rows() != n || t.dtype != DType::BF16) {
            return Err(Error::backend("concat_cols: parts need the same rows, bf16"));
        }
        self.check_bf16(parts, "concat_cols")?;
        let total: usize = parts.iter().map(|t| t.cols()).sum();
        let out = self.act(&[n, total])?;
        let mut r = self.lock()?;
        let mut off = 0usize;
        for t in parts {
            let cp = t.cols();
            // the kernel counts elements in 32 bits
            i32_of(n * cp, "elements")?;
            if n * cp > 0 {
                self.elementwise(
                    &mut r,
                    "place_cols",
                    &[B::T(&out), B::T(t)],
                    &[i32_of(n, "rows")?, i32_of(cp, "part cols")?, i32_of(total, "total cols")?, i32_of(off, "col offset")?],
                    &[],
                    n * cp,
                )?;
            }
            off += cp;
        }
        Ok(out)
    }

    /// The DFlash2 block convolution on the GPU, rounded as the host does.
    fn block_conv2(&self, x: &Tensor, base: &Tensor, dk: &Tensor, col: usize, group: usize) -> Result<Tensor> {
        self.check_bf16(&[x, base, dk], "block_conv2")?;
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 || base.numel() != 2 * c || dk.rows() != n || dk.cols() < col + 2 * (c / group) {
            return Err(Error::backend("block_conv2: shapes don't fit"));
        }
        // the kernel counts elements in 32 bits
        i32_of(n * c, "elements")?;
        let out = self.act(&[n, c])?;
        if n == 0 || c == 0 {
            return Ok(out);
        }
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "block_conv2",
            &[B::T(&out), B::T(x), B::T(base), B::T(dk)],
            &[i32_of(n, "rows")?, i32_of(c, "cols")?, i32_of(dk.cols(), "dk cols")?, i32_of(col, "dk col")?, i32_of(group, "group")?],
            &[],
            n * c,
        )?;
        Ok(out)
    }

    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        self.check_bf16(&[x, w], "hc_mix")?;
        check_same_shape(x, w, "hc_mix")?;
        let (n, c) = shape2(x);
        if streams == 0 || c % streams != 0 {
            return Err(Error::backend("hc_mix: columns not a multiple of the streams"));
        }
        let d = c / streams;
        let out = self.act(&[n, d])?;
        let mut r = self.lock()?;
        self.elementwise(&mut r, "hc_mix", &[B::T(&out), B::T(x), B::T(w)], &[i32_of(n, "rows")?, i32_of(streams, "streams")?, i32_of(d, "dim")?], &[], n * d)?;
        Ok(out)
    }

    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        self.check_bf16(&[hyper, h, iw], "hc_inject")?;
        let (n, c) = shape2(hyper);
        let (d, s) = (h.cols(), iw.cols());
        if s * d != c || h.rows() != n || iw.rows() != n {
            return Err(Error::backend("hc_inject: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "hc_inject",
            &[B::T(&out), B::T(hyper), B::T(h), B::T(iw)],
            &[i32_of(n, "rows")?, i32_of(s, "streams")?, i32_of(d, "dim")?],
            &[],
            n * c,
        )?;
        Ok(out)
    }

    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu: bool) -> Result<Tensor> {
        self.check_bf16(&[x, w, state], "conv1d")?;
        let (n, c) = shape2(x);
        let (wc, k) = shape2(w);
        if k == 0 || dilation == 0 {
            return Err(Error::backend("conv1d: empty kernel"));
        }
        let hist = (k - 1) * dilation;
        if wc != c || state.cols() != c || state.rows() != hist {
            return Err(Error::backend("conv1d: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        let ints = [i32_of(n, "rows")?, i32_of(c, "channels")?, i32_of(k, "kernel")?, i32_of(dilation, "dilation")?, silu as i32];
        self.elementwise(&mut r, "conv1d_causal", &[B::T(&out), B::T(x), B::T(w), B::T(state)], &ints, &[], n * c)?;
        if hist > 0 {
            let next = self.alloc(hist * c * 2, false)?;
            self.elementwise(&mut r, "conv_state_next", &[B::M(&next), B::T(x), B::T(state)], &[ints[0], ints[1], i32_of(hist, "hist")?], &[], hist * c)?;
            let count = hist * c;
            self.elementwise(&mut r, "copy_u16", &[B::T(state), B::M(&next)], &[i32_of(count, "copy")?, 0, 0], &[], count)?;
        }
        Ok(out)
    }

    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        self.check_bf16(&[a, b, a_log, dt_bias], "deltanet_gates")?;
        check_same_shape(a, b, "deltanet_gates")?;
        let (n, h) = shape2(a);
        if a_log.numel() != h || dt_bias.numel() != h {
            return Err(Error::backend("deltanet_gates: shapes don't fit"));
        }
        let g = self.tensor(DType::F32, &[n, h])?;
        let beta = self.act(&[n, h])?;
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "deltanet_gates",
            &[B::T(&g), B::T(&beta), B::T(a), B::T(b), B::T(a_log), B::T(dt_bias)],
            &[i32_of(n, "rows")?, i32_of(h, "heads")?],
            &[],
            n * h,
        )?;
        Ok((g, beta))
    }

    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        self.check_bf16(&[qkv, beta], "delta_rule")?;
        let (n, c) = shape2(qkv);
        if dk != 128 || dv % 32 != 0 || dv == 0 {
            return Err(Error::backend(format!("the Metal delta-rule kernel supports key size 128 and value sizes in steps of 32 (got {dk}, {dv})")));
        }
        if hk == 0 || hv % hk != 0 || c != 2 * hk * dk + hv * dv || state.numel() != hv * dk * dv || state.dtype != DType::F32 || g.dtype != DType::F32 || g.numel() != n * hv || beta.numel() != n * hv {
            return Err(Error::backend("delta_rule: shapes don't fit"));
        }
        self.buf(g)?;
        self.buf(state)?;
        let out = self.act(&[n, hv * dv])?;
        let mut r = self.lock()?;
        // prompts (more rows than a drafting check, whose rows must match
        // decoding's bit for bit): the wider kernel, if not turned off
        let wide = n > INVARIANT_ROWS && dv % 8 == 0 && self.wide_delta.load(Ordering::Relaxed);
        self.dispatch(
            &mut r,
            if wide { "delta_rule_128_wide" } else { "delta_rule_128" },
            &[B::T(&out), B::T(qkv), B::T(g), B::T(beta), B::T(state)],
            &[i32_of(n, "rows")?, i32_of(hk, "heads")?, i32_of(hv, "heads")?, i32_of(dv, "dim")?],
            &[],
            (hv * dv / if wide { 8 } else { 32 }, 1),
            32,
            &[],
        )?;
        Ok(out)
    }

    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        self.check_bf16(&[x], "rope")?;
        let (n, c) = shape2(x);
        if positions.len() != n || head_dim == 0 || c % head_dim != 0 || rot_dim > head_dim || inv_freq.len() * 2 != rot_dim {
            return Err(Error::backend("rope: shapes don't fit"));
        }
        // cos/sin on the host, exactly like the CPU reference: float32 angle,
        // cos/sin in float64, rounded to float32 then bf16.
        let half = rot_dim / 2;
        let mut cs = Vec::with_capacity(n * half * 2);
        for &p in positions {
            for &f in inv_freq {
                let a = (p as f32 * f) as f64;
                cs.push(round_bf16(a.cos() as f32));
                cs.push(round_bf16(a.sin() as f32));
            }
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "rope",
            &[B::T(&out), B::T(x), B::H(bytes_of(&cs))],
            &[i32_of(n, "rows")?, i32_of(c / head_dim, "heads")?, i32_of(head_dim, "dim")?, i32_of(rot_dim, "rot")?],
            &[],
            n * c,
        )?;
        Ok(out)
    }

    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        self.check_bf16(&[x], "mean_rows")?;
        let (n, c) = shape2(x);
        if group == 0 || n % group != 0 {
            return Err(Error::backend("mean_rows: rows not a multiple of the group"));
        }
        let out = self.act(&[n / group, c])?;
        let mut r = self.lock()?;
        self.elementwise(&mut r, "mean_rows", &[B::T(&out), B::T(x)], &[i32_of(n / group, "rows")?, i32_of(c, "cols")?, i32_of(group, "group")?], &[], n / group * c)?;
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
        self.check_bf16(&[q, k_cache, v_cache], "attention")?;
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || queries.len() != n || head_dim % 32 != 0 || head_dim == 0 || head_dim > 512 {
            return Err(Error::backend("attention: shapes don't fit (head size must be a multiple of 32, at most 512)"));
        }
        if kv_heads == 0 || heads % kv_heads != 0 || k_cache.cols() != kv_heads * head_dim || v_cache.cols() != kv_heads * head_dim || v_cache.rows() < k_cache.rows() {
            return Err(Error::backend("attention: cache shapes don't fit"));
        }
        let mut keys: Vec<u32> = Vec::new();
        let mut off: Vec<u32> = vec![0];
        for qr in queries {
            let ks = selected_keys(qr, group_size.max(1));
            if ks.iter().any(|&p| p >= k_cache.rows()) {
                return Err(Error::backend("attention: key outside the cache"));
            }
            keys.extend(ks.iter().map(|&p| p as u32));
            off.push(u32::try_from(keys.len()).map_err(|_| Error::backend("attention: too many keys"))?);
        }
        if keys.is_empty() {
            keys.push(0);
        }
        let out = self.act(&[n, qc])?;
        let mut r = self.lock()?;
        let ints = [i32_of(heads, "heads")?, i32_of(kv_heads, "heads")?, i32_of(head_dim, "dim")?];
        // few queries over many keys (decoding): split each query's keys so the
        // whole GPU works on it, then merge the partial softmaxes
        // (always for few queries, so decoding one token and checking a few
        // drafted ones run the same arithmetic per query)
        let decode = n <= INVARIANT_ROWS || n * heads < 256;
        let splits = if decode { off.windows(2).map(|w| { let len = (w[1] - w[0]) as usize; len.div_ceil(len.div_ceil(32).max(256)) }).max().unwrap_or(1).max(1) } else { 1 };
        if decode {
            let part = self.alloc(n * heads * splits * (head_dim + 2) * 4, false)?;
            let iv = [ints[0], ints[1], ints[2], splits as i32];
            self.dispatch(
                &mut r,
                "attention_part",
                &[B::M(&part), B::T(q), B::T(k_cache), B::T(v_cache), B::H(bytes_of(&keys)), B::H(bytes_of(&off))],
                &iv,
                &[scale],
                (n * heads, splits),
                256,
                &[],
            )?;
            self.dispatch(&mut r, "attention_merge", &[B::T(&out), B::M(&part)], &iv, &[], (n * heads, 1), 32, &[])?;
            return Ok(out);
        }
        // prompts on the matrix units: each query's keys one run of cache
        // rows, the same start for each block of ATTN_NAX_BLOCK queries
        if head_dim == 256 && self.nax.load(Ordering::Relaxed) && !self.attn_simple.load(Ordering::Relaxed) {
            if let Some((ks, kl)) = key_runs(&keys, &off, ATTN_NAX_BLOCK) {
                let iv = [i32_of(n, "rows")?, ints[0], ints[1]];
                self.dispatch(
                    &mut r,
                    "attention_nax",
                    &[B::T(&out), B::T(q), B::T(k_cache), B::T(v_cache), B::H(bytes_of(&ks)), B::H(bytes_of(&kl))],
                    &iv,
                    &[scale],
                    (n.div_ceil(ATTN_NAX_BLOCK), heads),
                    128,
                    &[],
                )?;
                return Ok(out);
            }
        }
        // many queries (prompts): read each key once for the 8 heads that share it
        if head_dim == 256 && heads == 8 * kv_heads && !self.attn_simple.load(Ordering::Relaxed) {
            self.dispatch(
                &mut r,
                "attention_gqa8",
                &[B::T(&out), B::T(q), B::T(k_cache), B::T(v_cache), B::H(bytes_of(&keys)), B::H(bytes_of(&off))],
                &ints,
                &[scale],
                (n * kv_heads, 1),
                256,
                &[],
            )?;
            return Ok(out);
        }
        self.dispatch(
            &mut r,
            "attention",
            &[B::T(&out), B::T(q), B::T(k_cache), B::T(v_cache), B::H(bytes_of(&keys)), B::H(bytes_of(&off))],
            &ints,
            &[scale],
            (n * heads, 1),
            256,
            &[],
        )?;
        Ok(out)
    }

    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        self.check_bf16(&[q, keys], "index_scores")?;
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || keys.cols() != head_dim || num_groups > keys.rows() {
            return Err(Error::backend("index_scores: shapes don't fit"));
        }
        let out = self.tensor(DType::F32, &[n, num_groups])?;
        let mut r = self.lock()?;
        self.elementwise(
            &mut r,
            "index_scores",
            &[B::T(&out), B::T(q), B::T(keys)],
            &[i32_of(n, "rows")?, i32_of(num_groups, "groups")?, i32_of(heads, "heads")?, i32_of(head_dim, "dim")?],
            &[],
            n * num_groups * 32,
        )?;
        Ok(out)
    }

    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        self.check_bf16(&[x], "moe")?;
        let (n, d) = shape2(x);
        let pe = experts
            .packed
            .as_ref()
            .and_then(|p| p.downcast_ref::<PackedExperts>())
            .ok_or_else(|| Error::backend("the Metal backend needs FP8 or MLX-quantized experts"))?;
        if pe.hidden != d {
            return Err(Error::backend("moe: hidden size doesn't match the experts"));
        }
        let ne = experts.experts.len();
        if routes.iter().any(|r| r.token as usize >= n || r.expert as usize >= ne) {
            return Err(Error::backend("moe: route out of range"));
        }
        let rn = routes.len();
        let inter = pe.inter;
        let out = self.act(&[n, d])?;
        let mut r = self.lock()?;
        if rn == 0 {
            let ob = self.buf(&out)?;
            self.zero_fill(&mut r, ob, n * d * 2)?;
            return Ok(out);
        }
        // the kernels read `I` as [inter, hidden, b0, b1, bits_gu, bits_d, gs, kind, which, experts]
        let (inter_i, d_i) = (i32_of(inter, "inter")?, i32_of(d, "hidden")?);
        let ne_i = i32_of(ne, "experts")?;
        // I[15] = 1: packing checked that 8-wide reads are safe
        let ints = |which: i32| -> [i32; 16] {
            if pe.kind == 0 {
                [inter_i, d_i, pe.q[0], pe.q[1], 0, 0, 0, 0, which, ne_i, 0, 0, 0, 0, 0, 1]
            } else {
                [inter_i, d_i, 0, 0, pe.q[0], pe.q[1], pe.q[2], pe.kind, which, ne_i, 0, 0, 0, 0, 0, 1]
            }
        };
        // y_row[i]: the row of Y holding route i's expert output
        let mut y_row = vec![0u32; rn];
        let y = self.alloc(rn * d * 2, false)?;
        if rn <= MOE_GEMV_MAX_ROUTES {
            // Decoding: read the experts route by route.
            let toks: Vec<u32> = routes.iter().map(|rt| rt.token).collect();
            let exps: Vec<u32> = routes.iter().map(|rt| rt.expert).collect();
            {
                // routes in slot order per token (route i's weight at i)
                let mut per_tok: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
                for (i, rt) in routes.iter().enumerate() {
                    per_tok[rt.token as usize].push((rt.slot, i as u32));
                }
                let mut tok_off = vec![0u32];
                let mut tok_routes = Vec::with_capacity(rn);
                for t in per_tok.iter_mut() {
                    t.sort_unstable();
                    tok_routes.extend(t.iter().map(|&(_, i)| i));
                    tok_off.push(tok_routes.len() as u32);
                }
                let weights: Vec<f32> = routes.iter().map(|rt| rt.weight).collect();
                let hb = (B::H(bytes_of(&toks)), B::H(bytes_of(&exps)), B::H(bytes_of(&weights)));
                if self.moe_decode_affine(&mut r, pe, ne, x, &out, hb, &tok_off, &tok_routes, rn)? {
                    return Ok(out);
                }
            }
            for (i, v) in y_row.iter_mut().enumerate() {
                *v = i as u32;
            }
            let a = self.alloc(rn * inter * 2, false)?;
            self.dispatch(
                &mut r,
                "moe_gate_up",
                &[B::M(&a), B::T(x), B::H(bytes_of(&toks)), B::H(bytes_of(&exps)), B::M(&pe.table), B::M(&pe.table)],
                &ints(0),
                &[],
                (inter.div_ceil(8), rn),
                256,
                &pe.resources,
            )?;
            self.dispatch(
                &mut r,
                "moe_down",
                &[B::M(&y), B::M(&a), B::H(&[]), B::H(bytes_of(&exps)), B::M(&pe.table), B::M(&pe.table)],
                &ints(2),
                &[],
                (d.div_ceil(8), rn),
                256,
                &pe.resources,
            )?;
        } else {
            // Prompt reading: routes sorted by expert, one grouped GEMM per projection.
            let mut order: Vec<usize> = (0..rn).collect();
            order.sort_by_key(|&i| (routes[i].expert, i));
            let mut rtok = Vec::with_capacity(rn);
            let mut tiles: Vec<i32> = Vec::new();
            let mut s = 0;
            while s < rn {
                let e = routes[order[s]].expert;
                let mut t = s;
                while t < rn && routes[order[t]].expert == e {
                    t += 1;
                }
                let mut a = s;
                while a < t {
                    let cnt = (t - a).min(64);
                    tiles.extend([e as i32, a as i32, cnt as i32]);
                    a += cnt;
                }
                s = t;
            }
            for (pos, &i) in order.iter().enumerate() {
                rtok.push(routes[i].token);
                y_row[i] = pos as u32;
            }
            let ntiles = tiles.len() / 3;
            let g = self.alloc(rn * inter * 2, false)?;
            let u = self.alloc(rn * inter * 2, false)?;
            let a = self.alloc(rn * inter * 2, false)?;
            let rtok_b = self.host_buffer(bytes_of(&rtok), true)?;
            let tiles_b = self.host_buffer(bytes_of(&tiles), true)?;
            // MLX affine experts on the matrix units (same tiles and outputs)
            let nax = self.nax.load(Ordering::Relaxed)
                && pe.kind == 1
                && pe.q[0] != 7
                && pe.q[1] != 7
                && pe.q[2] % 8 == 0
                && inter % 32 == 0
                && d % 32 == 0;
            // the matrix-unit kernel takes the affine table at buffer(4);
            // moe_gemm takes the fp8 table at 4 and the affine one at 5
            let gemm = if nax { "moe_gemm_aff_nax" } else { "moe_gemm" };
            let tables: &[B] = if nax { &[B::M(&pe.table)] } else { &[B::M(&pe.table), B::M(&pe.table)] };
            for (which, outb) in [(0, &g), (1, &u)] {
                let bufs = [&[B::M(outb), B::T(x), B::M(&rtok_b), B::M(&tiles_b)][..], tables].concat();
                self.dispatch(&mut r, gemm, &bufs, &ints(which), &[], (ntiles, inter.div_ceil(64)), 128, &pe.resources)?;
            }
            let total = rn * inter;
            self.elementwise(&mut r, "swiglu", &[B::M(&a), B::M(&g), B::M(&u)], &[i32_of(total, "size")?], &[], total)?;
            let bufs = [&[B::M(&y), B::M(&a), B::M(&rtok_b), B::M(&tiles_b)][..], tables].concat();
            self.dispatch(&mut r, gemm, &bufs, &ints(2), &[], (ntiles, d.div_ceil(64)), 128, &pe.resources)?;
        }
        // combine per token, in slot order
        let mut per_tok: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        for (i, rt) in routes.iter().enumerate() {
            per_tok[rt.token as usize].push((rt.slot, y_row[i]));
        }
        let mut tok_off = vec![0u32];
        let mut tok_routes = Vec::with_capacity(rn);
        for t in per_tok.iter_mut() {
            t.sort_unstable();
            tok_routes.extend(t.iter().map(|&(_, yr)| yr));
            tok_off.push(tok_routes.len() as u32);
        }
        let mut weights = vec![0f32; rn];
        for (i, rt) in routes.iter().enumerate() {
            weights[y_row[i] as usize] = rt.weight;
        }
        self.elementwise(
            &mut r,
            "moe_combine",
            &[B::T(&out), B::M(&y), B::H(bytes_of(&tok_off)), B::H(bytes_of(&tok_routes)), B::H(bytes_of(&weights))],
            &[i32_of(n, "rows")?, i32_of(d, "hidden")?],
            &[],
            n * d,
        )?;
        Ok(out)
    }

    /// Decoding: choose the sparse-attention groups on the GPU (no round trip
    /// to the host), then the split attention kernels on that key list.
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
        let n = positions.len();
        // decoding and checking drafts: split each query's keys (as
        // `attention` does for few queries); prompts: the groups are chosen on
        // the GPU too (the same choice and key order as the host's
        // select_groups + selected_keys: highest score first, ties to the
        // lower group, keys in group order then the unfinished group), so the
        // scores and key lists never cross to the host. Then the matrix units
        // (masked, below) or attention_gqa8, which is what `attention` runs
        // for those key lists (unless every query of a 32-block happened to
        // pick one shared run of keys: then it would take attention_nax)
        let prompt = n > INVARIANT_ROWS && n * heads >= 256;
        if n == 0 || group_size == 0 || budget == 0 {
            return Ok(None);
        }
        if prompt && !(head_dim == 256 && heads == 8 * kv_heads && self.prompt_topk.load(Ordering::Relaxed) && !self.attn_simple.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        self.check_bf16(&[q, k_cache, v_cache], "attention")?;
        let (qn, qc) = shape2(q);
        if qn != n || qc != heads * head_dim || head_dim % 32 != 0 || head_dim == 0 || head_dim > 512 || scores.dtype != DType::F32 || scores.rows() != n {
            return Err(Error::backend("attention: shapes don't fit"));
        }
        if kv_heads == 0 || heads % kv_heads != 0 || k_cache.cols() != kv_heads * head_dim || v_cache.cols() != kv_heads * head_dim || v_cache.rows() < k_cache.rows() {
            return Err(Error::backend("attention: cache shapes don't fit"));
        }
        let ncols = scores.cols();
        // each query's key count is known without the scores
        let mut qinfo: Vec<u32> = Vec::with_capacity(3 * n);
        let mut off: Vec<u32> = vec![0];
        for &pos in positions {
            if pos >= k_cache.rows() {
                return Err(Error::backend("attention: key outside the cache"));
            }
            let cg = (pos + 1) / group_size;
            if cg > budget && cg > ncols {
                return Err(Error::backend("attention: too few index scores"));
            }
            let count = if cg <= budget { pos + 1 } else { budget * group_size + (pos + 1 - cg * group_size) };
            let o = *off.last().expect("offsets");
            qinfo.extend([u32::try_from(pos).map_err(|_| Error::backend("attention: position too large"))?, cg as u32, o]);
            off.push(o.checked_add(u32::try_from(count).map_err(|_| Error::backend("attention: too many keys"))?).ok_or_else(|| Error::backend("attention: too many keys"))?);
        }
        let total = *off.last().expect("offsets") as usize;
        let keys = self.alloc(total.max(1) * 4, false)?;
        let out = self.act(&[n, qc])?;
        let mut r = self.lock()?;
        self.dispatch(
            &mut r,
            "index_select",
            &[B::M(&keys), B::T(scores), B::H(bytes_of(&qinfo))],
            &[i32_of(ncols, "groups")?, i32_of(budget, "budget")?, i32_of(group_size, "group")?],
            &[],
            (n, 1),
            1024,
            &[],
        )?;
        if prompt && self.nax.load(Ordering::Relaxed) && self.sparse_nax.load(Ordering::Relaxed) {
            // on the matrix units: each query's causal keys, masked to its
            // choice (bits per group), tiles nobody chose skipped
            let words = ncols.div_ceil(32);
            let mask = self.tensor(DType::F32, &[n, words.max(1)])?;
            self.dispatch(
                &mut r,
                "index_mask",
                &[B::T(&mask), B::M(&keys), B::H(bytes_of(&qinfo))],
                &[i32_of(words, "mask words")?, i32_of(budget, "budget")?, i32_of(group_size, "group")?],
                &[],
                (n, 1),
                256,
                &[],
            )?;
            let klen: Vec<u32> = positions.iter().map(|&p| p as u32 + 1).collect();
            let iv = [i32_of(n, "rows")?, i32_of(heads, "heads")?, i32_of(kv_heads, "heads")?, i32_of(words, "mask words")?, i32_of(budget, "budget")?, i32_of(group_size, "group")?];
            self.dispatch(
                &mut r,
                "attention_nax_masked",
                &[B::T(&out), B::T(q), B::T(k_cache), B::T(v_cache), B::H(bytes_of(&klen)), B::T(&mask)],
                &iv,
                &[scale],
                (n.div_ceil(ATTN_NAX_BLOCK), heads),
                128,
                &[],
            )?;
            return Ok(Some(out));
        }
        if prompt {
            let ints = [i32_of(heads, "heads")?, i32_of(kv_heads, "heads")?, i32_of(head_dim, "dim")?];
            self.dispatch(
                &mut r,
                "attention_gqa8",
                &[B::T(&out), B::T(q), B::T(k_cache), B::T(v_cache), B::M(&keys), B::H(bytes_of(&off))],
                &ints,
                &[scale],
                (n * kv_heads, 1),
                256,
                &[],
            )?;
            return Ok(Some(out));
        }
        let splits = off.windows(2).map(|w| { let len = (w[1] - w[0]) as usize; len.div_ceil(len.div_ceil(32).max(256)) }).max().unwrap_or(1).max(1);
        let part = self.alloc(n * heads * splits * (head_dim + 2) * 4, false)?;
        let iv = [i32_of(heads, "heads")?, i32_of(kv_heads, "heads")?, i32_of(head_dim, "dim")?, splits as i32];
        self.dispatch(
            &mut r,
            "attention_part",
            &[B::M(&part), B::T(q), B::T(k_cache), B::T(v_cache), B::M(&keys), B::H(bytes_of(&off))],
            &iv,
            &[scale],
            (n * heads, splits),
            256,
            &[],
        )?;
        self.dispatch(&mut r, "attention_merge", &[B::T(&out), B::M(&part)], &iv, &[], (n * heads, 1), 32, &[])?;
        Ok(Some(out))
    }

    fn moe_routed(&self, x: &Tensor, logits: &Tensor, experts: &ExpertSet, top_k: usize, normalize: bool) -> Result<Tensor> {
        match self.moe_routed_device(x, logits, top_k, normalize, experts)? {
            Some(out) => Ok(out),
            None => moe_routed_host(self, x, logits, experts, top_k, normalize),
        }
    }

    /// The argmax on the GPU: only the row indices come back to the host,
    /// not the whole logits (a drafting step needs two of these).
    fn argmax_rows(&self, x: &Tensor) -> Result<Vec<u32>> {
        let (n, c) = shape2(x);
        if x.dtype != DType::BF16 || n == 0 || c == 0 {
            let v = self.to_host_f32(x)?;
            return Ok((0..n).map(|r| squatchserve_core::sampling::argmax(&v[r * c..(r + 1) * c])).collect());
        }
        let out = self.alloc(n * 4, true)?;
        let mut r = self.lock()?;
        self.dispatch(&mut r, "argmax_rows", &[B::M(&out), B::T(x)], &[i32_of(c, "cols")?], &[], (n, 1), 1024, &[])?;
        self.sync(&mut r)?;
        // SAFETY: the GPU is idle and `out` holds n u32 written by the kernel.
        Ok(unsafe { std::slice::from_raw_parts(out.ptr() as *const u32, n).to_vec() })
    }

    /// Rows up to 8: every decode kernel gives each row exactly what it
    /// gets alone (tests/reference.rs `rows_up_to_8_match_one_at_a_time`;
    /// drafted greedy output matches plain at DFlash2 blocks of 6 and 8), so
    /// drafting can check up to 7 drafts per step. Was 4 until 2026-12-15.
    fn invariant_rows(&self) -> usize {
        INVARIANT_ROWS
    }

    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        self.check_bf16(&[k, q, value], "ple_gate")?;
        check_same_shape(k, q, "ple_gate")?;
        let (n, c) = shape2(k);
        let d = value.cols();
        if d * streams != c || value.rows() != n {
            return Err(Error::backend("ple_gate: shapes don't fit"));
        }
        let out = self.act(&[n, c])?;
        let mut r = self.lock()?;
        self.dispatch(
            &mut r,
            "ple_gate",
            &[B::T(&out), B::T(k), B::T(q), B::T(value)],
            &[i32_of(streams, "streams")?, i32_of(d, "dim")?],
            &[],
            (n * streams, 1),
            256,
            &[],
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn matrix_unit_prelude_marker_is_there() {
        // the matrix-unit library is kernels.metal up to this line, then kernels_nax.metal
        assert!(super::SOURCE.contains(super::NAX_PRELUDE_END));
        assert!(super::NAX_SOURCE.contains(&format!("#define AQ {}  //", super::ATTN_NAX_BLOCK)));
    }

    use super::*;

    #[test]
    fn every_kernel_has_a_write_list() {
        let w = kernel_writes(SOURCE);
        for name in KERNELS.iter().chain(EXTRA_KERNELS.iter()) {
            assert!(w.get(*name).copied().unwrap_or(0) != 0, "{name}");
        }
        assert_eq!(w["gemv_aff4_1"], 1);
        assert_eq!(w["gemv_affine"], 1);
        assert_eq!(w["moe_route"], 0b11, "moe_route writes experts and weights");
        assert_eq!(w["binary"], 1);
    }
}

/// For the matrix-unit prompt attention: each query's key list as (first
/// cache row, count) when it is one run of consecutive rows and every block
/// of `block` queries starts at the same row; else None.
fn key_runs(keys: &[u32], off: &[u32], block: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let n = off.len().saturating_sub(1);
    let mut ks = Vec::with_capacity(n);
    let mut kl = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (off[i] as usize, off[i + 1] as usize);
        if b <= a {
            return None;
        }
        let run = &keys[a..b];
        if run.windows(2).any(|w| w[1] != w[0].wrapping_add(1)) {
            return None;
        }
        if i % block != 0 && run[0] != ks[i - i % block] {
            return None;
        }
        ks.push(run[0]);
        kl.push((b - a) as u32);
    }
    Some((ks, kl))
}
