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

mod ffi;

use ffi::*;
use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::bf16_to_f32;
use squatchserve_core::safetensors::StDtype;
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::sync::{Arc, Mutex, MutexGuard};

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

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
}

const POOL_LIMIT: usize = 8 << 30;

impl Pool {
    fn take(&self, bytes: usize) -> Option<CUdeviceptr> {
        let mut f = self.free.lock().ok()?;
        let p = f.get_mut(&bytes)?.pop()?;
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
            // SAFETY: ptr came from cuMemAlloc in this context; make it current first.
            unsafe {
                cuCtxSetCurrent(self.ctx as CUcontext);
                cuMemFree_v2(ptr);
            }
            return;
        }
        *c += bytes;
        if let Ok(mut f) = self.free.lock() {
            f.entry(bytes).or_default().push(ptr);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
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
    pool: Option<Arc<Pool>>,
    ctx: usize,
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        match &self.pool {
            Some(p) => p.give(self.ptr, self.bytes),
            None => unsafe {
                // SAFETY: owned allocation from this context
                cuCtxSetCurrent(self.ctx as CUcontext);
                cuMemFree_v2(self.ptr);
            },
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

pub struct CudaBackend {
    h: Handles,
    pool: Arc<Pool>,
    lock: Mutex<()>,
    device_name: String,
}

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

const FUNCS: [&str; 29] = [
    "embedding", "strided_cols", "tile_cols", "bf16_to_f32", "gather_rows", "scatter_rows", "rms_norm", "gated_rms_norm", "unary",
    "binary", "swiglu", "hc_mix", "hc_inject", "conv1d_causal", "conv_state_next", "deltanet_gates", "delta_rule_128", "rope",
    "mean_rows", "attention", "index_scores", "fp8_route_gemv", "fp8_dequant", "moe_combine", "ple_gate", "embedding", "unary",
    "binary", "swiglu",
];

impl CudaBackend {
    /// Open GPU `ordinal` and load the kernels.
    pub fn new(ordinal: i32) -> Result<CudaBackend> {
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
            let ptx = CString::new(PTX).map_err(|_| Error::backend("PTX contains a NUL byte"))?;
            let mut module = std::ptr::null_mut();
            check(cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void), "load kernels")?;
            let mut funcs = HashMap::new();
            for f in FUNCS {
                let cname = CString::new(f).unwrap();
                let mut func = std::ptr::null_mut();
                check(cuModuleGetFunction(&mut func, module, cname.as_ptr()), f)?;
                funcs.insert(f, func);
            }
            let mut blas = std::ptr::null_mut();
            check_blas(cublasCreate_v2(&mut blas), "create")?;
            let pool = Arc::new(Pool { free: Mutex::new(HashMap::new()), cached: Mutex::new(0), ctx: ctx as usize });
            Ok(CudaBackend { h: Handles { ctx, dev, module, blas, funcs }, pool, lock: Mutex::new(()), device_name })
        }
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
                return Ok(CudaBuf { ptr, bytes, pool: Some(self.pool.clone()), ctx: self.h.ctx as usize });
            }
        }
        let mut ptr = 0;
        // SAFETY: valid out-pointer; context is current (callers hold `enter`).
        let r = unsafe { cuMemAlloc_v2(&mut ptr, bytes) };
        if r != CUDA_SUCCESS {
            return Err(Error::backend(format!(
                "out of GPU memory allocating {:.1} MB (CUDA error {r}); free memory or use a shorter context",
                bytes as f64 / 1e6
            )));
        }
        Ok(CudaBuf { ptr, bytes, pool: if pooled { Some(self.pool.clone()) } else { None }, ctx: self.h.ctx as usize })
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
            // SAFETY: b has at least bytes.len() bytes; source slice is valid.
            check(unsafe { cuMemcpyHtoD_v2(b.ptr, bytes.as_ptr() as *const c_void, bytes.len()) }, "copy to GPU")?;
        }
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
        // SAFETY: argument types match the kernel signature (see kernels.cu); every
        // pointer argument is a live device allocation held by the caller.
        check(
            unsafe { cuLaunchKernel(f, grid.0.max(1), grid.1.max(1), 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            name,
        )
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
                    CUDA_R_16BF,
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
            LinearWeight::Affine { .. } => Err(Error::backend("the CUDA backend doesn't read MLX-quantized weights (use the FP8 checkpoint)")),
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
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
            (StDtype::BF16, DType::BF16) | (StDtype::F32, DType::F32) | (StDtype::F8E4M3 | StDtype::U32, DType::U8) => std::borrow::Cow::Borrowed(v.bytes()),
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
        check(unsafe { cuMemsetD8_v2(b.ptr, 0, b.bytes) }, "memset")?;
        Ok(Tensor::new(dtype, shape.to_vec(), Arc::new(b)))
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let _g = self.enter()?;
        let n = t.numel();
        let mut raw = vec![0u8; n * dsize(t.dtype)];
        if n > 0 {
            // SAFETY: the tensor holds at least that many bytes.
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
        if dst.cols() != src.cols() || dst.dtype != src.dtype || dst_row + n > dst.rows() || src_row + n > src.rows() {
            return Err(Error::backend("copy_rows: rows out of range or shapes differ"));
        }
        let rb = dst.cols() * dsize(dst.dtype);
        if n == 0 {
            return Ok(());
        }
        check(
            unsafe { cuMemcpyDtoD_v2(self.ptr(dst)? + (dst_row * rb) as u64, self.ptr(src)? + (src_row * rb) as u64, n * rb) },
            "copy rows",
        )
    }

    fn prepare_experts(&self, experts: Vec<Expert>) -> Result<ExpertSet> {
        let _g = self.enter()?;
        let mut cols: [Vec<u64>; 6] = Default::default();
        let mut meta: Option<(usize, usize, [usize; 2])> = None;
        let mut all_fp8 = true;
        for e in &experts {
            for (i, lw) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                match lw {
                    LinearWeight::Fp8Block { w, scale, block } => {
                        cols[2 * i].push(self.ptr(w)?);
                        cols[2 * i + 1].push(self.ptr(scale)?);
                        if i == 0 {
                            meta = Some((w.shape[0], w.shape[1], *block));
                        }
                    }
                    LinearWeight::Bf16(_) | LinearWeight::Affine { .. } => all_fp8 = false,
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
        check(unsafe { cuCtxSynchronize() }, "synchronize")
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
        self.linear_into(self.ptr(x)?, n, w, self.ptr(&out)?)?;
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
        check(unsafe { cuMemcpyDtoD_v2(self.ptr(state)?, next.ptr, hist * c * 2) }, "conv state")?;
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
        if qc != heads * head_dim || queries.len() != n || head_dim % 32 != 0 || head_dim > 512 {
            return Err(Error::backend("attention: shapes don't fit (head size must be a multiple of 32, at most 512)"));
        }
        let mut keys: Vec<u32> = Vec::new();
        let mut off: Vec<u32> = vec![0];
        for qr in queries {
            let ks = selected_keys(qr, group_size);
            if ks.iter().any(|&p| p >= k_cache.rows()) {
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
            .ok_or_else(|| Error::backend("the CUDA backend needs FP8 experts (Qwen's official FP8 checkpoint)"))?;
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
            check(unsafe { cuMemsetD8_v2(self.ptr(&out)?, 0, n * d * 2) }, "memset")?;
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
}
