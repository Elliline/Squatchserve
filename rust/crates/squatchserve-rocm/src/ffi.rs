//! The few HIP runtime and rocBLAS functions we use, declared by hand (no
//! binding crates; types follow hip_runtime_api.h and rocblas-types.h).
//!
//! The libraries are opened at run time with dlopen, so the crate builds on
//! machines without ROCm and fails with a clear message only when the backend
//! is opened. `load()` must succeed before any wrapper below is called; until
//! then (or if it failed) every wrapper returns an error code.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

pub type hipError_t = c_int;
pub type hipDevice_t = c_int;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;
pub type hipStream_t = *mut c_void;
pub type hipDeviceptr_t = u64;
pub type hipEvent_t = *mut c_void;

pub const HIP_SUCCESS: hipError_t = 0;
/// Returned by the wrappers when the library isn't loaded.
pub const NOT_LOADED: c_int = -1000;

pub type rocblas_handle = *mut c_void;
pub type rocblas_status = c_int;
pub const ROCBLAS_STATUS_SUCCESS: rocblas_status = 0;
pub const ROCBLAS_OPERATION_NONE: c_int = 111;
pub const ROCBLAS_OPERATION_TRANSPOSE: c_int = 112;
pub const ROCBLAS_DATATYPE_F32_R: c_int = 151;
pub const ROCBLAS_DATATYPE_BF16_R: c_int = 168;
pub const ROCBLAS_GEMM_ALGO_STANDARD: c_int = 0;

macro_rules! api {
    ($( $lib:ident : $name:ident ( $($arg:ident : $ty:ty),* ) -> $ret:ty ; )*) => {
        /// Function pointers resolved from the ROCm libraries.
        pub struct Api {
            $( $name: unsafe extern "C" fn($($ty),*) -> $ret, )*
        }
        impl Api {
            fn resolve(hip: *mut c_void, blas: *mut c_void) -> Result<Api, String> {
                Ok(Api {
                    $( $name: {
                        let lib = match stringify!($lib) { "hip" => hip, _ => blas };
                        let cname = CString::new(stringify!($name)).unwrap();
                        // SAFETY: dlsym on a handle from dlopen with a NUL-terminated name.
                        let p = unsafe { libc::dlsym(lib, cname.as_ptr()) };
                        if p.is_null() {
                            return Err(format!("{} has no {}", stringify!($lib), stringify!($name)));
                        }
                        // SAFETY: the symbol has the C signature declared here (from the ROCm headers).
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($ty),*) -> $ret>(p) }
                    }, )*
                })
            }
        }
        $(
            /// # Safety
            /// Same contract as the C function of the same name.
            pub unsafe fn $name($($arg: $ty),*) -> $ret {
                match API.get() {
                    // SAFETY: forwarded to the C function; the caller upholds its contract.
                    Some(Ok(a)) => unsafe { (a.$name)($($arg),*) },
                    _ => NOT_LOADED as $ret,
                }
            }
        )*
    };
}

api! {
    hip: hipInit(flags: c_uint) -> hipError_t;
    hip: hipGetDeviceCount(count: *mut c_int) -> hipError_t;
    hip: hipSetDevice(dev: c_int) -> hipError_t;
    hip: hipDeviceGet(dev: *mut hipDevice_t, ordinal: c_int) -> hipError_t;
    hip: hipDeviceGetName(name: *mut c_char, len: c_int, dev: hipDevice_t) -> hipError_t;
    hip: hipDeviceSynchronize() -> hipError_t;
    hip: hipMemGetInfo(free: *mut usize, total: *mut usize) -> hipError_t;
    hip: hipMalloc(ptr: *mut *mut c_void, bytes: usize) -> hipError_t;
    hip: hipFree(ptr: *mut c_void) -> hipError_t;
    hip: hipMemcpyHtoD(dst: hipDeviceptr_t, src: *const c_void, bytes: usize) -> hipError_t;
    hip: hipMemcpyDtoH(dst: *mut c_void, src: hipDeviceptr_t, bytes: usize) -> hipError_t;
    hip: hipMemcpyDtoD(dst: hipDeviceptr_t, src: hipDeviceptr_t, bytes: usize) -> hipError_t;
    hip: hipMemsetD8(dst: hipDeviceptr_t, value: u8, bytes: usize) -> hipError_t;
    hip: hipMemcpyDtoDAsync(dst: hipDeviceptr_t, src: hipDeviceptr_t, bytes: usize, stream: hipStream_t) -> hipError_t;
    hip: hipMemsetD8Async(dst: hipDeviceptr_t, value: u8, bytes: usize, stream: hipStream_t) -> hipError_t;
    hip: hipHostMalloc(ptr: *mut *mut c_void, bytes: usize, flags: c_uint) -> hipError_t;
    hip: hipHostFree(ptr: *mut c_void) -> hipError_t;
    hip: hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    hip: hipModuleGetFunction(f: *mut hipFunction_t, module: hipModule_t, name: *const c_char) -> hipError_t;
    hip: hipModuleLaunchKernel(
        f: hipFunction_t, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
        shared: c_uint, stream: hipStream_t, params: *mut *mut c_void, extra: *mut *mut c_void
    ) -> hipError_t;
    blas: rocblas_create_handle(handle: *mut rocblas_handle) -> rocblas_status;
    blas: rocblas_destroy_handle(handle: rocblas_handle) -> rocblas_status;
    blas: rocblas_gemm_ex(
        handle: rocblas_handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int,
        alpha: *const c_void, a: *const c_void, atype: c_int, lda: c_int,
        b: *const c_void, btype: c_int, ldb: c_int, beta: *const c_void,
        c: *const c_void, ctype: c_int, ldc: c_int, d: *mut c_void, dtype: c_int, ldd: c_int,
        compute: c_int, algo: c_int, solution: i32, flags: u32
    ) -> rocblas_status;
}

/// The HIP event calls the opt-in GPU timer uses
/// (SQUATCHSERVE_ROCM_PROFILE=gpu). Resolved separately and optional, so a
/// runtime without them still loads; `profile_api()` is None then.
pub struct ProfApi {
    pub hipEventCreate: unsafe extern "C" fn(*mut hipEvent_t) -> hipError_t,
    pub hipEventSynchronize: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    pub hipEventElapsedTime: unsafe extern "C" fn(*mut f32, hipEvent_t, hipEvent_t) -> hipError_t,
    pub hipEventDestroy: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    #[allow(clippy::type_complexity)]
    pub hipExtModuleLaunchKernel: unsafe extern "C" fn(
        hipFunction_t, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        usize, hipStream_t, *mut *mut c_void, *mut *mut c_void, hipEvent_t, hipEvent_t, c_uint,
    ) -> hipError_t,
}

static PROF: OnceLock<Option<ProfApi>> = OnceLock::new();

/// The GPU timer's calls, if this HIP runtime has them (after `load`).
pub fn profile_api() -> Option<&'static ProfApi> {
    PROF.get().and_then(|p| p.as_ref())
}

fn resolve_prof(hip: *mut c_void) -> Option<ProfApi> {
    let sym = |n: &str| {
        let c = CString::new(n).unwrap();
        // SAFETY: dlsym on a handle from dlopen with a NUL-terminated name.
        let p = unsafe { libc::dlsym(hip, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    };
    // SAFETY (each transmute): the symbols have these C signatures (hip_runtime_api.h, hip_ext.h).
    unsafe {
        Some(ProfApi {
            hipEventCreate: std::mem::transmute::<*mut c_void, _>(sym("hipEventCreate")?),
            hipEventSynchronize: std::mem::transmute::<*mut c_void, _>(sym("hipEventSynchronize")?),
            hipEventElapsedTime: std::mem::transmute::<*mut c_void, _>(sym("hipEventElapsedTime")?),
            hipEventDestroy: std::mem::transmute::<*mut c_void, _>(sym("hipEventDestroy")?),
            hipExtModuleLaunchKernel: std::mem::transmute::<*mut c_void, _>(sym("hipExtModuleLaunchKernel")?),
        })
    }
}

/// hipGetErrorString returns a pointer, so it is resolved separately.
static ERR_STR: OnceLock<Option<unsafe extern "C" fn(hipError_t) -> *const c_char>> = OnceLock::new();
static API: OnceLock<Result<Api, String>> = OnceLock::new();

fn open(names: &[&str]) -> Result<*mut c_void, String> {
    for n in names {
        let c = CString::new(*n).unwrap();
        // SAFETY: dlopen with a NUL-terminated library name.
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err(format!("can't open {} (is ROCm installed?)", names[0]))
}

/// Open the HIP runtime and rocBLAS (once per process).
pub fn load() -> Result<&'static Api, String> {
    let r = API.get_or_init(|| {
        let hip = open(&["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"])?;
        let blas = open(&["librocblas.so.5", "librocblas.so.4", "librocblas.so", "/opt/rocm/lib/librocblas.so"])?;
        let name = CString::new("hipGetErrorString").unwrap();
        // SAFETY: as in Api::resolve.
        let p = unsafe { libc::dlsym(hip, name.as_ptr()) };
        let _ = ERR_STR.set(if p.is_null() {
            None
        } else {
            // SAFETY: hipGetErrorString has this signature.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(hipError_t) -> *const c_char>(p) })
        });
        let _ = PROF.set(resolve_prof(hip));
        Api::resolve(hip, blas)
    });
    r.as_ref().map_err(|e| e.clone())
}

/// HIP's text for an error code.
pub fn error_string(e: hipError_t) -> String {
    if e == NOT_LOADED {
        return "the HIP runtime isn't loaded".into();
    }
    match ERR_STR.get() {
        Some(Some(f)) => {
            // SAFETY: returns a pointer to a static string (or null).
            let s = unsafe { f(e) };
            if s.is_null() {
                format!("error {e}")
            } else {
                // SAFETY: NUL-terminated static string from the runtime.
                unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
            }
        }
        _ => format!("error {e}"),
    }
}
