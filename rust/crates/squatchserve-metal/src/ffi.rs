//! The few Objective-C runtime and Metal calls the backend needs, declared by
//! hand (no binding crates; the same choice as the CUDA crate's `ffi.rs`).
//!
//! Objective-C methods are called through `objc_msgSend`, cast to the exact
//! C signature of each method (arm64: no `_stret` variants are needed).
//! Selectors are looked up once at start (`Sels`).

#![allow(non_upper_case_globals, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr, CString};

pub type Id = *mut c_void;
pub type Sel = *const c_void;
pub const NIL: Id = std::ptr::null_mut();

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    pub fn new(w: usize, h: usize, d: usize) -> Self {
        MTLSize { width: w, height: h, depth: d }
    }
}

/// MTLResourceStorageModeShared (CPU and GPU see the same memory).
pub const STORAGE_SHARED: usize = 0;
/// MTLResourceHazardTrackingModeUntracked (read-only weights need no tracking).
pub const HAZARD_UNTRACKED: usize = 0x100;
/// MTLDispatchTypeConcurrent: dispatches may overlap unless a barrier separates them.
pub const DISPATCH_CONCURRENT: usize = 1;
/// MTLBarrierScopeBuffers.
pub const BARRIER_BUFFERS: usize = 1;
/// MTLResourceUsageRead.
pub const USAGE_READ: usize = 1;
/// MTLCommandBufferStatusCompleted / Error.
pub const CB_COMPLETED: usize = 4;

#[link(name = "objc")]
unsafe extern "C" {
    pub fn objc_getClass(name: *const c_char) -> Id;
    pub fn sel_registerName(name: *const c_char) -> Sel;
    pub fn objc_msgSend();
    pub fn objc_retain(o: Id) -> Id;
    pub fn objc_release(o: Id);
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(p: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    pub fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

/// Call an Objective-C method: `msg!(obj, sel, arg => Type, ... ; RetType)`.
#[macro_export]
macro_rules! msg {
    ($obj:expr, $sel:expr $(, $a:expr => $t:ty)* ; $ret:ty) => {{
        let f: unsafe extern "C" fn($crate::ffi::Id, $crate::ffi::Sel $(, $t)*) -> $ret =
            std::mem::transmute($crate::ffi::objc_msgSend as *const std::ffi::c_void);
        f($obj, $sel $(, $a)*)
    }};
}

pub fn sel(name: &str) -> Sel {
    let c = CString::new(name).expect("selector name");
    // SAFETY: sel_registerName takes a NUL-terminated string and returns a
    // process-wide selector (never freed).
    unsafe { sel_registerName(c.as_ptr()) }
}

pub fn class(name: &str) -> Id {
    let c = CString::new(name).expect("class name");
    // SAFETY: as above; returns null if the class doesn't exist.
    unsafe { objc_getClass(c.as_ptr()) }
}

macro_rules! sels {
    ($($field:ident = $name:literal),* $(,)?) => {
        pub struct Sels { $(pub $field: Sel,)* }
        impl Sels {
            pub fn load() -> Sels { Sels { $($field: sel($name),)* } }
        }
    };
}

sels! {
    name = "name",
    utf8 = "UTF8String",
    string_with_utf8 = "stringWithUTF8String:",
    new = "new",
    new_command_queue = "newCommandQueue",
    recommended_max = "recommendedMaxWorkingSetSize",
    current_allocated = "currentAllocatedSize",
    set_fast_math = "setFastMathEnabled:",
    set_language_version = "setLanguageVersion:",
    new_library_with_source = "newLibraryWithSource:options:error:",
    localized_description = "localizedDescription",
    new_function_with_name = "newFunctionWithName:",
    new_pipeline_with_function = "newComputePipelineStateWithFunction:error:",
    max_threads = "maxTotalThreadsPerThreadgroup",
    new_buffer_with_length = "newBufferWithLength:options:",
    new_buffer_no_copy = "newBufferWithBytesNoCopy:length:options:deallocator:",
    gpu_address = "gpuAddress",
    command_buffer = "commandBuffer",
    compute_command_encoder = "computeCommandEncoder",
    compute_command_encoder_with_type = "computeCommandEncoderWithDispatchType:",
    memory_barrier = "memoryBarrierWithScope:",
    set_pipeline = "setComputePipelineState:",
    set_buffer = "setBuffer:offset:atIndex:",
    set_bytes = "setBytes:length:atIndex:",
    dispatch_threadgroups = "dispatchThreadgroups:threadsPerThreadgroup:",
    use_resources = "useResources:count:usage:",
    end_encoding = "endEncoding",
    commit = "commit",
    wait_until_completed = "waitUntilCompleted",
    status = "status",
    error = "error",
    gpu_start_time = "GPUStartTime",
    gpu_end_time = "GPUEndTime",
}

// SAFETY: selectors are process-wide constants.
unsafe impl Send for Sels {}
unsafe impl Sync for Sels {}

/// Rust string from an NSString (empty if null).
pub unsafe fn nsstring_to_string(s: &Sels, o: Id) -> String {
    if o.is_null() {
        return String::new();
    }
    let p: *const c_char = unsafe { msg!(o, s.utf8; *const c_char) };
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// An autoreleased NSString (call inside an autorelease pool).
pub unsafe fn nsstring(s: &Sels, text: &str) -> Id {
    let c = CString::new(text).expect("no NUL in string");
    unsafe { msg!(class("NSString"), s.string_with_utf8, c.as_ptr() => *const c_char; Id) }
}

/// The `localizedDescription` of an NSError.
pub unsafe fn error_text(s: &Sels, err: Id) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    unsafe { nsstring_to_string(s, msg!(err, s.localized_description; Id)) }
}

/// Runs `f` inside an autorelease pool (objects autoreleased by Metal inside
/// are freed when it ends; retain anything that must live longer).
pub fn with_pool<R>(f: impl FnOnce() -> R) -> R {
    // SAFETY: push/pop are paired on this thread.
    let p = unsafe { objc_autoreleasePoolPush() };
    let r = f();
    unsafe { objc_autoreleasePoolPop(p) };
    r
}

/// A retained Objective-C object, released on drop.
pub struct Obj(pub Id);
// SAFETY: Metal device, queue, pipeline and buffer objects are thread-safe;
// command buffers and encoders are only used under the backend's lock.
unsafe impl Send for Obj {}
unsafe impl Sync for Obj {}
impl Drop for Obj {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: we own one reference.
            unsafe { objc_release(self.0) };
        }
    }
}
