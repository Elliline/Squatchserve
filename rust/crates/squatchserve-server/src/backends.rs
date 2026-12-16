//! Choosing the hardware layer. A user setting (`--backend` or
//! SQUATCHSERVE_BACKEND), never hard-coded: "cpu", "cuda", "rocm", "vulkan",
//! "metal", or "auto" (the first GPU backend this build has that starts,
//! else the CPU).

use squatchserve_core::backend::Backend;
use std::sync::Arc;

pub const NAMES: [&str; 6] = ["auto", "cpu", "cuda", "rocm", "vulkan", "metal"];

/// The backends compiled into this binary (features decide).
pub fn compiled() -> Vec<&'static str> {
    let mut v = vec!["cpu"];
    if cfg!(feature = "cuda") {
        v.push("cuda");
    }
    if cfg!(feature = "vulkan") {
        v.push("vulkan");
    }
    if cfg!(feature = "rocm") {
        v.push("rocm");
    }
    if cfg!(feature = "metal") {
        v.push("metal");
    }
    v
}

fn make(name: &str) -> Result<Arc<dyn Backend>, String> {
    match name {
        "cpu" => Ok(Arc::new(squatchserve_cpu::CpuBackend::new())),
        #[cfg(feature = "cuda")]
        "cuda" => squatchserve_cuda::CudaBackend::new(0).map(|b| Arc::new(b) as Arc<dyn Backend>).map_err(|e| e.message),
        #[cfg(feature = "rocm")]
        "rocm" => squatchserve_rocm::RocmBackend::new().map(|b| Arc::new(b) as Arc<dyn Backend>).map_err(|e| e.message),
        #[cfg(feature = "vulkan")]
        "vulkan" => squatchserve_vulkan::VulkanBackend::new().map(|b| Arc::new(b) as Arc<dyn Backend>).map_err(|e| e.message),
        #[cfg(feature = "metal")]
        "metal" => squatchserve_metal::MetalBackend::new().map(|b| Arc::new(b) as Arc<dyn Backend>).map_err(|e| e.message),
        other if NAMES.contains(&other) => Err(format!(
            "this build has no {other} backend (built with: {}); rebuild with `--features {other}`",
            compiled().join(", ")
        )),
        other => Err(format!("unknown backend {other:?}; choose one of {}", NAMES.join(", "))),
    }
}

/// Create the backend the setting asks for. "auto" tries the GPU backends
/// in the order of `compiled()`: CUDA, then Vulkan before ROCm. Measured on
/// Halo (2026-12-15, bf16 weights): Vulkan writes faster than ROCm in every
/// mode (plain, MTP and DFlash2, chat and code) and uses far less CPU; ROCm
/// still reads long prompts faster, and `--backend rocm` selects it.
/// (Before 2026-12-15 ROCm came first: then both wrote at 35-36 tokens/s
/// with one MTP draft and ROCm read 2,048 tokens in 2.8 s against 3.1 s.)
pub fn create(setting: &str) -> Result<Arc<dyn Backend>, String> {
    if setting != "auto" {
        return make(setting);
    }
    for name in compiled().into_iter().filter(|n| *n != "cpu") {
        if let Ok(b) = make(name) {
            return Ok(b);
        }
    }
    make("cpu")
}
