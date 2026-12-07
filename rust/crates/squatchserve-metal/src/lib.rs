//! SquatchServe's Metal backend (Apple GPUs; written and checked on the Mac
//! Studio, M5 Max 64 GB).
//!
//! - Kernels: `src/kernels.metal`, compiled from source when the backend
//!   starts (fast math off; no Xcode needed), bindings declared by hand in
//!   `ffi.rs` (no third-party crates).
//! - Unified memory: weights are not copied. Each checkpoint file is
//!   memory-mapped by the core; the backend wraps the mapped pages in Metal
//!   buffers (`newBufferWithBytesNoCopy`) in 256 MB windows, so the GPU reads
//!   the page cache directly. Only windows holding weights the model uses are
//!   wrapped: the 20 GB n-gram table is never touched by the GPU and stays on
//!   disk.
//! - Fewer, bigger GPU jobs: ops are recorded into one command buffer and
//!   only committed when the host needs a result (or after a few hundred
//!   dispatches, so the GPU starts early).
//! - FP8 weights stay FP8 and become their exact bf16 values inside the
//!   kernels. MoE: decoding reads each routed expert directly (one dispatch
//!   for gate+up+SwiGLU, one for down); prompt reading runs one grouped
//!   matrix product over all experts.
//!
//! All calls are serialized by one lock (the engine runs one forward pass at
//! a time anyway).

#[cfg(target_os = "macos")]
mod ffi;
#[cfg(target_os = "macos")]
mod metal;

#[cfg(target_os = "macos")]
pub use metal::MetalBackend;

#[cfg(not(target_os = "macos"))]
mod other {
    use squatchserve_core::backend::*;
    use squatchserve_core::error::{Error, Result};

    /// Placeholder on systems without Metal: `new` always fails.
    pub struct MetalBackend {
        _private: (),
    }

    impl MetalBackend {
        pub fn new() -> Result<MetalBackend> {
            Err(Error::backend("the metal backend needs macOS (Apple GPUs)"))
        }
    }

    fn no() -> Error {
        Error::backend("the metal backend needs macOS")
    }

    impl Backend for MetalBackend {
        fn name(&self) -> &'static str {
            "metal"
        }
        fn supports_nvfp4_experts(&self) -> bool {
            false
        }
        fn info(&self) -> BackendInfo {
            BackendInfo { name: "metal".into(), device: "unavailable".into(), memory_total: None, memory_free: None }
        }
        fn upload(&self, _: HostData<'_>, _: &[usize]) -> Result<Tensor> {
            Err(no())
        }
        fn zeros(&self, _: DType, _: &[usize]) -> Result<Tensor> {
            Err(no())
        }
        fn to_host_f32(&self, _: &Tensor) -> Result<Vec<f32>> {
            Err(no())
        }
        fn copy_rows(&self, _: &Tensor, _: usize, _: &Tensor, _: usize, _: usize) -> Result<()> {
            Err(no())
        }
        fn embedding(&self, _: &Tensor, _: &[u32]) -> Result<Tensor> {
            Err(no())
        }
        fn linear(&self, _: &Tensor, _: &LinearWeight) -> Result<Tensor> {
            Err(no())
        }
        fn rms_norm(&self, _: &Tensor, _: &Tensor, _: usize, _: f32, _: bool) -> Result<Tensor> {
            Err(no())
        }
        fn gated_rms_norm(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: usize, _: f32) -> Result<Tensor> {
            Err(no())
        }
        fn unary(&self, _: &Tensor, _: Unary) -> Result<Tensor> {
            Err(no())
        }
        fn binary(&self, _: &Tensor, _: &Tensor, _: Binary, _: Broadcast) -> Result<Tensor> {
            Err(no())
        }
        fn swiglu(&self, _: &Tensor, _: &Tensor) -> Result<Tensor> {
            Err(no())
        }
        fn strided_cols(&self, _: &Tensor, _: usize, _: usize, _: usize, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn tile_cols(&self, _: &Tensor, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn hc_mix(&self, _: &Tensor, _: &Tensor, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn hc_inject(&self, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
            Err(no())
        }
        fn conv1d_causal(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: usize, _: bool) -> Result<Tensor> {
            Err(no())
        }
        fn deltanet_gates(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<(Tensor, Tensor)> {
            Err(no())
        }
        fn delta_rule(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: usize, _: usize, _: usize, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn rope(&self, _: &Tensor, _: &[u32], _: usize, _: usize, _: &[f32]) -> Result<Tensor> {
            Err(no())
        }
        fn mean_rows(&self, _: &Tensor, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn attention(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: &[AttnQuery], _: usize, _: usize, _: usize, _: usize, _: f32) -> Result<Tensor> {
            Err(no())
        }
        fn index_scores(&self, _: &Tensor, _: &Tensor, _: usize, _: usize, _: usize) -> Result<Tensor> {
            Err(no())
        }
        fn moe_experts(&self, _: &Tensor, _: &[Route], _: &ExpertSet) -> Result<Tensor> {
            Err(no())
        }
        fn ple_gate(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: usize) -> Result<Tensor> {
            Err(no())
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub use other::MetalBackend;
