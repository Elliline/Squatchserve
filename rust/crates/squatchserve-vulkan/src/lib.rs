//! SquatchServe's Vulkan (any GPU with Vulkan 1.3; Halo's second path) backend.
//!
//! STUB. The trait is wired up so the server can be built with
//! `--features vulkan` and the shared test suite runs against it; every op
//! returns "not implemented yet". See README.md in this folder for exactly
//! what to implement and in what order, and HANDOFF.md at the workspace root.

use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};

pub struct VulkanBackend {
    _private: (),
}

impl VulkanBackend {
    /// Open the device. Returns an error until the backend is written.
    pub fn new() -> Result<VulkanBackend> {
        Err(todo_err("opening the device"))
    }
}

fn todo_err(what: &str) -> Error {
    Error::backend(format!("the vulkan backend is not written yet ({what}); see crates/squatchserve-vulkan/README.md"))
}

impl Backend for VulkanBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }
    fn info(&self) -> BackendInfo {
        BackendInfo { name: "vulkan".into(), device: "not written yet".into(), memory_total: None, memory_free: None }
    }
    fn upload(&self, _data: HostData<'_>, _shape: &[usize]) -> Result<Tensor> {
        Err(todo_err("upload"))
    }
    fn zeros(&self, _dtype: DType, _shape: &[usize]) -> Result<Tensor> {
        Err(todo_err("zeros"))
    }
    fn to_host_f32(&self, _t: &Tensor) -> Result<Vec<f32>> {
        Err(todo_err("to_host_f32"))
    }
    fn copy_rows(&self, _dst: &Tensor, _dst_row: usize, _src: &Tensor, _src_row: usize, _n: usize) -> Result<()> {
        Err(todo_err("copy_rows"))
    }
    fn embedding(&self, _table: &Tensor, _ids: &[u32]) -> Result<Tensor> {
        Err(todo_err("embedding"))
    }
    fn linear(&self, _x: &Tensor, _w: &LinearWeight) -> Result<Tensor> {
        Err(todo_err("linear"))
    }
    fn rms_norm(&self, _x: &Tensor, _w: &Tensor, _group: usize, _eps: f32, _unit_offset: bool) -> Result<Tensor> {
        Err(todo_err("rms_norm"))
    }
    fn gated_rms_norm(&self, _x: &Tensor, _z: &Tensor, _w: &Tensor, _group: usize, _eps: f32) -> Result<Tensor> {
        Err(todo_err("gated_rms_norm"))
    }
    fn unary(&self, _x: &Tensor, _op: Unary) -> Result<Tensor> {
        Err(todo_err("unary"))
    }
    fn binary(&self, _a: &Tensor, _b: &Tensor, _op: Binary, _bc: Broadcast) -> Result<Tensor> {
        Err(todo_err("binary"))
    }
    fn swiglu(&self, _gate: &Tensor, _up: &Tensor) -> Result<Tensor> {
        Err(todo_err("swiglu"))
    }
    fn strided_cols(&self, _x: &Tensor, _groups: usize, _stride: usize, _offset: usize, _len: usize) -> Result<Tensor> {
        Err(todo_err("strided_cols"))
    }
    fn tile_cols(&self, _x: &Tensor, _times: usize) -> Result<Tensor> {
        Err(todo_err("tile_cols"))
    }
    fn hc_mix(&self, _x: &Tensor, _w: &Tensor, _streams: usize) -> Result<Tensor> {
        Err(todo_err("hc_mix"))
    }
    fn hc_inject(&self, _hyper: &Tensor, _h: &Tensor, _iw: &Tensor) -> Result<Tensor> {
        Err(todo_err("hc_inject"))
    }
    fn conv1d_causal(&self, _x: &Tensor, _w: &Tensor, _state: &Tensor, _dilation: usize, _silu: bool) -> Result<Tensor> {
        Err(todo_err("conv1d_causal"))
    }
    fn deltanet_gates(&self, _a: &Tensor, _b: &Tensor, _a_log: &Tensor, _dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        Err(todo_err("deltanet_gates"))
    }
    fn delta_rule(&self, _qkv: &Tensor, _g: &Tensor, _beta: &Tensor, _state: &Tensor, _hk: usize, _hv: usize, _dk: usize, _dv: usize) -> Result<Tensor> {
        Err(todo_err("delta_rule"))
    }
    fn rope(&self, _x: &Tensor, _positions: &[u32], _head_dim: usize, _rot_dim: usize, _inv_freq: &[f32]) -> Result<Tensor> {
        Err(todo_err("rope"))
    }
    fn mean_rows(&self, _x: &Tensor, _group: usize) -> Result<Tensor> {
        Err(todo_err("mean_rows"))
    }
    fn attention(&self, _q: &Tensor, _k: &Tensor, _v: &Tensor, _queries: &[AttnQuery], _heads: usize, _kv_heads: usize, _head_dim: usize, _group_size: usize, _scale: f32) -> Result<Tensor> {
        Err(todo_err("attention"))
    }
    fn index_scores(&self, _q: &Tensor, _keys: &Tensor, _num_groups: usize, _heads: usize, _head_dim: usize) -> Result<Tensor> {
        Err(todo_err("index_scores"))
    }
    fn moe_experts(&self, _x: &Tensor, _routes: &[Route], _experts: &ExpertSet) -> Result<Tensor> {
        Err(todo_err("moe_experts"))
    }
    fn ple_gate(&self, _k: &Tensor, _q: &Tensor, _value: &Tensor, _streams: usize) -> Result<Tensor> {
        Err(todo_err("ple_gate"))
    }
}
