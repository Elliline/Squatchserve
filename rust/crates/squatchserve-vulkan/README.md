# Vulkan backend (stub)

For any GPU with Vulkan 1.3 compute; Halo's second path (works where ROCm
doesn't, and on other vendors' cards).

## Status

Stub: `VulkanBackend::new()` returns "not written yet"; every op does too.

## How to build it

- **Bindings**: `ash` (MIT OR Apache-2.0) is the usual choice; pin it exactly
  and add it to DEPENDENCIES.md.
- **Shaders**: GLSL or Slang compute shaders compiled to SPIR-V at build
  time (`glslc` from the Vulkan SDK; the compiled `.spv` can be checked in
  so the Rust build doesn't need the SDK).
- **bf16**: most devices have no bf16 arithmetic in shaders. Store bf16 as
  `uint16` and convert in the shader: to float is `uintBitsToFloat(b << 16)`;
  back to bf16 must round to nearest even exactly like
  `squatchserve_core::numerics::f32_to_bf16_bits` (add `0x7FFF + lsb`, shift).
- **GEMM**: a tiled shader with shared memory first; later
  `VK_KHR_cooperative_matrix` where available. Accumulate in float32.
- **Memory**: on Halo the 128 GB is shared, so host-visible device-local
  memory can hold the weights without a copy.

## What to build first

1. Instance/device/queue setup, buffers (`upload`, `zeros`,
   `to_host_f32`, `copy_rows`), one shader (`unary`) end to end.
2. `linear` (bf16, then FP8), `rms_norm`, `binary`, `embedding`.
3. The rest in the order of the table below, checking each with the
   conformance test.
4. The full reference suite.

## The ops to implement (`squatchserve_core::backend::Backend`)

Every op's exact numbers are written on the trait in
`crates/squatchserve-core/src/backend.rs`: activations are bf16, and the
docs say where each result is rounded to bf16 (round to nearest, ties to
even) and where float32 is kept. Follow those rounding points exactly; the
order of additions inside a sum is free. `crates/squatchserve-cpu/src/lib.rs`
is the plain reference implementation of every op, and
`crates/squatchserve-cuda/kernels/kernels.cu` is a GPU version to port from.

| Op | What it is | Notes |
|---|---|---|
| `upload`, `zeros`, `to_host_f32`, `copy_rows` | memory | caches are written with `copy_rows` |
| `load_weight` (optional) | weights from the memory-mapped checkpoint | default copies; override to upload without a temporary |
| `embedding` | row gather | exact copy |
| `linear` | `y = x·Wᵀ`, bf16 or FP8 block-scaled weights | the big one: bf16 GEMM with float32 accumulation |
| `rms_norm`, `gated_rms_norm` | norms over groups | weight index is `col % len` |
| `unary`, `binary`, `swiglu`, `strided_cols`, `tile_cols` | elementwise and copies | one rounding each |
| `hc_mix`, `hc_inject` | hyper-connection read / write | |
| `conv1d_causal` | depthwise causal convolution with state | DeltaNet (dilation 1) and n-gram (dilation 3) |
| `deltanet_gates`, `delta_rule` | Gated DeltaNet | `delta_rule` is sequential over tokens; state float32 `[32,128,128]` per layer |
| `rope` | partial rotary (first 64 of 256 / 128 dims) | cos/sin rounded to bf16 |
| `mean_rows`, `index_scores` | Qwen Sparse Attention indexer | scores only needed past 2,048 tokens |
| `attention` | attention over selected keys | 16 query heads, 2 KV heads, head size 256 |
| `moe_experts` | 8 routed FP8 experts per token | `prepare_experts` can pack them at load |
| `ple_gate` | n-gram table gate | |

## How to check it

1. Op by op, against the CPU backend (seconds, no model needed):
   add a test like `crates/squatchserve-cuda/tests/reference.rs`
   `ops_match_the_cpu_backend` that calls
   `squatchserve_core::conformance::run(your_backend, cpu_backend)`.
2. The whole model, against the PyTorch reference (needs the model):
   ```
   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> \
     cargo test -p squatchserve-vulkan --release -- --ignored --nocapture
   ```
   (`tests/reference.rs` in this crate is already written.)
3. If a layer looks wrong: `SQUATCHSERVE_DUMP_DIR=<dir>` dumps every
   layer's activations, `SQUATCHSERVE_DEBUG_FEED_DIR=<reference dump>`
   feeds each layer the reference's own input, and
   `tests/reference/compare_dumps.py` lines them up with the reference's
   (`tests/reference/dump_layers.py`).
