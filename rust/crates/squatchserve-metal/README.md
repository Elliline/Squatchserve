# Metal backend (stub)

For Apple GPUs; the target is the **Mac Studio** (M5 Max, 64 GB).

## Status

Stub: `MetalBackend::new()` returns "not written yet"; every op does too.

## How to build it

Two reasonable routes; pick one after a short trial:

- **MLX** through its C API (`mlx-c`, MIT): matmuls, elementwise ops and
  memory come from MLX, which already runs Qwen4 on the Studio. MLX rounds
  bf16 per op like PyTorch, which matches the backend contract. Custom ops
  (`delta_rule`, `moe_experts`, `ple_gate`) can be MLX custom Metal kernels.
- **Plain Metal**: Metal Shading Language kernels (MSL has `bfloat` on
  Apple GPUs from Metal 3.1), compiled at build time with `xcrun metal` or
  at start from source; bindings via `objc2-metal` (MIT) or hand-written
  Objective-C calls. GEMM: MPSGraph or a tiled MSL kernel.

**Memory is the hard part on a 64 GB machine**: FP8 experts 31.5 GB + bf16
weights 4.5 GB + the 20 GB n-gram table. The table is memory-mapped and
only 16 rows per token are read, so it can stay on disk (page cache), but
the rest must stay FP8 (do not expand the experts to bf16: that is 63 GB).
Expand FP8 to bf16 inside the kernel, like `fp8_route_gemv` in the CUDA
crate, and set `--no-mtp` to skip the 1.5 GB MTP head.

## What to build first

1. Memory ops and `linear` (bf16 and FP8), checked with the conformance test.
2. Elementwise ops, norms, `conv1d_causal`, `rope`.
3. `delta_rule`, `attention`, `moe_experts`, `ple_gate`, indexer ops.
4. The full reference suite (the model must fit: see memory above).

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
     cargo test -p squatchserve-metal --release -- --ignored --nocapture
   ```
   (`tests/reference.rs` in this crate is already written.)
3. If a layer looks wrong: `SQUATCHSERVE_DUMP_DIR=<dir>` dumps every
   layer's activations, `SQUATCHSERVE_DEBUG_FEED_DIR=<reference dump>`
   feeds each layer the reference's own input, and
   `tests/reference/compare_dumps.py` lines them up with the reference's
   (`tests/reference/dump_layers.py`).
