# ROCm backend (stub)

For AMD GPUs through ROCm/HIP; the target is **Halo** (Ryzen AI Max+ 395,
Radeon 8060S, gfx1151, 128 GB shared with the CPU).

## Status

Stub: `RocmBackend::new()` returns "not written yet"; every op does too.
The crate builds, the server accepts `--features rocm`, and
`--backend rocm` reports the stub clearly.

## How to build it

- **Device API**: the HIP runtime (`libamdhip64`), declared by hand like
  `crates/squatchserve-cuda/src/ffi.rs` (hipMalloc, hipMemcpy,
  hipModuleLoadData, hipModuleLaunchKernel, ...). Add no binding crates
  unless they are MIT/Apache/BSD and pinned.
- **Kernels**: port `crates/squatchserve-cuda/kernels/kernels.cu` (HIP is
  nearly source-compatible: `hip_bf16.h`, `__float2bfloat16` rounds to
  nearest even; warp size is 32 on RDNA, so the warp shuffles carry over).
  Compile with `hipcc --genco --offload-arch=gfx1151` in build.rs.
- **GEMM**: rocBLAS `rocblas_gemm_ex` (bf16 in/out, `rocblas_datatype_f32_r`
  compute) or hipBLASLt. Both are MIT-licensed parts of ROCm.
- **Memory**: unified (128 GB shared). The FP8 experts take 31.5 GB; keep
  them FP8 and expand inside the kernel like `fp8_route_gemv` does.
- **Licenses**: hipEngine is AGPL. Read its docs for ideas; copy no code.

## What to build first

1. Memory ops, `embedding`, `linear` (bf16 via rocBLAS), `rms_norm`,
   `unary`/`binary`. Run the conformance test until those lines say ok.
2. The rest of the elementwise ops, `conv1d_causal`, `deltanet_gates`,
   `delta_rule` (port `delta_rule_128`), `rope`.
3. `attention`, `moe_experts` (decoding path first, then the prompt path),
   `ple_gate`, `mean_rows`, `index_scores`.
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
     cargo test -p squatchserve-rocm --release -- --ignored --nocapture
   ```
   (`tests/reference.rs` in this crate is already written.)
3. If a layer looks wrong: `SQUATCHSERVE_DUMP_DIR=<dir>` dumps every
   layer's activations, `SQUATCHSERVE_DEBUG_FEED_DIR=<reference dump>`
   feeds each layer the reference's own input, and
   `tests/reference/compare_dumps.py` lines them up with the reference's
   (`tests/reference/dump_layers.py`).
