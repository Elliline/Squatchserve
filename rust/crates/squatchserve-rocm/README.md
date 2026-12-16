# ROCm backend

For AMD GPUs through ROCm/HIP; written and checked on **Halo** (Ryzen AI
Max+ 395, Radeon 8060S, gfx1151, 128 GB shared with the CPU).

## Status

Every `Backend` op is implemented. On Halo:

- `ops_match_the_cpu_backend` (conformance against the CPU backend): all ok.
- The shared reference suite (`tests/reference.rs`): **PASS**: 7/7
  prompts, no different choice where the reference had a clear one,
  tokenizer 35/35. Ties (steps where the reference's own top two were
  within 2.5 logits) are 0-5 per prompt, like the Vulkan backend.
- MTP drafting gives the same greedy text as plain decoding.

## How it is built

- **Device API**: the HIP runtime (`libamdhip64.so`) and rocBLAS
  (`librocblas.so`), declared by hand in `src/ffi.rs` and opened at run time
  with `dlopen`: nothing is linked, so the crate builds on machines without
  ROCm and says clearly what is missing when the backend is opened.
- **Kernels**: `kernels/kernels.hip`, compiled by build.rs with
  `hipcc --genco --offload-arch=gfx1151` (set `SQUATCHSERVE_ROCM_ARCH` for
  another GPU, `HIPCC` for another compiler). Without hipcc the checked-in
  `kernels/prebuilt/kernels.gfx1151.hsaco` is used; refresh it with
  `kernels/refresh-prebuilt.sh` after changing the kernels. The op kernels
  are the CUDA backend's (`crates/squatchserve-cuda/kernels/kernels.cu`),
  ported to HIP; the decoding kernels below are ports of the Vulkan ones.
- **Decoding** (up to 8 rows): `gemv_n{1,2,4,8}` (one output row per
  block of 256, its k range split over all 8 waves, 16-byte loads; rows of
  1,024 values or fewer pack 2, 4 or 8 rows per block),
  `fp8_gemv` for the experts (16 FP8 weights per load, each turned into its
  exact bf16 `rb(fp8 × scale)`), and routing on the GPU (`moe_route`, an
  override of `Backend::moe_routed`) so decoding never reads the router
  logits back.
- **Prompts**: rocBLAS `rocblas_gemm_ex` (bf16 in and out, float32
  compute) for bf16 linears, and for FP8 linears after expanding them to
  bf16 (both measured faster than our own tiled kernel). The experts and
  attention use the matrix cores (`wmma_*`, `v_wmma_f32_16x16x16_bf16`):
  FP8 blocks and int8/int4 weights become their exact bf16 values in the
  kernel; each 16-wide product starts from zero and is added in float32
  (chaining the WMMA accumulator rounds more coarsely on gfx1151). Experts
  are routed and grouped on the GPU (`moe_route`, `moe_count`, ...): routes
  sorted by expert, gate + up + swiglu in one launch, then down, every used
  expert in one launch. The delta rule (`dn_qk_norm`, `dn_scan`) runs the
  token loop with two lanes per state column.
- **Opt-in lossy weights** (`--weights fp8|q8|q4`; see HANDOFF.md for the
  quality check): `qgemv{8,4}_n*` for decoding (several short rows per
  block so all 256 threads work), `qgemv4_route` for int4 experts. With q4,
  packed experts carry one format for gate/up (int4) and one for down
  (FP8, as stored).
- **Fused small jobs**: `unary` runs a chain of up to 3 elementwise ops
  (`Backend::unary_chain`), rounding after each like separate calls.
- **Small arrays** (token ids, key lists, routes) go into a 64 MB ring of
  pinned host memory that kernels read directly, instead of a blocking copy
  that waits for all queued GPU work; the ring synchronizes only when it
  wraps around.
- **Memory**: `hipMalloc` works for the whole model on Halo (it allocates
  from GTT, not only the 2 GB VRAM carve-out); a caching pool (up to 8 GB)
  reuses the many small activation buffers and small `zeros` buffers.

## Exactness notes

rocBLAS with float32 compute is exact up to summation order: at the
model's shapes 0.1-0.4% of outputs differ by one bf16 step from the
exactly rounded sum (`examples/gemm_check.rs`), the same as any float32
accumulation. Everything else follows the rounding points written on the
trait, and the conformance test checks each op.

## How to check it

```
cargo test --release -p squatchserve-rocm ops_match -- --ignored --nocapture
SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-rocm reference_suite -- --ignored --nocapture
```

## Licenses

Only ROCm's MIT/BSD libraries are used, at run time. hipEngine (AGPL) was
not used for code.
