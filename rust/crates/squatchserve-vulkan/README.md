# Vulkan backend

For any GPU with Vulkan 1.3 compute; Halo's second path (works where ROCm
doesn't, and on other vendors' cards).

## Status

Written and checked on Halo (Radeon 8060S, Mesa RADV 26.2). Every op is
implemented. The shared reference suite passes (7/7 prompts, no different
choice where the reference had a clear one); MTP drafting gives the same
greedy text as plain decoding. Speeds are in HANDOFF.md.

## How it is built

- **Bindings**: `ash` 0.38 without its `libloading` feature; `device.rs`
  opens `libvulkan.so.1` with `dlopen`, so the crate builds anywhere and the
  server starts with another backend on machines without Vulkan.
- **No descriptor sets**: every buffer is passed to the shaders as a 64-bit
  device address (`VK_KHR_buffer_device_address`) in push constants, so the
  kernels read like the CUDA ones. Pipelines are created with 32-wide
  subgroups (`requiredSubgroupSize`), so `subgroupAdd` is CUDA's `warp_sum`.
- **Shaders**: one GLSL file, `shaders/kernels.comp`; build.rs compiles one
  SPIR-V module per kernel with glslc (`-DKERNEL_<name>`). Without glslc the
  checked-in modules in `shaders/prebuilt/` are used; after editing the
  shaders run `shaders/refresh-prebuilt.sh` (build.rs warns when they are
  stale).
- **bf16**: stored as `uint16`, converted with bit operations; back to bf16
  rounds to nearest even exactly like `numerics::f32_to_bf16_bits`.
  `rope` gets its cos/sin from the host (shader cos/sin are not accurate
  enough for large angles); everything else is computed on the GPU.
- **Commands**: ops are recorded into one command buffer with a memory
  barrier between dispatches and submitted only when the host needs a result
  (`to_host_f32`, `synchronize`) or a batch is full: 384 dispatches, or
  4 once the batch holds 4,096 workgroups. Long batches of big (prompt)
  dispatches ran slower on RADV (2,048 tokens: 2.41 s vs 1.78 s); writing
  keeps long batches, which save submits. Uploads go through a staging
  arena and a recorded copy, so they keep their place in that order.
- **Memory**: 256 MB chunks, bump-allocated, with a size-class pool for
  activations; on Halo the memory is device-local *and* host-mapped (type 3,
  the 93 GB GTT heap), so weights are copied straight from the checkpoint
  mapping. AMD's device-coherent/uncached memory types are skipped.
- **Decoding (up to 8 rows)**: `gemv_n{1,2,4,8}` for bf16 weights (one
  output row per workgroup of 256, the k range split over all 8 subgroups,
  16-byte loads; ~230 GB/s on Halo, the memory's limit; rows of 1,024
  values or fewer pack 2, 4 or 8 rows per workgroup, ~200 GB/s instead of
  83 for the 256-wide hyper-connection matrix), `fp8_gemv` for FP8
  experts and linears (R rows per workgroup by size), `qgemv{8,4}_n*` and
  `qgemv4_route` for the opt-in integer weights. FP8 values become their
  exact bf16 (`rb(fp8 x scale)`) inside the kernels.
- **Routing on the GPU**: `moe_route` (an override of `Backend::moe_routed`)
  picks the top 8 experts and their weights from the router logits, so
  decoding never waits for a read-back; `moe_combine_fixed` adds the
  weighted expert outputs in slot order.
- **Prompts, matrix units** (`VK_KHR_cooperative_matrix`; RADV offers only
  f16 x f16 -> f32, 16 x 16 x 16), from 32 rows up (`SQUATCHSERVE_VK_COOPMAT=0`
  turns them off). f16 can't hold bf16's range, so values are scaled by
  powers of two, which is exact:
  - activations per row (`row_scale`: largest value into [2^14, 2^15));
  - bf16 weights per row, or per row and 128-column block, checked once on
    the GPU (the span of exponents must fit f16 with its denormals:
    31 steps if the device keeps f16 denormals, else 28); a weight that
    doesn't fit stays on `gemm_t128` (one does, in this model);
  - FP8 weights as `rb(fp8 x s) x 2^(5 - e(s))`, the power of two undone
    per block; int8/int4 as the integer, the scale applied per group.
  Each 16-step is a fresh coopMatMulAdd from zero plus a float32 add, so
  rounding happens where the float32 kernels round. Kernels: `gemm_cm`
  (128 x 128 tiles, linears), `gemm_cmq` (integer weights), and for the
  experts `gemm_cmd` (gate and up together) and `gemm_cmg` (down), 64 rows
  x 256 outputs per tile. The tiled float32 `gemm_t128`/`gemm_t64d` remain
  for devices without matrix units.
- **Experts while reading a prompt** are routed and grouped on the GPU
  (`moe_count`, `moe_plan`, `moe_scatter`): routes sorted by expert, one
  dispatch per projection covers every used expert (tiles of up to 64 rows
  of one expert), and unused experts cost nothing.
- **Attention while reading a prompt**: `flash_attn` (keys in tiles, running
  softmax, no score matrix in memory).
- **Attention while decoding** splits the keys into chunks (a fixed count
  for up to 16 query rows, so MTP's verify step gives the same numbers as
  plain decoding) and combines them with `attention_combine`.
- **Fused small jobs**: `unary` runs a chain of up to 3 elementwise ops
  (`Backend::unary_chain`), rounding after each like separate calls.

## Launcher setting: RADV unified heap

On Halo (and other AMD APUs) RADV can show the GPU one heap over all
GPU-reachable memory instead of a VRAM heap plus a smaller system heap:

    radv_enable_unified_heap_on_apu=true squatchserve-server …

Measured on halo-speed-3 (kernel 7.3.7, Mesa 26.2): same speed in every
cell (±0.5 tokens/s, decoding, drafting and prompts), no errors, and the
heap grows from 89.8 GB to 134.7 GB, so larger models fit. 134.7 GB is
more than the machine's 123 GB of RAM, so a model that fills the heap can
still run the system out of memory: keep the memory guard. Set it in the
environment of the server's launcher or service only, not system-wide
(it changes every Vulkan program's memory reporting).

## Conformance note

`conformance::run(vulkan, cpu)`: every line "ok". Until 2026-12-06 four
MoE lines failed (`moe_experts 40 tokens`, `moe_routed 1 tokens`,
`moe_routed 40 tokens`, `moe 12 rows vs ref`). That was the kernels'
arithmetic, not summation order: GLSL's `exp` and `/` on RADV are a few
ulps off (exp via exp2, division via a reciprocal), so `rb(silu(g))`
rounded differently from the CPU for ~1 in 5,000 values, even with
bit-identical gate and up inputs. With the test's random FP8 experts the
down projection's sum cancels to near zero, so each flip moved whole
output values. silu and sigmoid now use the accurate `exp_acc` and
correctly rounded `div_rn` (as routing already did); the MoE lines now
match the CPU as closely as ROCm's do, with no tolerance changed.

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
