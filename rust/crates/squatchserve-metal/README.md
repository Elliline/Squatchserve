# Metal backend

For Apple GPUs; built and tested on the **Mac Studio** (M5 Max, 64 GB,
macOS 27.2). Every `Backend` op is implemented; the shared reference suite
passes on the FP8 checkpoint; the MLX 4-bit checkpoint (Unsloth) runs
through the same kernels.

## How it is built

- **No crates.** Metal is called through hand-written Objective-C runtime
  calls (`objc_msgSend`, declared in `src/ffi.rs`, used in `src/metal.rs`); the system Metal framework and
  libobjc are the only things linked. Kernels are Metal Shading Language in
  `src/kernels.metal`, compiled when the backend starts (well under a
  second), with
  fast math **off** and `#pragma METAL fp contract(off)` so float32
  arithmetic happens exactly as written (no fused multiply-adds the CPU
  backend wouldn't do).
- **Weights are not copied.** The safetensors files are memory-mapped and
  the mappings are handed to Metal as buffers (`newBufferWithBytesNoCopy`):
  loading takes about a second and the process stays at 3–5 GB. The
  20 GB n-gram table stays memory-mapped and is read 16 rows per token.
- **One command buffer, one concurrent encoder**: dispatches may overlap;
  a memory barrier goes in only when a dispatch reads or writes a range an
  earlier one (since the last barrier) wrote, or writes one it read. Which
  buffers each kernel writes is parsed from `kernels.metal` at start-up
  (the backend refuses to start if a kernel has none, or a comment in its
  parameter list); staging copies of host data count as reads.
  `SQUATCHSERVE_METAL_SERIAL=1` uses one serial encoder instead. Small integers go in buffer 20 (at most 16), floats in
  buffer 21 (at most 4); `dispatch` checks both before it encodes anything.
- **Weights it reads directly**: bf16, FP8 (block-scaled, the official
  checkpoint) and MLX affine 2- to 8-bit except 7 (scales + biases per
  group; 4-bit and 8-bit have fast paths; the op tests cover 4, 5 and 8
  bits against our CPU reader, and only 4-bit was checked against a real
  model). The loader refuses scales or biases below 2^-119 so no
  dequantized weight can be subnormal (the hardware rounding flushes
  those); scanning them adds about half a second to loading.
  Dequantization is exact: `fma(scale, q, bias)` (scale·q is exact in
  float32), then rounded to bf16 by the hardware conversion, which was
  checked against round-to-nearest-even over all 2³² floats (identical
  except for subnormals, which the dequantized weights never are).

## The kernels that matter for speed

| Path | Kernel | Notes |
|---|---|---|
| decoding, MLX 4/8-bit linear layers | `gemv_aff{4,8}_{1,2,4,8}` | 4 output rows per simdgroup, inputs split across up to 16 simdgroups, two blocks in flight; one variant per input-row count (1, 2, 4, 8) with the same per-row arithmetic, so rows are bit-identical whatever the batch |
| decoding, other linear layers | `gemv_*` | 8 rows per simdgroup, 8-wide weight reads, 4× unrolled, optional fused elementwise ops (`Backend::linear_unary`) |
| MoE, decoding, MLX experts | `moe_gate_up_aff{4,8}`, `moe_down_comb{4,5,6,8}` | gate and up share each input load; down with the weighted combine fused in (routes added in slot order) |
| prompts, linear layers | `gemm_tile` | bf16 8×8 simdgroup products, double-buffered tiles, float32 sums |
| MoE, decoding | `moe_route`, `moe_gate_up`, `moe_down` | routing on the GPU (no host round trip); `exp_exact` (float-float, one rounding) instead of Metal's exp; tests compare it bit for bit with routing on the host |
| MoE, prompts | `moe_gemm` | experts grouped: each expert's tokens in one tile job |
| attention, decoding | `index_select`, `attention_part`, `attention_merge` | top-k group choice on the GPU (exact radix select, host's tie order); keys split 32 ways then merged |
| attention, prompts | `attention_gqa8` | each key read once for the 8 query heads sharing it; arithmetic identical to the per-head kernel (tested bit for bit) |
| DeltaNet | `delta_rule_128` | sequential over tokens, state in float32 |

Two GPU results are deliberately bit-identical to what the host would
compute, because the reference suite showed the alternative moved ties:
the MoE routing (Metal's `precise::exp` differs from the host's `expf` on
40% of inputs; `exp_exact` agrees with macOS's `expf` on all but a small
fraction, `tools/exp_check.swift` checks all of them, and the suite and
op tests pick the same experts as the host) and the prompt attention (a faster
version using bf16 matrix products for the scores moved one prompt over
the tie limit and was not kept).

## Checking it

```
cargo test --release -p squatchserve-metal                       # ops vs CPU, long attention, GPU top-k vs host
SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-metal -- --ignored --nocapture   # full reference suite, about 40 s
```

4-bit against FP8 (teacher-forced on the reference conversations):

```
cargo run --release -p squatchserve-metal --example quantcheck -- ~/models/Qwen4-35B-A3B-FP8 /tmp/fp8.logits
cargo run --release -p squatchserve-metal --example quantcheck -- ~/models/Qwen4-35B-A3B-MLX-4bit /tmp/fp8.logits compare
```

## Measuring it

`examples/bench.rs`:

```
bench <model dir> speed [prompt tokens] [tokens] [drafts]   # TTFT, prompt reading, writing speed
bench <model dir> chat "<message>" [tokens]                 # one greedy reply (SQUATCHSERVE_MTP_DRAFTS=n to draft)
bench <model dir> breakdown [prompt tokens]                 # GPU time per part of the model
bench <model dir> trace                                     # one token's dispatches, by barrier-separated step
bench <model dir> gen <chat|code> <temp> <top_p> <drafts> [tokens] [seeds]   # sampled replies via Engine::generate
SQUATCHSERVE_METAL_PROFILE=1 bench <model dir> profile [n]  # GPU time per kernel
```

The MLX files have no MTP head: set `SQUATCHSERVE_MTP_DIR` to the FP8
checkpoint (its BF16 MTP layers are used; about 1.9 GB more mapped).
`examples/kbench.rs` times single matrix shapes.

Switches (testing only, read once at start): `SQUATCHSERVE_METAL_PROFILE=1`
times every kernel (it waits for the GPU after each one: never in
production); `SQUATCHSERVE_ATTN_SIMPLE=1` uses the per-head prompt
attention kernel (tests flip `MetalBackend::attn_simple` instead);
`SQUATCHSERVE_MTP_TIMING=1` (core) times each phase of a drafting step.

## Known limits

- One sequence at a time (no batching across requests).
- Prompt reading is about 870 tokens/s at 2,048 tokens and 720 at 8,192:
  `gemm_tile` and `moe_gemm` take 65% of it (not yet measured against the
  GPU's peak), and `delta_rule` is sequential over tokens (a chunked
  version is the next step).
- Writing takes about 10.4 ms of GPU time per token against a 5.3 ms
  floor at the measured 586 GB/s: most matrices are small (1–8 MB), so
  each costs latency more than bandwidth. Per part: hyper-connections
  2.3 ms, DeltaNet 2.9, experts 2.4, attention 1.2, head 0.9, shared
  expert 0.7.
- Checking MTP drafts: a pass over 2 rows costs about 1.8× one row, so
  drafting gains on code and repetitive text but not on chat replies.
- MTP output is identical to plain greedy decoding only because every
  kernel treats rows independently when checking up to 4 tokens (3
  drafts; the server's limit): the matrix-vector kernels take up to 32
  rows, GPU routing up to 256 routes, and split attention is used while
  rows × heads < 256. A kernel that
  mixes rows (or changes its split by row count) would break that; the
  bench's `SQUATCHSERVE_SAVE_IDS` comparison catches it.
