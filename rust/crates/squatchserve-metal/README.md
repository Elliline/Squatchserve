# Metal backend

For Apple GPUs; built and tested on the **Mac Studio** (M5 Max, 64 GB,
macOS 27.2). Every `Backend` op is implemented; the shared reference suite
passes on the FP8 checkpoint; the MLX 4-bit checkpoint (Unsloth) runs
through the same kernels.

## How it is built

- **No crates.** Metal is called through hand-written Objective-C runtime
  calls (`objc_msgSend`) in `src/metal.rs`; the system Metal framework and
  libobjc are the only things linked. Kernels are Metal Shading Language in
  `src/kernels.metal`, compiled when the backend starts (well under a
  second), with
  fast math **off** and `#pragma METAL fp_contract(off)` so float32
  arithmetic happens exactly as written (no fused multiply-adds the CPU
  backend wouldn't do).
- **Weights are not copied.** The safetensors files are memory-mapped and
  the mappings are handed to Metal as buffers (`newBufferWithBytesNoCopy`):
  loading takes under a second and the process stays at about 2.8 GB. The
  20 GB n-gram table stays memory-mapped and is read 16 rows per token.
- **One command buffer, one serial encoder**, untracked hazards with
  explicit barriers. Small integers go in buffer 20 (at most 16), floats in
  buffer 21 (at most 4); `dispatch` checks both before it encodes anything.
- **Weights it reads directly**: bf16, FP8 (block-scaled, the official
  checkpoint) and MLX affine 2- to 8-bit (scales + biases per group; 4-bit
  and 8-bit have fast paths and are what the op tests cover).
  Dequantization is exact: `fma(scale, q, bias)` (scale·q is exact in
  float32), then rounded to bf16 by the hardware conversion, which was
  checked against round-to-nearest-even over all 2³² floats (identical
  except for subnormals, which the dequantized weights never are).

## The kernels that matter for speed

| Path | Kernel | Notes |
|---|---|---|
| decoding, linear layers | `gemv_*` | 8 rows per simdgroup, 8-wide weight reads, 4× unrolled, optional fused elementwise ops (`Backend::linear_unary`) |
| prompts, linear layers | `gemm_tile` | bf16 8×8 simdgroup products, double-buffered tiles, float32 sums |
| MoE, decoding | `moe_route`, `moe_gate_up`, `moe_down` | routing on the GPU (no host round trip); `exp_exact` gives correctly rounded exp so it picks exactly the host's experts |
| MoE, prompts | `moe_gemm` | experts grouped: each expert's tokens in one tile job |
| attention, decoding | `index_select`, `attention_part`, `attention_merge` | top-k group choice on the GPU (exact radix select, host's tie order); keys split 32 ways then merged |
| attention, prompts | `attention_gqa8` | each key read once for the 8 query heads sharing it; arithmetic identical to the per-head kernel (tested bit for bit) |
| DeltaNet | `delta_rule_128` | sequential over tokens, state in float32 |

Two GPU results are deliberately bit-identical to what the host would
compute, because the reference suite showed the alternative moved ties:
the MoE routing (Metal's `precise::exp` differs from the host's `expf` on
40% of inputs, so `exp_exact` is used) and the prompt attention (a faster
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
bench <model dir> breakdown [prompt tokens]                 # time per part of the model
SQUATCHSERVE_METAL_PROFILE=1 bench <model dir> profile [n]  # GPU time per kernel
```

The MLX files have no MTP head: set `SQUATCHSERVE_MTP_DIR` to the FP8
checkpoint (its BF16 MTP layers are used; about 1.9 GB more mapped).
`examples/kbench.rs` times single matrix shapes.

Switches (testing only): `SQUATCHSERVE_METAL_PROFILE=1` times every kernel
(slow); `SQUATCHSERVE_ATTN_SIMPLE=1` uses the per-head prompt attention
kernel (the tests compare the two).

## Known limits

- One sequence at a time (no batching across requests).
- Prompt reading is about 870 tokens/s at 2,048 tokens and 720 at 8,192:
  `gemm_tile` reaches about a third of the GPU's bf16 peak, and
  `delta_rule` is sequential over tokens (a chunked version is the next
  step).
- Writing is bound by reading the 4-bit weights (`gemv_affine` is ~57% of
  GPU time per token).
- MTP output is identical to plain greedy decoding only because every
  kernel treats rows independently when checking ≤ 8 tokens. A kernel that
  mixes rows (or changes its split by row count) would break that; the
  bench's `SQUATCHSERVE_SAVE_IDS` comparison catches it.
