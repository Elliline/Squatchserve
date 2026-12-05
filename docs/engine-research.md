# How the leading engines make Qwen4-35B-A3B fast, and what SquatchServe should borrow

Research report, 2026-12-05. Research only: no engine code was written and none of our repos were touched.

## Read this first

- **Qwen4-35B-A3B is real and brand new.** It launched on 2026-12-04, so every Qwen4 speed number below is one or two days old and usually from a single person's machine. Treat them as rough.
- **The model's shape**, from SGLang's official cookbook page:
  - 35B parameters in total, about 3B used per token.
  - 40 layers, three Gated DeltaNet layers for every full-attention layer.
  - Sparse attention looks at a budget of 2,048 tokens, with keys compressed 4 to 1.
  - 4 hyper-connection streams.
  - 256 routed experts (8 picked per token) plus 1 shared expert.
  - Checkpoint size: about 106 GB in BF16, 56 GB in FP8, 44 GB in NVFP4. That includes the n-gram/PLE table, about 38 GB in BF16 or 19 GB in FP8.
- **A bigger sibling has been around since August.** Qwen3.8-Flash-Next (about 125B total, 6B active, 512 experts with 10 picked) uses the same architecture, which the code calls `qwen4_exp`. Most of the engine tuning so far was done on it, and that work carries over to our model. Speed numbers measured on Flash-Next are marked as such and are **not** like-for-like with ours.
- **Licences.** Every project whose source code was read is MIT or Apache-2.0: llama.cpp, MLX, mlx-lm, mistral.rs, flash-linear-attention and AMD's hrx-loom are MIT; vLLM and SGLang are Apache-2.0; candle is Apache-2.0/MIT. For hipEngine, fastasfuck and strixite (all AGPL) only the READMEs and docs were read, and nothing was copied from them. Projects with an unclear licence were treated as GPL (docs only).
- **Our starting point.** 2,048 tokens in 11 seconds is about 186 tokens/sec of prefill (reading the prompt). Generation runs at 6.3 tokens/sec.

### Words used in this report

| Term | Meaning |
|---|---|
| Prefill | Reading the prompt, before the first output token. |
| Decode | Generating output, one token at a time. |
| tok/s | Tokens per second. |
| Kernel | One small program that runs on the GPU. A "launch" is one call to it. |
| GEMM | A big matrix multiply. A "grouped GEMM" runs many different-sized multiplies in one launch. |
| Gated DeltaNet (GDN) | The linear-attention layer. It keeps a fixed-size memory ("state") instead of a growing key/value cache. |
| Scan / chunked | Two ways to run GDN on a prompt. The scan goes token by token. The chunked version handles 16–64 tokens at a time with matrix multiplies. |
| QSA | Qwen Sparse Attention. An "indexer" scores blocks of past tokens and attention reads only the best ones. |
| KV cache | The stored keys and values of past tokens, used by attention. |
| Top-k | Picking the k highest-scoring items. |
| MTP | Multi-token prediction. Extra heads in the checkpoint guess the next few tokens. |
| Speculative decoding | Guess several tokens cheaply, then check them all in one pass and keep the ones that were right. |
| DFlash | A separate small "draft" model that guesses a whole block of tokens at once. |
| Rollback | Undoing the GDN state for draft tokens that turned out wrong. |
| WMMA | AMD's matrix-multiply instructions. |
| Cooperative matrix | Vulkan's version of the same thing. |
| wave32 | AMD running 32 threads in lock-step, as RDNA chips like Strix Halo do. |
| LDS | AMD's fast on-chip scratch memory, 64 KB per workgroup on Strix Halo. |
| Unified memory | CPU and GPU share one pool of RAM, as on GB10, Strix Halo and Apple. |
| mmap | Opening a file so it looks like memory. Pages load only when they're read. |
| NVFP4 / MXFP4 | 4-bit number formats. NVFP4 is NVIDIA's version for Blackwell. |
| W4A16 | 4-bit weights, 16-bit activations. Marlin is a fast NVIDIA kernel for this. |
| GGUF Q4_K | llama.cpp's 4-bit file format. |
| Epilogue | Extra work done at the end of a matrix-multiply kernel, while results are still in fast memory. |

---

## Top 10 ideas, ranked by likely speed-up for us

| # | Idea | Taken from (licence) | Helps | Difficulty |
|---|---|---|---|---|
| 1 | Route prompt tokens only to their own experts, with a GPU-built expert map and one grouped GEMM | llama.cpp (MIT), vLLM (Apache-2.0), mistral.rs (MIT), MLX (MIT), AMD hrx-loom (MIT) | Halo most, then Sparky and Mac | Medium |
| 2 | Fuse the hyper-connection work into fewer, bigger steps | vLLM, SGLang (Apache-2.0), llama.cpp, mlx-lm (MIT) | All three | Easy to medium |
| 3 | MTP speculative decoding with cheap GDN rollback | llama.cpp, mistral.rs, MLX (MIT), SGLang (Apache-2.0) | All three | Medium |
| 4 | Sparse attention the way the engines do it: dense up to about 2,051 tokens, then a GPU top-k and attend only to the chosen rows | vLLM, SGLang (Apache-2.0), mistral.rs, mlx-lm, llama.cpp (MIT) | All three | Medium |
| 5 | One fused GDN decode kernel with the state kept in registers | mistral.rs, mlx-lm, llama.cpp (MIT) | All three | Easy to medium |
| 6 | Keep the PLE/n-gram table out of GPU memory (mmap it and prefetch the rows the next chunk needs) | SGLang (Apache-2.0), mistral.rs, hrx-loom (MIT) | Sparky and Halo most, also Mac | Easy |
| 7 | Chunked GDN prefill, switched on only above a measured prompt length | vLLM's RDNA3.5 kernel (Apache-2.0), flash-linear-attention, llama.cpp, MLX (MIT) | Halo and Sparky, later Mac | Medium to hard |
| 8 | Cut decode launch overhead on Halo before tuning kernel speed | Ideas from hipEngine's docs (AGPL, ideas only, no code) and llama.cpp (MIT) | Halo | Medium |
| 9 | Use the right 4-bit format per machine | SGLang, vLLM (Apache-2.0), llama.cpp, MLX (MIT) | All three | Medium |
| 10 | Rust plumbing: kernel-choice switches, a "fused kernel first, generic fallback" pattern, and headers generated from Rust structs | mistral.rs (MIT), candle (Apache-2.0/MIT) | All three (engine-wide) | Easy |

### 1. Route prompt tokens only to their own experts (fixes most of the 11 seconds)

- **What every engine does.** Not one of them runs prompt tokens through all 256 experts. They all do roughly the same three steps, all on the GPU:
  1. **Count.** A small kernel counts how many tokens chose each expert, then does a running total (a prefix sum).
  2. **Sort.** It writes each (token, expert) pair into that expert's slot, padded up to the matrix-tile height.
  3. **Multiply.** One grouped GEMM runs every tile. Each tile belongs to one expert, and experts with no tokens cost nothing.
- **Extra savings in vLLM's version:**
  - Activations are read straight from `row // top_k`, so there's no reshuffle copy.
  - Router weights are applied in the epilogue.
  - The second multiply also sums the 8 expert outputs, which removes one launch.
- **Where to look:**
  - llama.cpp: `ggml-cuda/mmid.cu` (CUDA and HIP), `count_experts` (Vulkan), `mul_mm_id_map0` (Metal).
  - vLLM: `fused_moe` with its `moe_align_block_size`.
  - mistral.rs: `routed_moe/cuda.rs`.
  - MLX: `gather_mm_offsets.metal` and `gather_qmm` with `sort_indices`.
  - AMD hrx-loom: `expert_buckets.loom`.
- **Why it's number 1.** Our dense fallback does about 28–32 times the expert work it needs: 257 experts per token instead of 9. At 2,048 tokens × 8 picks ÷ 256 experts, each expert gets about 64 rows on average, which is a good size for matrix instructions.
- **What other engines get on the same chip** for a 2,048-token prompt: llama.cpp Vulkan about 1,390 tok/s, Gufo about 3,336 tok/s. That's 0.6–1.5 seconds against our 11 seconds. Those engines did more than this one fix, so treat it as a ceiling, not a promise.

### 2. Fuse the hyper-connection work (aimed at our 22%)

- **Merge two matrices once, at load time.** The combine gate depends only on the layer's input, so the "down" matrix (10,240→320) and the "inject" matrix (10,240→4) can be glued into one matrix. Then one multiply produces both. vLLM, SGLang and mlx-lm all do this.
- **Fold constants in at load time.** mlx-lm folds the `1 + w` norm weights into the stored weights when the model loads.
- **Fuse the elementwise steps** (each kernel below is one launch):
  - llama.cpp `dsv4-hc.cu`: one kernel for "sigmoid gate + average the 4 streams"; one for "weighted residual combine".
  - vLLM: one kernel for "combine + the next layer's per-stream norm", with the gated shared-expert add folded in.
- **Small batches.** SGLang and vLLM have a separate kernel for decode with 8 or fewer rows.
- **Hide it.** SGLang computes the gate on a second GPU stream while the rest of the block runs.
- **Why it's worth fixing.** hipEngine's docs (ideas only) report one hyper-connection kernel spending 30.8% of its time waiting on LDS on Strix Halo, so this part is easy to make slow by accident.

### 3. MTP speculative decoding with cheap rollback

- **The checkpoint already has MTP heads.**
- **Reported gains:**
  - llama.cpp: 25–40% faster generation at a draft depth of 1–2.
  - Gufo on Strix Halo: 82.1 tok/s with MTP against 58.2 without.
  - GB10 (Qwen4 via llama.cpp, from the Unsloth docs): 62.8 tok/s rising to 81.3 with MTP.
- **The hard part is undoing the GDN state when a draft is wrong.** Don't save a full state copy per draft token. Instead:
  - llama.cpp and SGLang ("ReplaySSM") keep one state plus the last few tokens' inputs, and replay only the accepted ones.
  - MLX has `gated_delta_update(state_at=…)`, which returns the state at the accept point.
  - mistral.rs keeps a log of per-token state changes, and uses an autotuner to choose the draft depth.
- **Practical tips from the engines:**
  - Keep drafts shallow: on GB10, one draft token beat two or three.
  - Stop drafting when the guess's probability drops below about 0.85 (hrx-loom).
  - Reuse step 0's sparse-attention top-k for draft steps 1–3 (vLLM and SGLang call this "IndexShare").
- **Watch out:**
  - hipEngine saw MTP slow down to 0.87× when 4 requests ran at once.
  - The DFlash2 draft model (`RadixArk/Qwen4-35B-A3B-Dflash2`) roughly doubles code generation (329 vs 187 tok/s on 2× RTX 3090), but helps prose much less, and **its licence isn't stated.** Don't ship it until that's clear.

### 4. Sparse attention the way the engines do it (aimed at our 39%)

- **Below about 2,051 tokens, just run normal dense attention.** The 2,048-token budget means sparse selection has nothing to skip until the context is longer than that. mistral.rs and llama.cpp both do this, and it's a quick win for chats.
- **Above that, the indexer works in five steps:**
  1. Average every 4 keys into one block key.
  2. Store the compressed keys next to the KV cache, at slot `kv_slot // 4`.
  3. Score each block as the sum over heads of ReLU(q·k).
  4. Take the top 512 blocks (2,048 tokens), plus up to 3 tail tokens.
  5. Attend **only** to those rows, reading them in place without first copying them into a new buffer.
- **Top-k on the GPU.** llama.cpp has a Vulkan radix-select (`topk_radix_select.comp`). mistral.rs uses one workgroup per query. MLX runs top-k over chunks of 4,096 blocks, so memory stays flat at long context.
- **Mistakes to avoid:**
  - mistral.rs on Metal does this top-k on the CPU above 2,051 tokens.
  - SGLang's FP8 indexer refuses GPUs that aren't SM90 or SM100, which includes GB10 (`model_overrides/qwen4_exp.py:78-84`). Yet its own DGX Spark recipes pass that flag. One of the two is wrong; don't copy either blindly.

### 5. One fused GDN decode kernel

- For each generated token, do the gating, the short conv1d, the state update and the gated norm in **one** launch.
- Keep the FP32 state in registers while the kernel runs. mlx-lm uses 4 GPU lanes per state row (`mlx_lm/kernels/gated_delta.py`).
- mistral.rs has CUDA (`gdn.cu`) and Metal (`gdn.metal`) versions to copy from. Its Metal one is a ready template.
- Store states per sequence in a pool and update them in place.

### 6. Keep the PLE/n-gram table out of GPU memory

- **The table is about 19 GB (FP8) to 38 GB (BF16), but each token reads only a few rows.**
- **What the engines do:**
  - Run the hash on the CPU and prefetch only the rows each layer needs.
  - SGLang (Apache-2.0) maps the table from NVMe, prefetches with `fadvise(WILLNEED)` ahead of each prompt chunk, and runs a chunked `MADV_DONTNEED` trimmer so the page cache doesn't eat the KV budget. A code comment reports cold prefill on GB10 going from 650–750 to 1,000–2,100 tok/s with the prefetch.
  - mistral.rs keeps 25% of unified memory free as headroom.
  - hrx-loom (MIT) serves a 26.8 GB table through a 90 MB cache.
- **Cost and gains.**
  - Generation cost is about 1–2%: 42.79 vs 42.17 tok/s on GB10.
  - It frees 19–48 GB of memory.
  - On an RTX 3090, keeping the table in system RAM took prompt speed from 1,619 to 4,775 tok/s.
- **On unified memory, "pinned" memory frees nothing.** Use mmap, not pinned buffers.

### 7. Chunked GDN prefill, only above a measured length

- **The chunked method:**
  - Split the prompt into blocks of 16–64 tokens and handle each block with matrix multiplies.
  - Keep the state in FP32.
  - llama.cpp splits each FP32 input into two BF16 halves (3 multiplies) to stay accurate on BF16 matrix units.
  - MLX's version (`gated_delta_update_nax.h`) replaces the usual triangular solve with 15 matrix multiplies.
- **Surprise for Halo.** llama.cpp only switches to the chunked kernel on Strix Halo at **2,048+ tokens (ROCm)** or **4,096+ (Vulkan)**, because the plain scan was faster below that (`ggml-vulkan.cpp:12219`: "RDNA3: the scan is faster below ~4k tokens"). Measure the switch-over point on our own machine rather than assuming chunked is always better.
- **Best AMD kernel to copy:** vLLM's `csrc/rocm/rdna35_gdn_chunked.cu` (Apache-2.0; the maths comes from flash-linear-attention, MIT).
  - One launch per (head, sequence), with chunks of 32 so it fits in the 64 KB of LDS.
  - The state stays in registers across 16-lane wave32 groups.
  - **It only handles head size 128.** The cookbook says Qwen4's head size is 256, but that may mean the full-attention heads. Check the GDN head size in `config.json` before planning around this kernel.

### 8. Cut decode launch overhead on Halo

- hipEngine's docs (ideas only) report that, for Flash-Next on Strix Halo, a 153 ms decode step contained only 54 ms of actual GPU work. The rest was launch and sync overhead.
- The same docs found Vulkan replays tiny launches 2.4–10× more cheaply than HIP graphs, though that was measured on gfx1100, not our chip.
- **For us:**
  - Fuse elementwise steps (ideas 2 and 5).
  - Record each decode step once and replay it.
  - Avoid any CPU round trip inside a step. Do routing, top-k and MTP acceptance on the GPU.
- Our 6.3 tok/s is about 160 ms per token, a similar shape to hipEngine's numbers, so this is likely a large share of our time.

### 9. The right 4-bit format per machine

- **Sparky (GB10):**
  - NVFP4 routed experts, which SGLang and vLLM run through Marlin W4A16 on sm_121.
  - FP8 KV cache. vLLM's code doesn't allow NVFP4 KV on GB10.
- **RTX 3090:**
  - INT4 W4A16 through Marlin (vLLM).
  - llama.cpp has no AWQ/GPTQ path; it uses GGUF Q4_K or IQ4.
- **Halo:**
  - GGUF Q4_K_M or Q8 in llama.cpp.
  - INT4 weights turned into BF16 on the fly with SGLang's bit trick (OR the 4 bits into `0x4300` and subtract), which feeds WMMA directly.
  - ROCm 10.2's hipBLASLt adds gfx1151 assembly kernels and an INT4 weight-only GEMM (AMD's claim, 2026-11-18).
- **Mac:**
  - MLX affine 4-bit with group size 64.
  - MLX also turns prefill activations into int8 to use the M5's matrix units: +34% prefill but slightly slower generation (oMLX notes). Make that a prefill-only switch.

### 10. Rust plumbing worth copying (mistral.rs, MIT)

- **Shared structs without bindgen.** `build.rs` writes the C header from `#[repr(C)]` Rust structs, so Rust and kernel structs can't drift apart (`mistralrs-core/build.rs:84-149`).
- **Thin typed launch wrappers** per kernel (`cuda/qwen4_exp.rs`).
- **A `QuantMethod` trait with per-format codecs**, and a "group kind" that lets layers sharing an input ask for one fused kernel.
- **Fused first, generic fallback.** Try the fused kernel; if it can't run, fall back to generic tensor ops.
- **Environment variables to force a kernel choice** for side-by-side comparisons.
- **From candle (Apache-2.0/MIT):**
  - Build one routing plan and reuse it for both expert matrix multiplies.
  - Ship generic kernels as embedded code and heavy ones as per-architecture libraries.
- **What to avoid:** candle's backend list is fixed (CPU, CUDA, Metal) and has no ROCm or Vulkan, so don't build SquatchServe's Halo layer on top of candle.

---

## Hardware layer: CUDA (Sparky GB10, and RTX 3090)

### Copy
- **Experts:** llama.cpp's `mmid.cu`, or vLLM's sorted, block-padded grouped GEMM (idea 1). llama.cpp's kernel switch points on NVIDIA:
  - up to 8 tokens per expert: a matrix-vector kernel;
  - about 7–24: a "few-row" quantized kernel (Ampere to Blackwell);
  - above that: its main quantized matmul.
- **GDN:**
  - mistral.rs `gdn_mma.cu` (adapted from llama.cpp, MIT) for chunked prefill. It picks GB10's tensor-core path automatically.
  - `gdn.cu` for fused decode.
- **NVFP4 on GB10:** follow SGLang and vLLM, using Marlin W4A16 for the routed experts and FP8 KV cache.
- **Unified memory on GB10:**
  - mmap the PLE table and let the GPU read it in place, with `fadvise` prefetch (SGLang).
  - Keep about 25% of memory free as headroom (mistral.rs).
- **3090:** INT4 Marlin. Keep the PLE table in system RAM.

### Avoid
- **llama.cpp's integrated-GPU "zero-copy" mode on GB10.** It's switched off by default because it corrupted output (llama.cpp issue #15034). Unified memory there is opt-in (`GGML_CUDA_ENABLE_UNIFIED_MEMORY`).
- **Pinned host memory for big tables on GB10.** It frees nothing on unified memory.
- **FP8 sparse-attention indexer and some NVFP4 attention kernels on sm_121.** SGLang's code limits the FP8 indexer to SM90/SM100. Community posts say some QSA NVFP4 kernels aren't built for sm_121a.
- **vLLM's "MegaMoE".** It needs expert parallelism across several GPUs, so it's data-centre only.

### Reported speeds

| Machine | Engine and setup | Prompt | Generation | Model | Source |
|---|---|---|---|---|---|
| GB10 | llama.cpp | not given | 62.8 tok/s, 81.3 with MTP | Qwen4-35B | Unsloth docs, 2026-12-04 |
| GB10 | vLLM, FP8 + DFlash2 | not given | 77 tok/s (stock FP8 about 30) | Qwen4-35B | NVIDIA forum, 2026-12-05 |
| GB10 | vLLM, NVFP4/Marlin + DFlash2 | not given | 103–115 tok/s | Qwen4-35B | prestonlogan, 2026-12-04 |
| GB10 | SGLang, NVFP4 | not given | about 34–35 tok/s | Qwen4-35B | Classmethod, 2026-12-05 |
| GB10 | Basalt (MIT), with MTP | 4,354 tok/s at 32K tokens | 98 tok/s prose, 136 code | Qwen4-35B | Basalt README / QuattroSparks recipe, ≥2026-12-04 |
| GB10 | mistral.rs, Q4_K_XL, 2,048-token prompt (llama.cpp on the same machine) | 1,849 tok/s (llama.cpp 1,094) | 30.6 tok/s (llama.cpp 27.4) | **Flash-Next (bigger)** | mistral.rs release report, measured 27–29 Oct 2026 |
| RTX 3090 (1 card) | llama.cpp, PLE table in RAM | 1,619 → 4,775 tok/s | 110–134 tok/s | Qwen4-35B | thc1006, 2026-12-05 |
| 2× RTX 3090 | vLLM, INT4 Marlin | 7,278–11,042 tok/s at 64K tokens | 164–187 tok/s; 329 on code with DFlash2 | Qwen4-35B | lulakien / tonyd2wild, 2026-12-04/05 |

## Hardware layer: ROCm (Halo, Strix Halo gfx1151)

### Copy
- **Experts:** AMD's own hrx-loom `expert_buckets.loom` (MIT). One workgroup:
  - counts the routes per expert with atomics;
  - takes the running total;
  - scatters the routes into fixed-size records, with nothing going back to the CPU.

  Small batches use dot-product kernels; prefill groups up to 128 routes per expert into matrix tiles. llama.cpp's HIP build uses its main quantized matmul for MoE whenever there are 64 or more experts.
- **GDN prefill:** vLLM's `rdna35_gdn_chunked.cu` (idea 7). Use it only above about 2,048 tokens, as llama.cpp does on HIP.
- **Matrix maths:**
  - Use WMMA only when there are at least 16 real rows; below that, dot products win.
  - Keep register use low so more waves fit on each compute unit.
  - llama.cpp's HIP build uses its own WMMA wrappers, not rocWMMA.
- **Dequantization:** SGLang's INT4→BF16 bit trick for WMMA. SGLang also has gfx1151 kernels tuned on a Radeon 8060S using Flash-Next shapes, and an official gfx1151 Docker image (ROCm 7.2.4, AITER off).
- **Big prefill GEMMs:** hipBLASLt from ROCm 10.2 (2026-11-18), which adds gfx1151 assembly kernels and an INT4 weight-only GEMM (AMD's claim; we haven't measured it).
- **Memory setup used by community recipes:**
  - kernel parameters `amdgpu.gttsize=126976 ttm.pages_limit=32505856`;
  - plus `iommu=pt` (or `amd_iommu=off`);
  - and a small VRAM carve-out in the BIOS.

### Avoid
- **AITER and Composable Kernel on gfx1151.** CK still isn't listed for Ryzen in ROCm 10.2, and the AITER pull request adding gfx1151 attention was closed without merging on 2026-10-16.
- **vLLM's RDNA MoE kernel (`moe_q_gemm_rdna3.cu`).** It runs only on gfx1100, so on our chip vLLM falls back to its Triton path.
- **The fused hyper-connection and sparse-attention kernels in vLLM's and SGLang's AMD folders.** They target MI-series data-centre GPUs, which run 64-thread waves; Strix Halo runs 32.
- **HIP graphs for many tiny launches.** Fuse the kernels instead (idea 8).

### What AMD itself recommends
- AMD's own route for Qwen4 on Strix Halo is **hrx-loom**, a new runtime that talks to the GPU without a full ROCm install. Lemonade (AMD's local-AI server) recommends it.
- AMD reports **92 tok/s generation** on Strix Halo with Q4_K_M and 3 draft tokens, labelled preliminary, with no prompt speed given. AMD's own blog timed out, so this comes from three news reports quoting AMD's footnotes, 2026-12-04/05.
- AMD published no ROCm-versus-Vulkan guidance for gfx1151 in the five-month window.

### Reported speeds

| Engine and setup | Prompt | Generation | Model | Source |
|---|---|---|---|---|
| llama.cpp ROCm + MTP | 1,157 tok/s at 4K | 65.2 tok/s | Qwen4-35B | akitaonrails, 2026-12-04 |
| llama.cpp ROCm, Q8 | about 850 tok/s | 30–42 tok/s | Qwen4-35B | community roll-ups, 2026-12-04/05 |
| Gufo (MIT; see the licence note below) | 3,336 tok/s for 2,048 tokens | 58.2 tok/s, 82.1 with MTP | Qwen4-35B | Gufo docs, "as of 2026-12-04" |

## Hardware layer: Vulkan (Halo)

### Copy
- **Experts:** llama.cpp's `count_experts` plus `mul_mat_id`. It switches away from matrix-vector at 8 tokens per expert.
- **GDN:** llama.cpp's cooperative-matrix GDN kernel, but only above 4,096 tokens on RDNA3-class GPUs; use the scan below that.
- **Hyper-connections:** llama.cpp's fused kernels. Note they only support exactly 4 streams, which matches Qwen4.
- **Sparse attention top-k:** llama.cpp's `topk_radix_select.comp`.
- **Launch overhead:** cheap replay of small launches (idea 8).

### Avoid
- **Vulkan for long prompts.** ROCm wins prefill, and by a lot at long context:
  - 867 vs 517 tok/s on Qwen4 at 27K tokens;
  - 853 vs 120 tok/s on Flash-Next at about 188K.
- **Expecting chip-specific tuning.** Vulkan in llama.cpp treats Strix Halo as a generic RDNA3 GPU.

### Use Vulkan for
- **Short-context generation.** It's about 14–19% faster than ROCm there. With MTP on, the two end up about equal.

### Reported speeds

| Engine and setup | Prompt | Generation | Model | Source |
|---|---|---|---|---|
| llama.cpp Vulkan, Q4 (UD-Q4_K_XL) | 1,390 tok/s for 2,048 tokens | 48.5 tok/s | Qwen4-35B | huppiflupp, 2026-12-04 |

**A sensible split for Halo:** ROCm/HIP for prefill and long context, and test Vulkan against ROCm for short-context generation once MTP is in.

## Hardware layer: Metal (Mac Studio, M5 Max)

### Copy
- **Experts:** MLX `gather_qmm` with sorted indices. In `gather_mm_offsets.metal`, one thread per expert binary-searches where its rows start, so all experts run in one launch with no padding.
- **GDN decode:** mlx-lm's `gated_delta.py` kernel (4 lanes per state row), or mistral.rs's `gdn.metal`.
- **GDN prefill:** MLX core's chunked `gated_delta_update_nax.h`. It uses the M5's neural accelerators but covers only some head shapes; check Qwen4's. mlx-lm itself doesn't use this kernel yet and scans token by token.
- **Sparse attention:** mlx-lm's `sparse_attention.py`. It uses Metal 4 tensor ops on M5 (macOS 26.2+) and 8×8 simdgroup matrices otherwise, and reads selected key rows without copying them.
- **Hyper-connections:** mlx-lm's load-time weight merges (`qwen4_exp/checkpoint.py`).
- **Rollback for MTP:** MLX's `state_at` (idea 3).
- **Unified memory:** raise the GPU wired-memory limit as mlx-lm does, and load weights lazily.
- **Prefill only:** int8 activations on the M5's matrix units.

### Avoid
- **mlx-lm's current Qwen4 path as a whole.** It throws away the MTP weights, and its speculative decoding refuses hybrid models.
- **mistral.rs's Metal path for Qwen4.** Hyper-connections fall back to generic ops, sparse attention does its top-k on the CPU, and the paged mode (now the default) needs CUDA.
- **Expecting NVFP4 to help on Metal.** It doesn't run natively there; use MLX 4-bit.

### Reported speeds

| Machine | Engine and setup | Prompt | Generation | Model | Source |
|---|---|---|---|---|---|
| M5 Max | llama.cpp | not given | 91.2 tok/s, 118.5 with MTP | Qwen4-35B | Unsloth docs, 2026-12-04 |
| M5 Max | llama.cpp | not given | 88 tok/s, 97 with MTP | Qwen4-35B | bluehawana, 2026-12-04/05 |
| M5 Max | MLX | 2,656–3,810 tok/s | not given | Qwen4-35B | bluehawana, 2026-12-04/05 |
| M4 Max | llama.cpp | 1,355 tok/s | 74.8 tok/s | Qwen4-35B | dev.to, 2026-12-05 |
| M5 Ultra | oMLX, 4-bit, MTP | about 2,700–2,900 tok/s | 52–143 tok/s | **Flash-Next (bigger)** | MacStories, about 2026-09-21 |

---

## Fixing the long-prompt slowdown (2,048 tokens in 11 seconds)

### The cause
Every prompt token goes through all 256 experts plus the shared one: 257 expert computations instead of 9, about 28 times more work than needed. Experts were already 33% of time while generating, so in prefill they dominate.

### The fix, in order

1. **Route on the GPU** (idea 1): pick the top 8 experts per token, count tokens per expert, take the running total, and scatter each token into its expert's slot. No CPU round trip.
2. **Run one grouped multiply** over the per-expert tiles.
   - At 2,048 tokens each expert gets about 64 rows on average, a good fit for 16×16 matrix instructions.
   - Experts that nobody picked are skipped for free.
   - Read activations by `row // 8` instead of copying them, and apply router weights at the end of the kernel.
3. **Run the shared expert as one normal dense multiply** over all tokens.
4. **Pick the kernel by tokens per expert:** a dot-product or matrix-vector kernel for 8 or fewer, the tiled matrix kernel above that.
5. **Process long prompts in chunks** (for example 512–2,048 tokens at a time) so memory stays flat. While one chunk runs, prefetch the PLE rows the next chunk needs (idea 6).
6. **Leave the other layers simple at this length:**
   - The 2,048-token test prompt doesn't need the sparse-attention path at all, since dense is the right choice below about 2,051 tokens (idea 4).
   - On Halo, the token-by-token GDN scan is still the faster choice below about 2,048 tokens (idea 7).
7. **Run prefill on ROCm/HIP, not Vulkan.** ROCm wins prefill, especially for long prompts.

### What to expect
Other engines on the same Strix Halo chip read a 2,048-token prompt at about 1,390–3,336 tok/s, which is 0.6–1.5 seconds. Fixing the expert routing alone should remove most of our 11 seconds, but we won't know the exact figure until it's measured on Halo.

---

## Open questions and warnings

- **The numbers are very new.** All Qwen4 speeds are 0–2 days old, mostly single community runs with different settings. Re-measure on our machines before deciding anything.
- **Check the GDN head size.** vLLM's RDNA3.5 GDN kernel and MLX's chunked kernel both have head-size limits. Check Qwen4's GDN head size in `config.json` first.
- **SGLang's FP8 indexer on GB10.** Its code refuses GPUs other than SM90/SM100, yet its own DGX Spark recipes use the flag. Not resolved without running it.
- **Licence risks:**
  - **Gufo** is MIT but lists the AGPL hipEngine as a reference project. Check Gufo's third-party notices before borrowing code from it.
  - **The DFlash2 draft model's licence** isn't stated.
  - **PaoAI, TensorFold, DGPP and Radiance** have unclear licences, so only their posts were read.
- **Figures we couldn't open:** X posts returned 402 and Phoronix returned 403, so these were left out of the tables: Splash "232 tok/s on M5 Max", Strata "198 vs 113 on a 3090", Strata "94.8 tok/s on Strix Halo", and an SGLang "34–50 tok/s on Spark".
- **Projects without Qwen4 support yet:**
  - TensorRT-LLM, KTransformers, LMDeploy, TGI: none.
  - ik_llama.cpp: has qwen4exp merged, but CUDA/CPU only.
  - hipEngine: its latest release (v0.8.3, October) covers only Flash-Next.
- **How the code was obtained.** This PC has no git, and installing it wasn't allowed. Each project's current code was downloaded as a GitHub source archive using Windows' built-in `curl` and `tar` (exact commits below), so commit history wasn't available. Dates for older changes come from release notes and web pages.

---

## Sources

### Code snapshots
All downloaded 2026-12-05, read-only, in `C:\Users\EllieSchmidt\research\`.

| Project | Licence | Commit | Commit date |
|---|---|---|---|
| ggml-org/llama.cpp | MIT | 489b7443e861 | 2026-12-05 |
| vllm-project/vllm | Apache-2.0 | 2503f10dbfce | 2026-12-05 |
| sgl-project/sglang | Apache-2.0 | 4d2b0aea4af1 | 2026-12-05 |
| ml-explore/mlx | MIT | 5beed19d43eb | 2026-12-05 |
| ml-explore/mlx-lm | MIT | 3c5fda5c25b7 | 2026-12-01 |
| EricLBuehler/mistral.rs | MIT | 3de766de0d27 | 2026-12-04 |
| huggingface/candle | Apache-2.0 / MIT | 27c71477232e | 2026-12-03 |
| fla-org/flash-linear-attention | MIT | de9f182aaa2c | 2026-12-05 |

Docs inside those snapshots:
- `sglang/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` (model facts and recipes)
- `sglang/docs/src/snippets/configs/Qwen/qwen4.jsx`
- `vllm/recipes/models/Qwen/Qwen4-35B-A3B.yaml`
- `mistral.rs/releases/v0.9.5/report.md` (GB10 measurements, 27–29 Oct 2026)
- llama.cpp `docs/speculative.md` and the OpenVINO dev docs

Read on the web only:
- AMD ROCm/hrx-loom-library (MIT), current code: https://github.com/ROCm/hrx-loom-library
- ROCm/hrx-loom-kernels (MIT): https://github.com/ROCm/hrx-loom-kernels
- ROCm/hrx-system (Apache-2.0): https://github.com/ROCm/hrx-system

### Official and vendor (2026)
- 2026-12-04 — vLLM blog, Qwen4-35B-A3B: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- 2026-12-04 — Hugging Face blog, Qwen4: https://huggingface.co/blog/qwen4
- 2026-12-04 — AMD blog, Qwen4 35B A3B on Ryzen AI Max (timed out; read through news reports): https://www.amd.com/en/blogs/2026/run-qwen4-35b-a3b-on-amd-ryzen-ai-max-agentic-and-pcs-radeon-gpus.html
- 2026-12-04/05 — news reports quoting AMD:
  - https://windowsforum.com/news/amd-qwen4-35b-a3b-benchmarks-191-tokens-per-second-on-ubuntu-up-to-79-on-windows.455450/
  - https://www.neoteo.com/en/qwen4-amd-gpu-benchmarks-rates-and-test-setups
  - https://blockchain.news/news/amd-qwen4-35b-a3b-local-ai
- 2026-12-03 — llama.cpp PR #33626 "model: qwen4" (merged): https://github.com/ggml-org/llama.cpp/pull/33626
- 2026-12-03 — RadixArk NVFP4 model card: https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
- 2026-12-02 to 12-04 — Lemonade releases v2026.49.0–v2026.50.5: https://github.com/lemonade-sdk/lemonade/releases
- 2026-11-18 — ROCm 10.2 release notes and blog:
  - https://rocm.docs.amd.com/en/latest/about/release-notes.html
  - https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-10.2-blog/README.html
- 2026-10-19 — mistral.rs v0.9.5 release: https://github.com/EricLBuehler/mistral.rs/releases
- 2026-10-16 — ROCm/aiter PR #4340 (gfx1151 attention), closed unmerged: https://github.com/ROCm/aiter/pull/4340
- 2026-10-05 — ROCm 10.1 blog: https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-10.1-blog/README.html
- 2026-07-15 — ROCm 7.14 / TheRock blog: https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-7.14-blog/README.html
- Undated, live 2026-12-05:
  - vLLM Qwen4 recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B
  - SGLang cookbook: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B

### Other engines and recipes
- ≥2026-12-04 — Gufo (MIT) docs: https://github.com/gufo-org/gufo/blob/main/docs/models/qwen4-35b-a3b.md
- ≥2026-12-04 — Basalt (MIT): https://github.com/jesdga95/basalt
- ≥2026-12-04 — QuattroSparks Basalt Qwen4 Spark recipe: https://github.com/QuattroSparks/Qwen4-35B-A3B-DGX-Spark
- 2026-12-04 — Unsloth Qwen4 docs: https://unsloth.ai/docs/models/qwen4
- 2026-10-23 — hipEngine (AGPL; README and docs only), README v0.8.3: https://github.com/shisa-ai/hipEngine
  - `docs/QWEN4EXP-OPTIMIZATION-LEDGER.md` (Sep–Oct 2026)
  - `docs/RDNA3-TUNING-GUIDE.md` (to 2026-09-03)
  - `docs/QWEN4EXP-STATUS.md` (2026-10-13 to 10-18)
- About early Nov 2026 — oMLX v0.8.0 release notes: https://newreleases.io/project/github/jundot/omlx/release/v0.8.0
- 2026-09-29 — Strata (MIT) docs, benchmarks: https://github.com/Niko1221/Strata
- Aug–Nov 2026 — ik_llama.cpp (MIT) README: https://github.com/ikawrakow/ik_llama.cpp
- Undated — RadixArk Qwen4 DFlash2 draft model (licence not stated): https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2

### Hardware reports
- 2026-12-05 — NVIDIA forum, Qwen4 FP8 at 77 tok/s on one DGX Spark: https://forums.developer.nvidia.com/t/qwen4-35b-a3b-fp8-at-77-tok-s-on-one-dgx-spark-nothing-below-8-bits-vllm-docker-compose/391204
- 2026-12-05 — NVIDIA forum, Qwen4 on DGX Spark with NVFP4 KV and the sm_121a workaround: https://forums.developer.nvidia.com/t/howto-qwen4-35b-a3b-on-dgx-spark-with-nvfp4-kv-cache-1m-context-and-mtp-sm121a-workaround-for-vllm/391203
- 2026-12-05 — Classmethod, DGX Spark first touch: https://dev.classmethod.jp/en/articles/dgx-spark-qwen4-35b-a3b-first-touch/
- 2026-12-05 — thc1006, RTX 3090: https://github.com/thc1006/qwen4-speculative-decoding-rtx3090
- 2026-12-05 — lulakien, 2× RTX 3090: https://github.com/lulakien/qwen4-35b-a3b-2x3090
- 2026-12-05 — dev.to, Qwen4 on M4 Max: https://dev.to/aiexplore369zoho/qwen4-35b-a3b-on-a-mac-a-35-gb-local-llm-that-keeps-24-gb-in-ram-and-runs-at-65-to-72-tokens-a-40j6
- 2026-12-04/05 — bluehawana, M5 Max evaluation: https://github.com/bluehawana/qwen4-35b-a3b-m5max-eval
- 2026-12-04 — prestonlogan, single DGX Spark recipe: https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark
- 2026-12-04 — huppiflupp, Strix Halo speeds: https://github.com/huppiflupp/strix-halo-llm-speeds
- 2026-12-04 — akitaonrails, Qwen 4 35B benchmark: https://akitaonrails.com/en/2026/12/04/llm-open-source-benchmark-qwen-4-35b-the-new-champion/
- 2026-12-03/04 — tonyd2wild, DGX Spark and RTX 3090 recipes:
  - https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
  - https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090
- 2026-10-26 — besthub.dev, M5 Max and Flash-Next (collected community figures, not measured by the author): https://www.besthub.dev/articles/m5-max-128gb-running-125b-qwen3-8-flash-next-at-60-tok-s-with-mlx-mtp-a0c3b05937cb
- About 2026-09-21 — MacStories, M5 Ultra Mac Studio review: https://www.macstories.net/stories/m5-ultra-mac-studio-review-the-dream-mac-for-local-ai-agents/
- 2026-09-03 — NVIDIA forum, Flash-Next NVFP4 + vLLM PLE mmap on one Spark: https://forums.developer.nvidia.com/t/single-dgx-spark-success-qwen3-8-flash-next-nvfp4-with-vllm-54129-ple-mmap-mtp2-and-tool-calling/382173
- 2026-08-24 (updated 09-16) — howquant.dev, llama.cpp on Strix Halo, ROCm vs Vulkan: https://howquant.dev/guides/llama-cpp-strix-halo/
- 2026-08-03 — soothill.io, ROCm on Strix Halo setup: https://www.soothill.io/blog/2026/08/03/rocm-on-strix-halo-without-folklore/

### Background only (older than five months, not used for conclusions)
- DFlash paper, February 2026: https://arxiv.org/abs/2602.06036
- oMLX benchmark, Qwen3.5-35B-A3B 4-bit on M5 Max, 2026-04-13: https://omlx.ai/benchmarks/wvlr0udn

The detailed notes behind this report, with file and line references, are in `C:\Users\EllieSchmidt\research\notes\`. There's one file per project group, plus `BRIEF.md`.
