# Halo layers, night 1: Vulkan and ROCm backends

Branch `halo-layers` (14 commits on top of `rust-core`, pushed to GitHub,
not merged). Everything below was measured on Halo (Radeon 8060S, gfx1151,
128 GB shared memory) with the Qwen4-35B-A3B FP8 checkpoint. ComfyUI stayed
stopped; nothing was installed and no sudo was needed.

## In one paragraph

Both AMD backends work and pass the shared reference suite under the
strict rule (no different choice where the reference had a clear one). With
the default exact weights they write about **36 tokens a second** with
MTP on (28-30 with it off) and read a 2,048-token prompt in **2.8 seconds**
(ROCm) or **3.1 seconds** (Vulkan). llama.cpp does 51 / 59 tokens a second
and reads 2,048 tokens in 1.4 seconds, but with a lossy 4.8-bit model. Our
own 4-bit option (`--weights q4`) writes at **60 tokens a second on
Vulkan and 66 on ROCm with MTP**, faster than llama.cpp, but it is lossy
too and fails the strict suite. So it is an opt-in, not the default.
Prompt reading is where we are still about 2x behind.

## What works

- **Vulkan backend.** Every op, its own GPU kernels (GLSL), opened at run
  time, so the server still starts on machines without Vulkan.
- **ROCm backend.** Every op, HIP kernels plus rocBLAS, opened at run time.
  ROCm is the default when both are built (`--backend auto`); `--backend
  vulkan` picks Vulkan. The choice is a setting, as asked.
- **MTP drafting with the model's own head** (`--mtp N`, default 1, 0 =
  off). Greedy text with MTP is word for word the same as without, on both
  backends, every time it was measured. With sampling it keeps the exact
  distribution (speculative sampling, with a statistical test).
- **Weight formats** (`--weights`): `bf16` (default, exact), `fp8`, `q8`
  (8-bit), `q4` (4-bit, including the experts; 23.5 GB instead of 39 GB).
- **Speed work done:** fast decoding kernels (matrix-vector products at the
  memory's limit, ~230 GB/s), expert routing on the GPU, grouped experts for
  prompts (both backends), a tiled matrix kernel for prompts, fused small
  jobs (hyper-connection chains), MTP, 8-bit and 4-bit weights.
- **Reviews:** the security and auditor agents reviewed the whole branch.
  Neither found anything a client of the HTTP API could exploit. I fixed
  everything they confirmed:
  - a debug-only memory bug in Vulkan profiling;
  - a possible deadlock in the ROCm memory pool;
  - missing input checks on ROCm;
  - caches doubling at the end of the context with MTP;
  - dead code and stale comments.

  The remaining suggestions are listed in HANDOFF.md.

## Tests

- **Shared reference suite** (7 prompts, 308 checked steps), default
  weights: **PASS on both**, run again after every speed step and after the
  review fixes. Ties (steps where the reference itself was within 2.5
  logits) are 0-5 per prompt.
- **Op-by-op conformance against the CPU backend:**
  - ROCm: all ok.
  - Vulkan: all ok except three mixture-of-experts lines (53 / 2 / 25
    values more than one rounding step off). The cause is the order of
    additions, amplified by the test's large random values, not a bug.
    The GPU picks exactly the same experts as the CPU. This is explained
    in the Vulkan README, and the model suite (the real check) passes.
  - New tonight: 8-bit and 4-bit linears, 4-bit experts, fused
    elementwise chains, 2-, 8- and 130-row linears, and prompt-sized
    attention. All ok on both.
- **Unit and security tests:** all pass (no model needed).
- **The lossy formats under the same strict suite** (for information):

  | format | clear-step mismatches (of 308) | suite |
  |---|---|---|
  | fp8 | 1 | fail |
  | q8 | 1 | fail |
  | q4 | 7 | fail |

  So `fp8` and `q8` are nearly exact; `q4` drifts more (the text changes
  within the first few dozen words on 4 of 7 prompts).

## Speed against llama.cpp

128 tokens written, middle of 2 runs. "Writing" is tokens a second. llama.cpp
(Vulkan, UD-Q4_K_M, ~4.8 bits): 51 writing, 59 with MTP, 1.4 seconds to read
2,048 tokens.

| | ROCm exact | Vulkan exact | ROCm 4-bit | Vulkan 4-bit |
|---|---|---|---|---|
| writing after a short prompt, MTP off | 28.0 | 29.6 | 56.9 | 60.1 |
| writing after a short prompt, MTP 1 draft | **36.0** | 35.6 | **66.0** | 61.6 |
| writing after a short prompt, 2 drafts | 33.6 | 34.8 | 56.3 | 58.9 |
| writing after a short prompt, 3 drafts | 28.8 | 29.8 | 45.1 | 48.0 |
| writing after a 2,048-token prompt, MTP off | 25.4 | 27.6 | 47.2 | 53.3 |
| writing after a 2,048-token prompt, MTP 1 draft | 34.0 | 31.8 | 51.1 | 56.0 |
| time to first token (short prompt) | 0.5 s | 0.5 s | 0.55 s | 0.56 s |
| reading 2,048 tokens | **2.8 s** | 3.1 s | 3.4 s | 3.0 s |
| reading 8,192 tokens | 12.9 s | 15.6 s | 15.7 s | 14.6 s |
| GPU memory after loading | 39 GB | 39 GB | 23.4 GB | 23.6 GB |
| GPU memory after the 8,192-token prompt | 40 GB | 41 GB | 24 GB | 25 GB |
| loading the model | 8 s | 8 s | 36 s | 34 s |

Notes:
- One MTP draft is the best setting everywhere (+20-30% with exact
  weights). Two and three drafts are kept less often (about 60% and 40%)
  and cost more than they win. Hence the default of 1.
- 8-bit dense weights (`q8`, experts stay FP8): Vulkan 37 tokens a second
  (40.6 with MTP), ROCm 32.6 (40.7 with MTP).
- Loading 4-bit takes about half a minute longer, because the experts are
  converted on the CPU at load.

## Where the time goes (exact weights, after a 2,048-token prompt)

The breakdown waits for the GPU after each part, so the parts add up to
about 44 ms per token while the real time is about 34-37 ms.

| part | Vulkan | ROCm |
|---|---|---|
| Gated DeltaNet (30 layers) | 10.8 ms | 10.7 ms |
| hyper-connection mixing | 11.0 ms | 10.2 ms |
| experts (8 per token, incl. routing) | 7.4 ms | 6.9 ms |
| attention (10 layers) | 4.9 ms | 7.2 ms |
| output layer | 4.5 ms | 4.4 ms |
| shared expert + router | 4.6 ms | 4.0 ms |

Writing with exact weights is mostly limited by memory: about 6.4 GB is
read per token, and Halo delivers about 230 GB a second, which alone is
about 28 ms. The rest is about 1,600 small GPU jobs per token. This is
why 4-bit is twice as fast.

Reading 2,048 tokens (exact weights):

| part | Vulkan | ROCm |
|---|---|---|
| experts | 0.85 s | 1.4 s |
| attention | 0.87 s | 0.57 s |
| Gated DeltaNet | 0.75 s | 0.48 s |
| hyper-connection mixing | 0.42 s | 0.25 s |

## What is left

1. **Prompt reading** is 2x slower than llama.cpp. The biggest pieces:
   - Attention for prompts is a simple kernel. A tiled
     ("flash-attention" style) one would help.
   - The DeltaNet reads the prompt one token at a time. The chunked
     algorithm would help.
   - Our matrix kernels don't use the GPU's matrix cores (WMMA) yet.
2. **Writing with exact weights:** fewer small GPU jobs (more fusion, or
   recording a whole token's work once and replaying it).
3. **A better 4-bit format** (zero points or K-quant style groups) to bring
   the 7 mismatches down; save the converted 4-bit file so loading doesn't
   take an extra half minute.
4. **A rollback test for MTP:** today it is checked end to end only
   (identical text).
5. The rest of the reviewers' smaller suggestions are listed in HANDOFF.md.

## Next ideas

- Default to 4-bit for users who prefer speed, as a clearly named profile
  ("fast" = q4 + MTP 1: 60-66 tokens a second, 24 GB), keeping exact bf16 as
  the default.
- Run more than one request at a time (batching): Halo's memory speed is
  the limit for one stream, and batching shares each weight read.
- Try MTP on Sparky's CUDA backend: it is in the shared core, so it should
  work there as is (it needs a check that greedy text stays identical).

## Where things are

- Code: branch `halo-layers`. The backends are in
  `rust/crates/squatchserve-vulkan` and `rust/crates/squatchserve-rocm`.
  Their READMEs describe the kernels.
- `rust/HANDOFF.md`: how to build, test and measure on Halo, the table
  above, and the open items.
- The logs for every number here are in `reports/`: `halo-final-*.log` for
  the speed table, `halo-*-suite-*.log` for the suites.
