# Qwen4-35B-A3B in llama.cpp on Halo: ROCm vs Vulkan

5 December 2026, on Halo (Fedora 44, Strix Halo gfx1151 / Radeon 8060S, 123 GiB unified memory). This is a measurement only. No SquatchServe code or any of our repos was changed.

## Summary

- **Vulkan wins every test.** It is about 6–12% faster at reading prompts and about 18% faster at writing.
- **There is no switch-over point in the range we care about.** Vulkan's lead at reading actually grows with prompt length: +6% at 512 tokens, +12% at 8,192. A sweep of very small batches (1–256 tokens) found ROCm ahead at only two sizes, 16 and 64 tokens. Those sizes almost never come up in practice.
- **Writing speed:**
  - Without MTP: **50.9 tokens/sec on Vulkan** and 42.9 on ROCm, i.e. 256 tokens in 5.0 s vs 6.0 s.
  - With MTP: 55.7–58.8 tokens/sec on Vulkan and 47.3–51.1 on ROCm.
- **MTP (the model's own draft heads) works on both backends.** It adds 11–23% to writing speed. About a third to a half of the drafted tokens are accepted.
- **Reading a 2,048-token prompt takes 1.4 s on Vulkan and 1.5 s on ROCm.** For comparison, our engine takes 11 s.
- **Time to first token on a short prompt is about 0.15 s** on both backends.
- **Memory use is about 34 GiB at peak** on either backend: about 22 GiB on the GPU, plus 11–12 GiB of ordinary RAM for the n-gram table. MTP adds about 3 GiB.
- **Answers are sensible on both backends.** Both give a correct two-sentence answer about Paris and the Seine.
- **Compared with our engine:** llama.cpp writes 7–8× faster than our HIP-kernel path (6.3 tokens/sec) and reads prompts about 7.5× faster. Part of that gap is not the engine at all: llama.cpp is running a 4-bit model and ours runs bf16. See "How it compares to our numbers".

## Results

Each number is the middle of three runs. Speeds are in tokens per second, and times are the seconds the test took.

| Test | ROCm | Vulkan | Vulkan vs ROCm |
|---|---|---|---|
| Read 512-token prompt | 1,346 tok/s (0.38 s) | 1,426 tok/s (0.36 s) | +6% |
| Read 2,048-token prompt | 1,335 tok/s (1.53 s) | 1,425 tok/s (1.44 s) | +7% |
| Read 8,192-token prompt | 1,213 tok/s (6.76 s) | 1,364 tok/s (6.01 s) | +12% |
| Write 256 tokens, short prompt | 42.9 tok/s (5.97 s) | 50.9 tok/s (5.03 s) | +19% |
| Write 256 tokens, after a 2,048-token prompt | 42.3 tok/s (6.05 s) | 49.8 tok/s (5.14 s) | +18% |
| Time to first token, short prompt (14 tokens) | 0.15 s | 0.15 s | same |
| Time to first token, short prompt, with MTP | 0.19 s | 0.20 s | same |
| Write 256 tokens, short prompt, **no MTP** (server) | 41.9 tok/s (6.09 s) | 50.4 tok/s (5.06 s) | +20% |
| Write 256 tokens, short prompt, **with MTP** (server) | 47.3 tok/s (5.40 s) | 55.7 tok/s (4.58 s) | +18% |
| Write 256 tokens after 2,048, **no MTP** (server) | 41.4 tok/s (6.17 s) | 49.3 tok/s (5.18 s) | +19% |
| Write 256 tokens after 2,048, **with MTP** (server) | 51.1 tok/s (4.99 s) | 58.8 tok/s (4.34 s) | +15% |
| MTP draft acceptance (range over 6 runs) | 31–41% | 35–48% | |
| Peak memory, llama-bench (GPU + RAM) | 22.2 + 11.7 = 33.9 GiB | 22.3 + 11.0 = 33.3 GiB | |
| Peak memory, server, 16k context, no MTP | 22.1 + 12.2 = 34.3 GiB | 22.3 + 11.8 = 34.1 GiB | |
| Peak memory, server, 16k context, with MTP | 24.4 + 13.2 = 37.6 GiB | 25.0 + 12.0 = 37.0 GiB | |

How to read the table:

- **The first five rows come from llama-bench**, the cleanest measurement. The spread between its three runs was under 1%.
- **The server rows come from llama-server**, which was used because llama-bench can't do MTP. The server has a little overhead, so its no-MTP writing speed is about 1–2% below llama-bench's. The with/without MTP comparison is fair because both halves ran through the same server.
- **MTP runs varied more** (up to about ±10%), because the speed-up depends on how many drafted tokens happen to be accepted.
- **"GPU" memory** is VRAM plus GTT as reported by the amdgpu driver, measured above an idle baseline of 0.2 GiB. **"RAM"** is the process's peak resident memory.
- **Why RAM is so large:** by default llama.cpp keeps the model's 11 GiB n-gram table (`per_layer_token_embd`, stored in IQ4_NL) on the CPU side, on both backends. The log says IQ4_NL "cannot be used with preferred buffer type … using CPU instead". The other 21.7 GiB of weights sit on the GPU.

### Small-batch sweep (where a switch-over could hide)

These are reading speeds in tokens per second, each an average of three runs. MTP checks its drafts in batches of about 2–4 tokens, so the small sizes matter for writing too.

| Batch (tokens) | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| ROCm | 39.2 | 72.7 | 123.1 | 173.8 | **281.8** | 385.4 | **727.3** | 929.5 | 1,234.7 |
| Vulkan | **50.3** | **85.3** | **146.2** | **221.2** | 243.5 | **391.0** | 684.2 | **949.9** | **1,247.6** |

ROCm is ahead only at 16 and 64 tokens, which looks like a kernel-choice effect at those exact sizes, not a real crossover. From 128 tokens upward the two backends are within a few percent until Vulkan pulls ahead again on long prompts.

## Which backend wins

- **Writing: Vulkan, clearly.** It is about 18–20% faster with or without MTP. Writing one token at a time is limited by how fast weights can be read from memory, and Vulkan's kernels (through Mesa's RADV driver) do that better on this chip than llama.cpp's HIP kernels.
- **Reading prompts: Vulkan, by a smaller margin.** It is 6–7% faster up to 2,048 tokens and 12% faster at 8,192 tokens.
- **Switch-over point: none found.** We tested 1 to 8,192 tokens, and ROCm never wins over a stretch of sizes. If llama.cpp were our only option on Halo, it should run on Vulkan.

## How it compares to our numbers

| | Our engine | llama.cpp ROCm | llama.cpp Vulkan |
|---|---|---|---|
| Writing, batched Python path | 4.8 tok/s | 42.9 tok/s (8.9×) | 50.9 tok/s (10.5×) |
| Writing, our HIP kernel | 6.3 tok/s | 42.9 tok/s (6.8×) | 50.9 tok/s (8.1×) |
| Writing, with MTP | (none) | 47–51 tok/s | 56–59 tok/s |
| Reading a 2,048-token prompt | 11 s | 1.53 s (7.2× faster) | 1.44 s (7.6× faster) |
| Reading an 8,192-token prompt (from the 5 Dec baseline report) | 50 s | 6.76 s | 6.01 s |

**This is not an apples-to-apples comparison.** Keep two things in mind before using these as targets for the Rust engine:

1. **Weight format.**
   - **The size difference:** our engine runs the model in bf16 (16 bits per weight), while this test used Unsloth's 4-bit `UD-Q4_K_M` (about 4.8 bits per weight on average).
   - **Why it matters for writing:** writing speed on this chip is mostly limited by how many bytes of weights are read per token. llama.cpp therefore reads roughly a third of the data we do for each token, and part of its 7–8× lead comes from the file format, not from better code.
   - **What a fair target would be:** a bf16-vs-bf16 or 4-bit-vs-4-bit comparison. Either llama.cpp on a BF16 GGUF (Unsloth publishes one, about 70 GB), or our engine on 4-bit weights. Neither was measured here.
2. **Answer quality.** 4-bit weights do change the answers slightly. Our bf16 path is the reference output; this one isn't.

Even allowing for the format, reading prompts shows the clearest engineering gap. Prompt reading at long lengths is compute-bound, not memory-bound, so 4-bit weights don't explain a 7× difference there. llama.cpp reads 2,048 tokens in 1.4 s, while we take 11 s, or 5 s before the batched-experts change.

## Sanity check

The same question went to both backends: "What is the capital of France, and which river runs through it? Answer in two sentences." It used greedy decoding, the model's own chat template, and thinking left at its default (on).

- **ROCm:** "The capital of France is Paris. The Seine River runs through the city, flowing from the southeast toward the northwest and passing landmarks such as Notre-Dame Cathedral and the Eiffel Tower area before continuing to the English Channel."
- **Vulkan:** "The capital of France is Paris. The Seine River runs through it, dividing the city into its famous left and right banks."

Both are correct. Both had the same short thought first: "The user asks a simple factual question and wants a two-sentence answer." The wording splits after "runs through". That is expected: the two backends add numbers up in slightly different orders, and greedy decoding follows a different path once one token flips. The same effect is in the 5 December report. Turning MTP on did not change either backend's answer.

## Setup and exact commands

**Versions:**

- llama.cpp `master` at commit `fac2b1567e5ad734819fb2d30287d7e64721255d` (build b13016, 5 Dec 2026). Qwen4 support arrived in `74e7f4465` "model: qwen4 (#33626)" on 3 Dec. The architecture is called `qwen4exp`.
- Fedora's own ROCm: HIP 7.1.52802 and ROCm clang 20, under `/usr`.
- Mesa RADV 26.2.5 (`mesa-vulkan-drivers-26.2.5-1.fc44`).
- For the Vulkan build, you installed `vulkan-headers`, `vulkan-loader-devel`, `glslc` and `spirv-headers-devel`. Nothing else was installed.

**Model** (`unsloth/Qwen4-35B-A3B-GGUF`, Apache-2.0), in `~/models/Qwen4-35B-A3B-GGUF/`. All three SHA-256 checksums match Hugging Face:

| File | Size | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23.7 GB | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` (the n-gram table, IQ4_NL) | 11.5 GB | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` (MTP draft heads) | 2.0 GB | `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89` |

The separate `engram/` table files in the repo weren't needed, because Q4_K_M ships its table as its second file.

**Builds** (inside `~/bench/llama.cpp`):

```bash
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build-rocm -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake -S . -B build-vulkan -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-rocm -j 32 && cmake --build build-vulkan -j 32
```

**Settings, identical on both backends:**

- All layers on the GPU (`-ngl 99`) and flash attention on (`-fa on`).
- Batch sizes `-b 2048 -ub 512` and 16 CPU threads (`-t 16`).
- No tensor overrides, so the n-gram table stays wherever llama.cpp puts it by default (system RAM).
- ComfyUI was stopped for the whole run.

**llama-bench.** The script is `~/bench/scripts/run_llamabench.sh <rocm|vulkan> <run>`. It was run three times per backend, alternating ROCm and Vulkan:

```bash
M=~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
COMMON="-m $M -ngl 99 -fa on -b 2048 -ub 512 -t 16 -r 1 -o json"
build-$BE/bin/llama-bench $COMMON -p 512,2048,8192 -n 0       # reading
build-$BE/bin/llama-bench $COMMON -p 0 -n 256 -d 0,2048       # writing, empty and 2,048-token context
build-$BE/bin/llama-bench -m $M -ngl 99 -fa on -b 2048 -ub 512 -t 16 -r 3 -o json \
  -p 1,2,4,8,16,32,64,128,256 -n 0                            # small-batch sweep
```

**Server tests: time to first token, MTP on and off, and the sanity check.**

- **Script:** `~/bench/scripts/run_server.sh <rocm|vulkan> <nomtp|mtp>`. It starts the server, runs `~/bench/scripts/server_tests.py`, then stops the server.
- **Server command:**

  ```bash
  build-$BE/bin/llama-server -m $M -ngl 99 -fa on -c 16384 -b 2048 -ub 512 -t 16 -np 1 \
    --host 127.0.0.1 --port 8099 \
    [--spec-type draft-mtp --spec-draft-model ~/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-ngl 99]
  ```

  The bracketed part is added only for the MTP runs, which used llama.cpp's default draft settings.
- **Writing tests:** greedy decoding (`temperature 0`, `top_k 1`), `ignore_eos` so every run writes exactly 256 tokens, and no prompt caching. Each test was run three times after one warm-up request, and the table reports the middle run.
  - **The short prompt** is "Write a long, detailed essay about the history of suspension bridges."
  - **The 2,048-token prompt** is the first 2,048 tokens of `~/bench/scripts/long_text.txt`, which is llama.cpp's `docs/build.md`, `docs/speculative.md` and `README.md` joined together.
- **Time to first token** is measured from sending the request to receiving the first streamed token. The first of the three timings was consistently about 0.04 s faster than the other two on every configuration. I don't know why, and the table reports the middle one.

**Memory.** `~/bench/scripts/memwatch.sh` samples the amdgpu VRAM+GTT counters (`/sys/class/drm/card0/device/mem_info_*_used`) every 0.2 s while a test runs. It also records the process's peak resident memory (`VmHWM`).

**Raw results** are in `~/bench/results/{rocm,vulkan}/`: llama-bench JSON, server JSON and logs, and the `.mem` files. `~/bench/results/server-firstpass/` holds an earlier server pass, discarded because a script bug stopped its memory readings. Its speeds matched the final pass to within a few percent.

## Not covered / possible follow-ups

- **A same-format comparison** (bf16 GGUF in llama.cpp, or 4-bit weights in our engine) would give a fair target. See "How it compares to our numbers".
- **MTP was only run with llama.cpp's default draft length.** Acceptance was 31–48%, so a shorter draft might do better. Not tuned.
- **Very long contexts** (above 8,192 tokens) weren't tested.
