# Qwen4 on Halo: fixes and baseline attempt

4 December 2026, on Halo (Fedora 44, Strix Halo gfx1151, 123 GiB unified memory).

*Newest first: the 5 December batched-experts section, then the 5 December baseline, then the 4 December write-up.*

## 5 December 2026 (later): batched experts (branch `experts-batched`)

### Summary

- **Speed while writing:**
  - Baseline (plain loop): **4.21 tokens/sec**.
  - Step 1, batched experts in plain PyTorch: **4.84 tokens/sec (+15%)**. This is now the default.
  - Step 2, our own HIP kernel: **6.33 tokens/sec (+50% over baseline, +31% over Step 1)**. It is switched **off** by default.
  - For comparison: Sparky about 35, Mac Studio about 73.
- **Do the answers still match?**
  - **Step 1: yes, exactly.** On 5 fixed prompts the text is word-for-word identical to the plain loop, and the logits for the first 20 tokens are bit-identical (largest difference 0.0). The benchmark answers also match last night's baseline word for word.
  - **Step 2: no.** On 2 of 5 prompts the text starts to differ at about the 24th token, and the largest logit difference is 4.6. The kernel is not wrong: it is as close to the exact (float64) answer as the plain loop. It just adds numbers up in a different order, and this model at bf16 is very sensitive to that. A control proves it: merely reversing the order in which Step 1 adds the 8 experts made 4 of 5 prompts drift too. Because the brief says the answers must match word for word, the kernel stays in the branch, switched off (`SQUATCHSERVE_QWEN4_EXPERTS=hip` turns it on).
- **New biggest time-eater:**
  - The experts are still the largest single part, but they dropped from **53% to 33%** of the time per token.
  - Attention as a whole is now bigger, at **39%** (linear 25%, full 14%).
  - The hyper-connections are next at **22%**.
- **One regression:** reading a prompt is faster up to about 500 tokens, but slower for long prompts (2,048 tokens: 5 s → 11 s; 8,192 tokens: 20 s → 50 s). This is the price of never reading expert choices back to the CPU in plain PyTorch. Options are under "Open questions".
- **Reviews:** both agents reviewed every change. They found one serious bug in the first version of the kernel, now fixed and tested. Tests: **238 passed**.
- **Git:**
  - Committed to `experts-batched` (`a2be7a8`) and not pushed.
  - At your request, `security-fixes` was pushed to GitHub (`d41080293a9865d8d8eaec1cf09fb2648cc15b4e`, confirmed with `git ls-remote`), and origin now uses SSH.
- **Housekeeping:**
  - Nothing new was installed (the package list is unchanged), and torch and the ROCm packages are untouched. hipcc 7.1.1 and the HIP headers were already on Halo.
  - The model is unloaded, SquatchServe is running on 127.0.0.1:8111 with its default settings (PID 61850; `/`, `/api/tags` and `/api/ps` return 200), and ComfyUI is stopped.
  - Nothing asked for a password.

### What was built

- **`qwen4_experts.py` (Step 1).** A replacement for transformers' plain expert loop, swapped into Qwen4's 40 expert layers when the model loads. Nothing in site-packages was edited.
  - **Writing (up to 8 tokens):** for each token, gather the 8 chosen experts' weights and run the two expert projections as two batched matrix multiplies.
  - **Reading a prompt (more than 8 tokens):** run every token through every expert, 256 tokens at a time, then keep only each token's 8 chosen results.
  - **No read-backs:** expert choices never leave the GPU. There is no `.item()`, `.tolist()`, `.cpu()`, `.nonzero()`, and no Python loop over chosen experts. The only loop is over the 8 fixed "slots". This is proven on the GPU by torch's own sync detector (`set_sync_debug_mode("error")`), which the old loop trips and the new path doesn't.
  - **Same arithmetic order:** each token's experts are added in ascending order, one at a time in bf16, exactly as the old loop's `index_add_` does. That is why the answers come out bit-identical.
  - **When it applies:** it is only used where the worker has already fallen back to the plain loop (GPUs without grouped matmul, such as Halo). Other GPUs keep transformers' own path.
- **`csrc/qwen4_moe_decode.hip` + `qwen4_experts_hip.py` (Step 2).** A fused HIP kernel for writing (one token), tuned for gfx1151's 32-wide waves. It uses two GPU launches per layer:
  1. **Pick and project:** each block repeats the router's softmax and top-8 (only 256 numbers), then each 32-lane warp computes one gate/up row of a chosen expert, reading the weights in place with no copying.
  2. **Down and sum:** each warp computes one output value, adding the 8 experts in ascending order with the same bf16 rounding steps as the loop.

  More about Step 2:
  - **Build:** it's built as a torch extension with the hipcc already installed, into `build/` (git-ignored), on first use (about half a minute).
  - **A Fedora snag:** torch passes `-isystem /usr/include` for ROCm-under-`/usr`, which breaks the C++ library's `<math.h>`. The fix is a build-local `ROCM_HOME` folder holding only a link to `/usr/bin/hipcc`, with no system change.
  - **What still runs in torch:** prompts still go through Step 1's batched path. The router's own matrix multiply and the shared expert stay ordinary torch operations.
- **Switch:** `SQUATCHSERVE_QWEN4_EXPERTS` = `batched` (default) | `eager` (the old loop) | `hip`.
  - A bad value fails before the 2-minute load, not after it.
  - If the kernel can't build, `hip` falls back to `batched`.
- **Where ideas came from:** gathering only the chosen experts per token (instead of looping over experts), and one warp per output row reading weights in place, are the same idea as llama.cpp's MoE matrix-vector path (MIT licence). I didn't open or copy llama.cpp's code; I worked from the general technique, which I knew of. I didn't consult hipEngine's docs.

### Correctness

**Method:**
- `reports/qwen4-experts/check_correctness.py` loads Qwen4 once and runs 5 fixed prompts through each implementation with greedy decoding and thinking off. The prompts are a sum, a Fibonacci function, a thunderstorm, TCP vs UDP, and a French translation.
- It generates up to 100 tokens per prompt and compares the logits of the first 20 tokens and the full text.
- Call counters prove each implementation really ran: 15,240 plain-loop calls, 15,240 batched calls, and 15,480 kernel calls plus 200 batched calls (for the prompts).

| Against the plain loop | Text identical | Largest logit difference (first 20 tokens) |
|---|---|---|
| **Step 1, batched** | **5 of 5** | **0.0** (bit-identical) |
| Step 2, HIP kernel | 3 of 5 (prompts 3 and 4 drift at tokens 23 and 25) | 4.61 |
| Control: Step 1 with the 8 experts added in reverse order | 1 of 5 (one drifts at the very first token) | 6.56 |

**Supporting checks:**
- **Unit tests at Qwen4's real sizes** (2048 hidden, 512 per expert, 256 experts, top 8), 100 random tokens:
  - **Step 1:** 100 of 100 outputs are bit-identical to the loop.
  - **Kernel:** 18 of 100 are bit-identical. Measured against an exact float64 computation, though, its average error (0.20351) matches the loop's (0.20348).
- **Why the kernel differs:** it sums each 2,048-number dot product in its own order rather than rocBLAS's, so bf16 rounding sometimes lands one step differently. Matching rocBLAS bit for bit would mean copying its internal summation order, which isn't practical.
- **Repeatability check:** my control script had a mistake. Its second kernel run read the prompts with the reversed summing still switched on. That run's kernel numbers are excluded; I found and fixed this before drawing conclusions.

### Speed (same prompts, method and script as the baseline)

| | Baseline (plain loop) | Step 1: batched (default) | Step 2: HIP kernel (off) |
|---|---|---|---|
| Tokens/sec while writing: maths / code / prose | 4.22 / 4.21 / 4.19 | **4.83 / 4.85 / 4.84** | **6.33 / 6.35 / 6.33** |
| Time to first token: maths / code / prose | 1.9 / 2.3 / 1.7 s | 1.1 / 1.3 / 1.0 s | 1.0 / 1.2 / 1.0 s |
| Total time per 300-token answer | 1 min 13 s | 1 min 3 s | 0 min 48 s |
| Memory used (avg) | 89.6–90.0 GiB | 89.2–89.3 GiB | 89.2–89.3 GiB |
| GPU busy (avg) | 91–92% | 98–99% | 98% |
| Temperature (avg / max) | 37–42 / 43 °C | 42–45 / 48 °C | 44–47 / 49 °C |
| Power (avg / max) | 50–51 / 53 W | 58–73 / 75 W | 56–68 / 72 W |
| Same text as baseline? | — | yes, all 3 | no (rounding order) |

**Reading long prompts (one pass, no writing), plain loop vs Step 1:**

| Prompt length | 128 tokens | 512 | 2,048 | 8,192 |
|---|---|---|---|---|
| Plain loop | 0 min 1.9 s | 0 min 2.5 s | 0 min 5.0 s | 0 min 20 s |
| Batched | 0 min 0.9 s | 0 min 2.6 s | 0 min 11 s | 0 min 50 s |

The plain loop's read-back cost is fixed for each layer, however long the prompt is. The batched path runs every token through all 256 experts, 32 times the necessary work, so its cost grows with the prompt and it loses beyond about 500 tokens. The auditor predicted this before I measured it.

### Where the time goes now (torch profiler, Step 1)

Measured the same way as the baseline (8 tokens, the profiler roughly doubles everything, so compare shares):

| Part | Baseline | Step 1 |
|---|---|---|
| Expert (MoE) layers | 53% | **33%** |
| Attention, linear | 18% | 25% |
| Hyper-connections | 16% | 22% |
| Attention, full | 11% | 14% |
| N-gram table (PLE) | 0.6% | 3% |
| lm_head | 2% | 2.5% |
| Other | 1% | 1% |

- **The experts' GPU time halved** (1,963 → 897 ms in the profiled run).
- **The read-backs are gone:** the 30,000 GPU→CPU read-backs (`_local_scalar_dense`) and 7,900 `nonzero` calls don't appear at all.
- **Other parts' shares rose** only because the total got smaller; their own times barely changed.
- **Overall gain:** smaller than the experts' 53% share suggested, because the gather path copies about 50 MB of expert weights per layer per token before multiplying. The HIP kernel avoids that copy, which is most of its extra 31%.
- **Without the profiler:** about 209 ms per token, down from 237.

### Security and auditor findings

**Step 1** (`qwen4_experts.py`):
- **Security: pass.** It took the suggestion to only ever swap transformers' own classes, never a model's remote-code lookalike.
- **Auditor: numbers correct.** I added every guard it asked for:
  - Refuse non-contiguous weights (otherwise each prompt would silently copy 1 GiB per layer).
  - Never replace or remove accelerate's offload hooks; only undo our own swaps.
  - Refuse expert-parallel, transposed or FP8 layouts.
  - Match the loop's type promotion.
  - Treat an empty switch as the default, and check the switch before loading.
  - Add the GPU sync-detector tests.
- **Its long-prompt warning** was measured: see the prompt-length table above.

**Step 2** (the kernel):
- **Both agents independently found one critical bug in the first version.** A NaN or infinity in the router's numbers made top-k pick no valid expert. The kernel then read gigabytes past the weights, and the GPU fault would have killed the worker. The plain loop would have produced garbage text, not a crash.
  - **Fixed:** NaN ranks highest, as in `torch.topk`; the search starts from a valid index; chosen experts are tracked separately; every expert index is clamped before use.
  - **Tests:** NaN, +Inf and −Inf inputs, plus all-NaN router logits, all run on the GPU without a fault, and the GPU keeps working afterwards.
- **Also fixed:**
  - Check 16-byte alignment of the weights, and add a device guard.
  - Clear a stale build lock left by a killed build (otherwise every later load would hang).
  - Check the build folders symlink-safely; create them at 0755 regardless of Fedora's 002 umask; tolerate races.
  - Fall back at install time on a wrong dtype or layout.
  - Reject zero sizes.
  - Log clearly when hip mode can't apply.
- **Re-reviews:** both agents confirmed the out-of-bounds hole is closed.

### Open questions for you

1. **Long prompts.** The batched path reads prompts over about 500 tokens up to 2.5× slower than the old loop. Options:
   - **(a)** Above about 500 tokens, use the old loop. Its read-backs cost the same however long the prompt is. One line, but it breaks "no read-backs" for long prompts.
   - **(b)** Write a grouped-matmul HIP kernel for prompts. That's the proper fix and suits the next engine step.
   - **(c)** Accept it.

   I kept your rule (no read-backs anywhere) rather than choose (a) myself.
2. **The kernel's +31%.** It's real and its accuracy is equal, but the text isn't word-for-word identical. If "as accurate, different rounding" is acceptable, turning it on is just `SQUATCHSERVE_QWEN4_EXPERTS=hip`. Otherwise it stays off.
3. **Next big parts:** attention (39% together) and the hyper-connections (22%). Linear attention still runs transformers' slow reference code, because its fast libraries aren't installed.

Files: `reports/qwen4-experts/` holds the correctness, benchmark and profiler results and their scripts, and `reports/qwen4-baseline/decisions.md` has the running decision log.

---


## 5 December 2026: Qwen4 loaded, baseline measured

### Summary

- **It loaded and works.** It took about 2 minutes to load, the same way as before: weights converted as they load, Qwen's standard tokenizer from `tokenizer-compat/`, no triton, no Hub kernels. Asked "What is the capital of France?" with thinking off, it answered "The capital of France is Paris."
- **One extra fix was needed first.** The first load went fine, but every answer failed with `grouped gemm is not supported on ROCM`: by default transformers runs the expert layers with a torch function this ROCm build doesn't have. The worker now detects that and uses transformers' own plain expert loop instead (`eager`). That's the untuned choice; I deliberately didn't pick the faster `batched_mm` option, because this is the "before" number.
- **Speed: about 4.2 tokens/sec while writing.** That's the same on all three prompts. The first token takes about 2 seconds, and each 300-token answer takes about 1 min 13 s in total. For comparison, Sparky runs it at about 35 plain and the Mac Studio at about 73, so Halo is about **8× slower than Sparky** and **17× slower than the Mac**.
- **Biggest time-eater: the expert (MoE) layers, about 53% of the time per token.** In plain mode they run as a loop of small steps. For every token in every layer, the processor works out which experts were picked, then stops to read the answer back from the GPU before it can start the next step. The GPU spends most of its time waiting on those hand-offs instead of doing maths. That is likely also why it reads as ~92% busy but draws only ~50 W.
- **The rest:** attention takes about 29% in total (linear 18%, full 11%), and the hyper-connections about 16%. The n-gram lookup table (PLE) takes under 1%. The on-the-fly FP8 conversion is effectively nothing (0.02%).
- **Memory, for the record:** the lowest free memory during loading was 18.0 GiB on the load that was measured (12.4 GiB on the earlier load today). Once loaded, 35.0 GiB was free; about 89.8 GiB was in use while writing.

Nothing asked for a password, nothing new was installed (the package list is identical to last night's), and torch and the ROCm packages weren't touched. The model is unloaded, SquatchServe is running on 127.0.0.1:8111 (PID 54453; `/`, `/api/tags` and `/api/ps` all return 200), and ComfyUI is stopped.

### What I changed today

- **Memory watchdog removed.** It lived only in my measuring scripts (`reports/qwen4-baseline/sysmon.py`, and a guard in `load_probe.py`); SquatchServe itself never had one. `sysmon.py` now only records numbers and never stops anything.
  - For the record: last night's brief did say "Keep at least 16 GB of memory free while it runs"; today's brief removes that limit.
  - The security agent noted that, with no watchdog, a runaway load could now take Halo down. That's the trade-off you chose; nothing like that happened.
- **Expert layers on ROCm** (commit `d410802`).
  - The worker tries torch's grouped matmul once on tiny tensors at load. If it fails, it loads with `experts_implementation="eager"`, transformers' own fallback. Models without experts ignore the setting.
  - transformers' own check only looks at the GPU's capability number, which ROCm GPUs pass, so it never catches this itself.
  - Reviewed by both agents. The auditor traced the setting through to Qwen4's expert layers, including the text part of this multimodal model. Tests: **202 passed**.
- **Profiler script:** it now splits the FP8 n-gram lookup into "gather the FP8 rows" and "convert them to bf16". That's the only FP8 conversion still happening while the model runs; everything else is converted at load. Reviewed by both agents.
- **Reloads:** the first load today worked but couldn't answer, so I unloaded it, fixed the experts, restarted SquatchServe and loaded again. Neither load failed, so the "retry once" rule never came into it.
  - Before each question I checked that `/api/ps` showed the model as loaded, so no request started a second load.
- **Commit:** on `security-fixes`, not pushed. The measuring scripts and results in `reports/` are left uncommitted, as they were last night.

### Load

| Load | Time | Lowest free memory while loading | Free once loaded |
|---|---|---|---|
| 04:46 (experts not yet fixed) | 2.0 min | 12.4 GiB | 34.5 GiB |
| 04:51 (used for the benchmark) | 2.0 min | 18.0 GiB | 35.0 GiB |

Loaded size: 84.3 GiB of weights (65.3 GiB bf16, plus the 19.1 GiB n-gram table, still in FP8), 85.5 GiB held by PyTorch.

### Baseline speed

**Method:**
- **Requests:** through SquatchServe's `/api/chat`, streamed, thinking off, greedy (temperature 0), 300 tokens out. A short warm-up request came first and isn't counted.
- **Prompts:** the ones written last night in `reports/qwen4-baseline/prompts.json`.
- **Readings:** memory, GPU busy %, temperature and power are sampled every half second from `/proc` and the amdgpu sysfs files, and averaged over each request.

| | Maths | Code | Prose |
|---|---|---|---|
| Tokens out | 300 | 300 | 300 |
| Time to first token | 1.9 s | 2.3 s | 1.7 s |
| Tokens/sec while writing | **4.22** | **4.21** | **4.19** |
| Total time | 1 min 13 s | 1 min 13 s | 1 min 13 s |
| Memory used (avg) | 89.6 GiB | 89.8 GiB | 90.0 GiB |
| Free memory (lowest) | 33.8 GiB | 33.5 GiB | 33.4 GiB |
| GPU busy (avg / max) | 92% / 94% | 91% / 93% | 92% / 93% |
| Temperature (avg / max) | 37 / 40 °C | 40 / 41 °C | 42 / 43 °C |
| Power (avg / max) | 50 / 52 W | 51 / 53 W | 51 / 53 W |

- **The answers were sensible:** a worked solution to the trains problem, a Python log parser, and a short story. Full text is in `reports/qwen4-baseline/bench_results.json`.
- **Comparison:** Mac Studio (MLX) about 73 tokens/sec, Sparky about 35 plain, Halo **4.2**.

### Where the time goes (torch profiler)

**How it was measured:**
- **Setup:** a separate run of `reports/qwen4-baseline/profile_decode.py`, which loads the model exactly as SquatchServe does. It uses the maths prompt (109 tokens), then times the prompt alone and the prompt plus 8 written tokens. The difference is the time for 8 tokens.
- **Speed check:** without the profiler that run also wrote at **4.21 tokens/sec**, matching the benchmark.
- **Profiler cost:** with the profiler on, everything takes about twice as long. The *shares* below are what matter, not the absolute milliseconds.
- **Profiler mode:** this torch build has no Kineto, so the profiler times each labelled part with GPU events. That means the figures include time the GPU spends waiting for the CPU inside that part.

| Part | Share of time per token | GPU-timed ms for 8 tokens (profiled) |
|---|---|---|
| **Expert (MoE) layers**: router, 8 of 256 experts, shared expert | **53%** | 1963 |
| Attention, linear (3 of every 4 layers) | 18% | 662 |
| Hyper-connections (mixing between layers) | 16% | 581 |
| Attention, full (every 4th layer) | 11% | 406 |
| Output layer (lm_head) | 2% | 67 |
| Everything outside the layers (generate loop, sampling) | 1% | 35 |
| **N-gram lookup table (PLE)** | **0.6%** | 21 |
| └ of which **FP8 conversion on the fly** | **0.02%** | 0.3 (plus 0.6 for the FP8 gather itself) |

**In plain English:**
- **The expert layers are the single biggest cost, and most of it is waiting, not maths.**
  - In plain (`eager`) mode transformers runs the experts as a loop. For each token, in each of the 40 layers, it asks the GPU which experts were picked, copies that answer back to the processor (a "sync"), and then launches each chosen expert as its own small matrix multiply.
  - Over the profiled run that was about 30,000 GPU→CPU read-backs and 7,900 "which experts?" look-ups. Each one makes the processor sit and wait for the GPU, and the GPU sits idle between the small jobs.
  - That fits the readings: busy ~92% but only ~50 W, which is likely a GPU kept "busy" with many tiny jobs instead of a few big ones.
- **Attention (29% together) and the hyper-connections (16%) are also made of many small operations.**
  - The linear-attention layers, and the short convolution next to them, are running transformers' reference PyTorch code. transformers says so in the log, because the fast libraries (`flash-linear-attention`, `causal_conv1d`) aren't installed. I didn't install them; that's for the engine work.
- **The PLE n-gram table and the FP8 conversion are not a problem.**
  - The table lives on the GPU and only a handful of rows are read per token.
  - Converting those rows from FP8 costs about 0.04 ms per token.
- **Overall:** about 0.24 s per token without the profiler. The time is spread over tens of thousands of tiny GPU operations and CPU↔GPU hand-offs, rather than spent on the actual arithmetic.

Raw profiler output is in `reports/qwen4-baseline/profile/profile_summary.json`, and the decision log is `reports/qwen4-baseline/decisions.md`.

### Still open (not fixed, as asked)

- **Non-streaming chat hides worker errors.** It returned an empty answer instead of the grouped-matmul error. This was already on last night's list, and now it has actually bitten.
- **The grouped-matmul check always tests in bf16.** A model loaded in fp16 on a GPU that supports bf16 grouped matmul but not fp16 could get the wrong answer. That doesn't matter on Halo.
- **Last night's follow-up list still stands** (below).

---

## Summary

- **Part 1: both fixes are in.**
  - `/api/pull` works with huggingface_hub 2.6.0. It still runs the approved-makers check and writes the pull record.
  - Requests whose Host header isn't localhost / 127.0.0.1 / [::1] get a 403 with a clear message and a log line. A `--host` set at launch is allowed too.
  - All 199 tests pass, everything is committed on `security-fixes`, nothing is pushed.
  - SquatchServe is running on 127.0.0.1:8111 and `/`, `/api/tags` and `/api/ps` all return 200.
- **Part 2: Qwen4 downloaded but did not run.**
  - Qwen's official FP8 build (60 GB) came down through SquatchServe's own `/api/pull` in about 7 minutes and passed verification.
  - This GPU can't run FP8 maths through transformers here. The only way is a Hub kernel built on Triton, which the rules rule out. So I tried the fallback the brief allows: converting the weights to bf16 while loading.
  - Converted, the model takes **84.3 GiB**. With it loaded, about 35 GiB stays free.
  - The trouble is that loading needs another **~20 GiB of temporary space** on top of that, at the very end, while it puts together Qwen4's n-gram lookup table (the PLE). That pushes the low point right up against the limit.
  - In 7 loads the lowest free memory ranged from **13.1 to 24.2 GiB**. Two of them went below 16 GB and the watchdog stopped them.
  - The brief says to stop and report if converting as it loads can't stay inside the limit, so I stopped there. I didn't keep retrying in the hope that one run would squeeze through.
- **Part 3: not run.** There was no model loaded to measure. The prompts and measuring scripts are written and tested, ready for when it loads (see "Ready for Part 3").
- **Biggest time-eater: not measured**, for the same reason.
- **Your call needed** on how to get past the memory limit while loading. Options are under "What would unblock it".

Nothing asked for a password. Nothing was installed from outside PyPI, and torch and the ROCm packages were not touched. The model is not loaded, ComfyUI is stopped, and SquatchServe is still running on 127.0.0.1:8111 (PID 45086).

## Part 1: the two fixes

Commit `c41fb35`, "Fix /api/pull for huggingface_hub 2.x; refuse non-local Host headers".

### 1. Pull

**The bug:** `snapshot_download(..., local_dir_use_symlinks=False)`. huggingface_hub 2.6.0 no longer has that parameter. I removed it; files in `local_dir` are real files anyway.

**Why the tests didn't catch it:** the fake `snapshot_download` accepted any keyword. It now checks calls against the real function's signature. Against the old code, 8 pull tests now fail, which is correct.

All the approved-makers checks and the pull record are kept. While fixing this, the reviews turned up a few more problems with pull, all fixed and tested:
- **Server froze during downloads.** The download ran inside the request and blocked the whole server for its full length. It now runs in the background.
- **Overlapping pulls and disconnects.** Two pulls into the same folder could run at once. A client hanging up mid-download left the record stuck on "downloading".
- **Checks after download.**
  - The download is pinned to one commit, and every file is checked against the Hub's own hashes for that commit.
  - Files that changed, extra files and missing files are all refused. This covers every file, not just `.py`/`.json`.
  - Symlinks and special files (such as pipes) are refused.
- **Deleting during a pull** now gets a 409. A pull that never finished no longer blocks that model's name for good.

### 2. Host header (DNS rebinding)

- **Allowed:** `localhost`, `127.0.0.1`, `[::1]`, with or without a port.
- **Configured hosts are allowed too.** The host given with `--host` at launch is added to the list. That works with `python -m uvicorn server:app --host ...`, which is how SquatchServe is started, and with `server.py --host`. `SQUATCHSERVE_HOST` also works.
  - `0.0.0.0` / `::` add nothing, because they aren't names a browser would send.
- **Everything else gets a 403**, with this message: `Refused: this request was addressed to '<host>'. SquatchServe only answers requests addressed to ...`. It also logs a WARNING: `REFUSED request: Host '<host>' is not allowed (client=..., path=...)`.
  - A request with no Host header, or with two of them, is refused as well.
  - Websockets are closed with code 1008.
- **Why not Starlette's built-in host check:** its TrustedHostMiddleware reads `[::1]:8111` wrongly, so I wrote a small checker of my own.
- **Checked by hand:** `Host: localhost:8111` returns 200, and `Host: evil.example` returns 403 and writes the log line.
  - `[::1]` can't connect at all, because the server only listens on 127.0.0.1.

### Tests and restart

- **Tests:** 84 to start with, 180 after Part 1, and **199 passed** at the end, after the Part 2 commits below.
- **Restart:** done the same way as before, with `setsid nohup ./venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8111`. The PID is written to `squatchserve.pid`.
- **Health checks:** all three returned 200 after each restart.

## Part 2: Qwen4

### Which build, and why

| Qwen official upload | Size | Decision |
|---|---|---|
| Qwen/Qwen4-35B-A3B (BF16) | 113.68 GB | Too big: it would leave about 9 GB free of 123 GiB |
| **Qwen/Qwen4-35B-A3B-FP8** | **60.20 GB** | **Chosen** |

- **Pull:** through `/api/pull`, about 7 minutes. The approved-makers check passed and the pull record is complete.
- **Pinned commit:** `4d35041fcd017a5608bd83bb65388757919d029c`.
- **Location:** `~/models/Qwen4-35B-A3B-FP8`.
- **Every file** was checked against the Hub's hashes for that commit.

### transformers

- **No upgrade needed.** The installed transformers 5.26.0 already knows Qwen4 (`qwen4_moe`), and the checkpoint itself says it was made with 5.26.0.
- **The model code is transformers' own.** The only code from Qwen's repo is the tokenizer.

### Packages installed or upgraded

| Package | From | Why |
|---|---|---|
| tiktoken 0.14.0 | PyPI | Needed by Qwen's tokenizer code |

- **That is the only change.** Comparing `pip freeze` before and after shows just this one line.
- **torch is still Fedora's** `python3-torch-2.9.1-10.fc44` (HIP 7.1).
- **No CUDA / nvidia / triton packages were added.** `nvidia-ml-py` was already installed before I started.

**Not installed: xgrammar.** Qwen's tokenizer file imports it, though only for an SGLang helper that SquatchServe never calls. transformers still refuses to load the file without it.
- `pip install xgrammar` would also pull in **triton 3.9.0**, a GPU compiler whose PyPI build targets NVIDIA. I didn't install it: that breaks the "no CUDA packages" rule, and it could change how the ROCm torch behaves.
- Installing xgrammar without its dependencies would leave a broken package inside the worker, so I didn't do that either.
- **What I did instead:** the worker now falls back to the standard tokenizer Qwen ships in the same repo, `tokenizer-compat/`. It runs no model code.
  - I checked its token ids against Qwen's own vocabulary on the benchmark prompts plus some awkward text (code, emoji, Japanese, odd spacing). They were identical, and both vocabularies have 248,044 tokens.

### FP8 on this GPU

- **Native FP8 is out.** transformers' FP8 maths needs the Hub kernel `kernels-community/finegrained-fp8`. It is built on Triton and comes from the Hub, not PyPI or Qwen, and SquatchServe blocks Hub kernels (`USE_HUB_KERNELS=NO`).
- **So I used the fallback the brief allows:** convert the weights to bf16 while loading (`FineGrainedFP8Config(dequantize=True)`). Qwen's n-gram lookup table stays in FP8, as the checkpoint asks.

### Security review of Qwen's code (before anything ran)

The security agent read every code and config file at the pinned commit before anything ran. **Verdict: safe to run.**
- **Imported:** only `tokenization_qwen4.py` and `encoding_qwen4.py`.
- **Never imported:** `processing_qwen4.py` and `qwen4_detector.py`.
- **`config.json`** has no `auto_map`, so no model code comes from the repo.

Two findings, both applied:
1. **Control-token injection.** Text should be tokenized inside `apply_chat_template`, so that something like `<|im_start|>` in a user's message can't become a real control token.
2. **Shared vocab cache.** tiktoken would cache the vocab in a shared folder under `/tmp`, which another user on the machine could tamper with. Caching is turned off (`TIKTOKEN_CACHE_DIR=""`).

Later reviews of the `tokenizer-compat/` fallback found no problems:
- It loads with remote code off.
- It has no `auto_map`.
- It has `sanitize_control_tokens` turned on, so control-token text in chat messages stays plain text.

All Part 2 code changes were reviewed by both the security agent and the auditor agent, and every finding was fixed or noted here. One auditor catch is worth mentioning:
- I had added a GPU-memory garbage-collection setting and recorded a gain from it.
- The auditor showed torch ignores that setting unless another one is also set, so the "gain" was run-to-run noise.
- I turned it on properly and measured again. It made no difference, so I removed it.

Commits (all on `security-fixes`, not pushed):
- `4734c9f`: FP8 convert-on-load without Hub kernels, Qwen4 chat (thinking on/off), worker error output drained so a chatty load can't hang the server.
- `fc16c05`: the `tokenizer-compat/` fallback.
- `71c0daf`: on GPUs that share system RAM, skip transformers' up-front reservation of the whole model's memory.
- `f4e6ca5`: give back spare GPU memory after loading.

### What happened when loading

The watchdog (`reports/qwen4-baseline/sysmon.py`) checks free memory twice a second and stops the model worker if free memory drops below the limit.
- **Its limit started at 16 GiB (17.2 GB).** That was a deliberate extra margin on my part.
- **For load 4 I set it to exactly the brief's 16 GB (14.9 GiB).**

| # | Time | What | Lowest free memory | Result |
|---|---|---|---|---|
| 1 | 21:35 | First load | not measured; failed in 1 s, before using memory | Qwen's tokenizer needs xgrammar |
| 2 | 21:38 | Tokenizer fallback | 15.1 GiB (16.2 GB) | Stopped by watchdog (16 GiB limit) at 35 s. transformers had reserved 84.5 GiB before reading any weights |
| 3 | 21:40 | Up-front reservation skipped | 16.0 GiB (17.2 GB) | Reached the last weights in 1.8 min, then stopped by watchdog (16 GiB limit) |
| probe | 21:43 | Same load, measuring tool, outside SquatchServe | 21.8 GiB | Loaded. Weights 84.3 GiB; PyTorch held 97.8 GiB |
| probe | 21:46 | + GC setting (which turned out to be inactive) | 24.2 GiB | Loaded |
| probe | 21:50 | + GC setting really on | 19.0 GiB | Loaded; no gain, so the setting was removed |
| 4 | 21:54 | Final code, watchdog at 16 GB | **14.2 GiB (15.3 GB)** | **Stopped by watchdog: below the brief's limit** |
| 5 | 21:58 | Automatic load set off by my test question (my mistake, see below) | **13.1 GiB (14.0 GB)** | **Stopped by watchdog** |

- **Where the memory goes:**
  - The converted weights are 84.3 GiB: 65.3 GiB bf16, plus a 19.1 GiB n-gram table kept in FP8.
  - At the very end, transformers builds the n-gram table out of 128 pieces. It joins them in ordinary memory first, then copies the result to the GPU. On Halo the GPU and the CPU share the same RAM, so for a while the table exists twice, plus the files it's read from. That adds about 20 GiB at the peak.
  - How close the peak gets to the limit varies from run to run by about 10 GiB, depending on timing and how much file cache the system can let go of.
- **Once loaded,** with the spare memory handed back, the model takes 85 GiB and about **35 GiB stays free**, well inside the limit. The problem is only the last seconds of loading.
- **Every stop was clean.** The worker was killed within half a second, and memory went back to about 2.7 GiB used within 2 seconds.
- **My mistake:** I sent the test question (`/api/chat`) before checking that load 4 had worked. SquatchServe loads models on demand, so the question started load 5, which went down to 13.1 GiB before the watchdog stopped it.
  - I should have checked `/api/ps` first.
  - No harm done, but it was one more breach of the limit than there needed to be.

### What would unblock it (your call)

1. **Fix the end-of-load spike in the loader** *(my recommendation)*. Build the n-gram table straight into its final place, instead of joining it in ordinary memory and then copying. That should take about 20 GiB off the peak and leave roughly 30+ GiB free throughout.
   - It's a loader-only change: it doesn't change how the model runs, so the baseline stays a fair "before" number.
   - The cost is that it means changing how transformers loads this one table, which is more invasive than what I've done so far. That's why I stopped here rather than doing it unasked.
2. **Allow less headroom during loading only.** For example, 12 GB for the 2 minutes of loading and 16 GB while running. Most loads I saw would pass that, but not with a margin I'd trust.
3. **Native FP8.** This would need triton from PyPI, which bundles NVIDIA CUDA tools, plus Hub kernels allowed. Both go against this brief's rules. It would also likely give a faster and different baseline.

## Part 3: baseline speed: not run

The model never got loaded, so there's no time to first token, no tokens/sec, no profiler breakdown and no biggest time-eater to report.

For comparison when it does run: Qwen4 managed about 73 tokens/sec on the Mac Studio with MLX, and about 35 plain on Sparky.

### Ready for Part 3

These are in `reports/qwen4-baseline/`:
- **`prompts.json`:** a maths prompt (two trains), a code prompt (log parser) and a prose prompt (lighthouse keeper story, about 250 words), plus a warm-up.
  - **Sparky was unreachable.** Halo can't SSH out and `sparky` doesn't resolve, so I wrote these prompts myself in the same spirit instead of copying the Sparky tests.
- **`bench.py`:** streams each prompt through `/api/chat`, with thinking off, temperature 0 and 300 tokens out.
  - **It records:** time to first token, tokens/sec while writing, total time, memory used, GPU busy %, temperature and power. The last four come from the sysmon log.
  - **Where those readings come from:** amdgpu's sysfs files, because `amd-smi` shows N/A for busy % and power on this machine.
- **`profile_decode.py`:** torch profiler breakdown of a few tokens, split into full attention, linear attention, MoE experts, the PLE n-gram lookup, hyper-connections, norms, lm_head and everything else.
  - **Profiler mode:** this torch build has no Kineto, so the profiler runs in its older mode, which still gives GPU time per labelled part.
  - **Tested** on a small toy model only.
- **`sysmon.py`:** the sampler and watchdog. **`load_probe.py`:** the load-memory measuring tool.
- **`decisions.md`:** the running log of every decision, with times.
- **`logs/`:** CSV memory traces of every load attempt.

## Follow-ups noticed (not fixed)

- **Shutdown can hang during a pull.** uvicorn's graceful shutdown waits for an attached pull stream. Fixing it needs `--timeout-graceful-shutdown`, which would change the launch command.
- **No setting to allow LAN clients.** With `--host 0.0.0.0` the Host check would lock them out. I left it that way on purpose, because the brief says not to open SquatchServe to the network.
- **Re-pulling a complete model** marks it "downloading" until the pull finishes.
- **Races that were already there:**
  - Two loads of the same model can both start a worker.
  - Non-streaming chat ignores the worker's `{"error"}`.
  - A stop sequence returns before the generate thread finishes.
- **The "Worker died" message** returns the last lines of the worker's error output to whoever called the API.
- **`/api/ps` shows GPU "Unknown"** on AMD, because it reads through NVIDIA's library (pynvml).
- **On-demand loading** means any chat request for an unloaded model starts a full load, which is what bit me with load 5. It might be worth a check that refuses models known not to fit.
- **The tokenizer fallback** uses `tokenizer-compat/`. Qwen says its ids can differ from their own tokenizer in edge cases, such as special-token-like text inside messages. On the test texts they were identical.
- **Pull fingerprints changed.** Wider file coverage changes the fingerprint of any model pulled before this work. Halo had none.

## State left behind

- **SquatchServe:** running on 127.0.0.1:8111, PID 45086 (in `squatchserve.pid`). No model loaded; health checks all 200.
- **ComfyUI:** stopped (it was already stopped).
- **Watchdog:** stopped.
- **Git:** branch `security-fixes`, 5 new commits, not pushed. `reports/` is untracked.
- **Model:** `~/models/Qwen4-35B-A3B-FP8` (60.2 GB) stays on disk.
- **No system changes:** no sudo, no reboot, no system update, no kernel or memory settings touched.
