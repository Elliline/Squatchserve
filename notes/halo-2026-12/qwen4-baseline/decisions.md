# Decision log (working notes for qwen4-halo-baseline.md)

All times local, 2026-12-04.

## Part 1
- Pull bug: `snapshot_download(..., local_dir_use_symlinks=False)` — huggingface_hub 2.6.0 has no such parameter. Removed it (files in local_dir are real files anyway).
- Test fake for snapshot_download accepted `**kwargs`, which is why the old tests passed. The fake now binds against the real signature (8 pull tests fail against the old code, as they should).
- Also fixed: the download ran synchronously inside the async stream, freezing the whole server for the length of the download. Now in a thread/background task.
- Review round 1 (auditor + security) found: overlapping pulls into one folder, client disconnect leaving the record "downloading" while the download continued, weak tests, first-vs-last --host. All fixed.
- Security LOW 2 (older than this change): a retried/offline pull could record leftover or edited code files as the org's own. Fixed: after a download the folder's .py/.json files must all be in the repo's Hub file list; offline = pull fails.
- Host check: own ASGI middleware (Starlette's TrustedHostMiddleware mis-parses "[::1]:8111"). 403 + JSON error + WARNING log line. Missing or repeated Host header = refused.
- "--host" handling: SquatchServe is started as `python -m uvicorn server:app --host ...`, so main() never runs. Allowed hosts also come from SQUATCHSERVE_HOST, uvicorn's --host on the command line (last wins), UVICORN_HOST (only if no --host).
- Wildcard hosts (0.0.0.0, ::) add nothing: they aren't host names. Decided NOT to add a SQUATCHSERVE_ALLOWED_HOSTS setting (the brief says don't open to the network). Follow-up option for later.

## Part 2
- Qwen official uploads: Qwen/Qwen4-35B-A3B = 113.68 GB (BF16); Qwen/Qwen4-35B-A3B-FP8 = 60.20 GB. BF16 can't keep 16 GB free on 123 GB → FP8.
- transformers 5.26.0 (installed) already has qwen4_moe → no upgrade needed.
- Native FP8 in transformers needs the Hub kernel `kernels-community/finegrained-fp8` (Triton): not from Qwen, not from PyPI, blocked by USE_HUB_KERNELS=NO, and triton isn't installed. → fall back to dequantize-on-load.
- Size estimate from safetensors headers: dequantized ≈ 93.2 GB (experts 32→64 GB; n-gram/PLE table 20.5 GB stays FP8).
- Pull started 21:26 via /api/pull (SquatchServe's own; approved-makers check passed, record "downloading", pinned commit 4d35041fcd01). ~22 MB/s.
- Qwen4's tokenizer is Qwen's own code (tokenization_qwen4.py + encoding_qwen4.py, needs tiktoken). Qwen recommends it over tokenizer-compat/ (compat "may produce token sequences the model never saw"). Chose Qwen's tokenizer.
- Security agent read every code/config file at the pinned commit (scratch copy, non-weights only) BEFORE anything ran: SAFE TO RUN. Only tokenization_qwen4.py + encoding_qwen4.py get imported; model code is transformers' built-in. Findings applied: tokenize in apply_chat_template (stops user text becoming control tokens), TIKTOKEN_CACHE_DIR="" (no shared /tmp vocab cache).
- Installed tiktoken 0.14.0 from PyPI (only package added; pip freeze diff = that one line). torch still Fedora python3-torch 2.9.1 (HIP 7.1), no CUDA/nvidia packages added.
- transformers NOT upgraded: 5.26.0 already has qwen4_moe (the checkpoint says transformers_version 5.26.0.dev0).
- Worker: bf16 for bf16 models; FP8 → FineGrainedFP8Config(checkpoint fields, dequantize=True) (transformers replaces modules_to_not_convert with the passed one, so it must be carried over).
- Server: worker stderr drained continuously (old code would hang a chatty load at 64 KB); think passthrough.
- Pull finished 21:33:52 (7 min 6 s). Verified against Hub hashes at the pinned commit, record complete. Reviewed scratch copies == pulled files (22/22 identical).
- First load 21:35 failed in 1 s (before any memory use): transformers' import check on tokenization_qwen4.py demands xgrammar (only used by SGLang's init_xgrammar). xgrammar from PyPI requires triton 3.9.0 (GPU compiler, NVIDIA-targeted PyPI build bundling CUDA tools) → NOT installed (rule: no CUDA packages; also could change ROCm torch behaviour). --no-deps xgrammar rejected (broken install loaded into the worker for unused code).
- → Worker falls back to Qwen's own tokenizer-compat/ (standard HF tokenizer + Jinja template, no model code) only when the main tokenizer hits ImportError; sanitize_control_tokens=True. Qwen README: rendered text matches their tokenizer; ids differ only in edge cases (special-token-like text in messages). Template supports enable_thinking=False ("Reasoning effort is set to off.").
- Load #2 (21:38, compat tokenizer) killed by our watchdog at MemAvailable 15.06 GiB (= 16.2 GB) after ~35 s. Cause: transformers' caching_allocator_warmup reserved 84.5 GiB GTT before reading weights; then the 128-shard n-gram table was joined on the CPU (force_cpu=True, ~20 GB) on top → 106.5 GiB used. Memory back to 2.7 GiB used within 2 s of the kill. Watchdog threshold is 16 GiB (17.2 GB), a bit stricter than the brief's 16 GB, on purpose.
- Fix: worker skips the warmup on integrated/unified-memory GPUs (torch is_integrated=1 on gfx1151). Discrete GPUs unchanged. Not a speed tuning: a load-time memory-safety change.
- Load #3 (21:40, warmup skipped): got to the end of the weights (1 min 47 s) but our watchdog killed it at MemAvailable 15.98 GiB (= 17.16 GB, so the brief's 16 GB line itself was not crossed; my watchdog is set at 16 GiB on purpose). Peak used 107.5 GiB.
- Instrumented probe (reports/qwen4-baseline/load_probe.py, outside SquatchServe, own 16 GiB guard): weights after loading = 84.34 GiB (bf16 65.26 + FP8 n-gram table 19.07). PyTorch's cache of freed GPU blocks reached 13.4 GiB at the end of the load (FP8→bf16 conversion frees a lot). Lowest available 21.8 GiB in that run (timing varies run to run). expandable_segments: not supported by this ROCm torch.
- With garbage_collection_threshold 0.6: lowest available 24.2 GiB, spare cache max 9.3 GiB; after empty_cache: 85.0 GiB reserved, 34.4 GiB available.
- Worker change (integrated GPUs only): GC threshold 0.6 during load only, back to 0.99 (effectively off; torch refuses 0) afterwards so decode is not affected, then empty_cache. Left alone if the user's env sets a GC threshold. Not speed tuning: load-time memory safety.
- CORRECTION (auditor): the GC threshold never ran in that probe: torch only applies it once set_per_process_memory_fraction is set. The 21.8 → 24.2 GiB "gain" was run-to-run noise. Re-measured with the fraction set (GC really on): lowest available 19.0 GiB, spare cache 11.3 GiB → no gain (the spare memory is working space the load is still using). GC code removed. Kept: warmup skip + empty_cache after load (85 GiB held, ~35 GiB available while running).
- Lowest MemAvailable during a full load across 4 runs: 15.98, 21.8, 24.2, 19.0 GiB (= 17.2–26.0 GB). Watchdog changed from 16 GiB (17.2 GB, my own extra margin) to exactly the brief's 16 GB = 14.90 GiB. Load-time margin is thin (worst seen ~1.1 GiB above the limit); while running it's ~19 GiB above. Reported as a risk.
- Load #4 (21:54, final code, watchdog 14.90 GiB = 16 GB): stopped at 14.23 GiB. My /api/chat sanity question then auto-loaded (#5, 21:58): stopped at 13.07 GiB. Brief: if convert-on-load can't stay in the limit, stop and report → stopped Part 2; Part 3 not run. Report written.

## 2026-12-05 (new brief: no memory headroom limit)
- Watchdog removed from sysmon.py (records only now) and the guard from load_probe.py. Reviewed by both agents.
- profile_decode.py: FP8 n-gram lookups split into "gather FP8 rows" and "convert FP8 -> bf16" sub-labels inside the PLE part (the only on-the-fly FP8 conversion left; everything else is converted at load). Keeps accelerate hooks; records the table's device. Reviewed.
- Load 04:46: OK in 2.0 min. Lowest free 12.43 GiB (used 111.0) near the end; 34.5 GiB free once loaded. /api/ps showed it loaded before any request.
- Sanity question: empty answer. Streamed: "generation failed: grouped gemm is not supported on ROCM". transformers defaults MoE experts to torch._grouped_mm, which this ROCm torch lacks. (Non-stream path hides worker errors: known pre-existing issue.)
- Fix: worker probes torch._grouped_mm once; if it fails, experts_implementation="eager" (transformers' own fallback, plain per-expert loop). NOT batched_mm: that would be a speed choice; baseline stays plain. Model unloaded to reload with the fix.
- Load 04:51 (eager experts): OK in 2.0 min. Sanity: 'The capital of France is Paris.' (thinking off). Bench started right after.
- Bench 04:54-04:58 (warm-up then maths/code/prose, 300 tokens each, think off, greedy): ~4.2 tok/s writing, TTFT 1.7-2.3 s, ~1 min 13 s each. GPU busy ~92%, ~50 W, 37-43 °C, ~89.8 GiB used. Outputs sensible. Results: bench_results.json.
- Model unloaded from SquatchServe; profile_decode.py run separately (loads its own copy).
- Profiler 04:58-05:01: decode shares MoE 53%, linear attn 18%, hyper-connections 16%, full attn 11%, lm_head 2%, PLE 0.6% (FP8 convert 0.02%). Unprofiled 4.21 tok/s. Report section for 5 Dec written; sampler stopped; model unloaded.

## 2026-12-05 (later): experts-batched branch
- Branch experts-batched from security-fixes. hipcc 7.1.1 + rocm-hip-devel already installed → Step 2 possible.
- qwen4_experts.py: batched experts, no read-backs. <=8 tokens: gather chosen experts' weights + 2 bmm. >8 tokens: all experts densely (one linear vs all gate_up as [E*2I,H], bmm for down), token chunks of 256, keep chosen. Adds each token's experts in ascending order, slot by slot in bf16 (as the loop's index_add_). Swapped in by the worker only when it already uses the plain loop (no grouped matmul).
- Reviews: security PASS (+ only transformers' own classes). Auditor: numbers correct; guards W2/W3/I1-I4 applied; GPU sync-detector tests added. W1 (dense path does 32x work for long prompts) → to be measured.
- Correctness (5 prompts, 100 tokens, greedy, think off): text identical on all 5; logits for first 20 tokens: max diff 0.0 (bit-identical). To confirm both paths really ran, next run counts calls.
- Bench (server, batched default): 4.83/4.85/4.84 tok/s (baseline 4.22/4.21/4.19); TTFT 1.07/1.27/1.04 s (baseline 1.9/2.3/1.7); texts identical to baseline. GPU busy ~98.5%, 58-73 W.
- Step 2 kernel: security + auditor both found NaN/Inf router logits → out-of-range expert index → GPU fault (CRITICAL). Fixed (NaN ranks highest like torch.topk, valid start index, taken bitmap, clamp before use) + alignment check, device guard, stale build lock, symlink-safe build dir checks, Qwen4-size + NaN + sync tests.
- Profiler (batched): MoE 33% (was 53%), linear attn 25%, hyper-connections 22%, full attn 14%, PLE 3%, lm_head 2.5%, other 1%. Read-back ops gone. Unprofiled decode 4.78 tok/s.
- HIP fixes reviewed: security PASS (OOB closed), auditor ready. Small follow-ups applied (missing_ok, 0755 mkdir, zero sizes, lock race, dtype/contiguity at install).
- Three-way real-model check (call counters prove each ran: eager 15240 loop calls; batched 15240; hip 15480 kernel + 200 batched for prompts): batched bit-identical (logit diff 0.0, all 5 texts identical). HIP: 2 of 5 texts diverge (tokens 23 and 25), logit diff up to 4.6; fastest (100 tok ~16.4 s vs 21.2 batched vs 24.7 eager). At Qwen4 sizes HIP is as accurate as the loop vs float64 (mean err 0.20351 vs 0.20348) but rounds in a different order. → HIP fails the word-for-word rule: not the default.
- Prefill scan (W1), seconds, eager vs batched: 128: 1.86 vs 0.86; 512: 2.53 vs 2.60; 2048: 5.02 vs 10.95; 8192: 20.3 vs 50.2. Dense path loses above ~512 tokens. Decision: keep the brief's no-read-back rule for all lengths (not my call to break it); report with the fix options.
- Control run started: batched with reversed summation order vs eager, to see whether a harmless reordering diverges as HIP does.
- Control: batched with REVERSED summation order vs eager: 4 of 5 texts diverge (one at token 0), logit diff up to 6.56 (> HIP's 4.61). → HIP's drift is rounding-order noise, not a bug. (HIP numbers in correctness_control.json are invalid: the script left the reversed sum in place for HIP's prompt reading; fixed in the script.) HIP stays opt-in, off by default.
- HIP bench (server, SQUATCHSERVE_QWEN4_EXPERTS=hip): 6.33/6.35/6.33 tok/s, TTFT 1.05/1.20/0.98 s, total ~48 s; busy ~98%, 56-68 W. Texts differ from baseline (expected: rounding order).
- Report section written. Committed a2be7a8 on experts-batched (not pushed). security-fixes pushed to GitHub at d410802 (side task). Server on defaults, model unloaded, sampler stopped.
