# merge-dec6 recheck on Halo, after Sparky's fixes

Halo (ROCm and Vulkan), Qwen4-35B-A3B FP8 checkpoint, 2026-12-06, 15:06 to 15:28 (about 22 minutes of test time).

- **HEAD:** `b10fea5`. It contains d8cf1cb and 8f6e17b, the core fixes, and 1b001c5, Halo's earlier fix.
  - `git merge-base --is-ancestor b10fea5 HEAD` passes.
  - `invariant_rows()` returns 4 in both backends: `squatchserve-rocm/src/lib.rs:860` and `squatchserve-vulkan/src/lib.rs:637`.
- **Changes made:** none. I didn't change code, commit or push.
- **Short version:**
  - Two of the three fixes work on Halo. The draft head's slow first token is fixed, and the first token is back to night-2 times on both backends. The MLX loader test passes.
  - Everything else passes: the build, the reference suite, rollback, greedy drafting, quality and every speed figure.
  - **The NVFP4 op-test fix does not work on Halo.** `ops_match_the_cpu_backend` still fails on ROCm and Vulkan because of NVFP4. It is a test-only problem, explained below.

## Results

| Check | ROCm | Vulkan |
|---|---|---|
| Release build (`--features rocm,vulkan`, plus each crate's tests) | pass, no warnings | pass, no warnings |
| New warnings compared with the first check | none (the first check had none either) | none |
| MERGE-CHECK recheck, loader test (`linear_exact_uses_mlx_packed_weights_and_keeps_plain_ones`) | ok | ok |
| MERGE-CHECK recheck, step 1: op test, NVFP4 lines "skipped" | **FAIL**: 3 NVFP4 lines still ERROR | **FAIL**: 3 NVFP4 lines still ERROR. There is also a 4th MoE line, explained below |
| MERGE-CHECK recheck, step 2: first token with 1 draft after 2,048 tokens | **pass**, 1.18 s (was 2.16 s) | **pass**, 1.87 s (was 3.16 s) |
| Core unit tests | 40/40 pass | (same crate) |
| Strict reference suite, exact weights | PASS | PASS |
| Rollback, default 1 draft (and also 2 and 3 drafts) | exact: 18 of 18 "same state, same logits" | exact: 18 of 18 |
| Greedy drafting gives the plain text, 1 to 3 drafts, short and 3,500-token prompts | 96 of 96 tokens, all 6 cases | 96 of 96 tokens, all 6 cases |
| Bench check "text same as without MTP" (1 draft, bf16 and q4) | yes, all 4 | yes, all 4 |
| Quality, q4 | pass | pass |
| Quality, fp8 and q8 (also run) | pass | pass |

All model tests ran one at a time with `--test-threads=1`, under the memory guard. Only one model was loaded at a time. Available memory never fell below 48 GB, the lowest being during the Vulkan quality test.

## The failure: NVFP4 op lines still fail on ROCm and Vulkan

**The exact error.** It is the same on both backends, with "Vulkan" in place of "ROCm" on the other:

```
moe nvfp4 1 rows vs ref      0    0   NaN  ERROR the ROCm backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)
moe nvfp4 3 rows vs ref      0    0   NaN  ERROR the ROCm backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)
moe nvfp4 12 rows vs ref     0    0   NaN  ERROR the ROCm backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)
thread 'ops_match_the_cpu_backend' panicked at crates/squatchserve-rocm/tests/reference.rs:26:5:
some ROCm ops differ from the CPU backend
test result: FAILED. 0 passed; 1 failed
```

**Why it happens:**
- The new skip test is `nvfp4_refused` in `rust/crates/squatchserve-core/src/conformance.rs:512-514`. It counts an error as "skipped" only when the message contains `"only supported by the CUDA backend"`.
- ROCm and Vulkan produce that message only when given an NVFP4 *linear* weight: `rocm/src/lib.rs:775` and `vulkan/src/lib.rs:568`.
- The NVFP4 *MoE* experts in this check are refused with a different message: `rocm/src/lib.rs:1386` and `vulkan/src/lib.rs:1129` say "the … backend needs FP8 or int4 experts (Qwen's official FP8 checkpoint)".
- So the skip never matches, and each line is still reported as an ERROR.

**Possible fixes, for whoever picks this up.** Either one would do; I made neither.
- **In the backends:** have the MoE refusal for NVFP4 experts in ROCm and Vulkan use the same text the linear refusal uses, "NVFP4 weights are only supported by the CUDA backend". This only touches the ROCm and Vulkan crates.
- **In the core:** have `nvfp4_refused` also accept the "needs FP8 or int4 experts" refusal. That changes the shared core, so it would need agreement with the Studio.

**Effect:**
- This is a test-only failure. Serving, the reference suite, drafting and quality are unaffected.
- All other op lines are `ok` on ROCm.

**Vulkan's extra line.**
- MERGE-CHECK expects only the three halo-speed MoE lines on Vulkan, with "nothing else". Vulkan also shows `moe 12 rows vs ref   6144   78   1.51e0   DIFFERS`.
- This is the same line as in the first merge check, and the same rounding effect the Vulkan README explains.
- The three expected lines are unchanged: `moe_experts 40 tokens`, `moe_routed 1 tokens` and `moe_routed 40 tokens`.
- So MERGE-CHECK's expectation needs updating, or that check needs Vulkan's MoE tolerance.

## Quality (against `tests/quality/baselines.json`)

All scores are identical, to every printed digit, to the baselines and to the first merge check. Each mode answers 5/5 facts.

| Mode | Prose: perplexity / KL / top-1 | Code: perplexity / KL / top-1 | Result |
|---|---|---|---|
| ROCm q4 | 4.829 / 0.0528 / 90.5% | 1.611 / 0.0165 / 96.7% | pass |
| llama.cpp Q4_K_M, ROCm reference | 4.667 / 0.0473 / 90.4% | 1.607 / 0.0165 / 96.3% | reference |
| Vulkan q4 | 4.830 / 0.0538 / 90.1% | 1.609 / 0.0161 / 96.7% | pass |
| llama.cpp Q4_K_M, Vulkan reference | 4.667 / 0.0451 / 90.8% | 1.607 / 0.0148 / 96.7% | reference |

**Against llama.cpp Q4_K_M:**
- On code, q4 is about equal: its top-1 match is the same or better and its KL is within a hair.
- On prose, q4 is a little behind: KL is about 0.05 against 0.045-0.047, and perplexity is 4.83 against 4.67.
- This gap is the same as on night 2 and in the first check. It is not new.

## Speed against night 2

Each figure is the middle of 3 runs, using the same benchmark as night 2: `bench --decode 128 --mtp 1`, with `--runs 3` in place of night 2's 2. Speeds are in tokens per second. Anything more than 3% slower than night 2 counts as a regression.

| | night 2 | recheck | change | |
|---|---|---|---|---|
| Vulkan q4, writing | 48.1 | 48.0 | −0.2% | pass |
| Vulkan q4, writing with 1 draft | 57.6 | 57.2 | −0.7% | pass |
| ROCm q4, writing | 43.2 | 43.2 | 0% | pass |
| ROCm q4, writing with 1 draft | 52.4 | 52.3 | −0.2% | pass |
| ROCm exact, reading 2,048 tokens | 1.16 s | 1.14 s | 2% faster | pass |
| ROCm q4, reading 2,048 tokens | 1.23 s | 1.21 s | 2% faster | pass |
| ROCm exact, writing / with 1 draft | 28.1 / 36.6 | 28.1 / 36.6 | 0% | pass |
| Vulkan exact, writing / with 1 draft | 30.0 / 38.1 | 29.9 / 38.0 | −0.3% | pass |
| Vulkan reading 2,048 tokens, exact / q4 | 1.80 / 1.73 s | 1.77 / 1.70 s | 2% faster | pass |
| After a 2,048-token prompt, 1 draft: ROCm exact / q4 | 34.6 / 48.5 | 34.0 / 48.5 | −1.7% / 0% | pass |
| After a 2,048-token prompt, 1 draft: Vulkan exact / q4 | 36.8 / 56.6 | 36.8 / 56.4 | 0% / −0.4% | pass |

None of the figures is more than 3% slower than night 2.

**Time to first token with 1 draft, after a 2,048-token prompt:**

| | night 2 | first merge check | recheck |
|---|---|---|---|
| ROCm exact | 1.21 s | 2.16 s | **1.18 s** |
| ROCm q4 | 1.29 s | 2.23 s | **1.26 s** |
| Vulkan exact | 1.89 s | 3.16 s | **1.87 s** |
| Vulkan q4 | 1.80 s | 3.20 s | **1.78 s** |

The first token is back to night-2 times, or slightly better, on both backends.
- With a short prompt and no drafting, the first token is unchanged: 0.27 s on ROCm exact and 0.28 s on Vulkan q4.

**Load time.** The first load of the run, ROCm exact, took 25 seconds against night 2's 8. The other three loads took 9 to 15 seconds.
- This looks like the files not yet being in memory after the build, as already noted for night 2's 48-second load.
- Load time isn't in the brief's speed list. I didn't clear the cache to confirm, because that needs sudo.

## Reviews of Sparky's core changes

I asked the auditor and security agents only to read the code. I'm noting their findings here; I didn't fix anything.

**Security:** no issues.
- The new MLX packed-weight reading is bounded by checked shape arithmetic.
- The new draft-head functions check their row indices.
- One low-priority note on older code: `hc_lowrank + hc_count` from config.json is added without an overflow check, at `model.rs:745` and `model.rs:756`. A bad config could crash the load.

**Audit:** no blocking bugs.
- The draft head's state advances exactly as before.
- The NVFP4 skip can't hide a real CUDA failure.
- `linear_exact` is correct for MLX and plain weights.

The audit's informational notes:
- **CUDA draft token:** when the last prompt chunk is longer than 8 rows, the first draft token can now differ in rare near-ties, because a 1-row kernel replaces an n-row one. Verification decides the output, so the text can't change.
- **Unused code:** `Model::mtp_step` and `MtpHead::AllArgmax` now have no callers.
- **Error text:** the shared error text still says "mtp_step:" when another function raises it.
- **Loader test:** it checks shapes only, not scale and bias values.
- **NVFP4 on CUDA:** an error from `prepare_experts` in the NVFP4 check aborts the whole op report rather than showing as one failed line.

## Not rerun

**The sampled statistical drafting test.**
- The brief didn't ask for it, and it takes 35 to 60 minutes per backend.
- The sampled path did change: prompts split into several chunks now catch the draft head up without its output layer.
- The bench and greedy tests above cover that path for greedy decoding only.

**Report location.** MERGE-CHECK.md names `~/reports/merge-dec6-halo-recheck.md`. I wrote the report to the path in the brief instead.

**Logs:** `reports/merge-dec6-recheck/`. That folder has every test log, the four bench logs, `build.log` and `progress.txt`.

Halo verdict: NOT ready — the NVFP4 op-test fix doesn't match ROCm/Vulkan's MoE refusal message, so `ops_match_the_cpu_backend` still fails on both (test-only; everything else passes and speed is back to night 2)

## Rerun after 5a4eb04

2026-12-06, 17:45 to 17:53. **HEAD:** `5a4eb04` ("conformance: skip NVFP4 by backend capability, not error text").
- `git merge-base --is-ancestor 5a4eb04 HEAD` passes.
- I changed no code and pushed nothing.

**Do ROCm and Vulkan say "no NVFP4", and refuse to match?** Yes, I checked by reading the code.
- `supports_nvfp4_experts()` returns `false` in both: `squatchserve-rocm/src/lib.rs:868` and `squatchserve-vulkan/src/lib.rs:645`.
- The first line of each backend's `prepare_experts` is `refuse_unsupported_nvfp4(self, &experts)?`: `rocm/src/lib.rs:951` and `vulkan/src/lib.rs:712`.
- That shared function in `core/src/backend.rs` refuses NVFP4 experts exactly when the backend says it doesn't support them. So the answer and the refusal can't disagree.

**Build.** I built release with `--features rocm,vulkan`, then the core, ROCm and Vulkan tests. No warnings, the same as before.

**`ops_match_the_cpu_backend`**, one at a time with `--test-threads=1`:

| Backend | NVFP4 line | Other lines | Result |
|---|---|---|---|
| ROCm | `moe nvfp4 vs ref   0   0   0.00e0  skipped: the rocm backend doesn't support NVFP4 experts (CUDA runs them)` | all `ok` | **`test result: ok. 1 passed`** |
| Vulkan | `moe nvfp4 vs ref   0   0   0.00e0  skipped: the vulkan backend doesn't support NVFP4 experts (CUDA runs them)` | all `ok` except 4 MoE lines | `test result: FAILED` (expected, see below) |

Vulkan's four lines above the limit:

```
moe_experts 40 tokens               10240   53    5.00e-1  DIFFERS
moe_routed 1 tokens                   256    2    3.70e-2  DIFFERS
moe_routed 40 tokens                10240   25    2.00e-1  DIFFERS
moe 12 rows vs ref                   6144   78     1.51e0  DIFFERS
thread 'ops_match_the_cpu_backend' panicked at crates/squatchserve-vulkan/tests/reference.rs:29:5:
some Vulkan ops differ from the CPU backend
```

**The NVFP4 problem is fixed on both backends.** What remains on Vulkan is the same rounding effect as on halo-speed. It is not new, and it is not an NVFP4 problem.
- The first three lines are halo-speed's documented exceptions, explained in the Vulkan README's conformance note. They are unchanged.
- The fourth, `moe 12 rows vs ref`, is the extra line I reported in both earlier checks. It comes from the "vs ref" block added on cuda-speed, and has identical numbers each time.
- MERGE-CHECK.md line 131 still says "three MoE lines … and nothing else". It should list this fourth line, or the "vs ref" MoE comparison should use Vulkan's MoE tolerance. That is a test-expectation fix, not a code bug. Halo-speed's Vulkan op test also failed by design on its three lines.

**The other suites, run once with `--test-threads=1`:**

| Suite | ROCm | Vulkan |
|---|---|---|
| Core unit tests, including the new `nvfp4_experts_refused_without_the_capability` | 41/41 pass | (same crate) |
| Backend unit tests that need no model | none in either crate, as before | none |
| Strict reference suite, exact weights (loads the real FP8 model through the new `prepare_experts`) | PASS | PASS |
| Rollback, 1 to 3 drafts | ok, exact | ok, exact |
| Greedy drafting gives the plain text, 1 to 3 drafts, short and 3,500-token prompts | 96 of 96 tokens, all 6 cases | 96 of 96 tokens, all 6 cases |

- The drafting acceptance counts are identical to this afternoon's.
- No speed runs, as the brief said.
- Available memory never fell below 82 GB.
- Logs: `reports/merge-dec6-rerun-5a4eb04/`.

**Reviews:** both reviews found nothing blocking.
- **Security:** no issues.
- **Audit:**
  - All four of its checks pass: every backend refuses first or really runs NVFP4; both wrappers (the profiler and the conformance `Composed`) pass the capability through; CUDA can't pass without comparing NVFP4; FP8 and int4 checkpoints can't trigger the refusal.
  - It had two informational notes:
    - **Real NVFP4 checkpoint on ROCm and Vulkan:** loading one fails earlier, in `load_weight` (U8 isn't accepted; `rocm/src/lib.rs:899`, `vulkan/src/lib.rs:671`). The user gets a "can't load … as U8" error instead of the new clear message. Loading still fails safely.
    - **Mixed experts on CUDA:** CUDA accepts a mix of NVFP4 and other experts at preparation and only fails when running. This was true before this commit too.

Halo verdict: ready to merge
