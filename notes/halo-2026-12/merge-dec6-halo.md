# merge-dec6 on Halo (ROCm and Vulkan)

Checked on 2026-12-06, on Halo (Strix Halo, Radeon 8060S, 128 GB), with the Qwen4-35B-A3B FP8 checkpoint. The branch was `merge-dec6` at `b2dd6c3`; it is now `1b001c5` after my fix and the Studio's commit `ceb722d`, which is Metal only. ComfyUI was stopped throughout. No other machine was touched. Nothing was merged into rust-core or main. This report is not committed.

## Verdict

**Halo is clear for merge-dec6 to go into rust-core.**
- Both backends build and pass the strict reference suite.
- Every lossy mode scores exactly its recorded baseline.
- The merged rollback is bit-exact for 1, 2 and 3 drafts on both backends.
- Greedy drafting gives exactly the plain text.
- The sampled-drafting statistical test passes on both backends.
- Speeds are within normal run-to-run variation of halo-speed, apart from one exception below.

There are two shared-core issues for someone to fix, either before or after the merge. Neither one blocks it:

1. **Slower first token with greedy drafting after a long prompt.** It now arrives about 1 to 1.3 seconds later than on halo-speed. Writing speed is unchanged, and the text is correct. Details below.
2. **ROCm and Vulkan's `ops_match` can't go green**, because of a gap in the shared conformance code. It is a test-only problem. Details below.

## How it was run

- **One model process at a time.** The `guarded.sh` memory guard named in HANDOFF.md lives only on Sparky (`~/rust-core-work/...`), not in the repo. I used a small equivalent of my own for every model load. It:
  - refuses to start if another model process is running;
  - kills the run if available memory falls under 8 GB;
  - records the lowest available memory.

  The lowest seen was 78 GB, and the guard never had to act.
- **Model tests ran with `--test-threads=1`**, one after another.
- **Logs:** `~/projects/Squatchserve/reports/merge-dec6/`, one file per test or bench.

## Pass or fail for each test

| Test | ROCm | Vulkan |
|---|---|---|
| Build (server, and the whole workspace with all targets) | pass | pass |
| Unit and security tests: core 39, server 80, CPU 1 | pass, 120 of 120 | (shared) |
| `ops_match` (ops against the CPU) | **fails, test-only** (see below) | **fails, test-only** (see below) |
| Reference suite, exact weights | **PASS**, 7/7, 0 mismatches, largest logit gap 4.13 | **PASS**, 7/7, 0 mismatches, largest logit gap 4.56 |
| MTP rollback, 1-3 drafts | **18/18 exact** | **18/18 exact** |
| Greedy drafting = plain | **pass**, 1, 2 and 3 drafts | **pass**, 1, 2 and 3 drafts |
| Quality against baselines (fp8, q8, q4) | **pass**, every score identical to the baseline | **pass**, every score identical to the baseline |
| Sampled drafting, statistical test | **pass**, 1-3 drafts | **pass**, 1-3 drafts |

### The ops test

The ops test checks each operation against the CPU backend. Neither backend can show all `ok`, for two reasons. Neither of them is a bug in the ROCm or Vulkan code.

- **On both backends:** three new lines, `moe nvfp4 1/3/12 rows vs ref`, say ERROR. The message is "the ROCm (Vulkan) backend needs FP8 or int4 experts".
  - NVFP4 is CUDA-only, so this refusal is by design.
  - The NVFP4 check in the shared core counts any error as a failure. That check is at `crates/squatchserve-core/src/conformance.rs` lines 478-482.
  - Its neighbour, the int4 check at lines 395-401, treats "needs FP8" and "not supported" errors as reported, not failed. The NVFP4 check has no such rule.
- **On Vulkan only:** there is one new line above its limit, `moe 12 rows vs ref` (78 of 6,144 elements off, largest relative error 1.51).
  - The whole "vs ref" block is new from cuda-speed. I ran halo-speed's ops test to compare, and it has no such lines.
  - This is the same rounding effect the Vulkan README already explains for `moe_experts 40 tokens`. The test's random FP8 experts amplify one bf16 rounding step, and 12 rows go through Vulkan's grouped expert path.
  - The 3-row line on the same path already shows 29 elements off, but stays within its limit.
  - The model suite, which is the real check, passes on Vulkan.
- **Otherwise:** the three halo-speed Vulkan MoE exceptions are unchanged. Every other line, including the new `linear_unary` and affine-weight checks, is `ok`.

### Rollback, 1, 2 and 3 drafts

The test forces rejected drafts at every position, then compares the DeltaNet state, the attention caches and the hyper-connection state with a sequence that only ever saw the kept tokens.

| | short prompt (18 tokens) | long prompt (2,302 tokens) |
|---|---|---|
| ROCm, 1 draft (kept 1 or 2 of 2) | exact, exact | exact, exact |
| ROCm, 2 drafts (kept 1-3 of 3) | exact ×3 | exact ×3 |
| ROCm, 3 drafts (kept 1-4 of 4) | exact ×4 | exact ×4 |
| Vulkan, 1 draft | exact, exact | exact, exact |
| Vulkan, 2 drafts | exact ×3 | exact ×3 |
| Vulkan, 3 drafts | exact ×4 | exact ×4 |

Every case gives the same state and the same logits.
- **Sparky's concern doesn't appear on Halo.** Sparky saw a slight difference in one DeltaNet head when 3 drafts were checked at once, with CUDA's forced replay. Halo shows no such difference, at any draft count.
- **The reason:** neither ROCm nor Vulkan has its own fused DeltaNet. Plain decoding and the replay use the same composed ops (`delta_rule` and the rest), so the two can't round differently.

### Greedy drafting

`mtp_drafting_matches_plain_greedy` compared 96 tokens after a short prompt and after a 3,500-token prompt. For 1, 2 and 3 drafts, on both backends, all 96 were the same as plain decoding.
- Rejected drafts appeared in every case, so the rollback was exercised.
- The 2-draft and 3-draft cases were run after my change below.
- The speed bench also checked the text after a short and a 2,048-token prompt, with exact weights for 1 to 3 drafts and q4 for 1 to 3 drafts. Every one said "text same as without MTP".

### Quality

The scores are identical to the halo-speed baselines, to every printed digit. Every mode answers 5/5 reference facts.

| | ROCm prose KL / top-1 | ROCm code KL / top-1 | Vulkan prose KL / top-1 | Vulkan code KL / top-1 |
|---|---|---|---|---|
| fp8 | 0.0393 / 90.7% | 0.0153 / 97.0% | 0.0421 / 90.0% | 0.0154 / 96.4% |
| q8 | 0.0333 / 92.2% | 0.0108 / 98.0% | 0.0317 / 91.9% | 0.0097 / 97.3% |
| q4 | 0.0528 / 90.5% | 0.0165 / 96.7% | 0.0538 / 90.1% | 0.0161 / 96.7% |

### Sampled drafting, statistical test

The test writes 6-token replies thousands of times with and without drafting, and checks that the token frequencies agree.

| | power check | 1 draft | 2 drafts | 3 drafts | smallest p-value (fails below) | time |
|---|---|---|---|---|---|---|
| ROCm, cap 1 (first run) | p = 1.2e-14 | pass | n/a | n/a | 0.099 (8.3e-5) | 20 min 41 s |
| Vulkan, cap 1 (first run) | p = 7.3e-10 | pass | n/a | n/a | 0.040 (8.3e-5) | 31 min 48 s |
| ROCm, cap 3 (after the fix) | p = 1.2e-14 | pass | pass | pass | 0.088 (2.8e-5) | 36 min 40 s |
| Vulkan, cap 3 (after the fix) | p = 7.3e-10 | pass | pass | pass | 0.016 (2.8e-5) | 58 min 47 s |

Both settings, temperature 1.0 and temperature 0.6 with penalties, pass at every draft count.

## Speed, halo-speed (before) and merge-dec6 (after)

The bench is the same as on night 2: 128 tokens written, middle of 2 runs, in tokens per second unless noted.

| | ROCm exact | ROCm q4 | Vulkan exact | Vulkan q4 |
|---|---|---|---|---|
| writing, short prompt, no drafting | 28.1 → 28.1 | 43.2 → 43.1 | 30.0 → 30.0 | 48.1 → 48.0 |
| writing, short prompt, 1 draft | 36.6 → 36.5 | 52.4 → 51.5 | 38.1 → 37.9 | 57.6 → 56.7 |
| writing after 2,048 tokens, no drafting | 25.4 → 25.4 | 37.2 → 37.2 | 28.7 → 28.7 | 44.7 → 44.7 |
| writing after 2,048 tokens, 1 draft | 34.6 → 33.9 | 48.5 → 47.7 | 36.8 → 36.7 | 56.6 → 56.0 |
| reading 2,048 tokens | 1.16 → 1.15 s | 1.23 → 1.21 s | 1.80 → 1.78 s | 1.73 → 1.72 s |
| reading 8,192 tokens | 5.7 → 5.7 s | 6.0 → 5.9 s | 11.3 → 11.3 s | 10.9 → 10.7 s |
| time to first token, short prompt | 0.27 → 0.27 s | 0.24 → 0.24 s | 0.31 → 0.31 s | 0.28 → 0.28 s |
| **first token with drafting, after 2,048 tokens** | **1.21 → 2.16 s** | **1.29 → 2.23 s** | **1.89 → 3.16 s** | **1.80 → 3.20 s** |

- **Writing and prompt reading:** every change is under 2%, which is normal run-to-run variation. Nothing dropped beyond it.
- **Loading:** q4 loads from the cache took 13.5 s (ROCm) and 11.2 s (Vulkan), against 7.0 s and 6.9 s. The extra time was in checking the cache file: 7.1 s and 5.0 s, against 0.8 s on night 2. That points to the 25 GB cache file no longer being in the page cache after an hour of other tests, not to slower code. The next Vulkan q4 load, straight after a ROCm one, took 7.1 s. Clearing the page cache to confirm this needs sudo, so I didn't.
- **Regression: time to first token with greedy drafting, after a long prompt.**
  - It is about 1 second slower on ROCm and 1.3 seconds slower on Vulkan.
  - Writing speed and the text are unaffected.
  - The cause is in the shared core, explained below.

### More drafts

The bench measured 2 and 3 drafts even though the old cap was 1. The text was the same as plain decoding every time, but more drafts are rarely faster:

| | 1 draft | 2 drafts | 3 drafts |
|---|---|---|---|
| ROCm exact, short / after 2,048 | 36.5 / 33.9 | 33.5 / 35.7 | 28.7 / 32.5 |
| ROCm q4 | 51.5 / 47.7 | 47.9 / 47.9 | 41.7 / 42.6 |
| Vulkan exact | 37.9 / 36.7 | 36.6 / 36.0 | 32.3 / 32.3 |
| Vulkan q4 | 56.7 / 56.0 | 54.3 / 55.8 | 46.5 / 47.7 |

The default of 1 draft stays the right setting.

### Sampled drafting speed

Measured on whole replies (256 tokens at most, temperature 1.0, top-p 0.95, top-k 20, thinking off), 3 replies each, with exact weights:

| | plain | 1 draft | drafts kept |
|---|---|---|---|
| ROCm, code reply | 28.0 | 40.3 (+44%) | 96% |
| ROCm, chat reply | 28.4 | 33.9 (+19%) | 65% |
| Vulkan, code reply | 29.8 | 41.3 (+39%) | 96% |
| Vulkan, chat reply | 30.2 | 34.9 (+16%) | 67% |

- Chat replies also gain on Halo, as on CUDA and unlike on the Studio. The chat replies are short (114 to 358 tokens over 3 replies), so their figures are rougher.
- The only tool for this measurement was CUDA-only (`crates/squatchserve-cuda/examples/sampled.rs`). I made a copy that works on any backend, `crates/squatchserve-server/examples/sampled.rs`. It is left **uncommitted** in the working tree, so it can't clash with the Studio's check. Commit it if it's wanted.

## What I fixed and pushed

**`1b001c5` "ROCm, Vulkan: invariant_rows 4 (up to 3 MTP drafts), checked on the Halo"**, pushed to `merge-dec6`.

- **What it changes:** it follows MERGE-CHECK step 5, and is two lines plus a doc comment in the ROCm and Vulkan crates. With the old value of 2, the server allowed only 1 draft per step on Halo. Now it allows up to 3.
- **Defaults are unchanged:** 1 draft for greedy and 1 for sampled requests.
- **Checks before the commit:**
  - greedy drafting test with 1-3 drafts on both backends;
  - rollback with 1-3 drafts on both;
  - sampled statistical test with 1-3 drafts on both;
  - bench text check with exact and q4 weights.
- **Reviews:**
  - Security found no issues. Clients can't choose the draft count: it comes only from server flags and environment variables, capped at 7. The 4-row kernels check their row bounds.
  - The audit found every 1-4-row path row-independent. It found the first version of the comment overstated what was tested, and I corrected it. It also noted that q8 and fp8 at 3-4 rows match by reading the kernels, not by a run. The q4 bench did run them.
- **Rebase:** the commit was rebased on the Studio's `ceb722d`, which only adds a Metal test. The Metal crate still builds and tests on Linux.

**Shared docs left alone, to avoid clashing with the Studio.** They still say ROCm/Vulkan use `invariant_rows() = 2`, or "ROCm/Vulkan 1 until Halo checks more". Suggested edits for whoever closes the merge:

- `rust/MERGE-CHECK.md` lines 52-54, 154 and 487: ROCm/Vulkan are now 4 (1-3 drafts, checked on Halo).
- `rust/MERGE-CHECK.md` line 161: the sampled test now takes about 37 minutes on ROCm and 59 minutes on Vulkan, because it checks 1-3 drafts.
- `rust/HANDOFF.md` line 85: "ROCm/Vulkan 1 until Halo checks more" should read "ROCm/Vulkan up to 3".

## What the shared core needs (not changed here)

### 1. Greedy drafting computes the head's output layer for every prompt token (the slower first token)

- **What happens:**
  - `MtpDecoder::start` calls `flush_pending`, in `crates/squatchserve-core/src/spec.rs` around lines 200-215.
  - That runs `Model::mtp_step` over the whole prompt, through `mtp_run` (`crates/squatchserve-core/src/model.rs` lines 1704-1765).
  - `mtp_run` applies the full output layer (2,048 × 248,320) and an argmax to every row, at lines 1760-1764.
  - Only the last row's draft is used (`self.d1 = *am.last().unwrap()`).
- **The cost:** after a 2,048-token prompt, that is about 2.1 trillion operations of wasted work. It takes about 1 second on ROCm and 1.3 seconds on Vulkan, before the first token.
- **Who it affects:**
  - Halo's own code (halo-speed) ran the head's output layer only where needed, which is why its first token came about 0.05 s after the prompt.
  - The sampled path already does the right thing: `mtp_step_logits` takes only the last row.
  - CUDA pays the same cost, only faster.
- **The fix:**
  - In `flush_pending` (and anywhere else only the last row is needed), keep running the head's layers on all rows, since the MTP caches need them.
  - But copy out only the last row before `hc_read(&mtp.mixer, ..)`, the output layer and the argmax, as the `last_logits` branch already does. For example: an `mtp_step_last` variant, or a `last_only: bool` passed to `mtp_run`.
  - The verify step's catch-up calls, which need every row's argmax, stay as they are.

### 2. The NVFP4 ops check fails on every backend that doesn't do NVFP4

- **Where:** `crates/squatchserve-core/src/conformance.rs` lines 478-482.
- **The problem:** this check sends errors through `compare`, which marks any error as a failure. So ROCm's and Vulkan's correct refusal ("needs FP8 or int4 experts") turns `ops_match` red. The same will happen to Metal.
- **The fix:** match on the error first, as the int4 check does at lines 395-401. If `c.a.moe(..)` returns an error containing "needs FP8" or "not supported", push an `ok: true` result carrying the message. The report already prints those as "skipped".

### 3. Smaller points from the audit (for later; nothing is wrong today)

- **No automated check that 4 rows equal each row alone on ROCm and Vulkan.** `conformance::batch_invariance` is only called from the CUDA tests, and it ends with an NVFP4 case these backends refuse. Making it skip refused formats, and calling it from the ROCm and Vulkan tests, would turn today's evidence (bench text and drafting tests) into a direct check.
- **The value 4 rests on two quiet assumptions:**
  - `top_k × 4 ≤ ROUTE_GEMV_MAX` (64). This holds for this model, where top_k is 8.
  - `k % 8 == 0`.

  The doc comment now says so. A model with more experts per token would need this rechecked.
- **Vulkan's bf16 GEMV adds with `acc += x*w`,** so whether the multiply and add are fused is left to the driver, separately for each kernel variant. They agree on this driver. An explicit `fma`, as the quantized kernels use, would make that certain.

## Timing

- **Setup, build, unit and ops tests:** about 5 minutes.
- **First model test pass:**
  - reference suite, rollback, drafting and quality on both backends: 12 minutes;
  - sampled tests: 52 minutes;
  - benches and sampled speeds: 12 minutes.
- **After the change:**
  - greedy drafting reruns: 2 minutes;
  - sampled reruns: 1 hour 35 minutes;
  - q4 bench with 2-3 drafts: 3 minutes.
