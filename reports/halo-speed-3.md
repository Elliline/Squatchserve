# Halo speed push 3 (branch `halo-speed-3`)

Halo (Radeon 8060S, gfx1151, 128 GB, Fedora 44, kernel 7.3.7), Qwen4-35B-A3B
with the q4 weight mix, December 6, 2026. Branch `halo-speed-3` is cut from
tag `rust-core-2026-12-06` (5a4eb04) and pushed. It is **not** merged into
rust-core.

## The short version

- **200 tokens/s is out of reach on Halo for this model.** That holds even
  in theory. Memory bandwidth caps plain writing at about **72 tokens/s**.
  The MTP head's second and third drafts are mostly wrong, so drafting tops
  out around **95–100 tokens/s on code and 85–90 on chat**, even with
  perfect kernels. The "110–120 plain" figure in the brief assumed every
  weight is 4-bit. In the q4 mix only the experts are 4-bit, and a token
  reads about 3.15 GB, not about 1.5 GB.
- **Best speeds now vs before:** code with 1 draft, Vulkan 64.5 tokens/s (was 63.3) and ROCm 57.8 (was 56.2); chat with 1 draft, ROCm 54.5 (was 52.9); plain Vulkan 48.3 (was 48.0), ROCm 43.9 (was 42.8). See §7. The one change
  that shipped, fusing each linear with the elementwise ops after it, gave
  ROCm about 3% and Vulkan about 1%. Three other ideas were measured and
  dropped because they were no faster or slower.
- **The Vulkan rounding issue is fixed.** The 4 flagged MoE lines came from
  the kernels' arithmetic, not from tolerance. Vulkan `ops_match` passes
  with no tolerance changes.

## 1. Cleanup

**(a) Vulkan `ops_match` flagged 4 MoE lines.** MERGE-CHECK said 3.

- **Cause: real arithmetic, not summation order.** I checked stage by stage,
  bit for bit, against the CPU. The gate and up outputs were identical, but
  swiglu still differed in 3–4 values per expert.
  - RADV turns GLSL `exp` into `exp2(x · log2 e)` and `/` into
    reciprocal × x. Both are a few ulps off.
  - That flipped the bf16 rounding of `rb(silu(g))` for about 1 value in
    5,000.
  - The experts' down projection (random FP8 weights that mostly cancel out)
    then magnified each flip into a flagged line.
- **Fix:** I wrote our own `exp_acc` and `div_rn` and used them in silu,
  sigmoid and routing:
  - `exp_acc`: Cody-Waite range reduction plus a degree-7 polynomial.
  - `div_rn`: Newton-corrected division. The audit review later hardened it
    to two corrections, correct −0 and NaN/inf handling, and scaling of very
    large divisors.
- **No tolerance was changed.** Every Vulkan `ops_match` line is now "ok",
  and the MoE lines match ROCm's numbers.
- **New exhaustive test.** `silu_sigmoid_match_the_cpu_everywhere` runs
  every normal bf16 input.
  - Sigmoid matches the CPU everywhere.
  - Silu differs only for |x| < 2^-124. There the float32 result is a
    denormal, which the GPU flushes to zero.
- **Vulkan quality baselines re-recorded** (`tests/quality/baselines.json`,
  Vulkan section only):
  - The fix moved Vulkan's own exact model (bf16 prose perplexity 4.7649 →
    4.7760), and the lossy formats are scored against it.
  - KL stayed within its limit and top-1 went up for every format.
  - fp8 and q4 prose perplexity rose 0.9–1.0%, above the 0.5% check. The
    rerun gave identical numbers, so this is not noise. The baseline was
    re-recorded because its reference itself had changed.
  - The audit's stricter division moved it once more, so it was re-recorded
    a second time (§8).
- MERGE-CHECK.md is updated.

**(b) MERGE-CHECK's Studio command.** Metal `ops_match` now runs without
`--ignored` and expects `2 passed` (commit 52fc0bd).

## 2. Measured bandwidth and the real ceilings

**Bandwidth** (`examples/bandwidth.rs`): one-row linears over about 2 GB of
weights, best of 3.

| weight read | Vulkan | ROCm |
|---|---|---|
| large bf16 (qkv, lm_head) | 229–234 GB/s | 236–246 GB/s |
| large int8 (q4 mix dense layers) | 198–217 GB/s | 190–205 GB/s |
| one expert, 512×2048 / 2048×512 | 100–180 GB/s (8–16 µs per call) | similar |
| tiny (32×2048, router) | 2–7 µs per call | 3–7 µs per call |

Halo's LPDDR5X-8000 on a 256-bit bus peaks at 256 GB/s in theory. **About
235 GB/s is the real ceiling.**

**Bytes per token, q4 mix:** about 3.15 GB of weights.

| part | per token |
|---|---|
| experts (8 per layer) | 0.77 GB |
| shared experts | 0.13 GB |
| router | 0.04 GB |
| attention and DeltaNet projections | 1.34 GB |
| hyper-connection mixes | 0.35 GB |
| output layer (int8) | 0.52 GB |
| DeltaNet state, read and written | 0.13 GB |

That totals about 3.28 GB, so **plain writing tops out at about 72 tokens/s**
at 235 GB/s, or 78 at the theoretical 256. Today Vulkan writes 48 tokens/s
(67% of that) and ROCm 44.

**Where a plain Vulkan step goes** (`examples/vkgaps.rs`, GPU timestamps):

- 91% is inside kernels (18.9 ms) and 9% is between dispatches (2.0 ms;
  about 1,550 dispatches at 1.3 µs each).
- The int8 GEMVs alone take 12 ms at about 200 GB/s.
- What remains is a long tail of small kernels, each limited by latency.

**With drafting.** A verify pass checks the drafts plus one more token. The
tokens it produces were measured at the tag:

| drafts | code (greedy) | chat (greedy) |
|---|---|---|
| 1 | 1.92 per pass (92% of drafts kept) | 1.59–1.82 (59–82%) |
| 2 | 2.38 | 1.75 |
| 3 | 2.66 | 1.84 |

The ceilings that follow:

- **No ceiling:** if verifying and drafting cost nothing beyond a plain
  pass, the best case would be 72 × 2.66 = **191 tokens/s on code** and
  about 130 on chat.
- **Realistic, bandwidth-bound:**
  - **What a pass costs.** Checking 2 rows reads about 0.7 GB more than one,
    because the second token's experts are mostly different (measured, see
    §4). Each draft also costs one MTP-head pass, about 0.6 GB including its
    0.5 GB output layer. A 1-draft pass therefore moves about 4.6 GB, about
    19.6 ms at 235 GB/s.
  - **The result:** about **98 tokens/s on code** and **82–93 on chat**.
    More drafts don't help: 2 drafts on code come to about 94.
- **So 200 tokens/s is not reachable on Halo for this model at q4.** Only a
  much better draft head, or much smaller weights, would change that.

## 3. RADV unified heap (`radv_enable_unified_heap_on_apu=true`)

- **Speed:** the same as without it in every cell, within ±0.5 tokens/s.
  Examples: code 48.0 / 63.3 tokens/s, chat 48.1 / 49.8, prompt 1,206
  tokens/s at 2,048.
- **Stability:** no errors over the full speed grid, the bandwidth sweep and
  the bench.
- **Heap:** Vulkan sees one **134.7 GB heap instead of 89.8 GB**, so larger
  models fit. Because 134.7 GB is more than the 123 GB of RAM, the memory
  guard matters more.
- **How to use it:** it is documented in the Vulkan README as a launcher
  setting, e.g. `radv_enable_unified_heap_on_apu=true squatchserve-server …`.
  Do not set it system-wide.

## 4. What each change gave

Each change was measured on its own: 3 runs, middle value, the night-2
prompts. The full grids are in `~/reports/halo-speed-3-logs/<step>/`.

| change | result | kept? |
|---|---|---|
| **Fused GEMV + elementwise chain** (`linear_unary`). The hyper-connection and shared-gate chains run in the GEMV's store, removing about 290 dispatches per token. Bit-identical to separate dispatches: 480 cases per backend, plus the 2–4-row invariance test. | ROCm +2.5–3% in every cell (plain code 42.8 → 43.9, 1 draft 56.2 → 57.8), verify −1 ms. Vulkan plain +1% (48.0 → 48.4), 1 draft code 63.3 → 65.2. | **yes** |
| **Multi-token verify for experts.** Each expert's weights read once for all routes using it (up to 4), each row's arithmetic unchanged. Bit-exact (invariance tests passed). | **Slower:** Vulkan plain 48.4 → 46.3, 1 draft 65.2 → 61.3; ROCm plain 43.9 → 41.4. Adjacent tokens rarely share experts, and the heavier kernel cost more than it saved (FP8 expert GEMV 42 → 52 µs alone, 79 → 97 µs with 2 rows). | no |
| **No zero-fill in verify checkpoints.** About 60 needless 2 MB fills per verify pass (a core change). | No measurable change (verify 2 rows 28.18 → 28.20 ms). | no (a shared-core change isn't worth it for nothing) |
| **Rank-based top-8 routing** (one pass instead of 8 rounds with barriers). Bit-exact. | Vulkan `moe_route` slower (14.9 → 20.3 µs); ROCm ±0. | no |

The dense layers already read each weight once for up to 8 rows: that is
`gemv_n*` / `qgemv*_n*` at the tag. So multi-token verify was already in
place everywhere except the experts, and grouping the experts didn't pay.

**Not done, and why:**

- **Recording Vulkan command buffers once and replaying them.** Gaps between
  dispatches are only 2.0 ms of 20.9, so replaying would save 1–2 ms at
  most.
- **HIP graphs.** ROCm launch overhead looks similar. Both are left in
  "what's left".
- **A measured no-go: dropping barriers.** A test build without them lost
  the device, so independent dispatches need real dependency tracking.

## 5. Drafting depth

**One draft is the fastest setting in every cell, on both backends, for
code and chat, greedy and sampled.** Two drafts cost 3–15% and three cost
10–25%, because the head's later drafts are mostly rejected (see §2). The
default stays at 1.

At the tag, the 4-draft bench (`--mtp 4`, above the cap of 3) gave Vulkan
41.0 and ROCm 35.9 tokens/s: slower than plain.

## 6. Vulkan prompt reading (cooperative matrices)

The cooperative-matrix path (`VK_KHR_cooperative_matrix`, fp16 matrix units
with exponent scaling) was already in place at the tag. Its gain, on vs
`SQUATCHSERVE_VK_COOPMAT=0`:

| prompt | without | with | gain | ROCm (WMMA) |
|---|---|---|---|---|
| 512 tokens | 531 tok/s | 819 | 1.54× | 938 |
| 2,048 | 879 | 1,195 | 1.36× | 1,718 |
| 8,192 | 640 | 761 | 1.19× | 1,420 |

Time to first token on a short prompt falls from 0.50 s to 0.32 s.

At 2,048 tokens Vulkan is still 1.4× slower than ROCm:

| part | Vulkan | ROCm |
|---|---|---|
| experts | 659 ms | 411 ms |
| attention | 368 ms | 159 ms |
| hyper-connection mixes | 429 ms | 232 ms |

Retuning those GEMM and attention tiles is the next prefill job.

## 7. Before and after

q4 mix, tokens/s, middle of 3 runs, night-2 prompts. "Before" is the tag
(5a4eb04) and "after" is the branch head, measured the same way on the same
night. Full grids: `~/reports/halo-speed-3-logs/{baseline,final-speed}/`.

**Vulkan**

| cell | before | after | change |
|---|---|---|---|
| greedy code, plain | 48.0 | 48.3 | +0.6% |
| greedy code, 1 draft | 63.3 | **64.5** | +1.9% |
| greedy code, 2 / 3 drafts | 60.3 / 55.3 | 62.4 / 57.5 | +3–4% |
| sampled code, plain / 1 draft | 47.7 / 62.8 | 48.2 / 63.8 | +1–2% |
| greedy chat, plain | 48.1 | 48.4 | +0.6% |
| greedy chat, 1 draft | 49.3 | 54.8 | (different text, see below) |
| sampled chat, plain / 1 draft | 47.9 / 52.8 | 48.2 / 50.6 | (different text) |
| prompt, 512 / 2,048 tokens | 822 / 1,207 | 823 / 1,196 | ±1% |
| time to first token | 0.324 s | 0.321 s | same |
| verify 1 / 2 / 4 rows + rollback | 21.0 / 28.4 / 38.2 ms | 20.9 / 28.2 / 38.0 ms | −0.2 ms |

**ROCm**

| cell | before | after | change |
|---|---|---|---|
| greedy code, plain | 42.8 | 43.9 | +2.6% |
| greedy code, 1 draft | 56.2 | **57.8** | +2.8% |
| greedy code, 2 / 3 drafts | 52.5 / 48.1 | 53.7 / 49.2 | +2% |
| sampled code, plain / 1 draft | 42.7 / 56.0 | 43.8 / 57.8 | +2.6–3.2% |
| greedy chat, plain / 1 draft | 43.2 / 52.9 | 44.3 / **54.5** | +2.5–3% |
| sampled chat, plain / 1 draft | 43.0 / 49.0 | 44.2 / 50.5 | +2.8–3.1% |
| prompt, 512 / 2,048 tokens | 938 / 1,718 | 941 / 1,724 | same |
| time to first token | 0.262 s | 0.261 s | same |
| verify 1 / 2 / 4 rows + rollback | 24.0 / 32.8 / 44.1 ms | 23.4 / 31.8 / 42.9 ms | −0.6 to −1.2 ms |

**Vulkan chat cells compare different texts.** The silu/sigmoid rounding fix
changed Vulkan's chat answers. Greedy chat is now 42 tokens per run instead
of 35, close to ROCm's 41, and sampled chat is 114 instead of 161. Drafting
speed on chat depends on how predictable the text is, so the Vulkan chat
drafting rows (+11% greedy, −4% sampled) are mostly the text changing, not
speed. The plain rows (+0.6%) and the verify times are the honest
comparison. Code text is unchanged on both backends (same token counts, and
greedy drafting still matches plain decoding).

**Best now:** code with 1 draft, Vulkan 64.5 (was 63.3), ROCm 57.8 (was
56.2). Chat with 1 draft, ROCm 54.5 (was 52.9). Plain decoding is Vulkan 48.3
and ROCm 43.9, which is 67% and 61% of the 72 tokens/s bandwidth ceiling.

## 8. Tests

All on Halo at 140554b (the code as pushed; later commits change only the
Vulkan baselines, the README and this report), Rust tests with
`--test-threads=1`, one model at a time. Logs: `~/reports/halo-speed-3-logs/final/`.

| test | Vulkan | ROCm |
|---|---|---|
| unit tests, whole workspace except CUDA/Metal | 122 passed (shared) | |
| `ops_match` vs the CPU | pass, 181 lines ok, no tolerance changed | pass, 181 ok |
| `silu_sigmoid_match_the_cpu_everywhere` (new) | pass | (Vulkan only) |
| `linear_unary_fused_matches_separate` (new, bitwise) | pass | pass |
| `small_batches_are_batch_invariant` (2..=`invariant_rows`, bitwise; now with int4 experts and fused chains) | pass | pass |
| `reference_suite` | pass | pass |
| `mtp_rollback_restores_state` | pass | pass |
| greedy drafting = plain (1–3 drafts, every token) | pass | pass |
| sampled drafting statistical test (smallest p, limit 2.8e-5) | pass, 0.088 | pass, 0.129 |
| quality vs `baselines.json`, every mode | pass after re-record (below) | pass, unchanged baseline |
| `cargo check` CUDA / Metal | ok / ok (crates unchanged since the tag) | |

- **First unit-test run failed to build:** the new `vkgaps` example needs
  the `vulkan` feature. Fixed in 140554b (`required-features`), then all 122
  passed.
- **Vulkan quality failed once more in the final run, and was re-recorded
  again (b8dc99a).** The audit's correctly rounded `div_rn` moved Vulkan's
  exact bf16 model a second time (prose ppl 4.7760 → 4.7474).
  - Four scores went just past the limits: fp8 code KL 0.01480 vs 0.01385
    and top-1 97.00% vs 97.52%; q8 code KL 0.01067 vs 0.00986; q8 prose
    top-1 92.07% vs 92.66%.
  - Every one of these matches ROCm's numbers for the same format (0.01527,
    97.00%, 0.01078, 92.17%), and others improved (q4 code top-1 96.87% →
    97.78%).
  - Two runs gave identical numbers.
  - **Judgement for review:** this is the reference moving, not the
    quantized formats getting worse. The re-record is its own commit, so it
    is easy to question or revert.
  - The rerun against the new baseline passes (`final/vulkan-quality-final.log`).
- **CUDA on Halo:** there is no nvcc, so `cargo check -p squatchserve-cuda`
  ran with a stand-in `NVCC` that writes an empty PTX file. It type-checks
  with the 2 warnings already present at the tag. CUDA and Metal sources are
  unchanged (`git diff rust-core-2026-12-06 -- crates/squatchserve-cuda
  crates/squatchserve-metal` is empty).

## 9. What's left

- **The real limit is bytes per token** (§2). The biggest remaining levers
  change the model's footprint, not the kernels:
  - An int4 output layer for the MTP head only: drafts are verified anyway,
    and it would save about 0.25 GB per draft.
  - 4-bit hyper-connection and attention projections, if the quality check
    allows it.
- **Kernel efficiency:** plain Vulkan is at 67% of the bandwidth ceiling.
  The GEMVs already run at 85–90%. The rest is about 900 tiny dispatches
  per token (norms, mixes, routing, combine), each limited by latency.
  Fusing hc_read (norm + 3 linears + mix) into one or two kernels, and
  moe_route + combine, is worth about 1–2 ms per token.
- **Verify cost:** checking 2 rows costs 1.35× one row (Vulkan 28.2 vs
  20.9 ms). That's about 5 ms more, mostly the second token's own experts,
  which can't be shared (§4).
- **Vulkan prefill vs ROCm** (§6).
- **ROCm still uses the HIP `expf` and IEEE `/`** in silu, sigmoid and
  routing. They are accurate and its `ops_match` passes. Vulkan now uses
  its own `exp_acc` and `div_rn`. The two backends may differ by an ulp in
  rare cases.

## 10. Notes for the Studio and Sparky

- **One shared-core change, test code only:**
  `conformance::batch_invariance` now also checks int4 experts through
  `moe_routed` and `linear_unary`. A backend that refuses int4 experts is
  reported, not failed. CUDA's `small_batches_are_batch_invariant` calls
  it, so **Sparky: rerun it**. It should pass, since CUDA refuses int4 and
  `linear_unary` falls back to the default.
- **Bandwidth arithmetic for your pushes:** measure bytes per token for your
  weight mix first. On Halo the q4 mix moves 3.15 GB per token, and
  "q4 = 1.5 GB" was the wrong assumption.
- **MTP drafting:** the head's acceptance falls off fast after the first
  draft on every backend: about 92% → 69% → 55% on code, about 59% → 38% →
  28% on chat. Unless your verify pass costs nearly the same as one row,
  one draft will be the fastest setting for you too.
- **Grouping routes by expert in a verify pass did not pay on Halo.** Before
  spending time on it, check how often consecutive tokens share experts
  with your router.
- **Fusing an elementwise chain into a GEMV's store is bit-exact** as long
  as you round to bf16 first and between ops, exactly as a separate unary
  launch does. It paid 3% on ROCm, where launches cost more.
- **New tools in `crates/squatchserve-server/examples`:** `speed3`,
  `bandwidth`, `verifycost`, and `vkgaps` (Vulkan only).
