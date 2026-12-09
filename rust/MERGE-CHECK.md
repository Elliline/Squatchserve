# merge-speed-2026-12-09: what was checked

Branch `merge-speed-2026-12-09` is `rust-core` (5a4eb04) plus
`sparky-speed-4` (c60ddd2, CUDA + the MXFP8 loader), `halo-speed-3`
(b6c1ec0, ROCm + Vulkan) and `studio-speed-4` (b7bef1a, Metal + adaptive
drafting), merged on Sparky with no conflicts. Results and speeds:
`~/reports/squatchserve-merge-2026-12-09.md` on Sparky.

New shared checks that now reach other backends:
- `conformance::run` gained Sparky's `linear mxfp8`, `linear_unary mxfp8`
  and `mxfp8 e8m0` lines: run `ops_match` on ROCm, Vulkan and Metal.
- `conformance::batch_invariance` gained Halo's int4-expert and
  `linear_unary` cases: run `small_batches_are_batch_invariant` on CUDA.
- Metal drafts adaptively by default (up to 3).

**Still to run on Sparky** (the GPU was held by the agent server on
2026-12-09, so no CUDA test could create a context): `ops_match_the_cpu_backend`,
`small_batches_are_batch_invariant`, `native_kernels_match_portable`, then the
model tests one at a time, and the speed set:

```
cd ~/projects/Squatchserve/rust
cargo test --release -p squatchserve-cuda --test reference -- --ignored --test-threads=1 ops_match_the_cpu_backend small_batches_are_batch_invariant native_kernels_match_portable
```

The merge-dec6 notes below are kept for their history.

---

# merge-dec6: checks for Halo and the Mac Studio

Branch `merge-dec6` (github.com/Elliline/Squatchserve) is `rust-core` plus
the three speed branches, merged on Sparky on 2026-12-06:

1. `cuda-speed` (e47a9f6): CUDA speedups, NVFP4, batched decoding, the
   batching `Scheduler`, `--ple-prefetch`, the CUDA test lock.
2. `halo-speed` (5cc1d96): ROCm + Vulkan speedups, weight formats
   (`--weights fp8|q8|q4`) and the weight cache, the quality check, the
   MTP rollback test.
3. `studio-metal-speed` (8a1c845): the Metal backend, MLX/Unsloth 4-bit
   checkpoints, `--mtp-dir`, device routing / `linear_unary` /
   `attention_topk` trait methods, speculative sampling.

Sparky built and tested everything it can (CUDA, CPU, server; ROCm,
Vulkan and Metal are type-checked on Linux; Metal's own backend file only
compiles on macOS). This file is what Halo and the Studio must run before
`merge-dec6` goes into `rust-core`. It is written so a Claude Code session
on that machine can follow it alone.

**Rules on every machine** (same as Sparky's):
- If anything asks for a password, sudo password or passphrase: stop and
  ask the user. Install nothing system-wide.
- Only one process with the model loaded at a time. Run model tests with
  `--test-threads=1`. Don't run the CPU reference suite while anything
  else uses the model or GPU.
- Don't push to `rust-core` or `main`. Commit fixes to `merge-dec6` (or a
  branch from it) and push that.

---

## Recheck after the fixes (2026-12-06, short)

Halo's and the Studio's first runs of this file found three problems in
the shared core. They are fixed on `merge-dec6` (commit d8cf1cb and
later; see "Sparky's results after the fixes" at the end):

1. The MLX 4-bit model didn't load ("shared_expert_gate ... shape
   [1, 512], expected [1, 2048]"): `Loader::linear_exact` now reads MLX's
   packed weights, as `Loader::linear` does.
2. `ops_match_the_cpu_backend` failed on non-CUDA backends only on the
   three "moe nvfp4" lines. Each backend now says whether it runs NVFP4
   experts (`Backend::supports_nvfp4_experts`: CUDA and CPU yes, ROCm,
   Vulkan and Metal no). On a "no" backend the comparison is skipped and
   the test checks instead that the backend refuses NVFP4 experts (one
   line, "moe nvfp4 vs ref ... skipped: the <name> backend doesn't
   support NVFP4 experts (CUDA runs them)"). It no longer matches each
   backend's error wording (the first try, in b10fea5, did, and missed
   ROCm's, Vulkan's and Metal's own messages).
3. With drafting on, the first word after a long prompt came about a
   second late: the draft head ran its full output layer over every
   prompt row. Now it runs only for the last row.

If your machine already passed the rest of this file, only the checks
below are needed. Same rules as above: one model load at a time,
`--test-threads=1`, stop and ask if anything wants a password, no pushes
to `rust-core` or `main`.

First, on either machine:

```
cd ~/projects/Squatchserve
git fetch origin
git checkout merge-dec6
git reset --hard origin/merge-dec6     # only if you have no local commits to keep
git log --oneline -3                   # must include "conformance: skip NVFP4 by backend capability, not error text"
cd rust
cargo test --release -p squatchserve-core linear_exact   # the new loader test
```

Expected: `linear_exact_uses_mlx_packed_weights_and_keeps_plain_ones ... ok`.
(If `git reset --hard` would throw away commits of yours, merge instead:
`git merge origin/merge-dec6`.)

### Studio recheck (about 15 minutes)

```
cargo build --release -p squatchserve-metal --all-targets
export SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8
M4=~/models/Qwen4-35B-A3B-MLX-4bit
B="cargo run --release -p squatchserve-metal --example bench --"
```

1. **The MLX 4-bit model loads and talks** (fix 1):
   `$B $M4 chat "Write two sentences about the sea." 64`
   Expected: two sensible sentences, then "... prompt tokens, first token
   after ... s". Before the fix it stopped while loading with the
   `shared_expert_gate` shape error.
2. **Metal op test** (fix 2):
   `cargo test --release -p squatchserve-metal ops_match -- --nocapture --test-threads=1`
   (no `--ignored`: on macOS the Metal op tests are ordinary tests, so
   `--ignored` runs 0 of them and passes without checking anything.)
   Expected: `test result: ok. 2 passed` (`ops_match_the_cpu_backend` and
   `mlx_quantized_ops_match_the_cpu_backend`). One line `moe nvfp4 vs ref` says
   "skipped: the metal backend doesn't support NVFP4 experts (CUDA runs
   them)" (not ERROR). Every other line "ok", as before.
3. **4-bit tolerance** (the Studio's quality check, 4-bit vs FP8):
   two runs, one model at a time (the first saves FP8's logits):
   ```
   Q="cargo run --release -p squatchserve-metal --example quantcheck --"
   $Q ~/models/Qwen4-35B-A3B-FP8 /tmp/fp8-logits.bin
   $Q $M4 /tmp/fp8-logits.bin compare
   ```
   Expected as on studio-metal-speed: top-1 agreement 94.5-96.4%, mean KL
   0.03-0.045 nats, perplexity 1.17 (FP8) vs 1.19-1.21 (4-bit).
4. **First word with 1 draft after 2,048 tokens** (fix 3):
   `SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 speed 2048 128 1`
   and, for comparison, without drafting: `$B $M4 speed 2048 128`.
   Expected: "first token after" about 2.5 s with 1 draft (it was 3.1-3.3 s
   before the fix; plain is about 2.5 s), peak memory back to about 5 GB
   (was 7.3 GB), and writing speed as before the fix.
5. Optional, if time allows: `mtp_drafting_matches_plain_greedy` (FP8)
   from step 3 of the Studio section; it must still say "same as plain"
   for 1-3 drafts.

Write the results to `~/reports/merge-dec6-studio-recheck.md`. If all
four pass, the Studio side is ready for rust-core.

### Halo recheck (about 15 minutes)

```
cargo build --release -p squatchserve-server --features rocm,vulkan
cargo build --release -p squatchserve-rocm -p squatchserve-vulkan --tests
export SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8
```

1. **Op tests** (fix 2), one at a time:
   ```
   cargo test --release -p squatchserve-rocm ops_match -- --ignored --nocapture --test-threads=1
   cargo test --release -p squatchserve-vulkan ops_match -- --ignored --nocapture --test-threads=1
   ```
   Expected: one `moe nvfp4 vs ref` line saying "skipped: the rocm (or
   vulkan) backend doesn't support NVFP4 experts (CUDA runs them)".
   ROCm and Vulkan: `test result: ok`, every line "ok"; no NVFP4
   failure. (Vulkan used to flag 4 MoE lines, not the 3 this file said:
   `moe_experts 40 tokens`, `moe_routed 1 tokens`, `moe_routed 40 tokens`
   and `moe 12 rows vs ref`. Fixed on halo-speed-3: they came from GLSL's
   inexact `exp` and `/` in silu, see the Vulkan README.)
2. **First word with 1 draft after 2,048 tokens** (fix 3), each backend
   on its own:
   ```
   cargo run --release -p squatchserve-server --features rocm,vulkan --example bench -- \
     ~/models/Qwen4-35B-A3B-FP8 --backend rocm --weights bf16 --mtp 1
   cargo run --release -p squatchserve-server --features rocm,vulkan --example bench -- \
     ~/models/Qwen4-35B-A3B-FP8 --backend vulkan --weights bf16 --mtp 1
   ```
   Read the line "MTP 1 draft(s), after the 2,048-token prompt: ... time
   to first token X s; ... text same as without MTP". Expected: about
   1.2 s on ROCm (it was 2.2 s) and about 1.9 s on Vulkan (it was 3.2 s),
   writing speed as before, and "text same as without MTP" on both
   prompts.

Write the results to `~/reports/merge-dec6-halo-recheck.md`. If both
pass, the Halo side is ready for rust-core.

---

## What changed for your machine (read first)

**One drafting path.** Halo's `Generator`/`forward_ex`/`commit` and the
Studio's `forward_ext`/`Replay`/`mtp_forward`/`prefill_mtp`/`mtp_step*`
are gone. Every backend drafts through `spec::MtpDecoder`
(core/src/spec.rs):
- `Model::forward_verify` checks the drafts; `Model::rollback` undoes the
  rejected tail. DeltaNet states come back either from the backend's own
  per-token checkpoints (`Backend::native_deltanet_ckpt()`, CUDA only) or
  from the saved state plus a replay of the kept rows (`DnCkpt::Replay`,
  what Halo and the Studio both wrote). ROCm, Vulkan and Metal use the
  replay.
- Sampled drafting (the Studio's speculative sampling) is
  `MtpDecoder::step_sampled`, using `Model::mtp_step_logits` and
  `Model::forward_verify_logits`.
- `engine::Generator` (single sequence) is rebuilt on the engine's own
  decode state: `Generator::new(engine, room, &params)` drafts as the
  server would; `Generator::with_drafting(engine, room, Some(MtpOptions{..}))`
  drafts exactly as asked (tests, benches).
- A request drafts only while it runs alone, at most
  `Backend::invariant_rows() - 1` drafts per step. **ROCm, Vulkan and
  Metal: `invariant_rows() = 4` (up to 3 drafts).** ROCm/Vulkan were
  raised from 2 after Halo's check (step 5: greedy drafting exact with 1-3
  drafts, rollback exact); Metal was checked on the Studio. The defaults
  stay at 1 draft (Metal off).
- Defaults (`spec::default_drafts`): ROCm/Vulkan greedy 1, sampled 1;
  Metal 0 and 0; CUDA greedy 1, sampled 0. Flags: `--mtp N|aN` (=
  `--mtp-drafts`), `--mtp-sampled-drafts N`, `--no-mtp`; env
  `SQUATCHSERVE_MTP`, `SQUATCHSERVE_MTP_SAMPLED`.

**Backend trait** (core/src/backend.rs, fused.rs). New methods, each with
a default that composes existing ops: `unary_chain` (Halo),
`linear_unary` and `attention_topk` (Studio), `moe_routed` (Halo's
signature `(x, logits, experts, top_k, normalize) -> Tensor`; the default
calls `backend::moe_routed_host`), `native_deltanet_ckpt`,
`batch_invariant`, `invariant_rows`. The default `attention_indexed`
tries `attention_topk` first. Metal's `moe_routed` became
`moe_routed_device` (returns `Option`) plus a `moe_routed` that falls back
to the host routing.

**Weights.** `LinearWeight` has `Bf16`, `Fp8Block`, `Nvfp4` (CUDA only),
`Quant` (Halo's q8/q4; ROCm, Vulkan, CPU) and `Affine` (MLX; Metal, CPU).
Every backend returns a clear error for the ones it can't run. One
`Loader` does the weight cache (skipped for MLX files), the q8/q4/fp8
conversions, NVFP4, MLX affine weights and stacked experts, and
`--mtp-dir`.

**Tests now shared** in core/src/spec_check.rs:
`greedy_drafting_matches_plain` and `sampled_drafting_matches_plain`
(the Studio's chi-square test). The ROCm, Vulkan, Metal and CUDA test
files all call them (`mtp_drafting_matches_plain_greedy`,
`mtp_sampled_drafting_matches_plain_sampling`).

**Metal tests and examples** are wrapped so they compile everywhere: on
macOS they are exactly what they were, inside `mod mac` (examples) or
under `#![cfg(target_os = "macos")]` (tests/reference.rs).

---

## Halo (ROCm + Vulkan)

### 1. Get the branch and build (about 5 minutes)

```
cd ~/projects/Squatchserve            # or wherever the repo is on Halo
git fetch origin
git checkout -B merge-dec6 origin/merge-dec6
cd rust
cargo build --release -p squatchserve-server --features rocm,vulkan
cargo build --release --workspace --all-targets --exclude squatchserve-cuda --features squatchserve-server/rocm,squatchserve-server/vulkan
```

Expected: no errors. If the second line's feature syntax is refused, use
`cargo build --release --workspace --all-targets --exclude squatchserve-cuda`
and then the first line.

### 2. Unit and security tests (1-2 minutes)

```
cargo test --release --workspace --exclude squatchserve-cuda
```

Expected: every test passes (core 39 incl. 2 new spec_check unit tests,
server 80, CPU 1; ignored tests are skipped). The Metal crate compiles to
stubs here.

### 3. Ops against the CPU backend (seconds each, no model)

```
cargo test --release -p squatchserve-rocm ops_match -- --ignored --nocapture --test-threads=1
cargo test --release -p squatchserve-vulkan ops_match -- --ignored --nocapture --test-threads=1
```

Expected: ROCm and Vulkan all `ok` (`test result: ok`). Before
halo-speed-3, Vulkan flagged 4 MoE lines (`moe_experts 40 tokens`,
`moe_routed 1 tokens`, `moe_routed 40 tokens`, `moe 12 rows vs ref`);
they came from inexact silu arithmetic, fixed there (Vulkan README). The merge added conformance checks for the
`linear_unary` default and the Studio's affine weights (`run_affine`):
look for any new failing line and compare with the halo-speed run.

### 4. Model tests, one at a time (`SQUATCHSERVE_MODEL_DIR` = the FP8 folder)

Run each line on its own; each loads the model (about 39 GB).

```
export SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8
for crate in rocm vulkan; do
  cargo test --release -p squatchserve-$crate reference_suite -- --ignored --nocapture --test-threads=1
  cargo test --release -p squatchserve-$crate mtp_rollback_restores_state -- --ignored --nocapture --test-threads=1
  cargo test --release -p squatchserve-$crate mtp_drafting_matches_plain_greedy -- --ignored --nocapture --test-threads=1
  cargo test --release -p squatchserve-$crate quality_against_baselines -- --ignored --nocapture --test-threads=1
done
```

Expected, per backend:
- `reference_suite_*`: `RESULT: PASS`, 7/7 prompts (as on halo-speed).
- `mtp_rollback_restores_state`: 18/18 cases exact. **This now runs
  through the merged `forward_verify` + `rollback` (DnCkpt::Replay)
  instead of Halo's own Generator**, so it is the key check of the merged
  rollback on Halo. Watch for: the replay rebuilds the delta rule's
  inputs with the composed ops (`linear`, `deltanet_gates`,
  `conv1d_causal`, `delta_rule`), while plain decoding may use the
  backend's own fused `deltanet`. Where the two round differently, a
  rollback is off in the last bit. On CUDA (test-only replay, Sparky
  2026-12-06) exactly this showed up in 3 of 18 cases: one head of layer 38
  after a 4-row verify. Halo now verifies up to 4 rows (`invariant_rows()
  = 4` since step 5); its rollback test was exact for 1-3 drafts.
- `mtp_drafting_matches_plain_greedy`: "same as plain for 96 of 96
  tokens" for 1, 2 and 3 drafts on both prompts (with `invariant_rows()
  = 4`), and at least one rejected draft.
- `quality_against_baselines`: no "worse than the baseline" lines; KL and
  top-1 as in HANDOFF.md (q4 prose KL ~0.053, top-1 ~90%; 5/5 facts).

Then the statistical sampled-drafting test, once per backend (about 15-25
minutes each; it writes 6-token replies thousands of times):

```
cargo test --release -p squatchserve-rocm mtp_sampled_drafting_matches_plain_sampling -- --ignored --nocapture --test-threads=1
cargo test --release -p squatchserve-vulkan mtp_sampled_drafting_matches_plain_sampling -- --ignored --nocapture --test-threads=1
```

Expected: "power check ... p = " well below 0.001, then for each setting
"N drafts: X of Y drafts accepted; p-values by position ..." (N = 1, 2
and 3) with every
p-value above the printed limit (about 1.4e-4), and "smallest p-value".
A failure here means sampled drafting changes the output distribution on
that backend: do not merge; report it.

### 5. Can ROCm/Vulkan draft more than 1 token? (optional, 5 minutes)

The server bench now measures the draft count you ask for even above the
backend's limit, and says whether the text still equals plain decoding:

```
cargo run --release -p squatchserve-server --features rocm,vulkan --example bench -- \
  ~/models/Qwen4-35B-A3B-FP8 --backend rocm --weights bf16 --mtp 1,2,3
```

If "MTP 2 draft(s)" and "MTP 3 draft(s)" both say "text same as without
MTP" after both prompts, the 3- and 4-row kernels are row-independent:
set `invariant_rows()` to 4 in `crates/squatchserve-rocm/src/lib.rs`
(and likewise for Vulkan with `--backend vulkan`), rerun
`mtp_drafting_matches_plain_greedy` (it then checks 1-3 drafts), commit
to merge-dec6. If any says "differs", leave it at 2 and note it.
(Done on 2026-12-06: both backends are at 4, commit 1b001c5.)

### 6. Speed (compare with halo-speed, night 2)

```
cargo run --release -p squatchserve-server --features rocm,vulkan --example bench -- \
  ~/models/Qwen4-35B-A3B-FP8 --backend rocm --weights bf16 --mtp 1
cargo run --release -p squatchserve-server --features rocm,vulkan --example bench -- \
  ~/models/Qwen4-35B-A3B-FP8 --backend vulkan --weights bf16 --mtp 1
# and the same with --weights q4 (and q8 if there is time)
```

Previous numbers (halo-speed night 2, 128 tokens written, median of 2;
tokens/s unless noted). A result more than ~5% worse is a regression to
report (with the bench output):

| | ROCm bf16 | ROCm q8 | ROCm q4 | Vulkan bf16 | Vulkan q8 | Vulkan q4 |
|---|---|---|---|---|---|---|
| writing, short prompt, MTP off | 28.1 | 41.0 | 43.2 | 30.0 | 45.5 | 48.1 |
| writing, short prompt, MTP 1 | 36.6 | 47.1 | 52.4 | 38.1 | 56.7 | 57.6 |
| writing after 2,048 tokens, MTP off | 25.4 | 35.5 | 37.2 | 28.7 | 42.5 | 44.7 |
| writing after 2,048 tokens, MTP 1 | 34.6 | 45.9 | 48.5 | 36.8 | 52.8 | 56.6 |
| time to first token, short prompt | 0.27 s | 0.26 s | 0.24 s | 0.31 s | 0.29 s | 0.28 s |
| reading 2,048 tokens | 1.16 s | 1.27 s | 1.23 s | 1.80 s | 1.86 s | 1.73 s |
| reading 8,192 tokens | 5.7 s | 6.1 s | 6.0 s | 11.3 s | 11.2 s | 10.9 s |
| warm load (weight cache hit) | 8.2 s | 8.6 s | 7.0 s | 8.6 s | 7.9 s | 6.9 s |

Things the merge touched that could move Halo's numbers (check these
first if something got slower):
- The MTP step is now Sparky's `MtpDecoder` (drafting cost per step may
  differ from Halo's own Generator: compare "MTP 1" rows).
- MoE: the fused default now issues the shared expert's projections
  before the router (the Studio's order) and calls `moe_routed` with
  Halo's signature; ROCm/Vulkan's own `moe_routed` overrides are unchanged.
- The hyper-connection read uses `linear_unary` (default = `linear` +
  `unary_chain`), the DeltaNet gates are computed before the convolution,
  and the attention projections are all issued before their norms (the
  Studio's order). Same arithmetic, different launch order.

### 7. Report back

Write the results (pass/fail per test, the speed table filled in, any
`invariant_rows` change) to `~/reports/merge-dec6-halo.md` on Halo and
commit any fix to `merge-dec6`.

---

## Mac Studio (Metal)

Nothing below was compiled on Sparky except through the Linux stubs: the
real `crates/squatchserve-metal/src/metal.rs`, `tests/reference.rs` and
the examples were edited by hand. **Step 1 is the real compile check.**

### 1. Get the branch and build (about 3 minutes)

```
cd ~/projects/Squatchserve
git fetch origin
git checkout -B merge-dec6 origin/merge-dec6
cd rust
cargo build --release -p squatchserve-server --features metal
cargo build --release -p squatchserve-metal --all-targets
```

What was changed in the Metal crate (look here first if it doesn't
compile):
- `src/metal.rs`: the trait's `moe_routed` is now
  `fn moe_routed(&self, x, logits, experts, top_k, normalize) -> Result<Tensor>`;
  the old body moved to `MetalBackend::moe_routed_device` (an inherent
  method in the second `impl MetalBackend` block, same arguments as
  before, returns `Option`), and `moe_routed` falls back to
  `moe_routed_host`. New `invariant_rows() -> 4`. `linear_into`: new arms
  for `LinearWeight::Nvfp4` and `Quant` (error), and `vec_ok` is false for
  them.
- `tests/reference.rs`: the two MTP tests call
  `squatchserve_core::spec_check`; `chi2_tail`/`same_distribution` moved
  there; `LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }`.
- `examples/bench.rs`: `speed` with drafts uses
  `Generator::with_drafting` (the per-phase timings `dec.seconds` are gone;
  it prints drafts kept); `LoadOptions` gets `..Default::default()`.
- `examples/*.rs` are wrapped in `#[cfg(target_os = "macos")] mod mac`.

If something fails to compile, fix it in the smallest way, commit to
merge-dec6 with a message saying what and why.

### 2. Unit and op tests (about 1 minute)

```
cargo test --release --workspace --exclude squatchserve-cuda --exclude squatchserve-rocm --exclude squatchserve-vulkan
cargo test --release -p squatchserve-metal
```

Expected: all pass, including the Metal op tests against the CPU
(attention, GPU top-k `gpu_group_choice_matches_the_host`, and the
conformance run that now also checks `linear_unary`, affine weights and
`moe_routed` against the host routing bit for bit).

### 3. Model tests, one at a time

```
export SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8
cargo test --release -p squatchserve-metal reference_suite_metal -- --ignored --nocapture --test-threads=1
cargo test --release -p squatchserve-metal mtp_drafting_matches_plain_greedy -- --ignored --nocapture --test-threads=1
cargo test --release -p squatchserve-metal concurrent_dispatch_matches_serial -- --ignored --nocapture --test-threads=1
cargo test --release -p squatchserve-metal mtp_sampled_drafting_matches_plain_sampling -- --ignored --nocapture --test-threads=1
```

Then the drafting test on the 4-bit MLX files (their MTP head comes from
the FP8 folder):

```
SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-MLX-4bit SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-metal mtp_drafting_matches_plain_greedy -- --ignored --nocapture --test-threads=1
```

Expected:
- `reference_suite_metal`: `RESULT: PASS` on FP8 (about 40 s), as on
  studio-metal-speed.
- `mtp_drafting_matches_plain_greedy`: "same as plain for 96 of 96
  tokens" for 1, 2 and 3 drafts on the short and the 3,500-token prompt,
  on FP8 and on the 4-bit files. **This is the main check of the merged
  drafting on Metal** (it now goes through `MtpDecoder` and
  `Model::rollback`'s replay instead of the Studio's own code). The replay
  rebuilds the delta rule's inputs with the composed ops; if Metal's fused
  `deltanet` rounds differently, 2-3 drafts would show "differs" here (on
  CUDA the forced replay was off by one head in 3 of 18 cases at 4 rows).
  If so, set Metal's `invariant_rows()` to the largest count that passes
  and report it.
- `concurrent_dispatch_matches_serial`: passes.
- `mtp_sampled_drafting_matches_plain_sampling`: about 12 minutes; power
  check p well below 0.001; every p-value above the limit (0.001/36).

The 4-bit model against FP8 (the Studio's quality method):

```
Q="cargo run --release -p squatchserve-metal --example quantcheck --"
$Q ~/models/Qwen4-35B-A3B-FP8 /tmp/fp8-logits.bin             # FP8 run, saves its logits
$Q ~/models/Qwen4-35B-A3B-MLX-4bit /tmp/fp8-logits.bin compare  # 4-bit run, compares
```

Expected (studio-metal-speed): top-1 agreement 94.5-96.4%, mean KL
0.03-0.045 nats, perplexity 1.17 (FP8) vs 1.19-1.21 (4-bit).

### 4. Speed (compare with studio-metal-speed, night 2)

```
B="cargo run --release -p squatchserve-metal --example bench --"
M4=~/models/Qwen4-35B-A3B-MLX-4bit
$B $M4 speed 16 128           # short prompt, plain
$B $M4 speed 2048 128         # after 2,048 tokens
$B $M4 speed 8192 128
SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 speed 16 128 1     # greedy, 1 draft
SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 gen code 1.0 0.95 0 256 3
SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 gen code 1.0 0.95 1 256 3
SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 gen chat 1.0 0.95 0 256 3
SQUATCHSERVE_MTP_DIR=~/models/Qwen4-35B-A3B-FP8 $B $M4 gen chat 1.0 0.95 1 256 3
$B ~/models/Qwen4-35B-A3B-FP8 speed 16 128   # FP8
```

Previous numbers (studio-metal-speed, night 2, M5 Max, 4-bit MLX):

| | before |
|---|---|
| writing after a short prompt, plain | ~90 tok/s |
| writing after 2,048 or 8,192 tokens | ~77 tok/s |
| greedy, 1 draft, code | 93-96 vs 90 plain |
| sampled code reply, 1 draft (`gen code ... 1`) | 92-94 vs 87-88 plain |
| sampled chat reply, 1 draft | below plain (drafting costs on chat; default off) |
| reading 2,048 tokens | 2.5 s |
| reading 8,192 tokens | 11.6 s |
| FP8, writing plain | ~55 tok/s |

A result more than ~5% worse is a regression to report. What the merge
changed on the Metal path:
- Drafting is `MtpDecoder` (Sparky's), not the Studio's engine code: its
  verify computes the argmax on the device (greedy) or all-row logits on
  the host (sampled, same as before); the head's catch-up runs as one
  batch of the kept rows. Greedy drafting cost per step may differ.
- MoE routing goes through `moe_routed` -> `moe_routed_device` (the same
  kernel; the host fallback is Halo's `moe_routed_host`, which does what
  the Studio's fallback did).
- `hc_read`, the shared expert and the attention projections run through
  the fused defaults in core/src/fused.rs, which now carry the Studio's
  order and `linear_unary` uses. They should issue the same Metal work as
  before; if writing speed dropped, compare a `bench breakdown` with the
  night-2 one.

### 5. Report back

Write the results to `~/reports/merge-dec6-studio.md` on the Studio and
commit any fix to `merge-dec6`.

---

## Sparky's results (2026-12-06)

Everything below ran on Sparky (GB10, CUDA) one model load at a time under
the memory guard, with agentsrv stopped. "Before" = the cuda-speed build
(e47a9f6) measured in the same session; "after" = merge-dec6.

**Builds**: the whole workspace builds with all targets and the cuda, rocm
and vulkan features (Metal as stubs). The only warnings are two that were
already on cuda-speed.

**Unit tests**: core 39, server 80 (incl. 74 security), CPU 1: all pass.

**CUDA test file** (12 tests, 29 minutes): all pass.
- Batched decoding: batches of 2, 3, 4 and 8 identical to decoding alone.
- Greedy drafting, 1-3 drafts, short and 3,500-token prompts: identical
  to plain decoding in every case.
- Studio's sampled-drafting test: power check p = 1.6e-6; at 1, 2 and 3
  drafts, for both settings, every p-value is above the limit (smallest
  0.016, fails below 2.8e-5).
- Rollback: CUDA's own checkpoints exact in 18 of 18 cases. The forced
  replay (information only on CUDA) differs in 3 of 18: one head of layer
  38 after a 4-row verify (see Halo step 4).
- NVFP4 4-bit tolerance: PASS.
- Quality (FP8 path): prose KL 0.043, top-1 91.6%; code KL 0.014, top-1
  96.9%; facts 5/5. Recorded as the CUDA baseline.
- Reference suite: PASS. Scheduler late arrivals: identical to alone.
  Sampled drafting -> batched switch: identical to plain decoding.
- Ops vs CPU: pass (formats CUDA refuses are reported as "skipped").

**CPU reference suite** (alone, last): PASS, 7 of 7 prompts, 24 minutes; every per-prompt figure (matches, ties, largest logit difference) is the same as on cuda-speed.

**Speed, before -> after** (tokens/s unless noted):

| | before | after |
|---|---|---|
| FP8 writing, short prompt | 34.0 | 34.2 |
| FP8 writing after 2,048 tokens | 32.9 | 33.2 |
| FP8 reading 2,048 tokens | 1.14 s | 1.10 s |
| NVFP4 writing, short prompt | 35.3 | 35.4 |
| FP8 drafting, all prompts: plain / 1 / 2 / 3 drafts | 33.5 / 45.1 / 43.8 / 39.9 | 33.3 / 43.9 / 43.5 / 39.7 |
| NVFP4 drafting: plain / 1 draft | 35.3 / 47.9 | 35.0 / 47.8 |
| 1 / 2 / 4 / 8 users at once, total | 40.3 / 53.3 / 75.5 / 97.6 | 40.5 / 53.3 / 76.4 / 96.5 |
| 4 users, ~2,048-token prompts, total | 24.9 | 24.8 |
| 4 users, first token, ~2,048-token prompts | 4.67 s | 4.71 s |

All within run-to-run variation (FP8 1-draft: five of seven prompts within
1%, prose 44.3 -> 42.6).

**Sampled drafting on CUDA** (new; 5 replies of up to 256 tokens, top-k 20):

| reply | temperature / top-p | plain | 1 draft | drafts kept |
|---|---|---|---|---|
| code | 1.0 / 0.95 | 34.2 | 48.7 | 91% |
| code | 0.7 / 0.8 | 34.3 | 49.6 | 93% |
| chat | 1.0 / 0.95 | 34.6 | 43.9 | 70% |
| chat | 0.7 / 0.8 | 34.5 | 44.6 | 74% |

Unlike the Studio, chat replies also gain on CUDA. The CUDA default
stays at 0 sampled drafts (as on cuda-speed); `--mtp-sampled-drafts 1`
turns it on.

---

## Every conflict and how it was resolved

`cuda-speed` merged with no conflicts. `halo-speed` conflicted in 10
files, `studio-metal-speed` in 14.

### halo-speed into (rust-core + cuda-speed): 10 files

| File | Conflict | Resolution |
|---|---|---|
| core/src/model.rs | Two MTP implementations: Halo's `Generator` + `forward_ex`/`ForwardOpts`/`Undo`/`commit` and halo-style `mtp_forward`; Sparky's `forward_verify`/`rollback`/`mtp_step` + `spec::MtpDecoder`. Also `LoadOptions` (Halo `weights`, Sparky `ple_prefetch`), the loader (Halo quant + weight cache, Sparky NVFP4). | Kept Sparky's drafting (the Scheduler is built on it). Halo's undo (save the DeltaNet state, replay the kept rows) became `DnCkpt::Replay` in `run_layers`/`rollback`, used on every backend without `native_deltanet_ckpt` (new trait method, CUDA true). `LoadOptions` has both fields. Loader has both. Added `forward_all_logits` (quality.rs used `forward_ex`). |
| core/src/engine.rs | Halo's `Generator` and `--mtp` defaults vs Sparky's Session/Run/Scheduler. | Kept Sparky's Scheduler; `Generator` rebuilt on the engine's own `Run`; `mtp_drafts`/`mtp_adaptive` per backend via `spec::default_drafts`. |
| core/src/backend.rs | `LinearWeight` variants (Nvfp4 vs Quant); new trait methods on both sides (`unary_chain`, `moe_routed` vs `batch_invariant`, `deltanet_ckpt`, ...). | All variants and all methods kept, each with a default; `invariant_rows` added (drafts per step = invariant_rows - 1). |
| core/src/conformance.rs | Halo's quant/linear checks vs Sparky's ckpt/batch checks. | Both kept (`Ctx` has `quants` and `lenient`). |
| core/src/reference.rs | Halo's `SQUATCHSERVE_SUITE_WEIGHTS` vs Sparky's `..Default::default()`. | Halo's, with the default for the rest. |
| cpu/src/lib.rs | `linear` arms for Nvfp4 and Quant. | Both arms. |
| cuda/src/lib.rs | `linear_into` arms; load dtype match. | Nvfp4 kept, Quant returns a clear error; U8 accepted. |
| server/src/lib.rs, main.rs | `--weights` (Halo) vs `--ple-prefetch` and MTP flags (Sparky). | All flags kept. |
| HANDOFF.md | Both sides' sections. | Combined (rewritten after the third merge). |
| numerics.rs (not a git conflict) | Both sides added `f32_to_fp8_e4m3`. | One kept; both give the same bits for all 2^32 inputs (checked). |

### studio-metal-speed into the above: 14 files

| File | Conflict | Resolution |
|---|---|---|
| core/src/model.rs (21 hunks) | A third MTP implementation (`FwdOpts`/`forward_ext`/`Replay`/`ReplayItem`/`rollback`/`mtp_forward`/`enable_mtp`, MTP caches in `SeqState`); the MLX loader (`Loader.mlx`, `affine`, stacked `switch_mlp` experts, `norm_unit`, split fused down/inject, `dequant_affine_rows`); `mtp_dir`; GPU clock in `Timings`; the Studio's own `moe` with the old `moe_routed` signature; attention with on-device top-k. | Studio's drafting removed (the same algorithm lives in `MtpDecoder` + `DnCkpt::Replay`). MLX loader merged into the one `Loader` next to the weight cache, quant and NVFP4 (cache skipped for MLX files). `mtp_dir` kept via `Loader::exact`; a head that doesn't fit is skipped with a warning. `Timings::gpu_clock` kept. The dump path's `moe` uses the merged `moe_routed`. Git's auto-merge had also left a second `conv1d_causal` in `deltanet` and the Studio's replay saves outside the conflict hunks: removed. |
| core/src/engine.rs | Studio's `MtpDecoder` struct, `prefill_mtp(_with)`, `mtp_step(_sampled)`, the old one-request generate loop, `mtp_drafts_sampled`. | Sparky's Scheduler kept; `mtp_drafts_sampled` added; sampled drafting ported into `spec::MtpDecoder::step_sampled` (+ `Model::mtp_step_logits`, `forward_verify_logits`); `drafts_for` picks greedy or sampled (top_k 1-1023) per request; `Generator::with_drafting`. |
| core/src/backend.rs | Studio's `linear_unary`, `attention_topk`, and `moe_routed` returning `Option` vs Halo's `moe_routed` returning `Tensor`. | Halo's signature kept; Metal adapted (`moe_routed_device` + host fallback). `linear_unary`, `attention_topk` added with defaults; the default `attention_indexed` tries `attention_topk` first. |
| core/src/fused.rs (no conflict, carried over) | The Studio moved its forward-pass changes into model.rs, which no longer runs them. | Same changes made in the fused defaults: hyper-connection reads with `linear_unary`, DeltaNet gates before the conv, shared-expert projections before the router, attention projections first. |
| core/src/sampling.rs | Halo's `verify_draft` vs the Studio's `dist`/`uniform`/`Dist`/`top_k_finite`. | The Studio's version (nothing uses `verify_draft` any more). |
| core/src/ple.rs | Studio's `Store` (FP8 or MLX affine) vs Sparky's prefetch over shards. | `Store` kept; prefetch and `bytes()` iterate `views()`. |
| core/src/config.rs | Order of the zero-size checks. | Union of both lists. |
| core/src/conformance.rs | Studio's `run_affine`. | Added; uses the merged `moe_routed`. |
| core/src/reference.rs | `LoadOptions` literal. | Halo's `SQUATCHSERVE_SUITE_WEIGHTS` kept. |
| cpu/src/lib.rs | `linear` arms; load dtype match. | Nvfp4, Quant and Affine arms; `(F8E4M3 or U8 or U32) as U8`. |
| cuda/src/lib.rs | `linear_into` arms; load dtype match. | All arms (Affine/Quant error); U8 and U32 accepted. |
| server/src/lib.rs, main.rs | Studio's `--mtp-drafts`, `--mtp-sampled-drafts`, `--mtp-dir`, `SQUATCHSERVE_MTP_SAMPLED` vs Sparky/Halo flags. | All flags; `--mtp N` = `--mtp-drafts N`; `--no-mtp` turns both off; `--mtp-dir` canonicalized at start. |
| DEPENDENCIES.md | Toolchain table. | One table with every machine's system software. No new crates. |
| HANDOFF.md | Known-limitations section. | Rewritten for the merged drafting; stale lines fixed after review. |

### Changes made after the merges (not conflicts)

- Metal: `invariant_rows() = 4`; ROCm/Vulkan: `invariant_rows() = 2` at
  the merge, raised to 4 after Halo's check (1b001c5).
- Metal tests/examples compile on every OS (macOS-only inside).
- `spec_check` module: the Studio's greedy and sampled drafting tests, shared.
- CUDA tests added: quality (FP8), rollback (both rollback modes),
  engine-level greedy drafting, sampled drafting, sampled drafting ->
  batched switch. ROCm/Vulkan test files gained the two drafting tests.
- Server `bench` example measures the draft count asked for (to find out
  whether ROCm/Vulkan can draft more).
- Review fixes: see the commit "merge-dec6 review fixes".

---

## Sparky's results after the fixes (2026-12-06, afternoon)

The three core fixes (d8cf1cb) and the review fixes (8f6e17b), tested on
Sparky one model load at a time under the memory guard:

- **Unit tests:** core 40 (including the new
  `linear_exact_uses_mlx_packed_weights_and_keeps_plain_ones`, which fails
  without fix 1), server 80, CPU 1: all pass.
- **Full CUDA test file:** 12 of 12 pass (29 minutes):
  - The op test's three NVFP4 checks still run on CUDA and pass. They are
    not skipped.
  - Greedy drafting with 1-3 drafts is identical to plain decoding, with
    the same drafts kept as before the fix.
  - Rollback is exact, 18 of 18.
  - The sampled-drafting statistics pass (smallest p-value 0.016).
  - The NVFP4 tolerance check passes.
  - Quality matches CUDA's recorded baseline exactly.
  - The reference suite, batched decoding and the scheduler tests pass.
- **First word after a ~2,048-token prompt with 1 draft** (256-token
  answers, 3 runs each):
  - before fix 3: 1.26 s;
  - after: 1.18-1.19 s, the same as without drafting (1.18-1.20 s).
  - CUDA had the same delay, but only about 0.08 s of it.
  - Peak memory dropped from 41.7 to 38.8 GB.
- **Speeds:**
  - FP8 writing: 34.2 tok/s, and 33.2 after 2,048 tokens.
  - Reading 2,048 tokens: 1.11 s.
  - Drafting, all prompts: plain 33.7, then 45.5 / 44.2 / 40.4 tok/s with
    1 / 2 / 3 drafts. Earlier merge-dec6 measured 33.3, then 43.9 / 43.5 /
    39.7. The output is identical to plain decoding.
- **CPU reference suite:** PASS, 7 of 7 prompts, 24 minutes; every per-prompt figure the same as this morning.
