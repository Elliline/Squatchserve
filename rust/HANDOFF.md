# SquatchServe Rust engine: handoff

Branch `merge-dec6`: `rust-core` plus the three speed branches of
2026-12-05/06 (`cuda-speed`, `halo-speed`, `studio-metal-speed`), merged on
Sparky; `MERGE-CHECK.md` says what Halo and the Studio still have to check
before this goes into `rust-core`. The Python server (repo root) is
unchanged and stays the reference. Everything Rust is in this `rust/` folder:

```
rust/
  Cargo.toml, Cargo.lock, rust-toolchain.toml   workspace, pinned Rust 1.100.1
  DEPENDENCIES.md                               every dependency and its license
  crates/
    squatchserve-core     model layout, weights, tokenizer, chat format, sampling,
                          scheduling, the Backend trait, the shared test suite
    squatchserve-server   OpenAI-compatible HTTP server (binary: squatchserve)
    squatchserve-cpu      plain CPU reference backend (slow, for checking)
    squatchserve-cuda     CUDA backend (works; checked on Sparky)
    squatchserve-rocm     ROCm/HIP backend (works; checked on Halo)
    squatchserve-vulkan   Vulkan backend   (works; checked on Halo)
    squatchserve-metal    Metal backend    (works; checked on the Studio; macOS only)
  tests/reference/        the shared reference and the tools that made it
```

## Ground rules for every backend

- All hardware maths lives behind `squatchserve_core::backend::Backend`.
  Nothing in `squatchserve-core` changes when you add a backend.
- Each op's doc comment says exactly where results are rounded to bf16.
  Follow those points; the order of additions inside a sum is free.
- Which backend runs is a setting: `squatchserve --backend cuda` (or
  `SQUATCHSERVE_BACKEND`), `auto` picks the first GPU backend compiled in.
  A backend is compiled in with a cargo feature: `--features rocm`.
- Dependencies: exact versions, MIT/Apache/BSD only, listed in
  DEPENDENCIES.md. hipEngine is AGPL: docs only, no code.
- Correctness before speed. Three checks, in this order:
  1. `squatchserve_core::conformance::run(new, cpu)`: every op against the
     CPU backend on random inputs (seconds, no model).
  2. The shared suite against the PyTorch reference (needs the model):
     `cargo test -p <crate> --release -- --ignored --nocapture` with
     `SQUATCHSERVE_MODEL_DIR` set to the Qwen/Qwen4-35B-A3B-FP8 folder.
  3. If a layer is off: `SQUATCHSERVE_DUMP_DIR` + `tests/reference/compare_dumps.py`
     against `tests/reference/dump_layers.py`, and
     `SQUATCHSERVE_DEBUG_FEED_DIR` to feed each layer the reference's input.

### What "matches the reference" means here

Qwen4 in bf16 is very sensitive to rounding: one bf16 step of difference
in one layer grows through 40 layers to logits that differ by up to ~2-3
(float64 shows the PyTorch reference is just as far from the exact answer
as we are). Greedy text therefore matches word for word until the first
step where the reference's own top two tokens are tied or nearly tied in
bf16; there either choice is "correct", and the PyTorch reference itself
picks differently when run with other kernels. The suite checks every step
with the reference's own prefix (teacher forcing) and fails on any
different choice where the reference's margin was above `TIE_BAND`
(2.5 logits: between two valid PyTorch kernel choices the reference's own
margins move by up to 2.27 at the 95th percentile). See
~/reports/rust-core-start.md for the measurements.

## Model

The official `Qwen/Qwen4-35B-A3B-FP8` checkpoint (revision
4d35041fcd017a5608bd83bb65388757919d029c). Loaded as:

- FP8 experts stay FP8 (31.5 GB); each value becomes its exact bf16
  (`bf16(fp8 × block scale)`, what the reference gets when it dequantizes
  at load) inside the kernels. Expanding them to bf16 would take 63 GB.
- All other weights are bf16 as stored (about 5.5 GB with the embedding
  and output layers; 1.5 GB more for the MTP head unless `--no-mtp`).
- The 20 GB n-gram (PLE) table stays memory-mapped on the host for every
  backend: only 16 rows (~2 KB) are read per token.
- MTP head: drafts tokens. Each step the head drafts N tokens, the main
  model checks them in one pass (`Model::forward_verify`), and the caches
  are rolled back past the first rejected one (`Model::rollback`: DeltaNet
  states from the CUDA kernel's per-token checkpoints, or on other backends
  the saved state plus a replay of the kept rows; attention: positional).
  Greedy output is identical to plain decoding; sampled requests use
  speculative sampling (`speculative::check`), which keeps the exact
  distribution. One implementation for every backend: `spec::MtpDecoder`.
  `--mtp-drafts N|aN` (greedy; `--mtp N` is the same flag) and
  `--mtp-sampled-drafts N`; defaults per backend (`spec::default_drafts`):
  CUDA 1 / 0, ROCm and Vulkan 1 / 1, Metal adaptive up to 3 / adaptive up
  to 3 (`spec::default_adaptive`, studio-speed-4), CPU 0 / 0. A request drafts
  only while it runs alone, and at most `Backend::invariant_rows() - 1`
  tokens per step (7 on every GPU backend: CUDA, Metal, ROCm and Vulkan
  all check 8 rows a step now). The defaults draft 1 (see below).
- `--weights` (or `SQUATCHSERVE_WEIGHTS`): `bf16` (default, exact),
  `fp8` (dense linears to FP8 blocks), `q8` (dense linears int8),
  `q4` (dense linears and routed experts int4, ~23.5 GB). The router and
  the shared-expert gate are never converted: they stay as the checkpoint
  stores them (bf16/FP8; in the MLX 4-bit files the gate is MLX's 8-bit). The lossy formats are faster
  but do NOT pass the reference suite's strict rule (1-7 clear-step
  mismatches over 308 steps): they are measurements and an opt-in, not
  the default. `SQUATCHSERVE_SUITE_WEIGHTS=q4` runs the suite with one.

## Halo (ROCm + Vulkan)

Both backends work (branch `halo-layers`): every op, the conformance test
(see each crate's README for the explained exceptions on Vulkan) and the
shared reference suite (PASS, 7/7) with the default exact weights.

**Build**

```
cd rust
cargo build --release -p squatchserve-server --features rocm,vulkan
```

Shaders and HIP kernels compile with glslc / hipcc when present; otherwise
the checked-in SPIR-V (`crates/squatchserve-vulkan/shaders/prebuilt/`) and
code object (`crates/squatchserve-rocm/kernels/prebuilt/`) are used.
After editing kernels run `shaders/refresh-prebuilt.sh` /
`kernels/refresh-prebuilt.sh` and commit the result. The CUDA crate can't
build on Halo (no nvcc): use `--exclude squatchserve-cuda` for workspace
commands.

**Run**: `--backend auto` picks Vulkan, then ROCm (since 2026-12-15:
Vulkan writes faster in every mode); `--backend rocm` chooses ROCm. With
the DFlash2 folder given (SQUATCHSERVE_DFLASH2), a GGUF file (Halo's
UD-Q4_K_M) drafts with `auto` on both Vulkan and ROCm: MTP for chat,
DFlash2 for greedy code requests (since 2026-12-16). Other files: Vulkan
drafts with DFlash2 by default for greedy requests (sampled ones keep MTP
unless SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED gives a block size), ROCm with
MTP. SQUATCHSERVE_DRAFTER=off|mtp|dflash2|auto overrides
(`engine::default_drafter` has the whole table).

**Test**

```
cargo test --release --workspace --exclude squatchserve-cuda       # unit + security
cargo test --release -p squatchserve-rocm ops_match -- --ignored --nocapture
SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-rocm reference_suite -- --ignored --nocapture
```

(same with `-p squatchserve-vulkan`). Speed:
`cargo run --release -p squatchserve-server --features rocm,vulkan --example bench --
<model dir> --backend rocm --weights bf16 --mtp 1,2,3`; per-kernel GPU
time on Vulkan: `SQUATCHSERVE_VK_PROFILE=1` with
`crates/squatchserve-vulkan/examples/profile.rs`.

**Measured, night 2** (branch `halo-speed`; Halo, 128 tokens written,
median of 2 runs; llama.cpp Vulkan with UD-Q4_K_M, ~4.8 bits: 51 tokens/s,
59 with MTP, 2,048 tokens read in 1.4 s). In brackets: night 1.

| | ROCm bf16 | ROCm q8 | ROCm q4 | Vulkan bf16 | Vulkan q8 | Vulkan q4 |
|---|---|---|---|---|---|---|
| writing, short prompt, MTP off | 28.1 (28.0) | 41.0 | 43.2 (56.9) | 30.0 (29.6) | 45.5 | 48.1 (60.1) |
| writing, short prompt, MTP 1 | 36.6 (36.0) | 47.1 | 52.4 (66.0) | 38.1 (35.6) | 56.7 | 57.6 (61.6) |
| writing after 2,048 tokens, MTP off | 25.4 (25.4) | 35.5 | 37.2 (47.2) | 28.7 (27.6) | 42.5 | 44.7 (53.3) |
| writing after 2,048 tokens, MTP 1 | 34.6 (34.0) | 45.9 | 48.5 (51.1) | 36.8 (31.8) | 52.8 | 56.6 (56.0) |
| time to first token, short prompt | 0.27 s (0.50) | 0.26 s | 0.24 s (0.55) | 0.31 s (0.50) | 0.29 s | 0.28 s (0.56) |
| reading 2,048 tokens | 1.16 s (2.8) | 1.27 s | 1.23 s (3.4) | 1.80 s (3.1) | 1.86 s | 1.73 s (3.0) |
| reading 8,192 tokens | 5.7 s (12.9) | 6.1 s | 6.0 s (15.7) | 11.3 s (15.6) | 11.2 s | 10.9 s (14.6) |
| GPU memory after loading | 39.1 GB | 36.8 GB | 30.3 GB (23.4) | 39.1 GB | 36.7 GB | 30.3 GB (23.6) |
| warm load (weight cache hit) | 8.2 s | 8.6 s | 7.0 s (36) | 8.6 s | 7.9 s | 6.9 s (34) |

Drafted text equals plain greedy text in every cell. q4 is slower and bigger
than night 1 on purpose: night 1's all-4-bit q4 was below llama.cpp's
quality; night 2's q4 copies UD-Q4_K_M's mix (below) and now matches it.

Where the time goes reading 2,048 tokens (bf16): ROCm 386 ms MoE, 323 ms
DeltaNet, 247 ms hyper-connections, 142 ms attention; Vulkan 634 ms MoE,
438 ms DeltaNet, 348 ms hyper-connections, 349 ms attention (scalar
flash attention, no matrix units yet). Writing (bf16, after 2,048 tokens,
~43 ms per token): DeltaNet 25%, hyper-connections 23%, attention 12-17%,
MoE 16%, output layer 10%.

**Weight formats** (`--weights bf16|fp8|q8|q4`, default bf16 = exact):
- `q8`: int8, group 128, for everything.
- `q4`: dense weights int8 (group 128); expert gate/up int4 (group 32,
  scales fitted per group by `fit_int4`); expert down kept FP8; the last
  `Q4_FP8_LAYERS` (8) layers' experts and the MTP head kept FP8. This
  mirrors UD-Q4_K_M (IQ4_XS early, Q4_K middle, Q5/Q6_K late layers and
  down projections). Packed experts carry `quant` (gate/up) and
  `down_quant` separately.

**Weight cache**: converting q4 takes ~85 s, so the first load writes
`<model>/.cache/squatchserve/weights-<format>.sqcache` and later loads read
it (7-9 s). It is tied to the source by format, converter hash, config
hash, and each safetensors file's stat and header hash, plus samples of
every converted weight; every entry has a SHA-256 checked (in parallel)
before use, folders may not be symlinks, and a mismatch means "convert
again", never "trust it". Writes go to a temporary file, renamed when
complete. `SQUATCHSERVE_WEIGHT_CACHE=0` turns it off. Code:
`squatchserve_core::weight_cache`; the `converters_unchanged` test fails
when a converter changes without bumping `CACHE_VERSION`. Time a load with
`--example loadtime -- <dir> --backend rocm --weights q4`.

**Quality check**: `rust/tests/quality/README.md`. Scores (prose / code):

| | KL ROCm | top-1 ROCm | KL Vulkan | top-1 Vulkan |
|---|---|---|---|---|
| fp8 | 0.0393 / 0.0153 | | 0.0421 / 0.0154 | |
| q8 | 0.0333 / 0.0108 | | 0.0317 / 0.0097 | |
| q4 | 0.0528 / 0.0165 | 90.5% / 96.7% | 0.0538 / 0.0161 | 90.1% / 96.7% |
| llama.cpp Q4_K_M | 0.0474 / 0.0165 | 90.4% / 96.3% | 0.0451 / 0.0148 | 90.8% / 96.7% |

All formats answer 5/5 reference facts. q4's prose KL is ~12-19% above
Q4_K_M's; q4's code is level with it.

**MTP rollback**: `mtp_rollback_restores_state` (both backends) forces
rejected drafts (1, 2, 3) at chosen positions after a short and a 2,302
token prompt and compares the DeltaNet state, attention caches and
hyper-connection state bit for bit with plain forwarding
(`squatchserve_core::rollback`). 18/18 cases exact on both.

**What CUDA and Metal can reuse**
- Grouped-expert prompt reading (Vulkan `moe_prompt_gpu`, ROCm the same
  shape): route on the GPU, sort the token→expert pairs by expert, run
  one fused gate+up+SwiGLU GEMM per expert group, then down and a
  weighted scatter-add. This took MoE from the biggest cost to a third of
  the prompt.
- The quality check lives in the core: add a `quality_against_baselines`
  test (copy ROCm's, ~20 lines) and add a per-backend line to
  `tests/quality/baselines.json` with `SQUATCHSERVE_QUALITY_OUT`.
- The weight cache is backend-independent: any backend that loads through
  `Loader::converted` gets it for free.
- `rollback::run` works on any backend with `Model::state_dump`.
- Batching lesson (Vulkan): submitting work in short batches once there is
  enough of it (4 dispatches / 4,096 workgroups) keeps the GPU busy while
  the CPU records the rest: 2.41 → 1.80 s for 2,048 tokens. CUDA streams do
  this already; Metal command buffers benefit the same way.
- Exact bf16/f16 matrix-unit GEMMs (f32 accumulate) pass the strict suite;
  no need to fall back to scalar code for exactness.

**Next**

1. Vulkan prompt reading (1.80 s vs llama.cpp's 1.4 s): flash attention
   with cooperative matrices (349 ms now), the MoE grouped GEMMs (634 ms
   vs ROCm's 386 ms), and the small-output linears (one takes 49 ms).
2. q4 prose quality: the gap to Q4_K_M is on prose only; try per-group
   minimums (Q4_K style) for gate/up, or int5 for the first layers.
3. Writing: fuse more small jobs (hyper-connection read/write, norms) or
   record decode once (Vulkan command-buffer reuse / HIP graphs).
4. Extend the rollback test to the MTP head's own cache, quantized weights
   and chained passes.
5. ROCm memory: the pool caps cached buffers at 8 GB.

## Sparky (CUDA + NVFP4)

**Build**

```
cd ~/projects/Squatchserve/rust
cargo build --release -p squatchserve-server --features cuda     # needs /usr/local/cuda (nvcc, cuBLAS)
```

The kernels are built into one fat binary with native code for both the
AI Server's RTX 3090s (sm_86) and Sparky's GB10 (sm_121a), plus compute_80
PTX that the driver JIT-compiles on any other GPU from Ampere on. The driver
loads the code built for the card it runs on; the backend prints which on
start (`cuda: NVIDIA GB10, kernels: native code for compute capability 12.1`).
GB10's code converts FP8/FP4 weights with Blackwell's own instructions; the
3090 code keeps the portable conversion. Both give the same bits.
- `SQUATCHSERVE_CUDA_TARGETS=sm_86,sm_121a` (default) picks the native targets;
  one this nvcc can't build is skipped with a warning (sm_121a needs CUDA 12.9+).
- `SQUATCHSERVE_CUDA_KERNELS=portable` runs the compute_80 PTX instead (the
  kernels as they were before sparky-speed-3), to compare or fall back.
- Check what a build holds: `cuobjdump --list-elf --list-ptx target/release/build/squatchserve-cuda-*/out/kernels.fatbin`.

**Run**

```
./target/release/squatchserve --backend cuda --models-dir ~/models \
    --config-dir ~/projects/Squatchserve          # shares approved_orgs.json with the Python server
curl -s localhost:8111/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off"}'
```

The model folder must be a real folder inside `--models-dir` (e.g. a pull
with `POST /api/pull {"name":"Qwen/Qwen4-35B-A3B-FP8"}`, or a copy). The
Hugging Face cache folder (symlinks into blobs) works for the tests via
`SQUATCHSERVE_MODEL_DIR` but is not a models folder.

**Test**

```
SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> SQUATCHSERVE_NVFP4_DIR=<RadixArk NVFP4 snapshot> \
  cargo test --release -p squatchserve-cuda -- --ignored --nocapture --test-threads=1
```

**Memory rules on Sparky (after the 2026-12-05 crash).** Sparky's GPU
memory *is* its 128 GB of system RAM: whatever a CUDA process allocates is
pinned by the driver, can't be swapped or reclaimed, and isn't even counted
against that process, so the OOM killer can't find it. On 12/05 the CUDA
test file ran its four model tests in parallel (Rust's default) while the
CPU suite ran in the background: about 146 GB asked of 128, and the machine
had to be power-cycled. So:

- Never more than one process with the model loaded at once. No background
  test runs while anything else has the model loaded.
- Before each model load, check `MemAvailable` in /proc/meminfo: start only
  with at least 30 GB more than the load needs. Measured peaks (12/06): FP8
  model 38-40 GB, FP8 + MTP 47.5 GB, NVFP4 24-35 GB. The CPU suite shows
  only ~2 GB (it reads the weights through the page cache, which counts as
  available) but takes about 25 minutes, 16 of them on the long-context
  prompt.
- The CPU reference suite runs only when nothing else is using the model or
  the GPU.
- Batched/load tests: 8 users at most.
- Stop the agent engine first (`sudo systemctl stop agentsrv`; restart with
  `sudo systemctl start agentsrv`). It allows 3 starts in 6 hours: stop once,
  start once.
- The CUDA tests now take a shared lock (`one_at_a_time()` in
  tests/reference.rs), so even without `--test-threads=1` they run one after
  another. Keep that for any new model test.
- `~/rust-core-work/suite-speed/guarded.sh <name> <need_GB> <command…>`
  does all of the above for one run: refuses if another model process or
  agentsrv is up or memory is short, records the peak, and kills the run if
  free memory drops under 8 GB. Logs: ~/reports/cuda-speed-night1-logs/.

**n-gram table prefetch** (`--ple-prefetch auto|on|off` on the server,
`SQUATCHSERVE_PLE_PREFETCH` for tests and examples, `LoadOptions::ple_prefetch`
in code). After loading, the 20.5 GB n-gram table can be read into the page
cache so decoding never waits on the disk for a row. `auto` (the default)
does it only while free memory (`MemAvailable` on Linux, free + inactive
pages on macOS) stays at least the rest of the table plus a spare margin:
30 GB on Linux; on macOS an eighth of the Mac's memory, from 8 GB up to 30 GB
(8 GB on a 64 GB Studio). `SQUATCHSERVE_PLE_HEADROOM_GB` sets the margin
(GiB, 0-1024) anywhere. On macOS the table must also fit in the Mac's
memory after the memory nothing can drop (wired, anonymous, compressed), the
model's whole size (its weights are mapped and fill in as they are read, so
right after loading they still look free) and the margin; the margin also
has to cover what is allocated after the check (a DFlash2 drafter, the KV
cache), and `SQUATCHSERVE_PLE_HEADROOM_GB=0` leaves nothing for it. It is checked
again before each of the 128 shards; otherwise the rows are
read from disk the first time they're needed. `on` always reads it (the
old behaviour), `off` never does. The pages are ordinary reclaimable cache
either way.

**What's built (branch cuda-speed, 2026-12-05/06)** — for the other
backends to reuse:

- **Fused decode kernels** (kernels/fused.cu): DeltaNet, attention
  projection, hyper-connection mixing and the experts each run as a few
  big kernels instead of ~1,500 small launches per token. Grouped-GEMM
  experts (tokens sorted by expert, each used expert run once) for reading
  prompts. The trait methods in core/src/backend.rs have per-row defaults,
  so a backend without fused kernels still works.
- **GPU indexer key selection** (`idx_select`): bit-exact with the host
  `select_groups` (ties, ±0, NaN included); 8K-token read 6.8 s → 4.8 s.
- **MTP drafting** (core/src/spec.rs `MtpDecoder`): 1 draft is the default
  and the fastest (`SQUATCHSERVE_MTP=0` off, `N` drafts, `aN` adaptive);
  output is identical to plain greedy (tests `mtp_matches_greedy`,
  `mtp_drafting_matches_plain_greedy`). Sampled drafting (the Studio's
  speculative sampling, merged into `MtpDecoder::step_sampled`) is off by
  default on CUDA (`--mtp-sampled-drafts 1` turns it on); test
  `mtp_sampled_drafting_matches_plain_sampling`.
- **MXFP8** (sparky-speed-4, merged 2026-12-09; `Loader::mxfp8` in
  `model.rs`): ModelOpt's mixed-precision builds store some linears as E4M3
  with one E8M0 scale per 32 columns (`weight_scale`, U8 `[out, in/32]`).
  They load as `Fp8Block [1, 32]`, which every backend's FP8 path already
  handles (scale index divides by the block). Scale codes are accepted from
  10 to 246; a layer whose experts mix FP8 block sizes is refused. On CUDA
  they decode through dequantise + cuBLAS, so they are slower than bf16
  until an FP8 matrix-vector kernel exists. `--weights q4` does not convert
  MXFP8 experts (they stay 8-bit). Checked by the `linear mxfp8` /
  `mxfp8 e8m0` lines of `conformance::run`.
- **NVFP4** (`LinearWeight::Nvfp4`, ModelOpt layout: packed E2M1 pairs,
  E4M3 scales per 16 columns, a float32 global): loads
  RadixArk/Qwen4-35B-A3B-NVFP4. Checked against the FP8 reference within a
  4-bit tolerance (no clear-choice token differs, logits within 8; test
  `nvfp4_within_4bit_tolerance`).
- **Batched decoding** (`Model::forward_batch`): up to 8 sequences per
  step, sharing the weight reads, each with its own caches; bit-identical
  to decoding each alone on CUDA (test `batched_decoding_matches_alone`,
  batches of 2, 3, 4 and 8).
- **Batching scheduler** (core/src/engine.rs): up to 8 running requests
  decoded together; a request alone drafts with MTP and switches to
  batched decoding when others arrive. Batching is used only where
  `Backend::batch_invariant()` is true (CUDA); other backends run one at a
  time. A request whose caches can't grow fails alone; a client that stops
  reading is cancelled after 2 s when others share the engine (120 s
  alone). Test `scheduler_late_arrivals_match_alone`; load test
  `examples/serve.rs`.

**Speed on Sparky (12/06, FP8 unless noted)**: 33.7 tok/s writing without
drafting (baseline 21.4), 45.9 with MTP; NVFP4 36.2 / 48.8. First token
0.12 s short, 1.13 s at 2,048 tokens. Reading 2,048 / 8,192 tokens 1.0 s /
4.6 s. 4 users at once: 74 tok/s total. Full numbers in
~/reports/cuda-speed-night1.md.

**Still to do**: interleave prompt reading with decoding (today a new
prompt is read whole before the batch continues, so 4 users with 2,048-token
prompts wait 4.8 s for a first token); a GPU-memory budget for the KV
caches across a batch; CUDA graphs for the decode loop; FP4 tensor-core
GEMMs (NVFP4 is weight-only today); scheduler tests in the server's
security suite (they use a fake model today).
## Studio (Metal / MLX)

Branch `studio-metal`. Mac Studio M5 Max, 64 GB, macOS 27.2, Rust 1.100.1.

**Build and test**

```
cd rust && cargo build --release -p squatchserve-server --features metal
cargo test --release -p squatchserve-metal           # ops vs CPU, attention, GPU top-k
SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-metal -- --ignored --nocapture   # reference suite, ~40 s
```

**State**: every op on Metal (`crates/squatchserve-metal/README.md`); the
suite passes on FP8. Serve the 4-bit model with drafting:

```
target/release/squatchserve --backend metal --mtp-dir ~/models/Qwen4-35B-A3B-FP8 --models-dir ~/models --load <model name>
```

**Speeds** (M5 Max, 4-bit Unsloth MLX), after night 2 (branch
`studio-metal-speed`): writing about 90 tok/s plain after a short prompt
(night 1: 64), 77 after 2,048 or 8,192 tokens (night 1: 58); drafting
helps on code (sampled 92–94 vs 87–88 plain, greedy 93–96 vs 90) and
repetitive text, but costs on chat (checking 2 rows still costs ~1.8× one
row). Since studio-speed-4 (merged 2026-12-09) Metal drafts adaptively by
default (up to 3, greedy and sampled): plain decoding on chat, drafting on
code. `--mtp-drafts N` / `--mtp-sampled-drafts N` give a fixed count
instead (and turn adaptive off for that kind); `0` turns drafting off. Prompts: 2,048 tokens in 2.5 s, 8,192 in
11.6 s (unchanged). FP8: 55 tok/s plain. Full numbers:
`~/reports/studio-metal-night1.md` and `studio-metal-night2.md` on the
Studio (not in the repo).

### Reusable by the other layers

- **MLX / Unsloth checkpoints** (`core/src/model.rs`, `Loader.mlx`): found
  by the `model.embed_tokens.weight` name. Affine weights become
  `LinearWeight::Affine` (bits 2–8, group size, scales, biases); stacked
  `switch_mlp` experts become packed experts; mlx-lm's fused
  `[down; inject]` hyper-connection matrix is split back. **mlx-lm stores
  the `x·(1+w)` norms with the 1 already added**; `norm_unit` takes it off
  again, which is exact for every value (checked at load). The CPU backend
  runs affine weights too (`run_affine`), so any backend can be checked
  against it.
- **Tokenizer**: MLX folders have `tokenizer.json`, not `tiktoken.model`;
  `Tokenizer::from_dir` falls back to it. Same ids as the official
  tokenizer (`core/tests/tokenizer_reference.rs`, needs both folders).
- **4-bit vs FP8 method** (`metal/examples/quantcheck.rs`): both models
  teacher-forced on the reference conversations' own outputs, every step's
  logits compared: top-1 agreement 94.5–96.4%, mean KL 0.03–0.045 nats,
  perplexity of the reference text 1.17 (FP8) vs 1.19–1.21 (4-bit); the
  ranges are four runs over the night's code changes, which move both
  sides' sums slightly. 4-bit vs itself gives 100% / 0.0000, so the
  method has no noise of its own. Any
  backend can run it; the 4-bit model can't pass the FP8 suite (it is a
  different model), so this is how to tell it is the *right* 4-bit model.
- **New optional trait methods** (defaults keep every backend working):
  - `moe_routed`: routing on the device. **Its exp must match the host's
    closely** (last bit at most, rarely): Metal's `precise::exp` differs on
    40% of inputs and moved 7 suite tokens. `exp_exact` in `kernels.metal`
    is a portable float-float version (Cody–Waite, 64-entry table, one
    final rounding) — copy it for HIP/CUDA/Vulkan. The conformance test
    compares routing on the device with routing on the host bit for bit.
    Note a Linux host's glibc `expf` was not compared.
  - `linear_unary`: a linear layer with up to 4 elementwise ops fused.
  - `attention_topk`: sparse-attention group choice on the device (exact
    radix select in f32 total order, ties to the lower group, keys in the
    host's order). Removes the per-layer round trip past 2,048 tokens;
    `metal/tests/reference.rs::gpu_group_choice_matches_the_host` is the
    test to copy.
- **Attention lesson**: a faster prompt kernel with bf16 matrix products
  for the scores gave 7 ties on `prose` (limit 6). Sharing the K/V reads
  across the 8 heads of a group but keeping the exact per-head arithmetic
  was safe and gave most of the gain.
- **MTP drafting (greedy)**: since merge-dec6 the Studio's own drafting
  code (`forward_ext`, its `rollback`, `mtp_forward`) is replaced by the
  shared `spec::MtpDecoder` (Sparky's), which does the same thing; the
  replay rollback the Studio and Halo both wrote is `DnCkpt::Replay` in
  `Model::rollback`. Used for temperature-0 requests without penalties
  when `--mtp-drafts N` (1–3) and the head is loaded.
  The MLX files have no MTP head: `--mtp-dir` points at the FP8 checkpoint
  (its BF16 MTP layers and FP8 experts, its own config). Output is
  token-identical to plain greedy **only if every kernel treats rows
  independently** for small row counts (checked: 1, 2, 3 drafts, FP8 and
  4-bit, short and 2,048-token prompts). Best: 1 draft on chat (2 is close;
  3 loses); more drafts only pay on repetitive text.
- **Speculative sampling (night 2), shared core, no hardware code** —
  CUDA/ROCm/Vulkan get it for free once their greedy MTP drafting works:
  - `core/src/speculative.rs`: `check` (accept draft x with probability
    min(1, p(x)/q(x)), else draw from max(0, p − q)) and `residual`.
  - `core/src/sampling.rs`: `Sampler::dist(logits, extra)` is the exact
    distribution `sample()` draws from (penalties counting `extra`
    not-yet-observed tokens, temperature, top-k, min-p, top-p); `sample()`
    is `dist` + `draw` with unchanged arithmetic and random-number use.
    `top_k_finite` is a one-pass top-k (same set and order as a sort).
  - Since merge-dec6: `spec::MtpDecoder::step_sampled` (was
    `engine.rs` `mtp_step_sampled`), with `Model::mtp_step_logits` and
    `forward_verify_logits`. `Engine::mtp_drafts_sampled` (server
    `--mtp-sampled-drafts 0-7`), only for requests with top_k 1–1023.
  - Seeded requests are reproducible per setting, but the same seed gives
    a different (equally likely) reply with drafting on than off.
  - The test (600 fixed-seed replies per mode, chi-square per position,
    plus a power check that it tells temperature 1.0 from 0.8; about 12
    minutes on the Studio) is now `core/src/spec_check.rs`, run by the
    CUDA, ROCm, Vulkan and Metal test files
    (`mtp_sampled_drafting_matches_plain_sampling`).
- **Night-2 Metal lessons** that carry over to any GPU:
  - Measure the real bandwidth first (`metal/tools/bandwidth.swift`: 586
    GB/s read, 504 copy here) and the GPU time per part (`bench
    breakdown`, `Backend::take_gpu_time`).
  - A concurrent encoder with barriers only on real read/write overlap
    (write sets parsed from the kernel source; staging copies of host data
    count as reads — missing that was a real race on long prompts).
    `concurrent_dispatch_matches_serial` is the test.
  - Fewer dependent steps did **not** help once the GPU was busy: fusing
    the shared expert into the expert kernel cut 121 steps per token and
    gained nothing (patch kept in the night-2 logs, not merged).
  - For the MTP identity, a multi-row kernel must add up each row exactly
    as the one-row kernel does; using a different (older, faster for 2–4
    rows) kernel for checking would break it. Make variants of the same
    arithmetic instead (`gemv_aff*_{1,2,4,8}`).
- **CUDA**: the Studio's edits to the CUDA crate (`LoadOptions` literals,
  the `LinearWeight::Affine` arm) were built and tested on Sparky at the
  merge (merge-dec6).

## Known limitations (all machines)

Found in review and deliberately left for later; none affects correctness of
the output:

- Only CUDA batches requests (up to 8, where rows are batch-invariant);
  ROCm, Vulkan and Metal run one request at a time and queue the rest (up
  to 32). There a running request keeps drafting while others wait.
- Past 2,048 tokens the indexer's scores come back to the host for the
  top-k choice on the CPU, ROCm and Vulkan backends,
  and on Metal for prompts. CUDA (`idx_select`) and Metal while decoding
  (`Backend::attention_topk`) choose on the device.
- A non-streaming request whose client disconnects runs to its end
  (`max_tokens`, default 8,192). Streaming requests are cancelled when the
  client goes away or stops reading for 2 minutes.
- tiny_http has no socket timeouts, so very slow clients can hold threads.
  The server listens on 127.0.0.1 by default; put a proxy with timeouts in
  front before exposing it to a network.
- The Python server's Ollama-style `/api/chat` and `/api/generate` are not
  ported (the Rust server speaks the OpenAI API); `/api/tags` and `/api/ps`
  give times as Unix seconds rather than Python's `ctime` strings.
- Loading a second model unloads the first (`max_loaded = 1`), because two
  copies of a 35B model don't fit on one of our boxes.
- MTP drafting (merge-dec6): one path in the core, `spec::MtpDecoder`.
  Greedy requests draft `--mtp-drafts N` (or `aN`, adaptive), sampled ones
  `--mtp-sampled-drafts N` (speculative sampling; top_k 1–1023 only), each
  only while the request runs alone and at most
  `Backend::invariant_rows() - 1` per step. Defaults per backend
  (`spec::default_drafts`): CUDA greedy 1 / sampled 0, ROCm and Vulkan 1 / 1,
  Metal adaptive up to 3 for both, CPU 0 / 0. On Metal a fixed draft still
  costs too much for chat replies to gain, so adaptive drafting falls back
  to plain decoding there. The MTP head is about 1.5 GB; `--no-mtp` skips it.
- With sampling and a seed, drafting draws the random numbers differently,
  so a seeded request gives different (equally distributed) text with
  drafting on and off.
- The integer weight formats (`--weights q8|q4`) are not supported by the
  CUDA backend yet (it says so when loading); NVFP4 is CUDA only; MLX
  affine weights run on Metal and the CPU reference only.
- Left from the `halo-layers` reviews:
  - Routing on the GPU (`moe_route`) computes the softmax with the device's
    exp; the expert choice is safe, but a routing weight can differ from the
    host's by one bf16 step. Vulkan also routes prompts on the GPU, ROCm on
    the host.
  - The ROCm build only warns when the prebuilt code object is older than
    kernels.hip (timestamps); a source hash would be safer. `ffi.rs` may pair
    HIP 7 with an older rocBLAS if both are installed.
  - Vulkan conformance shows three MoE lines above the limit (explained in
    its README), so `ops_match` is not green there; the model suite is the
    gate.
