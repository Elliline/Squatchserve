# SquatchServe Rust engine: handoff

Branch `rust-core`; the AMD (Halo) layers are on `halo-layers` (not merged
yet). The Python server (repo root) is unchanged and stays the
reference. Everything Rust is in this `rust/` folder:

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
    squatchserve-metal    stub + README      (Studio)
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
- MTP head: drafts tokens (`--mtp N`, default 1; 0 = off). Each step the
  head drafts N tokens, the main model checks them in one pass, and the
  caches are rolled back past the first rejected one (DeltaNet: saved state
  plus a replay of the kept rows; attention: positional). Greedy output is
  identical to plain decoding; with sampling, `Sampler::verify_draft` keeps
  the exact distribution (speculative sampling).
- `--weights` (or `SQUATCHSERVE_WEIGHTS`): `bf16` (default, exact),
  `fp8` (dense linears to FP8 blocks), `q8` (dense linears int8),
  `q4` (dense linears and routed experts int4, ~23.5 GB). The router and
  the shared-expert gate always stay exact. The lossy formats are faster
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

**Run**: `--backend auto` picks ROCm, then Vulkan; `--backend vulkan`
chooses Vulkan.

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
SQUATCHSERVE_CUDA_ARCH=compute_121 cargo build ...               # optional: PTX for GB10 directly
```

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
does it only while `MemAvailable` stays at least the rest of the table plus
30 GB, checked again before each of the 128 shards; otherwise the rows are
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
  and the fastest (`SQUATCHSERVE_MTP=0` off, `N` drafts, `aN` adaptive).
  Only for plain greedy requests on a batch-invariant backend; output is
  identical to plain greedy (test `mtp_matches_greedy`).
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
1. Speed of the existing path, measured in the report: decode spends most
   time in many small kernel launches (about 1,500 per token) and the
   per-layer router read-back. CUDA graphs for decode, fusing the hyper-
   connection ops, and a fused MoE kernel are the big wins.
2. `delta_rule` reads the prompt one token at a time: port the chunked
   algorithm (transformers' `torch_chunk_gated_delta_rule`) for prompts.
3. Prompt attention is a simple kernel: a flash-attention style tiled
   kernel for long prompts.
4. NVFP4: a new `LinearWeight` variant (or a second backend crate) for
   RadixArk's NVFP4 checkpoint. GB10 (sm_121) has FP4 tensor cores; the
   reference for NVFP4 has to be made anew (its numbers differ from FP8).
5. MTP drafting is now in the core (branch `halo-layers`, `--mtp N`,
   default 1). On CUDA: check that greedy text with `--mtp 1` equals
   `--mtp 0` (bench prints this), and that the attention kernel gives the
   same numbers for 1-4 query rows as for 1 (on Vulkan the key-chunk count
   had to be fixed for small batches to get this).

## Studio (Metal / MLX)

**Build**

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cd rust && cargo build --release -p squatchserve-server          # CPU only, to start
cargo test --release                                              # unit + security tests
```

**Test**: as above with `-p squatchserve-metal` once it exists; the
conformance test first.

**Build first**: the Metal backend (`crates/squatchserve-metal/README.md`),
via MLX's C API or plain Metal kernels. Memory is the constraint on 64 GB:
keep experts FP8 (31.5 GB), use `--no-mtp`, leave the n-gram table on
disk (it is memory-mapped; 16 rows per token). The CPU reference suite
needs the same ~37 GB of weights through the page cache and will be slow
on 64 GB; run the conformance test there and the full suite on the GPU
backend.

## Known limitations (all machines)

Found in review and deliberately left for later; none affects correctness of
the output:

- One request at a time per model (the scheduler queues the rest, up to 32).
  Batching several sequences is the next big step for throughput.
- Past 2,048 tokens the indexer's scores come back to the host for the
  top-k choice: fine at a few thousand tokens, slow at hundreds of
  thousands. Do the top-k on the device and return only the chosen groups.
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
- MTP drafting is implemented in the core but only measured on Halo; the
  CUDA backend gets it through the trait defaults (check it on Sparky).
- The integer weight formats (`--weights q8|q4`) are not supported by the
  CUDA backend yet (it says so when loading).
- Left from the `halo-layers` reviews:
  - With sampling and a seed, MTP draws extra random numbers, so a seeded
    request gives different (equally distributed) text with `--mtp 0` and
    `--mtp 1`.
  - Routing on the GPU (`moe_route`) computes the softmax with the device's
    exp; the expert choice is safe, but a routing weight can differ from the
    host's by one bf16 step. Vulkan also routes prompts on the GPU, ROCm on
    the host.
  - `Model::commit` is not atomic: an error in the middle leaves the
    sequence state inconsistent (the request fails; the next starts fresh).
  - The ROCm build only warns when the prebuilt code object is older than
    kernels.hip (timestamps); a source hash would be safer. `ffi.rs` may pair
    HIP 7 with an older rocBLAS if both are installed.
  - Vulkan conformance shows three MoE lines above the limit (explained in
    its README), so `ops_match` is not green there; the model suite is the
    gate.
