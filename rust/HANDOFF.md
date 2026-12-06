# SquatchServe Rust engine: handoff

Branch `rust-core`. The Python server (repo root) is unchanged and stays the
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
    squatchserve-rocm     stub + README      (Halo)
    squatchserve-vulkan   stub + README      (Halo)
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
- MTP head: loaded and shape-checked, not used for drafting yet.

## Halo (ROCm + Vulkan)

**Build**

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # once; rust-toolchain.toml picks 1.100.1
cd rust
cargo build --release -p squatchserve-server                     # CPU only
cargo build --release -p squatchserve-server --features rocm     # once the ROCm backend exists
```

**Test**

```
cargo test --release                                             # unit + security tests (no model)
SQUATCHSERVE_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
  cargo test --release -p squatchserve-cpu -- --ignored --nocapture   # suite on CPU (~4 min)
SQUATCHSERVE_MODEL_DIR=... cargo test --release -p squatchserve-rocm -- --ignored --nocapture
```

**Build first**: the ROCm backend (`crates/squatchserve-rocm/README.md`).
Port `crates/squatchserve-cuda/kernels/kernels.cu` to HIP (nearly 1:1),
rocBLAS `gemm_ex` for bf16 matmuls, the hand-written FFI pattern of
`crates/squatchserve-cuda/src/ffi.rs`. Get `conformance::run(rocm, cpu)`
all "ok" before the model suite. Then Vulkan (`crates/squatchserve-vulkan/README.md`).
Memory: 128 GB shared; the engine needs ~38 GB plus the n-gram table's
page cache, so it fits beside other work.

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
SQUATCHSERVE_MODEL_DIR=... cargo test --release -p squatchserve-cuda -- --ignored --nocapture
```

Stop the agent engine first (`sudo systemctl stop agentsrv`; restart with
`sudo systemctl start agentsrv`): the engine needs ~40 GB of GPU memory.

**Build first** (speed, then NVFP4):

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
5. MTP drafting: the head is loaded (`Model::mtp`); the decode loop needs
   the draft/verify step (vLLM's `qwen4_exp/nvidia/mtp.py` describes it).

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
target/release/squatchserve --backend metal --mtp-drafts 1 --mtp-dir ~/models/Qwen4-35B-A3B-FP8 --models-dir ~/models --load <model name>
```

**Speeds** (M5 Max, 4-bit Unsloth MLX), after night 2 (branch
`studio-metal-speed`): writing about 90 tok/s plain after a short prompt
(night 1: 64), 77 after 2,048 or 8,192 tokens (night 1: 58); drafting
helps on code (sampled 92–94 vs 87–88 plain, greedy 93–96 vs 90) and
repetitive text, but costs on chat (checking 2 rows still costs ~1.8× one
row), so both `--mtp-drafts` and `--mtp-sampled-drafts` default to 0;
use 1 for code-heavy work. Prompts: 2,048 tokens in 2.5 s, 8,192 in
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
- **MTP drafting (greedy)** in core (`engine.rs`, `model.rs`):
  `forward_ext` (all-row logits, the streams, replay data),
  `rollback` (attention caches truncate; DeltaNet conv/state and the
  n-gram conv are restored and replayed over the kept rows), `mtp_forward`
  (the head's own cache, rebuilt from the main model's streams for the
  accepted tokens). `Engine::generate` uses it for temperature-0 requests
  without penalties when `--mtp-drafts N` (1–3) and the head is loaded.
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
  - `core/src/engine.rs`: `prefill_mtp_with`, `mtp_step_sampled`; the
    rollback (DeltaNet conv/state restore and replay) is shared with the
    greedy step. `Engine::mtp_drafts_sampled` (server
    `--mtp-sampled-drafts 0-3`), only for requests with top_k 1–1023.
  - Seeded requests are reproducible per setting, but the same seed gives
    a different (equally likely) reply with drafting on than off.
  - Test to copy: `metal/tests/reference.rs::mtp_sampled_drafting_matches_plain_sampling`
    (600 fixed-seed replies per mode, chi-square per position, plus a
    power check that it tells temperature 1.0 from 0.8; about 12 minutes).
    Its `chi2_tail` / `same_distribution` helpers are backend-free.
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
- **CUDA**: the `LoadOptions` literals and the new `LinearWeight::Affine`
  arm in the CUDA crate were edited without a CUDA machine (it can't be
  compiled on the Mac). Build it on Sparky before merging.

## Known limitations (all machines)

Found in review and deliberately left for later; none affects correctness of
the output:

- One request at a time per model (the scheduler queues the rest, up to 32).
  Batching several sequences is the next big step for throughput.
- Past 2,048 tokens the indexer's scores come back to the host for the
  top-k choice on CPU and CUDA (and on Metal for prompts). Metal does it on
  the device while decoding (`Backend::attention_topk`); port that.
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
- The MTP head is loaded (about 1.5 GB; `--no-mtp` skips it) and used for
  drafting only with `--mtp-drafts N` (greedy) or `--mtp-sampled-drafts N`
  (sampled, speculative sampling; top_k 1–1023 only). On Metal, checking
  drafts still costs too much for chat replies to gain.
