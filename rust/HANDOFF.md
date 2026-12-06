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

**Measured** (Halo, 128 tokens written, median of 2 runs; llama.cpp Vulkan
with UD-Q4_K_M, ~4.8 bits: 51 tokens/s, 59 with MTP, 2,048 tokens read in
1.4 s):

| | ROCm bf16 | Vulkan bf16 | ROCm q4 | Vulkan q4 |
|---|---|---|---|---|
| writing, short prompt, MTP off | 28.0 | 29.6 | 56.9 | 60.1 |
| writing, short prompt, MTP 1 | 36.0 | 35.6 | 66.0 | 61.6 |
| writing after 2,048 tokens, MTP off / 1 | 25.4 / 34.0 | 27.6 / 31.8 | 47.2 / 51.1 | 53.3 / 56.0 |
| time to first token, short prompt | 0.50 s | 0.50 s | 0.55 s | 0.56 s |
| reading 2,048 tokens | 2.8 s | 3.1 s | 3.4 s | 3.0 s |
| reading 8,192 tokens | 12.9 s | 15.6 s | 15.7 s | 14.6 s |
| GPU memory after loading | 39.1 GB | 39.1 GB | 23.4 GB | 23.6 GB |

Writing with exact bf16 weights is limited by memory bandwidth (~6.4 GB
read per token at ~230 GB/s); the rest is ~1,600 small launches per
token. Prompt reading is where llama.cpp is still 2x ahead.

**Next**

1. Prompt reading: attention for prompts is a simple kernel (0.9 s of
   3.0 s at 2,048 tokens on Vulkan); a flash-attention style tiled kernel.
   The delta rule reads prompts one token at a time: the chunked
   algorithm. WMMA (gfx1151 matrix cores) for the prompt GEMMs.
2. Writing: fuse more small jobs (hyper-connection read/write, norms) or
   record decode once (Vulkan command-buffer reuse / HIP graphs).
3. A better 4-bit format (per-group zero points or K-quants style) to
   cut the 7 mismatches; and converting experts at load takes ~30 s
   (cache the converted file).
4. ROCm memory: the pool caps cached buffers at 8 GB; memory after long
   bench sessions is ~41 GB with bf16.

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
  - No test yet that `forward_ex(undo)` + `commit(keep)` + continuing gives
    the same caches as plain forwarding (MTP rollback); today it is checked
    end to end (greedy MTP text equals plain decoding on both Halo backends).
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
