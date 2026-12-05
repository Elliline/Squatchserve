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
- The MTP head is loaded (about 1.5 GB; `--no-mtp` skips it) but not used.
