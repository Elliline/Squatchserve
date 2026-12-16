# SquatchServe on the AI Server's RTX 3090s (2026-12-15)

First build and run on the AI Server: 2× RTX 3090 (sm_86, 24 GB each, no
GPU-to-GPU link, PCIe x8), Fedora 44, NVIDIA driver 620.73.

## Building here

- Rust: rustup in the home folder, the pinned 1.100.1.
- CUDA: no system toolkit on this box. The pip CUDA 13.3 kit from
  `~/flashnext-migration/gguf/cuda133env` (nvcc/crt/nvvm 13.3.73, cuBLAS 13.6)
  works. CUDA 13.0 does not: its math headers clash with Fedora 44's
  glibc 2.43 (`rsqrt`/`rsqrtf` exception specification).
- nvcc refuses Fedora's GCC 16, so: `NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"`.
- The build script's rpath only reaches the CUDA library crate, not the
  binaries, so run with `LD_LIBRARY_PATH=$CUDA_HOME/lib`.

```
export CUDA_HOME=$HOME/flashnext-migration/gguf/cuda133env/lib/python3.14/site-packages/nvidia/cu13
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15" LD_LIBRARY_PATH=$CUDA_HOME/lib
cargo build --release -p squatchserve-server --features cuda
```

No source change was needed to build. The default targets (sm_86, sm_121a)
put native 3090 code in the fat binary.

## What passed on a 3090

| Check | Result |
|---|---|
| core tests | 55 passed |
| `ops_match_the_cpu_backend` (bf16, FP8, MXFP8, NVFP4, attention, DeltaNet…) | 182 ok, 0 off; 14 skipped (integer q8/q4 weights are not on CUDA yet) |
| `native_kernels_match_portable`, op part | 196 ops, 0 differ (sm_86 code = portable PTX, bit for bit) |
| `mtp_drafting_matches_plain_greedy` * | same as plain, every setting |
| `mtp_rollback_restores_state` * | ok |
| `dflash2_drafting_matches_plain_greedy` * (blocks 3/4/6/8; chat, code, 2,000 tokens) | same as plain, 128 of 128 tokens each |
| `mtp_sampled_drafting_matches_plain_sampling` * | ok at 3,000 runs (600 runs too few on this model: power check) |
| `dflash2_sampled_drafting_matches_plain_sampling` * | ok at 3,000 runs |

\* On a **20-layer cut of Qwen's FP8 checkpoint** (first 20 of 40 layers,
config edited in a scratch folder; the DFlash2 drafter pointed at layers 15-19).
The whole 35B does not fit one 24 GB card in any format the CUDA backend
reads, and the backend uses one GPU. These tests compare the engine with
itself (drafting vs plain), so they stay valid on the cut model; drafts are
rarely accepted because the heads were trained on layer 40, not 20.
The tests that compare with the PyTorch reference need the whole model.

FP8 and NVFP4 already run on sm_86 through the portable conversion (the
Blackwell instructions are behind `__CUDA_ARCH__ >= 1200`); no 3090 fallback
was needed.

## Speed, 20-layer cut, one 3090, FP8 as stored

`examples/bench.rs`, 128 tokens, greedy, 3 runs, middle result:
**160.0 tok/s (6.25 ms a token)** on a short prompt, **152.0 tok/s** after a
2,048-token prompt; prompt reading 5,710 tok/s. The output layer is 1.3 ms of
each token, the 20 layers about 4.75 ms.

Estimate for all 40 layers split over the two cards (layer split,
one user): about 9.5 ms of layers + 1.3 ms output + handover ≈ **11 ms, ~90 tok/s**
plain. Sparky's MTP/DFlash2 speed-ups (docs/dflash2.md) would put that near
120-130 tok/s for chat and up to ~220 for code. vLLM serves Juno at ~300.

## What is missing

1. Splitting one model over two GPUs (layers on two backends, the per-token
   state handed over through host memory).
2. Juno's W4A16 file (compressed-tensors, int4 g32 experts): refused at
   config; and integer weights have no CUDA path yet.
3. Qwen's BF16 release cannot load: the loader wants the n-gram table in FP8.
