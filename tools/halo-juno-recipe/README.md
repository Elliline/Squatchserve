# halo-juno-recipe (2026-12-19)

Test-only tools: Juno's Qwen4-35B-A3B recipe (routed experts 4-bit, everything else 8-bit, output and embeddings
16-bit, MTP kept) built as a GGUF on Halo with the local llama.cpp, then measured with SquatchServe on Vulkan.
Report: `~/reports/halo-juno-recipe-2026-12-19.md` on Halo. Nothing here is used by SquatchServe itself.
Paths are Halo's (`~/juno-recipe`, `~/models`).

- `poison_check.py` (stdlib): file types, no remote-code hooks beyond the FP8 release's own, safetensors headers
  and offsets, tensor names and shapes against Qwen's FP8 release (routed experts fused in the 16-bit release).
- `fp8_match.py` (torch, read-only): rounds every 16-bit tensor with the FP8 release's own scales and compares
  byte for byte with the FP8 release (same byte or the next FP8 value counts as agreeing).
- `build.sh`: 16-bit checkpoint -> BF16 GGUF (offline) -> `llama-quantize` with the recipe's types, no imatrix.
- `sscheck.py`: speed (chat and code, greedy, thinking off, up to 512 tokens, median of 3, decode only, as
  `tools/juno-recipe-test/vcheck.py`) and 10 everyday answers, through SquatchServe's chat API.
- `speed-phase.sh`: one test server on 127.0.0.1:8112 with one drafter setting, `sscheck.py` steps, server stopped.
- `speed-all.sh`: every phase for both GGUFs.

Accuracy uses SquatchServe's own quality test (`quality_against_baselines`, Vulkan) with
`SQUATCHSERVE_QUALITY_CHECKPOINTS=gguf-ud-q4km=<UD folder>,gguf-juno=<this GGUF's folder>`.
