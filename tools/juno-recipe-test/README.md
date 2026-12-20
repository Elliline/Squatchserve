# juno-recipe-test (2026-12-18/19)

Test-only tools: Juno's Qwen4-35B-A3B W4A16 build and vLLM launch (AI Server `~/qwen4-serve.sh`), reproduced on
Sparky (GB10) and scored with tonight's checks (`~/reports/mixed-nvfp4-2026-12-19.md`). Report:
`~/reports/juno-recipe-on-sparky-2026-12-19.md`. Nothing here is used by SquatchServe itself.

- `quant.sh`: rebuilds the checkpoint from `Qwen/Qwen4-35B-A3B@c93e56b8` with the recipe's pinned quantizer
  (lulakien/qwen4-35b-a3b-2x3090 @ 40e5cb2, `quant/quantize_w4a16.py`, sha256-checked), same image digest (arm64).
- `tensor_hash.py`, `tensor_get.py`: stdlib, read-only per-tensor hashes / bytes, to compare two copies.
- `serve-sparky.sh`: Juno's launch on one GB10 (changes listed in its header), test port 127.0.0.1:8130.
- `lift-sm86-gate.sh`: patched copies of two recipe overlay files for the `w8` mode (int8 dense layers on GB10).
- `phase.sh`: one test phase (server under the memory guard, `vcheck.py` steps, server stopped).
- `vcheck.py`: prose/code log-probabilities as llama-perplexity `--kl-divergence-base` files, 5 facts,
  10 everyday answers, plain/MTP speed.
- `score.sh`: scores those files with SquatchServe's own `quality_against_baselines` test against the exact
  Qwen FP8 model (`SQUATCHSERVE_QUALITY_LLAMA`); the result shows up under the format's name, `llama-q4_k_m`.

Paths are Sparky's (`~/juno-recipe`).
