#!/bin/bash
# Juno's W4A16 rebuild (AI Server ~/model-refresh-2026-12-09/scripts/quant-2026-12-09.sh) on Sparky:
# same quantizer (pinned sha256), same image digest (its arm64 build), CPU, OMP_NUM_THREADS=24, same flags.
# Sparky's FP8 source is Qwen4-35B-A3B-FP8@4d35041 (Juno's PROVENANCE: its table shards are identical to 96ea0a8),
# hard-linked into ~/juno-recipe/fp8link (the quantizer hard-links table-only shards into the output).
set -euo pipefail
J=$HOME/juno-recipe
Q=$J/recipe/quant
OUT=$J/fp8link/w4a16-build-c93e56b8
[ -e "$OUT" ] && { echo "refusing: $OUT exists"; exit 1; }
sha256sum -c --quiet - <<SUMS
2505c090900b196a41fe14088c75b63bebc25347973019d0969c763e98170efc  $Q/quantize_w4a16.py
278b23827e972a4a94be9a6e4988d40f686e99c14901c2842d9c7290fac21084  $Q/sizes_fp8.json
SUMS
mkdir "$OUT"
exec nice -n 10 docker run --rm --name juno-quant --network=none --user "$(id -u):$(id -g)" \
  --cap-drop=all --security-opt no-new-privileges --pids-limit 512 --memory 64g \
  -e HOME=/tmp -e OMP_NUM_THREADS=24 \
  -v $Q/quantize_w4a16.py:/q/quantize_w4a16.py:ro -v $Q/sizes_fp8.json:/q/sizes_fp8.json:ro -v $J/bf16-c93e56b8:/b:ro \
  -v $J/fp8link:/f -v $J/sizes_bf16-c93e56b8.from-hf.json:/sizes_bf16.json:ro \
  --entrypoint python3 vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 \
  /q/quantize_w4a16.py --bf16 /b --fp8 /f --out /f/w4a16-build-c93e56b8 \
  --sizes /sizes_bf16.json --sizes-fp8 /q/sizes_fp8.json --device cpu
