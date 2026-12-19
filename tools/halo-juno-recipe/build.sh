#!/bin/bash
# Juno's recipe as a GGUF (Halo, 2026-12-19), with the local llama.cpp (~/bench/llama.cpp @ fac2b1567).
# 1. Qwen's 16-bit checkpoint -> one BF16 GGUF (MTP layer kept, no vision tower), offline.
# 2. llama-quantize, no imatrix (no calibration): routed experts Q4_K, n-gram table Q8_0,
#    token embedding and output layer BF16, every other matrix Q8_0 (the base type);
#    norms, router, conv and indexer stay as llama-quantize keeps them (F32/BF16).
# Afterwards: check every tensor's type (gguf-py's GGUFReader) and run ggufcheck against the FP8 release.
# usage: build.sh <bf16 folder> <work folder> <final model folder>
set -euo pipefail
SRC=$1; WORK=$2; DST=$3
L=$HOME/bench/llama.cpp
[ -e "$DST" ] && { echo "refusing: $DST exists"; exit 1; }
mkdir -p "$WORK"
BF=$WORK/Qwen4-35B-A3B-BF16.gguf
# a BF16 GGUF already in WORK is reused only if it was made from this same source folder
if [ -e "$BF" ] && [ "$(cat "$BF.source" 2>/dev/null)" != "$(realpath "$SRC")" ]; then
  echo "refusing: $BF was not made from $SRC"; exit 1
fi
if [ ! -e "$BF" ]; then
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    nice -n 10 /opt/comfyui/venv-amd/bin/python $L/convert_hf_to_gguf.py "$SRC" --outtype bf16 --outfile "$BF.part"
  realpath "$SRC" > "$BF.source"
  mv "$BF.part" "$BF"
fi
[ -e "$DST.part" ] && { echo "refusing: $DST.part exists (an earlier run stopped)"; exit 1; }
mkdir "$DST.part"
nice -n 10 $L/build-vulkan/bin/llama-quantize \
  --tensor-type '^token_embd\.weight$=bf16' \
  --tensor-type '^output\.weight$=bf16' \
  --tensor-type '^per_layer_token_embd\.weight$=q8_0' \
  --tensor-type '_exps\.weight$=q4_k' \
  "$BF" "$DST.part/Qwen4-35B-A3B-juno-recipe.gguf" Q8_0 16
mv "$DST.part" "$DST"
