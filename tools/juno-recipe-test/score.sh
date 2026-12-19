#!/bin/bash
# Scores one vcheck.py kld folder with SquatchServe's own quality test (tonight's binary, mixed-nvfp4 3e692a3):
# the exact Qwen FP8 model on CUDA is the reference, the folder's q4km-*.kld files are scored as "llama-q4_k_m"
# (that mode name is the file format's, here it holds vLLM's numbers). Memory guard as always.
# usage: score.sh <label> <kld folder>
set -u
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
label=$1; dir=$2
Q=$HOME/mixed-nvfp4/ss-target/release/build/squatchserve-cuda/e47741c451645384/out/reference-e47741c451645384
FP8=$HOME/rust-core-work/models/Qwen4-35B-A3B-FP8
[ -e "$dir/quality.json" ] && { echo "$dir/quality.json exists"; exit 2; }
SQUATCHSERVE_MODEL_DIR=$FP8 SQUATCHSERVE_QUALITY_MODES= SQUATCHSERVE_QUALITY_LLAMA=$dir SQUATCHSERVE_QUALITY_OUT=$dir/quality.json \
  $HOME/rust-core-work/merge-dec6/guarded.sh "juno-score-$label" 50 "$Q" --ignored --nocapture --test-threads=1 quality_against_baselines
echo "exit $? (a 'worse than the baseline' failure only compares with llama.cpp's Q4_K_M baseline; the numbers are in quality.json)"
