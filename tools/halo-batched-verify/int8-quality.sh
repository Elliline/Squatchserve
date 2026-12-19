#!/bin/bash
# Next-word agreement, KL and perplexity against FP8 and the 5 facts, for the GGUF build with each int8 setting
# (SQUATCHSERVE_VK_INT8), one after another. Usage: int8-quality.sh <setting>...
set -u
L=$HOME/reports/halo-int8-compute-2026-12-19-logs
export PATH=$HOME/.cargo/bin:$PATH
cd $HOME/projects/Squatchserve/rust
for v in "$@"; do
    echo "$(date +%T) start $v" >> $L/quality.txt
    SQUATCHSERVE_VK_INT8=$v SQUATCHSERVE_MODEL_DIR=$HOME/models/Qwen4-35B-A3B-FP8 SQUATCHSERVE_QUALITY_MODES= SQUATCHSERVE_QUALITY_CHECKPOINTS=ud-q4km=$HOME/models/Qwen4-35B-A3B-GGUF-q4run SQUATCHSERVE_QUALITY_OUT=$L/quality-$v.json timeout 3000 cargo test --release -p squatchserve-vulkan --test reference quality_against_baselines -- --ignored --nocapture --test-threads=1 > $L/quality-$v.log 2>&1
    echo "$(date +%T) $v rc=$? $(grep -h '^ckpt' $L/quality-$v.log | head -1)" >> $L/quality.txt
done
cargo build --release -p squatchserve-server --features rocm,vulkan --bins --examples >> $L/rebuild.log 2>&1
echo "$(date +%T) QDONE" >> $L/quality.txt
