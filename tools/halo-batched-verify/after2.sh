#!/bin/bash
# After the threshold sweep: AMD's next-word rows, then the quality test (FP8 exact, our UD-Q4_K_M, AMD's int4).
set -u
L=$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs
R=$HOME/projects/Squatchserve/rust
export PATH=$HOME/.cargo/bin:$PATH
until grep -q SWEEPDONE "$L/sweep-conf.log" 2>/dev/null; do sleep 30; done
echo "$(date +%T) start amd-kld" >> "$L/after2.txt"
$HOME/amd-hipep/run-amd-py.sh $HOME/amd-hipep/tools/amd_score.py kld $HOME/amd-hipep/model-251eb3e/target $L/amd-kld > $L/amd-kld.log 2>&1; echo "kld rc=$?" >> $L/after2.txt
echo "$(date +%T) start quality" >> "$L/after2.txt"
cd "$R"
SQUATCHSERVE_MODEL_DIR=$HOME/models/Qwen4-35B-A3B-FP8 SQUATCHSERVE_QUALITY_MODES= SQUATCHSERVE_QUALITY_CHECKPOINTS=ud-q4km=$HOME/models/Qwen4-35B-A3B-GGUF-q4run SQUATCHSERVE_QUALITY_LLAMA=$L/amd-kld SQUATCHSERVE_QUALITY_OUT=$L/quality.json timeout 5400 cargo test --release -p squatchserve-vulkan --test reference quality_against_baselines -- --ignored --nocapture --test-threads=1 > $L/quality.log 2>&1; echo "quality rc=$?" >> $L/after2.txt
cargo build --release -p squatchserve-server --features rocm,vulkan --bins --examples >> $L/rebuild.log 2>&1
echo "$(date +%T) AFTER2DONE" >> $L/after2.txt
