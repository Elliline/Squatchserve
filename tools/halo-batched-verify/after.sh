#!/bin/bash
# GPU work after speed-all.sh, one job at a time: correctness tests and verify cost on the final build, AMD's engine
# on our speed prompts, AMD's next-word rows and fact answers, then the quality test (FP8 exact vs our GGUF vs AMD).
set -u
L=$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs
R=$HOME/projects/Squatchserve/rust
export PATH=$HOME/.cargo/bin:$PATH
until grep -q ALLDONE "$L/speed-all.log" 2>/dev/null; do sleep 30; done
step() { echo "$(date +%T) start $1" >> "$L/after.txt"; }
cd "$R"
step verifycost
./target/release/examples/verifycost ~/models/Qwen4-35B-A3B-GGUF-q4run --backend vulkan --ks 1,2,3,4,8 > $L/verifycost-final.log 2>&1
SQUATCHSERVE_GROUPED_EXPERTS=0 SQUATCHSERVE_VK_NATIVE_CKPT=0 ./target/release/examples/verifycost ~/models/Qwen4-35B-A3B-GGUF-q4run --backend vulkan --ks 1,2,3,4,8 > $L/verifycost-final-both-off.log 2>&1
$HOME/ss-current/rust/target/release/examples/verifycost ~/models/Qwen4-35B-A3B-GGUF-q4run --backend vulkan --ks 1,2,3,4,8 > $L/verifycost-current.log 2>&1
step tests
M=$HOME/models/Qwen4-35B-A3B-GGUF-q4run
SQUATCHSERVE_MODEL_DIR=$M timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 mtp_rollback_restores_state small_batches_are_batch_invariant mtp_drafting_matches_plain_greedy > $L/tests-final-1.log 2>&1; echo "tests1 rc=$?" >> $L/after.txt
SQUATCHSERVE_MODEL_DIR=$M SQUATCHSERVE_DFLASH2_DIR=$HOME/models/Qwen4-35B-A3B-Dflash2 timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 dflash2_drafting_matches_plain_greedy gguf_kernels_match_cpu > $L/tests-final-2.log 2>&1; echo "tests2 rc=$?" >> $L/after.txt
SQUATCHSERVE_MTP_CONF=0.6 SQUATCHSERVE_MODEL_DIR=$M timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 mtp_drafting_matches_plain_greedy > $L/tests-final-3-conf.log 2>&1; echo "tests3 rc=$?" >> $L/after.txt
# cargo test may rebuild the server without features: rebuild it
cargo build --release -p squatchserve-server --features rocm,vulkan --bins --examples > $L/rebuild.log 2>&1
step amd-speed
$HOME/amd-hipep/amd-speed.sh
step amd-kld
$HOME/amd-hipep/run-amd-py.sh $HOME/amd-hipep/tools/amd_score.py kld $HOME/amd-hipep/model-251eb3e/target $L/amd-kld > $L/amd-kld.log 2>&1; echo "kld rc=$?" >> $L/after.txt
step amd-facts
$HOME/amd-hipep/run-amd-py.sh $HOME/amd-hipep/tools/amd_score.py facts $HOME/amd-hipep/model-251eb3e/target $L/amd-facts.json > $L/amd-facts.log 2>&1; echo "facts rc=$?" >> $L/after.txt
step quality
SQUATCHSERVE_MODEL_DIR=$HOME/models/Qwen4-35B-A3B-FP8 SQUATCHSERVE_QUALITY_MODES= SQUATCHSERVE_QUALITY_CHECKPOINTS=ud-q4km=$M SQUATCHSERVE_QUALITY_LLAMA=$L/amd-kld SQUATCHSERVE_QUALITY_OUT=$L/quality.json timeout 5400 cargo test --release -p squatchserve-vulkan --test reference quality_against_baselines -- --ignored --nocapture --test-threads=1 > $L/quality.log 2>&1; echo "quality rc=$?" >> $L/after.txt
cargo build --release -p squatchserve-server --features rocm,vulkan --bins --examples >> $L/rebuild.log 2>&1
echo "$(date +%T) AFTERDONE" >> $L/after.txt
