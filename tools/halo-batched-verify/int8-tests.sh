#!/bin/bash
# Correctness with int8 activations (SQUATCHSERVE_VK_INT8=$1): batch invariance, MTP and DFlash2 drafting identical
# to plain greedy, rollback; and the float kernels against the CPU with int8 off.
set -u
L=$HOME/reports/halo-int8-compute-2026-12-19-logs
M=$HOME/models/Qwen4-35B-A3B-GGUF-q4run
export PATH=$HOME/.cargo/bin:$PATH
cd $HOME/projects/Squatchserve/rust || exit 1
v=${1:-}
[[ $v =~ ^[a-z0-9,]+$ ]] || { echo "bad INT8"; exit 2; }
mkdir -p -m 700 "$L"
t() { echo "$(date +%T) start $1 ($v)" >> $L/tests.txt; shift; "$@"; }
t inv env SQUATCHSERVE_VK_INT8=$v SQUATCHSERVE_MODEL_DIR=$M timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 mtp_rollback_restores_state small_batches_are_batch_invariant mtp_drafting_matches_plain_greedy > $L/tests-$v-1.log 2>&1; echo "tests1 $v rc=$?" >> $L/tests.txt
t dfl env SQUATCHSERVE_VK_INT8=$v SQUATCHSERVE_MODEL_DIR=$M SQUATCHSERVE_DFLASH2_DIR=$HOME/models/Qwen4-35B-A3B-Dflash2 timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 dflash2_drafting_matches_plain_greedy > $L/tests-$v-2.log 2>&1; echo "tests2 $v rc=$?" >> $L/tests.txt
t conf env SQUATCHSERVE_VK_INT8=$v SQUATCHSERVE_MTP_CONF=0.8 SQUATCHSERVE_MODEL_DIR=$M timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 mtp_drafting_matches_plain_greedy > $L/tests-$v-3.log 2>&1; echo "tests3 $v rc=$?" >> $L/tests.txt
t cpu env SQUATCHSERVE_VK_INT8=off SQUATCHSERVE_MODEL_DIR=$M timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 gguf_kernels_match_cpu > $L/tests-off-cpu.log 2>&1; echo "tests-cpu rc=$?" >> $L/tests.txt
cargo build --release -p squatchserve-server --features rocm,vulkan --bins --examples >> $L/rebuild.log 2>&1
echo "$(date +%T) TDONE $v" >> $L/tests.txt
