#!/bin/bash
# Correctness of the fewer-launches build (fused kernels on, the default):
# rollback, batch invariance, MTP (plain and confident-guess) and DFlash2
# drafting identical to plain greedy, and the kernels against the CPU.
set -u
L=$HOME/reports/halo-fewer-launches-2026-12-19-logs
M=$HOME/models/Qwen4-35B-A3B-GGUF-q4run
export PATH=$HOME/.cargo/bin:$PATH
cd "$HOME/projects/Squatchserve/rust" || exit 1
mkdir -p -m 700 "$L"
chmod 700 "$L"
run() {
    local name=$1
    shift
    echo "$(date +%T) start $name" >> "$L/tests.txt"
    env SQUATCHSERVE_MODEL_DIR="$M" "$@" timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 "${TESTS[@]}" > "$L/tests-$name.log" 2>&1
    echo "$(date +%T) $name rc=$?" >> "$L/tests.txt"
}
TESTS=(mtp_rollback_restores_state small_batches_are_batch_invariant mtp_drafting_matches_plain_greedy)
run inv
TESTS=(dflash2_drafting_matches_plain_greedy)
run dfl SQUATCHSERVE_DFLASH2_DIR="$HOME/models/Qwen4-35B-A3B-Dflash2"
TESTS=(mtp_drafting_matches_plain_greedy)
run conf SQUATCHSERVE_MTP_CONF=0.8
TESTS=(gguf_kernels_match_cpu)
run cpu
echo "$(date +%T) TDONE" >> "$L/tests.txt"
