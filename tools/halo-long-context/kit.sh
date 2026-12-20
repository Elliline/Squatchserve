#!/bin/bash
# The usual checks on a new build, one GPU job at a time, after the
# long-context measurement (run-new.txt ends with NEW DONE):
#  1. engine tests: rollback, batch invariance, MTP (plain and confidence 0.8)
#     and DFlash2 drafting equal plain greedy, GGUF kernels against the CPU,
#     the GPU group choice against the host's
#  2. next-word agreement with FP8 (prose, code) and the 5 facts
#     (quality_against_baselines, as in the Dec 19 reports)
#  3. short-context speed and the 10 everyday answers: the starting build and
#     the new one on 127.0.0.1:8112 (8111 is never touched), plain, MTP
#     (3 drafts, confidence 0.8) and DFlash2
# Settings (defaults: the Dec 20 long-context job): KIT_LOGS, a folder
# under ~/reports; KIT_BASE and KIT_NEW, server binaries under
# ~/squatchserve-builds.
set -u
L=${KIT_LOGS:-$HOME/reports/halo-long-context-2026-12-20-logs}
R=$HOME/projects/Squatchserve/rust
M=$HOME/models/Qwen4-35B-A3B-GGUF-q4run
BASE=${KIT_BASE:-$HOME/squatchserve-builds/fewer-launches-2026-12-19/squatchserve}
NEW=${KIT_NEW:-$HOME/squatchserve-builds/long-context-2026-12-20/squatchserve}
ok_path() { [[ $2 == "$1"/* && $2 =~ ^[A-Za-z0-9/._-]+$ && $2 != *..* ]]; }
ok_path "$HOME/reports" "$L" || { echo "KIT_LOGS must be a folder under ~/reports"; exit 2; }
for b in "$BASE" "$NEW"; do
    ok_path "$HOME/squatchserve-builds" "$b" && [ -x "$b" ] || { echo "KIT_BASE and KIT_NEW must be binaries under ~/squatchserve-builds"; exit 2; }
done
export PATH=$HOME/.cargo/bin:$PATH
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
until grep -q "NEW DONE" "$L/run-new.txt" 2>/dev/null; do sleep 30; done
log() { echo "$(date +%T) $*" >> "$L/kit.txt"; }
cd "$R" || exit 1
t() {
    local name=$1
    shift
    log "start $name"
    env SQUATCHSERVE_MODEL_DIR="$M" "$@" timeout 3000 cargo test --release -p squatchserve-vulkan --test reference -- --ignored --nocapture --test-threads=1 "${TESTS[@]}" > "$L/tests-$name.log" 2>&1
    log "$name rc=$?"
}
TESTS=(mtp_rollback_restores_state small_batches_are_batch_invariant mtp_drafting_matches_plain_greedy gpu_group_choice_matches_the_host)
t inv
TESTS=(dflash2_drafting_matches_plain_greedy)
t dfl SQUATCHSERVE_DFLASH2_DIR="$HOME/models/Qwen4-35B-A3B-Dflash2"
TESTS=(mtp_drafting_matches_plain_greedy)
t conf SQUATCHSERVE_MTP_CONF=0.8
TESTS=(gguf_kernels_match_cpu q8_0_prompt_batches_match_rows_alone gguf_prompt_experts_match_tokens_alone)
t cpu
log "start quality"
SQUATCHSERVE_MODEL_DIR=$HOME/models/Qwen4-35B-A3B-FP8 SQUATCHSERVE_QUALITY_MODES= SQUATCHSERVE_QUALITY_CHECKPOINTS=ud-q4km=$M \
    SQUATCHSERVE_QUALITY_LLAMA=$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs/amd-kld SQUATCHSERVE_QUALITY_OUT=$L/quality.json \
    timeout 5400 cargo test --release -p squatchserve-vulkan --test reference quality_against_baselines -- --ignored --nocapture --test-threads=1 > "$L/quality.log" 2>&1
log "quality rc=$?"
sp=
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; exit 130' INT TERM
phase() {
    local engine=$1 mode=$2 bin env label
    case $engine in base) bin=$BASE ;; new) bin=$NEW ;; *) return 2 ;; esac
    case $mode in
        off) env=(SQUATCHSERVE_DRAFTER=off) ;;
        mtp3c) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=3 SQUATCHSERVE_MTP_CONF=0.8) ;;
        dflash2) env=(SQUATCHSERVE_DRAFTER=dflash2 SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2) ;;
        *) return 2 ;;
    esac
    label=short-$engine-$mode
    if ss -ltn "sport = :8112" | grep -q LISTEN; then log "port 8112 in use"; return 2; fi
    env "${env[@]}" "$bin" --host 127.0.0.1 --port 8112 --backend vulkan --models-dir "$HOME/models" --load "$(basename "$M")" \
        >> "$L/server-$label.log" 2>&1 < /dev/null &
    sp=$!
    SSCHECK_SERVER_PID=$sp SSCHECK_LABEL=$label python3 -I "$HOME/juno-recipe/tools/sscheck.py" 8112 "$(basename "$M")" "$L" speed-chat speed-prose speed-code answers >> "$L/short-speed.txt" 2>&1
    log "phase $label: sscheck exit $?"
    kill $sp 2>/dev/null
    wait $sp
    sp=
}
for mode in off mtp3c dflash2; do
    phase base $mode
    phase new $mode
done
trap - INT TERM
log KITDONE
