#!/bin/bash
# Speed and word-for-word output: the live build's binary against the
# fewer-launches build, both on a test server at 127.0.0.1:8112 (one at a
# time; the server on 8111 is never touched), in plain mode, MTP with the
# confident-guess setting (3 drafts, confidence 0.8, as on 8111) and DFlash2.
# Every phase: chat, prose and code speed (3 runs each, the replies' text
# kept) and the 10 everyday questions. Each test server is stopped after its
# phase.
#   fewer-launches-speed.sh [round label, default r1]
set -u
round=${1:-r1}
[[ $round =~ ^[a-z0-9]+$ ]] || { echo "bad round"; exit 2; }
OUT=$HOME/reports/halo-fewer-launches-2026-12-19-logs
LIVE=$HOME/squatchserve-builds/new-batched-verify-2026-12-19/squatchserve
NEW=$HOME/squatchserve-builds/fewer-launches-2026-12-19/squatchserve
model=Qwen4-35B-A3B-GGUF-q4run
mkdir -p -m 700 "$OUT"
chmod 700 "$OUT"
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
sp=
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; trap - INT TERM; kill -INT $$' INT TERM
phase() {
    local engine=$1 mode=$2 bin env label
    case $engine in live) bin=$LIVE ;; new) bin=$NEW ;; *) return 2 ;; esac
    case $mode in
        off) env=(SQUATCHSERVE_DRAFTER=off) ;;
        mtp3c) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=3 SQUATCHSERVE_MTP_CONF=0.8) ;;
        dflash2) env=(SQUATCHSERVE_DRAFTER=dflash2 SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2) ;;
        *) return 2 ;;
    esac
    label=$round-$engine-$mode
    if ss -ltn "sport = :8112" | grep -q LISTEN; then echo "port 8112 in use"; return 2; fi
    env "${env[@]}" "$bin" --host 127.0.0.1 --port 8112 --backend vulkan --models-dir "$HOME/models" --load "$model" \
        >> "$OUT/server-$label.log" 2>&1 < /dev/null &
    sp=$!
    SSCHECK_SERVER_PID=$sp SSCHECK_LABEL=$label python3 -I "$HOME/juno-recipe/tools/sscheck.py" 8112 "$model" "$OUT" speed-chat speed-prose speed-code answers
    local rc=$?
    kill $sp 2>/dev/null
    wait $sp
    sp=
    echo "phase $label: sscheck exit $rc"
}
for mode in off mtp3c dflash2; do
    phase live $mode
    phase new $mode
done
trap - INT TERM
echo "SPEED DONE $round"
