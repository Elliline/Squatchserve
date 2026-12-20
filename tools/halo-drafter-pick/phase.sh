#!/bin/bash
# One build and drafting mode on a test server at 127.0.0.1:8112 (8111 is
# never touched); the server is stopped at the end.
#   phase.sh pick|mtp|dflash2|oldpick
# All modes: 8111's settings (DFlash2 folder, MTP 3 drafts, confidence 0.8).
#   pick     the drafter-pick build, drafter left to auto (the new pick)
#   mtp      the drafter-pick build, MTP forced
#   dflash2  the drafter-pick build, DFlash2 forced
#   oldpick  the prompt-speed build (8111's), drafter left to auto (the old pick)
# Runs: short-chat speed (speed.py, six kinds), long context at ~8K and
# ~16K tokens of chat and code (longctx.py, the prompt-switch report's cut
# points); pick also: the 5 facts and the 10 everyday answers.
set -u
mode=$1
if [ "$mode" = oldpick ] && [ -e "$HOME/reports/halo-drafter-pick-2026-12-20-logs/skip-oldpick" ]; then echo "$(date +%T) skipped oldpick" >> "$HOME/reports/halo-drafter-pick-2026-12-20-logs/run.txt"; exit 0; fi
L=$HOME/reports/halo-drafter-pick-2026-12-20-logs
B=$HOME/squatchserve-builds
T=$(dirname "$(readlink -f "$0")")
LC=$HOME/projects/Squatchserve/tools/halo-long-context/longctx.py
model=Qwen4-35B-A3B-GGUF-q4run
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
env=(SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2 SQUATCHSERVE_MTP=3 SQUATCHSERVE_MTP_CONF=0.8)
bin=$B/drafter-pick-2026-12-20/squatchserve
case $mode in
    pick) env+=(SQUATCHSERVE_PICK_LOG=1) ;;
    pick2) bin=$B/drafter-pick-v2-2026-12-20/squatchserve; env+=(SQUATCHSERVE_PICK_LOG=2) ;;
    pick3) bin=$B/drafter-pick-v3-2026-12-20/squatchserve; env+=(SQUATCHSERVE_PICK_LOG=2) ;;
    pick4) bin=$B/drafter-pick-v4-2026-12-20/squatchserve; env+=(SQUATCHSERVE_PICK_LOG=2) ;;
    mtp) env+=(SQUATCHSERVE_DRAFTER=mtp) ;;
    dflash2) env+=(SQUATCHSERVE_DRAFTER=dflash2) ;;
    oldpick) bin=$B/prompt-speed-2026-12-20/squatchserve ;;
    *) echo "bad mode"; exit 2 ;;
esac
if ss -ltn "sport = :8112" | grep -q LISTEN; then echo "port 8112 in use"; exit 2; fi
log() { echo "$(date +%T) $*" | tee -a "$L/run.txt"; }
sp=
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; exit 130' INT TERM
log "start $mode ($bin)"
env "${env[@]}" "$bin" --host 127.0.0.1 --port 8112 --backend vulkan --models-dir "$HOME/models" --load "$model" \
    >> "$L/server-$mode.log" 2>&1 < /dev/null &
sp=$!
SPEED_SERVER_PID=$sp SPEED_LABEL=$mode python3 -I "$T/speed.py" 8112 "$model" "$L" chat prose mention mention2 mixed code >> "$L/speed.txt" 2>&1
log "$mode speed exit $?"
for k in chat code; do
    LONGCTX_SERVER_PID=$sp LONGCTX_LABEL=$mode LONGCTX_OUT=$L python3 -I "$LC" 8112 "$model" "$L" "$k" 8000 16000 >> "$L/longctx.txt" 2>&1
    log "$mode longctx $k exit $?"
done
if [[ $mode == pick* ]]; then
    python3 -I "$T/facts.py" 8112 "$model" "$L/facts-$mode.json" >> "$L/facts.txt" 2>&1
    log "facts exit $?"
    SSCHECK_SERVER_PID=$sp SSCHECK_LABEL=$mode python3 -I "$HOME/juno-recipe/tools/sscheck.py" 8112 "$model" "$L" answers >> "$L/answers.txt" 2>&1
    log "answers exit $?"
fi
kill $sp 2>/dev/null
wait $sp
sp=
log "done $mode"
