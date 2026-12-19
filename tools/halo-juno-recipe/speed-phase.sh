#!/bin/bash
# One speed phase: a test SquatchServe on 127.0.0.1:8112 (Vulkan) with one drafter setting,
# sscheck.py steps, then the test server is stopped. The server on 8111 is never touched.
# usage: speed-phase.sh <model folder name> <label> <off|mtp1|mtp2|mtp1cut|mtp2cut|dflash2> <sscheck steps...>
# mtpNcut: MTP drafts with the output head cut to 65,536 + 384 ids (SQUATCHSERVE_MTP_VOCAB=65536), the GGUF
# default for a quantized head; a 16-bit head is not cut unless asked (test server only, defaults unchanged).
set -u
model=$1; label=$2; mode=$3; shift 3
[[ $label =~ ^[A-Za-z0-9_-]+$ && $model =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad name"; exit 2; }
OUT=$HOME/reports/halo-juno-recipe-2026-12-19-logs
SS=$HOME/projects/Squatchserve/rust/target/release/squatchserve
mkdir -p -m 700 "$OUT"
ss -ltn "sport = :8112" | grep -q LISTEN && { echo "port 8112 in use"; exit 2; }
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
case $mode in
  off) env=(SQUATCHSERVE_DRAFTER=off) ;;
  mtp1) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=1) ;;
  mtp2) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=2) ;;
  mtp1cut) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=1 SQUATCHSERVE_MTP_VOCAB=65536) ;;
  mtp2cut) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=2 SQUATCHSERVE_MTP_VOCAB=65536) ;;
  dflash2) env=(SQUATCHSERVE_DRAFTER=dflash2 SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2) ;;
  *) echo "bad mode"; exit 2 ;;
esac
sp=
# Ctrl-C stops the server, then this script dies of SIGINT so speed-all.sh stops too
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; trap - INT TERM; kill -INT $$' INT TERM
env "${env[@]}" $SS --host 127.0.0.1 --port 8112 --backend vulkan --models-dir $HOME/models --load "$model" \
  >> "$OUT/server-$label.log" 2>&1 < /dev/null &
sp=$!
SSCHECK_SERVER_PID=$sp SSCHECK_LABEL=$label python3 -I $HOME/juno-recipe/tools/sscheck.py 8112 "$model" "$OUT" "$@"
rc=$?
kill $sp 2>/dev/null; wait $sp
trap - INT TERM
echo "phase $label: sscheck exit $rc"
exit $rc
