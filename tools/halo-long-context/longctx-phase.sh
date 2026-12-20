#!/bin/bash
# Long-context speed and output, one build and drafting mode per phase, on a
# test server at 127.0.0.1:8112 (8111 is never touched). The server is
# stopped at the end of the phase.
#   longctx-phase.sh <binary> <label> off|mtp3c|dflash2 [extra VAR=value ...]
# off: chat and code prompts; mtp3c (3 drafts, confidence 0.8, as on 8111):
# chat; dflash2: code. Lengths: about 1k, 2k, 4k, 8k, 16k and 32k tokens.
set -u
bin=$1 label=$2 mode=$3
shift 3
[[ $label =~ ^[a-z0-9-]+$ ]] || { echo "bad label"; exit 2; }
[ -x "$bin" ] || { echo "no binary $bin"; exit 2; }
# results folder: LONGCTX_OUT (a folder under ~/reports), default the Dec 20 long-context logs
OUT=${LONGCTX_OUT:-$HOME/reports/halo-long-context-2026-12-20-logs}
case $OUT in "$HOME"/reports/*) ;; *) echo "LONGCTX_OUT must be under ~/reports"; exit 2 ;; esac
[[ $OUT =~ ^[A-Za-z0-9/._-]+$ && $OUT != *..* ]] || { echo "bad LONGCTX_OUT"; exit 2; }
TOOLS=$(dirname "$(readlink -f "$0")")
model=Qwen4-35B-A3B-GGUF-q4run
LENGTHS=(1000 2000 4000 8000 16000 32000)
mkdir -p -m 700 "$OUT"
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
case $mode in
    off) env=(SQUATCHSERVE_DRAFTER=off); kinds=(chat code) ;;
    mtp3c) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=3 SQUATCHSERVE_MTP_CONF=0.8); kinds=(chat) ;;
    dflash2) env=(SQUATCHSERVE_DRAFTER=dflash2 SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2); kinds=(code) ;;
    *) echo "bad mode"; exit 2 ;;
esac
for kv in "$@"; do
    [[ $kv =~ ^SQUATCHSERVE_[A-Z0-9_]+=[A-Za-z0-9._-]*$ ]] || { echo "bad extra setting $kv"; exit 2; }
    env+=("$kv")
done
if ss -ltn "sport = :8112" | grep -q LISTEN; then echo "port 8112 in use"; exit 2; fi
sp=
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; exit 130' INT TERM
env "${env[@]}" "$bin" --host 127.0.0.1 --port 8112 --backend vulkan --models-dir "$HOME/models" --load "$model" \
    >> "$OUT/server-$label-$mode.log" 2>&1 < /dev/null &
sp=$!
rc=0
for k in "${kinds[@]}"; do
    LONGCTX_SERVER_PID=$sp LONGCTX_LABEL=$label-$mode python3 -I "$TOOLS/longctx.py" 8112 "$model" "$OUT" "$k" "${LENGTHS[@]}" || rc=$?
done
kill $sp 2>/dev/null
wait $sp
sp=
echo "phase $label-$mode: exit $rc"
