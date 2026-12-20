#!/bin/bash
# One speed phase: a test SquatchServe on 127.0.0.1:8112 (Vulkan) with one drafter setting,
# sscheck.py steps, then the test server is stopped. The server on 8111 is never touched.
# usage: speed-phase.sh <current|new> <label> <mode> <sscheck steps...>
#   INT8=<SQUATCHSERVE_VK_INT8 value> (default off) for the int8-activation comparison; OUT=<log dir>
#   current: the live engine's code (halo-speed-2026-12-18, built in ~/ss-current)
#   new:     this branch (halo-batched-verify-2026-12-19)
#   modes:   off | mtp1 | mtp2 | mtp3 | mtpNc (N = 1..7 drafts, confidence-gated, SQUATCHSERVE_MTP_CONF=$CONF,
#            default 0.6) | dflash2
set -u
engine=$1; label=$2; mode=$3; shift 3
[[ $label =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad label"; exit 2; }
model=Qwen4-35B-A3B-GGUF-q4run
OUT=${OUT:-$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs}
int8=${INT8:-off}
[[ $int8 =~ ^[a-z0-9,]+$ ]] || { echo "bad INT8"; exit 2; }
case $engine in
  current) SS=$HOME/ss-current/rust/target/release/squatchserve ;;
  new) SS=$HOME/projects/Squatchserve/rust/target/release/squatchserve ;;
  *) echo "bad engine"; exit 2 ;;
esac
conf=${CONF:-0.6}
[[ $conf =~ ^0\.[0-9]+$ ]] || { echo "bad CONF"; exit 2; }
mkdir -p -m 700 "$OUT" && chmod 700 "$OUT"
ss -ltn "sport = :8112" | grep -q LISTEN && { echo "port 8112 in use"; exit 2; }
for v in $(compgen -e | grep "^SQUATCHSERVE_"); do unset "$v"; done
case $mode in
  off) env=(SQUATCHSERVE_DRAFTER=off) ;;
  mtp1|mtp2|mtp3) env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=${mode#mtp}) ;;
  mtp[1-7]c) n=${mode#mtp}; env=(SQUATCHSERVE_DRAFTER=mtp SQUATCHSERVE_MTP=${n%c} SQUATCHSERVE_MTP_CONF=$conf) ;;
  dflash2) env=(SQUATCHSERVE_DRAFTER=dflash2 SQUATCHSERVE_DFLASH2=$HOME/models/Qwen4-35B-A3B-Dflash2) ;;
  *) echo "bad mode"; exit 2 ;;
esac
sp=
trap '[ -n "$sp" ] && { kill $sp 2>/dev/null; wait $sp; }; trap - INT TERM; kill -INT $$' INT TERM
env+=(SQUATCHSERVE_VK_INT8=$int8)
env "${env[@]}" $SS --host 127.0.0.1 --port 8112 --backend vulkan --models-dir $HOME/models --load "$model" \
  >> "$OUT/server-$label.log" 2>&1 < /dev/null &
sp=$!
SSCHECK_SERVER_PID=$sp SSCHECK_LABEL=$label python3 -I $HOME/juno-recipe/tools/sscheck.py 8112 "$model" "$OUT" "$@"
rc=$?
kill $sp 2>/dev/null; wait $sp
trap - INT TERM
echo "phase $label: sscheck exit $rc ($engine $mode ${env[*]})"
exit $rc
