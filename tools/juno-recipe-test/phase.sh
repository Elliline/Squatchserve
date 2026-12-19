#!/bin/bash
# One test phase: start serve-sparky.sh under the memory guard, run vcheck.py steps, stop the server.
# usage: phase.sh <label> <mtp|plain> <stock|w8> <vcheck steps...>
set -u
label=$1; spec=$2; num=$3; shift 3
[[ $label =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad label"; exit 2; }
J=$HOME/juno-recipe
OUT=$J/res/$label
mkdir -p -m 700 "$J/res"
systemctl is-active -q agentsrv agentsrv.timer && { echo "REFUSED: agentsrv running"; exit 2; }
ss -ltn "sport = :8130" | grep -q LISTEN && { echo "port 8130 in use"; exit 2; }
$HOME/rust-core-work/merge-dec6/guarded.sh "juno-vllm-$label" 80 $J/tools/serve-sparky.sh "$label" "$spec" "$num" &
gp=$!
trap 'docker stop -t 30 juno-test >/dev/null 2>&1; wait $gp; exit 130' INT TERM
VCHECK_GUARD_PID=$gp VCHECK_LABEL=$label python3 -I $J/tools/vcheck.py 8130 qwen4-35b-a3b-w4a16 "$OUT" "$@"
rc=$?
docker stop -t 30 juno-test >/dev/null 2>&1
wait $gp
trap - INT TERM
echo "phase $label: vcheck exit $rc"
exit $rc
