#!/bin/bash
# Every speed phase of the comparison, one after another (each starts and stops its own test server on 8112).
set -u
D=$(dirname "$0")
L=$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs
run() { "$D/speed-phase.sh" "$@" >> "$L/speed-all.log" 2>&1 || echo "FAILED: $*" >> "$L/speed-all.log"; }
for e in current new; do
  run $e $e-off off speed-chat speed-prose speed-code answers
  run $e $e-mtp1 mtp1 speed-chat speed-prose
  run $e $e-mtp2 mtp2 speed-chat speed-prose
  run $e $e-mtp3 mtp3 speed-chat speed-prose
  run $e $e-dflash2 dflash2 speed-code
done
run new new-mtp2c mtp2c speed-chat speed-prose
run new new-mtp3c mtp3c speed-chat speed-prose
echo ALLDONE >> "$L/speed-all.log"
