#!/bin/bash
# The confidence gate's threshold and draft cap on chat and prose (new build only).
set -u
D=$(dirname "$0")
L=$HOME/reports/halo-amd-vs-squatchserve-2026-12-19-logs
run() { CONF=$1 "$D/speed-phase.sh" new "$2" "$3" speed-chat speed-prose >> "$L/sweep-conf.log" 2>&1 || echo "FAILED: $*" >> "$L/sweep-conf.log"; }
run 0.8 new-mtp3c-t08 mtp3c
run 0.4 new-mtp3c-t04 mtp3c
run 0.6 new-mtp4c-t06 mtp4c
run 0.8 new-mtp4c-t08 mtp4c
echo SWEEPDONE >> "$L/sweep-conf.log"
