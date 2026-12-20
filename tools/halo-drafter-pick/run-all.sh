#!/bin/bash
# Every mode in turn, one test server at a time.
T=$(dirname "$(readlink -f "$0")")
for m in pick mtp dflash2 oldpick; do "$T/phase.sh" $m; done
echo "$(date +%T) ALL DONE" >> "$HOME/reports/halo-drafter-pick-2026-12-20-logs/run.txt"
