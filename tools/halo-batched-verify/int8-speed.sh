#!/bin/bash
# Speed of this branch's build with each SQUATCHSERVE_VK_INT8 setting: plain (chat, prose, code), MTP up to 3
# drafts with the confidence gate 0.8 (chat, prose; the live 8111 setting), DFlash2 (code). Test port 8112.
set -u
D=$(dirname "$0")
export OUT=$HOME/reports/halo-int8-compute-2026-12-19-logs
for i8 in "$@"; do
    [[ $i8 =~ ^[a-z0-9]+$ ]] || { echo "one INT8 part per argument (labels can't hold commas): $i8" >> $OUT/speed.log; continue; }
    INT8=$i8 "$D/speed-phase.sh" new "i8-$i8-off" off speed-chat speed-prose speed-code >> $OUT/speed.log 2>&1 || echo "FAILED $i8 off" >> $OUT/speed.log
    INT8=$i8 CONF=0.8 "$D/speed-phase.sh" new "i8-$i8-mtp3c" mtp3c speed-chat speed-prose >> $OUT/speed.log 2>&1 || echo "FAILED $i8 mtp3c" >> $OUT/speed.log
    INT8=$i8 "$D/speed-phase.sh" new "i8-$i8-dflash2" dflash2 speed-code >> $OUT/speed.log 2>&1 || echo "FAILED $i8 dflash2" >> $OUT/speed.log
done
echo SPEEDDONE >> $OUT/speed.log
