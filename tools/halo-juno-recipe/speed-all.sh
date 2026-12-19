#!/bin/bash
# Every speed phase, both GGUFs, one after another; stops at the first failed phase.
set -e
cd $HOME/juno-recipe
P=tools/speed-phase.sh
J=Qwen4-35B-A3B-GGUF-juno-recipe; U=Qwen4-35B-A3B-GGUF-q4run
$P $J juno-off2 off speed-code answers
$P $J juno-mtp1 mtp1 speed-chat
$P $J juno-mtp2 mtp2 speed-chat speed-code
$P $J juno-dflash2 dflash2 speed-code speed-chat
$P $U ud-off off speed-chat speed-code answers
$P $U ud-mtp1 mtp1 speed-chat
$P $U ud-mtp2 mtp2 speed-chat speed-code
$P $U ud-dflash2 dflash2 speed-code speed-chat
echo ALL DONE
