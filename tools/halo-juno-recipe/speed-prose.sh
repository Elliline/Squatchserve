#!/bin/bash
set -e
cd $HOME/juno-recipe
P=tools/speed-phase.sh
J=Qwen4-35B-A3B-GGUF-juno-recipe; U=Qwen4-35B-A3B-GGUF-q4run
$P $J juno-prose-off off speed-prose
$P $J juno-prose-mtp1 mtp1 speed-prose
$P $J juno-prose-mtp2 mtp2 speed-prose
$P $U ud-prose-off off speed-prose
$P $U ud-prose-mtp1 mtp1 speed-prose
$P $U ud-prose-mtp2 mtp2 speed-prose
echo ALL DONE
