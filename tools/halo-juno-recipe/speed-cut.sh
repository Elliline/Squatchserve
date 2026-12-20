#!/bin/bash
# The juno-recipe GGUF with MTP's head cut by hand (its output layer is 16-bit, which is not cut by default).
set -e
cd $HOME/juno-recipe
P=tools/speed-phase.sh
J=Qwen4-35B-A3B-GGUF-juno-recipe
$P $J juno-mtp1cut mtp1cut speed-prose speed-chat
$P $J juno-mtp2cut mtp2cut speed-prose speed-chat speed-code
echo ALL DONE
