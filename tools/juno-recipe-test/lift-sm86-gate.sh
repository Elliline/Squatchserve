#!/bin/bash
# For the "w8" numerics mode on Sparky (GB10, sm_121): makes patched copies in ~/juno-recipe/w8-sm121/ of two
# recipe overlay files, so the w8dense int8 dense weights run on GB10 as on Juno's 3090s.
#  1. skinny86/low_latency_gemm.py: its one sm_86 gate also accepts (12, 1); with it skinny86's split-K kernels
#     (3090-tuned plans) and w8dense load, exactly as with QWEN4_SKINNY86=1 on sm_86.
#  2. hcfuse/hyperconnection.py: on sm_90+ stock vLLM picks a CuTe-DSL bf16 kernel (hc_down_silu) for the HC
#     down projection at decode sizes, decided before w8dense swaps that weight to int8; on sm_86 it is never
#     picked. The copy turns that choice off when "hc" is in QWEN4_W8, so decode uses the int8 path as on Juno.
#     hcfuse itself stays off (its own sm_86 gate is left alone).
# Nothing else changes; the diffs are printed.
set -euo pipefail
R=$HOME/juno-recipe/recipe/patches
D=$HOME/juno-recipe/w8-sm121
mkdir -p -m 755 "$D"
S=$R/skinny86/low_latency_gemm.py
[ "$(grep -c '^    and current_platform.get_device_capability() == (8, 6)$' "$S")" = 1 ] || { echo "skinny86 gate not found once"; exit 1; }
sed 's/^    and current_platform.get_device_capability() == (8, 6)$/    and current_platform.get_device_capability() in ((8, 6), (12, 1))/' "$S" > "$D/low_latency_gemm.py"
S=$R/hcfuse/hyperconnection.py
[ "$(grep -c '^                and current_platform.has_device_capability(90)$' "$S")" = 1 ] || { echo "hc_down_silu choice not found once"; exit 1; }
sed 's/^                and current_platform.has_device_capability(90)$/                and current_platform.has_device_capability(90)\n                and "hc" not in __import__("os").environ.get("QWEN4_W8", "").split(",")/' "$S" > "$D/hyperconnection.py"
chmod 644 "$D"/*.py
diff "$R/skinny86/low_latency_gemm.py" "$D/low_latency_gemm.py" || true
diff "$R/hcfuse/hyperconnection.py" "$D/hyperconnection.py" || true
