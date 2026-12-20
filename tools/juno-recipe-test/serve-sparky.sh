#!/bin/bash
# Juno's engine (AI Server ~/qwen4-serve.sh, read 2026-12-18) on Sparky, as a TEST server.
# usage: serve-sparky.sh <label> <mtp|plain> <stock|w8>
#   mtp   Juno's --speculative-config (MTP 2, index_share_for_mtp_iteration); plain: none
#   stock Juno's overlays and env exactly; on GB10 (sm_121) the sm_86-gated ones stay off, so the dense
#         layers run in BF16
#   w8    the same, plus skinny86's sm_86 gate lifted and one HC kernel choice fixed (tools/lift-sm86-gate.sh)
#         so w8dense's int8 dense weights are active, as on Juno; hcfuse, qsa86, gdn86 stay off on sm_121
# Changes from Juno's launch, all for Sparky's hardware: one GB10 instead of two 3090s
# (--tensor-parallel-size 1), the arm64 build of the same image digest, docker --gpus all instead of
# podman CDI devices, --gpu-memory-utilization 0.65 instead of 0.94 (GB10 memory is shared with the
# n-gram table's ~37 GB of pinned host memory inside that share; 0.40 left -12 GiB for the KV cache), test port 127.0.0.1:8130, own cache folder.
# Added for the tests only: --max-logprobs 256 (vcheck's prompt log-probabilities). Kept as on Juno:
# BF16 KV cache (no --kv-cache-dtype), --limit-mm-per-prompt (vision loaded), memlock ulimit.
# Container hardening (not on Juno): no --ipc=host (shm 16g instead, one GPU needs no host IPC), own uid,
# no capabilities; caches under ~/juno-recipe/cache (Juno: /root/.cache).
# Runs in the foreground; a watcher kills the container if MemAvailable drops under 10 GB.
set -euo pipefail
label=$1; spec=$2; numerics=$3
[[ $label =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad label"; exit 2; }
H=/home/ellie
R=$H/juno-recipe/recipe/patches
P=/usr/local/lib/python3.14/dist-packages/vllm
MODEL=$H/juno-recipe/build/qwen4-35b-a3b-w4a16-fp8ple-c93e56b8
IMG=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
NAME=juno-test
CACHE=$H/juno-recipe/cache
mkdir -p -m 700 "$CACHE"
# the overlays must be the recipe repo's pinned commit, unmodified
[ "$(git -C $H/juno-recipe/recipe rev-parse HEAD)" = 40e5cb27f43a0668a15732ddcb48baac0c4c070c ] && [ -z "$(git -C $H/juno-recipe/recipe status --porcelain)" ] || { echo "recipe repo not at 40e5cb2 or modified"; exit 2; }
docker ps -a --format '{{.Names}}' | grep -qx agentsrv && docker ps --format '{{.Names}}' | grep -qx agentsrv && { echo "agentsrv is running: refused"; exit 2; }
docker ps -a --format '{{.Names}}' | grep -qx $NAME && { echo "$NAME exists: refused"; exit 2; }
LLG=$R/skinny86/low_latency_gemm.py
HCP=$R/hcfuse/hyperconnection.py
if [ "$numerics" = w8 ]; then
  LLG=$H/juno-recipe/w8-sm121/low_latency_gemm.py; HCP=$H/juno-recipe/w8-sm121/hyperconnection.py
  [ -f "$LLG" ] && [ -f "$HCP" ] || { echo "run lift-sm86-gate.sh first"; exit 2; }
fi
[ "$numerics" = stock ] || [ "$numerics" = w8 ] || { echo "numerics: stock|w8"; exit 2; }
SPEC=()
[ "$spec" = mtp ] && SPEC=(--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}')
[ "$spec" = mtp ] || [ "$spec" = plain ] || { echo "spec: mtp|plain"; exit 2; }
# watcher: kills the container if MemAvailable drops under 10 GB; ends once the container, seen running, is gone
( seen=0; while sleep 1; do
    a=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    if [ "$a" -lt $((10 * 1048576)) ]; then echo "WATCH: MemAvailable $a kB, killing $NAME"; docker kill $NAME; exit; fi
    if docker ps --format '{{.Names}}' | grep -qx $NAME; then seen=1; elif [ $seen = 1 ]; then exit; fi
  done ) &
watch=$!
trap 'kill $watch 2>/dev/null; docker kill $NAME >/dev/null 2>&1 || true' EXIT INT TERM
docker run --rm --name $NAME --gpus all --shm-size 16g --ulimit memlock=-1 -p 127.0.0.1:8130:8000 \
  --user "$(id -u):$(id -g)" --cap-drop=all --security-opt no-new-privileges \
  -e HOME=/cache -e XDG_CACHE_HOME=/cache -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 -e VLLM_USE_RUST_FRONTEND=1 \
  -e TRITON_CACHE_DIR=/cache/triton -e HF_HUB_OFFLINE=1 \
  -v $CACHE:/cache \
  -v $MODEL:/models/model:ro \
  -v $LLG:$P/models/qwen4_exp/nvidia/low_latency_gemm.py:ro \
  -v $R/skinny86/skinny86.py:/skinny86/skinny86.py:ro \
  -v $R/skinny86/plans_sm86.json:/skinny86/plans_sm86.json:ro \
  -v $R/skinny86/w8_gemm.py:/skinny86/w8_gemm.py:ro \
  -v $R/skinny86/plans_w8_sm86.json:/skinny86/plans_w8_sm86.json:ro \
  -v $R/hostar_ce/cuda_communicator.py:$P/distributed/device_communicators/cuda_communicator.py:ro \
  -v $R/hostll/hostar.py:/hostar/hostar.py:ro \
  -v $R/pov/cear.py:/hostar/cear.py:ro \
  -v $R/draftw8/mtp.py:$P/models/qwen4_exp/nvidia/mtp.py:ro \
  -v $R/draftw8/qwen3_dflash2.py:$P/model_executor/models/qwen3_dflash2.py:ro \
  -v $R/draftw8/w8_gemm.py:/draftw8/w8_gemm.py:ro \
  -v $R/draftw8/draft_vocab.py:/draftw8/draft_vocab.py:ro \
  -v $R/draftw8/draft_vocab_order.npy:/draftw8/draft_vocab_order.npy:ro \
  -v $R/draftw8/draft_vocab_order_special.txt:/draftw8/draft_vocab_order_special.txt:ro \
  -v $R/qsa86/qsa.py:$P/models/qwen4_exp/nvidia/ops/qsa.py:ro \
  -v $R/pov/model.py:$P/models/qwen4_exp/nvidia/model.py:ro \
  -v $R/gdn86/qwen_gdn_linear_attn.py:$P/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro \
  -v $HCP:$P/models/qwen4_exp/nvidia/hyperconnection.py:ro \
  -v $R/hcfuse/hcfuse.py:/hcfuse/hcfuse.py:ro \
  -v $R/moefast/moefast.py:/moefast/moefast.py:ro \
  -v $R/moefast/moe_runner.py:$P/model_executor/layers/fused_moe/runner/moe_runner.py:ro \
  -v $R/moefast/marlin_moe.py:$P/model_executor/layers/fused_moe/experts/marlin_moe.py:ro \
  -e QWEN4_SKINNY86=1 -e VLLM_HOST_ALLREDUCE=1 -e VLLM_HOST_ALLREDUCE_DIR=/hostar -e HOSTAR_BUILD_DIR=/cache/hostar-build \
  -e VLLM_CE_ALLREDUCE=1 -e VLLM_CE_ALLREDUCE_MAX_BYTES=67108864 -e VLLM_CE_ALLREDUCE_PIECES=10 -e VLLM_CE_ALLGATHER=1 \
  -e HOSTAR_LL_MAX_BYTES=16384 -e HOSTAR_LL_BLOCKS=8 -e HOSTAR_LL_THREADS=128 -e HOSTAR_PF_BLOCKS=16 -e HOSTAR_PF_DELAY_NS=1500 \
  -e QWEN4_DRAFT_HEAD_W8=1 -e QWEN4_DRAFT_BODY_W8=1 -e QWEN4_MTP_FC_REPL=1 -e QWEN4_DRAFT_VOCAB=/draftw8/draft_vocab_order.npy \
  -e QWEN4_QSA86=1 -e QWEN4_W8=gdn,qsa,hc,shared,mtpfc -e QWEN4_PREFILL_OVERLAP=1 -e QWEN4_POV_PIPE=1 -e QWEN4_POV_PRE=1 \
  -e QWEN4_POV_ATTN_SPLIT=1 -e QWEN4_POV_ATTN_SPLIT_QSA=1 -e QWEN4_POV_PRE_QSA=1 -e QWEN4_GDN86=1 -e QWEN4_HCFUSE=1 \
  -e QWEN4_HC_PREFETCH=1 -e QWEN4_MOEFAST=1 -e QWEN4_MOEFAST_FUSE=0 \
  $IMG /models/model --served-model-name qwen4-35b-a3b-w4a16 --trust-remote-code --tensor-parallel-size 1 \
  --disable-custom-all-reduce --max-model-len 409600 --gpu-memory-utilization 0.65 --max-num-seqs 8 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen4 \
  --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":6,"video":0}' --max-num-batched-tokens 8192 \
  --max-logprobs 256 "${SPEC[@]}"
