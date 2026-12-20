#!/usr/bin/env bash
# Start one vLLM server inside Apptainer (no sudo needed), pinned to one GPU.
# Normally started for you by `python -m kvmig deploy launch` (one per model per node).
#
#   VLLM_SIF=vllm.sif MODEL=/path/to/model GPU=0 PORT=8000 MAX_LEN=16384 ./cluster/serve_vllm.sh
#
# Get the image once:   apptainer pull vllm.sif docker://vllm/vllm-openai:<version>
# Run the SAME image, model and flags on both nodes.
set -euo pipefail
VLLM_SIF=${VLLM_SIF:-vllm.sif}
MODEL=${MODEL:?set MODEL to a model dir or HF id}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-16384}
GPU_UTIL=${GPU_UTIL:-0.90}
TP=${TP:-1}
GPU=${GPU:?set GPU to the index of the GPU this model gets (one model per GPU)}
BLOCK=${BLOCK:-16}             # must equal `kvmig replay --block-size`
DTYPE=${DTYPE:-float16}
SERVED_NAME=${SERVED_NAME:-replay-model}
EXTRA=${EXTRA:-}

# VLLM_SERVER_DEV_MODE=1 exposes POST /reset_prefix_cache, used to isolate runs.
exec apptainer exec --nv --cleanenv \
  --env CUDA_VISIBLE_DEVICES="$GPU" \
  --env VLLM_SERVER_DEV_MODE=1 \
  --env HF_HOME="${HF_HOME:-$PWD/.hf}" \
  --bind "$PWD" \
  "$VLLM_SIF" \
  vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --host 0.0.0.0 --port "$PORT" \
    --dtype "$DTYPE" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --tensor-parallel-size "$TP" \
    --block-size "$BLOCK" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --seed 0 \
    $EXTRA
