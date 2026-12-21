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

# Paths: the model is resolved to an absolute path and mounted explicitly, and HF_HOME (yours, if
# set; else ./.hf) is mounted too, so nothing depends on the container's working directory or on
# Apptainer's default mounts. HF_HUB_OFFLINE=1 (default) makes a missing local model fail clearly
# instead of falling back to a Hugging Face download.
BINDS=(--bind "$(readlink -f "$PWD")")
if [ -e "$MODEL" ]; then
  MODEL=$(readlink -f "$MODEL")
  BINDS+=(--bind "$MODEL")
elif [[ "$MODEL" == ./* || "$MODEL" == /* || "$MODEL" == models/* ]]; then
  echo "ERROR: model path '$MODEL' does not exist (run from the kvmig directory, or use an absolute path)" >&2
  exit 2
fi
HF_HOME=${HF_HOME:-$PWD/.hf}
mkdir -p "$HF_HOME"
HF_HOME=$(readlink -f "$HF_HOME")
BINDS+=(--bind "$HF_HOME")
echo "serve: model=$MODEL gpu=$GPU port=$PORT HF_HOME=$HF_HOME offline=${HF_HUB_OFFLINE:-1}"

# VLLM_SERVER_DEV_MODE=1 exposes POST /reset_prefix_cache, used to isolate runs.
# VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 lets max_model_len exceed the model's native context: outputs are
# replayed, so generation quality past it is irrelevant; compute and KV per token are unchanged.
exec apptainer exec --nv --cleanenv \
  --env CUDA_VISIBLE_DEVICES="$GPU" \
  --env VLLM_SERVER_DEV_MODE=1 \
  --env VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  --env HF_HOME="$HF_HOME" \
  --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  "${BINDS[@]}" \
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
