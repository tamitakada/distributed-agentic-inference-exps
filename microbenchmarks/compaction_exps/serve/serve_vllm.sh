#!/usr/bin/env bash
# Serve Qwen3.8-27B from the HF cache in $HF_HOME (offline). Extra vLLM flags pass through:
#   bash serve/serve_vllm.sh                      # defaults
#   TP=2 bash serve/serve_vllm.sh --max-model-len 1010000 --hf-overrides '...'
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_HOME:?HF_HOME must be set}"

export HF_HUB_OFFLINE=1          # resolve the model from $HF_HOME/hub, never download
export VLLM_SERVER_DEV_MODE=1    # enables POST /reset_prefix_cache (trial isolation)

SIF="${SIF:-$(ls sif/*.sif | head -n 1)}"   # default: the image in compaction-bench/sif/
echo "Using $SIF"

apptainer exec --nv --bind "$HF_HOME" "$SIF" \
  vllm serve "${MODEL:-Qwen/Qwen3.8-27B}" \
    --served-model-name qwen3.8-27b \
    --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size "${TP:-1}" \
    --max-model-len "${MAX_MODEL_LEN:-262144}" \
    --enable-prefix-caching \
    --mamba-cache-mode align \
    --enable-prompt-tokens-details \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    "$@"
