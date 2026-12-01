#!/usr/bin/env bash
# Start one vLLM instance on one GPU or MIG slice and wait until it is ready.
# Usage: ./launch_vllm.sh <DEVICE_UUID> <PORT>     (GPU-... or MIG-... UUID from `nvidia-smi -L`)
# Stop it with: kill $(cat logs/vllm_<PORT>.pid)
#
# Settings (environment variables):
#   SIF            path to the vLLM Apptainer image        (default: $HOME/vllm.sif)
#   MODEL          Hugging Face model id                   (default: Qwen/Qwen3.8-27B)
#   MAX_MODEL_LEN  context limit; unset = model's default  (lower it if vLLM says the KV cache can't hold it)
set -euo pipefail

DEVICE_UUID=$1
PORT=$2
SIF=${SIF:-$HOME/vllm.sif}
MODEL=${MODEL:-Qwen/Qwen3.8-27B}

EXTRA_ARGS=()
if [ -n "${MAX_MODEL_LEN:-}" ]; then
    EXTRA_ARGS+=(--max-model-len "$MAX_MODEL_LEN")
fi

mkdir -p logs
apptainer exec --nv --env CUDA_VISIBLE_DEVICES="$DEVICE_UUID" "$SIF" \
    vllm serve "$MODEL" \
        --host 127.0.0.1 --port "$PORT" \
        --gpu-memory-utilization 0.92 \
        --enable-prefix-caching \
        --enable-prompt-tokens-details \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    > "logs/vllm_$PORT.log" 2>&1 &
PID=$!
echo "$PID" > "logs/vllm_$PORT.pid"

echo "waiting for vLLM on port $PORT (log: logs/vllm_$PORT.log)"
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 "$PID" 2> /dev/null || { echo "vLLM exited; see logs/vllm_$PORT.log"; exit 1; }
    sleep 5
done
echo "vLLM ready on port $PORT"
grep -i "KV cache" "logs/vllm_$PORT.log" | tail -n 2 || true
