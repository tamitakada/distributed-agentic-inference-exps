#!/usr/bin/env bash
# Start one vLLM instance on one MIG slice and wait until it is ready.
# Usage: ./launch_vllm.sh <MIG_UUID> <PORT>        (find MIG UUIDs with `nvidia-smi -L`)
# Stop it with: kill $(cat logs/vllm_<PORT>.pid)
set -euo pipefail

MIG_UUID=$1
PORT=$2
SIF=${SIF:-$HOME/vllm.sif}
MODEL=${MODEL:-Qwen/Qwen3.8-27B}          # switch to the FP8 checkpoint for real runs
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}   # lower this if vLLM says the KV cache cannot hold it

mkdir -p logs
apptainer exec --nv --env CUDA_VISIBLE_DEVICES="$MIG_UUID" "$SIF" \
    vllm serve "$MODEL" \
        --host 127.0.0.1 --port "$PORT" \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization 0.92 \
        --enable-prefix-caching \
        --enable-prompt-tokens-details \
    > "logs/vllm_$PORT.log" 2>&1 &
PID=$!
echo "$PID" > "logs/vllm_$PORT.pid"

echo "waiting for vLLM on port $PORT (log: logs/vllm_$PORT.log)"
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 "$PID" 2> /dev/null || { echo "vLLM exited; see logs/vllm_$PORT.log"; exit 1; }
    sleep 5
done
echo "vLLM ready on port $PORT"
