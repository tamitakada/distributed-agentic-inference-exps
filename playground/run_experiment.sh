#!/usr/bin/env bash
# Run the GPU sampler and one replay client against one running vLLM instance.
# Usage: ./run_experiment.sh <DEVICE_UUID> <PORT> <OUT_DIR> [extra replay.py args...]
#   DEVICE_UUID is the same GPU-... or MIG-... UUID the instance was launched on.
# Example:
#   ./run_experiment.sh GPU-aaaa 8100 results/gpu0 --trace traces.jsonl \
#       --num-sessions 20 --mean-interarrival 300 --duration 3600
set -euo pipefail

DEVICE_UUID=$1
PORT=$2
OUT=$3
shift 3
SIF=${SIF:-$HOME/vllm.sif}
SAMPLE_INTERVAL=${SAMPLE_INTERVAL:-1.0}  # seconds between GPU samples
IDLE_SECONDS=${IDLE_SECONDS:-30}         # idle baseline recorded before and after the replay

mkdir -p "$OUT"
apptainer exec --nv "$SIF" python3 gpu_sampler.py \
    --device-uuid "$DEVICE_UUID" --vllm-url "http://127.0.0.1:$PORT" \
    --interval "$SAMPLE_INTERVAL" --out "$OUT/gpu.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2> /dev/null' EXIT

sleep "$IDLE_SECONDS"
apptainer exec "$SIF" python3 replay.py --url "http://127.0.0.1:$PORT" --out-dir "$OUT" "$@"
sleep "$IDLE_SECONDS"
