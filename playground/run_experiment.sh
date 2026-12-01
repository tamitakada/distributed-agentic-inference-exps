#!/usr/bin/env bash
# Run the GPU sampler and one replay client against one running vLLM instance.
# Usage: ./run_experiment.sh <MIG_UUID> <PORT> <OUT_DIR> [extra replay.py args...]
# Example:
#   ./run_experiment.sh MIG-aaaa 8100 results/card0 --trace traces.jsonl \
#       --num-sessions 50 --mean-interarrival 60 --duration 3600
set -euo pipefail

MIG_UUID=$1
PORT=$2
OUT=$3
shift 3
SIF=${SIF:-$HOME/vllm.sif}
SAMPLE_INTERVAL=${SAMPLE_INTERVAL:-1.0}  # seconds between GPU samples
IDLE_SECONDS=${IDLE_SECONDS:-30}         # idle baseline recorded before and after the replay

mkdir -p "$OUT"
apptainer exec --nv "$SIF" python3 gpu_sampler.py \
    --mig-uuid "$MIG_UUID" --interval "$SAMPLE_INTERVAL" --out "$OUT/gpu.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2> /dev/null' EXIT

sleep "$IDLE_SECONDS"
apptainer exec "$SIF" python3 replay.py --url "http://127.0.0.1:$PORT" --out-dir "$OUT" "$@"
sleep "$IDLE_SECONDS"
