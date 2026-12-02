#!/usr/bin/env bash
# Run one replay client across one or more running vLLM instances, with a GPU sampler per instance.
# Usage: ./run_experiment.sh <OUT_DIR> <DEVICE_UUID>:<PORT> [<DEVICE_UUID>:<PORT> ...] -- [replay.py args]
#   each DEVICE_UUID:PORT is an instance started with launch_vllm.sh (same UUID and port)
# Example (two instances sharing a KV pool, sessions may move between them):
#   ./run_experiment.sh results/run1 GPU-aaaa:8100 GPU-bbbb:8101 -- --trace traces.jsonl \
#       --mean-interarrival 60 --duration 3600 --policy threshold --system-prompt openhands_system_prompt.txt
# Outputs in OUT_DIR: replay.py's files, gpu_<PORT>.csv per instance, and kv_pool.db (a copy of the
# shared pool's index with its transfers and waits) if the instances use a pool.
set -euo pipefail

OUT=$1
shift
INSTANCES=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    INSTANCES+=("$1")
    shift
done
[ $# -gt 0 ] && shift   # the "--"
[ ${#INSTANCES[@]} -gt 0 ] || { echo "give at least one DEVICE_UUID:PORT"; exit 1; }
SIF=${SIF:-$HOME/vllm.sif}
SAMPLE_INTERVAL=${SAMPLE_INTERVAL:-1.0}  # seconds between GPU samples
IDLE_SECONDS=${IDLE_SECONDS:-30}         # idle baseline recorded before and after the replay
POOL_DB=/dev/shm/${KV_POOL_NAME:-kvpool}.db

mkdir -p "$OUT"
SAMPLERS=()
URLS=()
for instance in "${INSTANCES[@]}"; do
    device=${instance%:*}
    port=${instance##*:}
    apptainer exec --nv "$SIF" python3 gpu_sampler.py --device-uuid "$device" \
        --vllm-url "http://127.0.0.1:$port" --interval "$SAMPLE_INTERVAL" --out "$OUT/gpu_$port.csv" &
    SAMPLERS+=($!)
    URLS+=(--url "http://127.0.0.1:$port")
done
trap 'kill "${SAMPLERS[@]}" 2> /dev/null' EXIT

sleep "$IDLE_SECONDS"
apptainer exec "$SIF" python3 replay.py "${URLS[@]}" --out-dir "$OUT" "$@"
sleep "$IDLE_SECONDS"

if [ -f "$POOL_DB" ]; then   # consistent copy of the pool's index (transfers, waits) for analysis
    apptainer exec "$SIF" python3 -c "import sqlite3, sys; sqlite3.connect(sys.argv[1]).backup(sqlite3.connect(sys.argv[2]))" \
        "$POOL_DB" "$OUT/kv_pool.db"
fi
