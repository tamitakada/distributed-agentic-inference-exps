#!/usr/bin/env bash
# Run one replay client across one or more running vLLM instances, with a GPU sampler per instance.
# Usage: ./run_experiment.sh <OUT_DIR> --topology <FILE> -- [replay/replay.py args]
#        ./run_experiment.sh <OUT_DIR> <DEVICE_UUID>:<PORT> [<DEVICE_UUID>:<PORT> ...] -- [replay/replay.py args]
#   --topology: the instances started with launch_cluster.sh FILE (replay.py gets --topology FILE: locations,
#   virtual locations, per-location power caps); otherwise each DEVICE_UUID:PORT is an instance started with
#   launch_vllm.sh (same UUID and port), each its own location.
# Example:
#   ./run_experiment.sh results/run1 --topology topology.json -- --trace data/traces.jsonl \
#       --mean-interarrival 60 --duration 3600 --policy least_loaded --system-prompt data/openhands_system_prompt.txt
# Outputs in OUT_DIR: replay.py's files, gpu_<PORT>.csv per instance, traces_<PORT>.jsonl per instance with
# VLLM_TRACE=1 (see replay/trace_collector.py), vllm_<PORT>.log (a copy of each
# instance's log, from its launch to the end of the run), and kv_pool.db (a copy of the shared pool's
# index: holdings, transfers, waits, loads, evictions) if the instances use a pool, topology.json (with
# --topology) and nvidia_smi_L.txt (which MIG slices share a card: replay/cap_compliance.py counts a card once).
# These copies are made even if the replay fails.
set -euo pipefail

OUT=$1
shift
SIF=${SIF:-$HOME/vllm.sif}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
INSTANCES=()
TOPOLOGY_ARGS=()
if [ "${1:-}" = --topology ]; then
    TOPOLOGY=$2
    shift 2
    mapfile -t INSTANCES < <(apptainer exec "$SIF" python3 "$SCRIPT_DIR/replay/topology.py" instances "$TOPOLOGY" |
                             awk '{print $1 ":" $2}')
    TOPOLOGY_ARGS=(--topology "$TOPOLOGY")
fi
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    INSTANCES+=("$1")
    shift
done
[ $# -gt 0 ] && shift   # the "--"
[ ${#INSTANCES[@]} -gt 0 ] || { echo "give --topology FILE or at least one DEVICE_UUID:PORT"; exit 1; }
SAMPLE_INTERVAL=${SAMPLE_INTERVAL:-1.0}  # seconds between GPU samples
VLLM_TRACE=${VLLM_TRACE:-0}              # 1: collect vLLM's per-request traces (instances launched with VLLM_TRACE=1)
IDLE_SECONDS=${IDLE_SECONDS:-30}         # idle baseline recorded before and after the replay
POOL_DB=/dev/shm/${KV_POOL_NAME:-kvpool}.db

mkdir -p "$OUT"
[ -n "${TOPOLOGY:-}" ] && cp "$TOPOLOGY" "$OUT/topology.json"
(nvidia-smi -L 2> /dev/null || apptainer -q exec --nv "$SIF" nvidia-smi -L) > "$OUT/nvidia_smi_L.txt" || true
SAMPLERS=()
URLS=()
for instance in "${INSTANCES[@]}"; do
    device=${instance%:*}
    port=${instance##*:}
    # --watch-pid: the sampler stops by itself once this script has ended, even if it is killed
    # (killing the apptainer process below does not always stop the program inside it)
    apptainer exec --nv "$SIF" python3 "$SCRIPT_DIR/replay/gpu_sampler.py" --device-uuid "$device" \
        --vllm-url "http://127.0.0.1:$port" --interval "$SAMPLE_INTERVAL" --out "$OUT/gpu_$port.csv" \
        --watch-pid $$ &
    SAMPLERS+=($!)
    if [ "$VLLM_TRACE" = 1 ]; then   # (where launch_vllm.sh points the instance's traces)
        apptainer exec "$SIF" python3 "$SCRIPT_DIR/replay/trace_collector.py" \
            --port $((port + ${VLLM_TRACE_PORT_OFFSET:-20000})) \
            --out "$OUT/traces_$port.jsonl" --watch-pid $$ &
        SAMPLERS+=($!)
    fi
    [ -n "${TOPOLOGY:-}" ] || URLS+=(--url "http://127.0.0.1:$port")   # (with a topology, replay.py reads it)
done
trap 'kill "${SAMPLERS[@]}" 2> /dev/null' EXIT
if [ "$VLLM_TRACE" = 1 ]; then   # (each trace collector says on stderr that it is receiving, or why it could not)
    sleep 3
    for pid in "${SAMPLERS[@]}"; do
        kill -0 "$pid" 2> /dev/null || echo "WARNING: a sampler or trace collector has already exited (see its message above)"
    done
fi

sleep "$IDLE_SECONDS"
status=0
apptainer exec "$SIF" python3 "$SCRIPT_DIR/replay/replay.py" ${URLS[@]+"${URLS[@]}"} \
    ${TOPOLOGY_ARGS[@]+"${TOPOLOGY_ARGS[@]}"} --out-dir "$OUT" "$@" || status=$?
sleep "$IDLE_SECONDS"
[ "$VLLM_TRACE" = 1 ] && sleep 6   # (vLLM sends traces in batches, every 5 s)

if [ -f "$POOL_DB" ]; then   # consistent copy of the pool's index for analysis
    apptainer exec "$SIF" python3 -c "import sqlite3, sys; sqlite3.connect(sys.argv[1]).backup(sqlite3.connect(sys.argv[2]))" \
        "$POOL_DB" "$OUT/kv_pool.db"
fi
for instance in "${INSTANCES[@]}"; do   # the vLLM logs (launch_vllm.sh writes them to logs/ in its working directory)
    port=${instance##*:}
    cp "logs/vllm_$port.log" "$OUT/" 2> /dev/null || echo "no vLLM log for port $port in logs/ (run from where you ran launch_vllm.sh)"
done
exit "$status"
