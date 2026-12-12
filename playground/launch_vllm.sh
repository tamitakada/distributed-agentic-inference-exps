#!/usr/bin/env bash
# Start one vLLM instance on one GPU or MIG slice and wait until it is ready.
# Usage: ./launch_vllm.sh <DEVICE_UUID> <PORT>     (GPU-... or MIG-... UUID from `nvidia-smi -L`)
# Stop it with: kill $(cat logs/vllm_<PORT>.pid)
#
# Settings (environment variables):
#   SIF            path to the vLLM Apptainer image        (default: $HOME/vllm.sif)
#   MODEL          Hugging Face model id                   (default: Qwen/Qwen3.8-27B)
#   MAX_MODEL_LEN  context limit; unset = model's default  (lower it if vLLM says the KV cache can't hold it)
#   HF_HUB_OFFLINE 1 = load the model from the existing HF cache without contacting the Hub or writing
#                  to the cache (default: 1). Set to 0 if the model still needs to be downloaded.
#   HF_HOME        if set, it is mounted read-only into the container so the cached model is visible there
#   VLLM_ARGS      extra flags passed to `vllm serve`, e.g. "--max-num-seqs 16 --enforce-eager"
#   VLLM_TRACE     1 = vLLM sends a trace of every finished request (its time queued, time to prefill, ...)
#                  to http://127.0.0.1:<PORT+VLLM_TRACE_PORT_OFFSET>/v1/traces, where run_experiment.sh (also
#                  with VLLM_TRACE=1) collects them into OUT_DIR/traces_<PORT>.jsonl (default: 0)
#   VLLM_TRACE_PORT_OFFSET  trace port = PORT + this; the same for both scripts (default: 20000, e.g. 28100)
#
# Shared KV pool (optional; enabled when KV_POOL_BYTES is set). See kvshare/kv_pool.py and kvshare/shared_pool_tier.py.
#   KV_POOL_BYTES  this instance's room in the shared pool, in bytes (or "unlimited", see below): its own share, which no other instance
#                  can use (as if each site had its own host memory). May differ per instance; the pool
#                  file in /dev/shm grows to the sum of the instances' values.
#                  "unlimited" (all instances alike): an index-only pool that never evicts and keeps no
#                  KV bytes; loads from it return zeros. Hit rates, transfers and timing stay real; for
#                  replays, whose KV values are never read. Uses no /dev/shm space for data.
#   KV_CPU_BYTES   size of this instance's own CPU tier in bytes (required with KV_POOL_BYTES)
#   KV_POOL_NAME   pool name; instances with the same name share the pool   (default: kvpool)
#   KV_SITE        this instance's name in the pool                         (default: instance-<PORT>)
#   KV_POOL_VERIFY 1 = checksum every chunk stored and loaded (for testing)  (default: 0)
#   Emulated network between instances (all instances sharing a pool must use the same values):
#   KV_TRANSFER_MODE   instant | continuous | on_demand                      (default: instant)
#   KV_LINK_BANDWIDTH  bytes/s per direction (required unless instant)
#   KV_LINK_LATENCY    seconds per chunk, added after sending                (default: 0)
#   KV_LINKS           per-direction overrides, JSON keyed by "<site>-><site>", e.g.
#                      '{"instance-8100->instance-8101": {"bandwidth": 1e8, "latency": 0.1}}'
#   KV_NETWORK         the whole network as JSON (per-link settings, virtual sites, disk; see replay/topology.py),
#                      instead of KV_TRANSFER_MODE, KV_LINK_*, KV_LINKS and KV_DISK*. launch_cluster.sh sets it
#                      from a topology file, with KV_SITE.
#   Emulated disk per instance (all instances sharing a pool must use the same values):
#   KV_DISK            1 = each instance keeps its pool holdings on its own emulated disk, of size
#                      KV_POOL_BYTES (e.g. 1e12), with the timing below; the pool is then index-only
#                      (no KV bytes kept, loads return zeros), like "unlimited" but with a size and
#                      LRU eviction. Every chunk is written there when stored or received, and read
#                      from there when loaded. vLLM's own CPU tier (KV_CPU_BYTES) is unchanged and real.  (default: 0)
#   KV_DISK_READ_BW    bytes/s                                               (default: 4e9, NVMe)
#   KV_DISK_WRITE_BW   bytes/s                                               (default: 2e9)
#   KV_DISK_LATENCY    seconds per operation                                 (default: 1e-4)
set -euo pipefail

DEVICE_UUID=$1
PORT=$2
SIF=${SIF:-$HOME/vllm.sif}
MODEL=${MODEL:-Qwen/Qwen3.8-27B}
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

BIND_ARGS=()     # Apptainer only mounts $HOME, the current dir and /tmp by default
if [ -n "${HF_HOME:-}" ]; then
    BIND_ARGS+=(--bind "$HF_HOME:$HF_HOME:ro")
fi

EXTRA_ARGS=()
if [ -n "${MAX_MODEL_LEN:-}" ]; then
    EXTRA_ARGS+=(--max-model-len "$MAX_MODEL_LEN")
fi
TRACE_ENV=()
if [ "${VLLM_TRACE:-0}" = 1 ]; then   # per-request traces to replay/trace_collector.py (run_experiment.sh starts it)
    EXTRA_ARGS+=(--otlp-traces-endpoint "http://127.0.0.1:$((PORT + ${VLLM_TRACE_PORT_OFFSET:-20000}))/v1/traces")
    TRACE_ENV=(--env OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf)
fi

if [ -n "${KV_POOL_BYTES:-}" ]; then
    LINKS_JSON=${KV_LINKS:-"{}"}
    POOL_BYTES_JSON=$KV_POOL_BYTES
    [ "$KV_POOL_BYTES" = unlimited ] && POOL_BYTES_JSON='"unlimited"'   # index-only pool: no room limit, no bytes kept
    case "${KV_DISK:-0}" in 0|1) ;; *) echo "KV_DISK must be 0 or 1 (got '$KV_DISK')"; exit 1 ;; esac
    if [ -n "${KV_NETWORK:-}" ]; then   # (a topology) the network comes whole from it: nothing may be ignored silently
        for v in KV_DISK KV_DISK_READ_BW KV_DISK_WRITE_BW KV_DISK_LATENCY KV_TRANSFER_MODE KV_LINK_BANDWIDTH \
                 KV_LINK_LATENCY KV_LINKS; do
            if [ -n "${!v:-}" ] && [ "${!v}" != 0 ]; then
                echo "$v is set, but KV_NETWORK (a topology, e.g. from launch_cluster.sh) sets the whole network,"
                echo "so $v would be ignored. Put it in the topology file instead (an emulated disk: its \"disk\""
                echo "entry; links: \"link\", \"wan\", \"wan_overrides\") and unset $v (or unset KV_NETWORK)."
                exit 1
            fi
        done
    fi
    DISK_JSON=null
    if [ "${KV_DISK:-0}" = 1 ]; then
        DISK_JSON="{\"read_bandwidth\": ${KV_DISK_READ_BW:-4e9}, \"write_bandwidth\": ${KV_DISK_WRITE_BW:-2e9}, \"latency\": ${KV_DISK_LATENCY:-1e-4}}"
    fi
    NETWORK_JSON="\"transfer_mode\": \"${KV_TRANSFER_MODE:-instant}\",
                        \"link_bandwidth\": ${KV_LINK_BANDWIDTH:-null}, \"link_latency\": ${KV_LINK_LATENCY:-0},
                        \"links\": $LINKS_JSON, \"disk\": $DISK_JSON"
    if [ -n "${KV_NETWORK:-}" ]; then   # (a topology: launch_cluster.sh)
        NETWORK_JSON="\"network\": $KV_NETWORK"
    fi
    : "${KV_CPU_BYTES:?set KV_CPU_BYTES (bytes for the own CPU tier of this instance) when using KV_POOL_BYTES}"
    EXTRA_ARGS+=(--kv-transfer-config "$(cat << JSON
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_connector_extra_config": {
   "spec_name": "TieringOffloadingSpec",
   "cpu_bytes_to_use": $KV_CPU_BYTES,
   "offload_prompt_only": false,
   "secondary_tiers": [{"type": "SharedPoolTier", "module_path": "shared_pool_tier",
                        "pool_name": "${KV_POOL_NAME:-kvpool}", "pool_bytes": $POOL_BYTES_JSON,
                        "site": "${KV_SITE:-instance-$PORT}",
                        "verify_checksums": $([ "${KV_POOL_VERIFY:-0}" = 1 ] && echo true || echo false),
                        $NETWORK_JSON}]}}
JSON
)")
fi
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)   # kvshare/ goes on vLLM's Python path, for the pool tier

mkdir -p logs
apptainer exec --nv \
    --env CUDA_VISIBLE_DEVICES="$DEVICE_UUID" \
    --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
    --env PYTHONPATH="$SCRIPT_DIR/kvshare" \
    ${TRACE_ENV[@]+"${TRACE_ENV[@]}"} \
    ${BIND_ARGS[@]+"${BIND_ARGS[@]}"} \
    "$SIF" \
    vllm serve "$MODEL" \
        --host 127.0.0.1 --port "$PORT" \
        --gpu-memory-utilization 0.92 \
        --enable-prefix-caching \
        --enable-prompt-tokens-details \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        ${VLLM_ARGS:-} \
    > "logs/vllm_$PORT.log" 2>&1 &
PID=$!
echo "$PID" > "logs/vllm_$PORT.pid"
echo "$DEVICE_UUID" > "logs/vllm_$PORT.device"   # cleanup.sh checks the memory of these devices only

echo "waiting for vLLM on port $PORT (log: logs/vllm_$PORT.log)"
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 "$PID" 2> /dev/null || { echo "vLLM exited; see logs/vllm_$PORT.log"; exit 1; }
    sleep 5
done
echo "vLLM ready on port $PORT"
grep -i "KV cache" "logs/vllm_$PORT.log" | tail -n 2 || true
