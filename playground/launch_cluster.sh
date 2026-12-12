#!/usr/bin/env bash
# Start one vLLM instance per GPU of a topology file (see replay/topology.py), all at once, sharing one KV pool
# whose links follow the topology, and wait until every one is ready.
# Usage: ./launch_cluster.sh topology.json
# Then:  ./run_experiment.sh results/run1 --topology topology.json -- <replay/replay.py args>
# Stop:  ./cleanup.sh
#
# Settings: as for launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, VLLM_TRACE, ...), the same for every
# instance. KV_POOL_BYTES and KV_CPU_BYTES are needed whenever the topology has more than one site (GPUs plus
# virtual locations): sessions move through the pool. The topology sets each instance's KV_SITE ("<location>/<port>")
# and the network (KV_NETWORK); KV_TRANSFER_MODE, KV_LINK_*, KV_LINKS and KV_DISK* are not used.
# Each instance logs to logs/vllm_<PORT>.log as with launch_vllm.sh.
set -euo pipefail

TOPOLOGY=${1:?usage: ./launch_cluster.sh topology.json}
SIF=${SIF:-$HOME/vllm.sif}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
topology() { apptainer exec "$SIF" python3 "$SCRIPT_DIR/replay/topology.py" "$1" "$TOPOLOGY"; }

apptainer exec "$SIF" python3 "$SCRIPT_DIR/replay/topology.py" show "$TOPOLOGY"   # (fails on a bad file)
mapfile -t INSTANCES < <(topology instances)
mapfile -t VIRTUAL < <(topology virtual)
SITES=$(( ${#INSTANCES[@]} + ${#VIRTUAL[@]} ))
if [ "$SITES" -gt 1 ] && [ -z "${KV_POOL_BYTES:-}" ]; then
    echo "this topology has $SITES sites: set KV_POOL_BYTES and KV_CPU_BYTES (sessions move through the shared pool)"
    exit 1
fi
for v in KV_DISK KV_DISK_READ_BW KV_DISK_WRITE_BW KV_DISK_LATENCY KV_TRANSFER_MODE KV_LINK_BANDWIDTH \
         KV_LINK_LATENCY KV_LINKS; do   # (the topology sets the whole network: these would be ignored)
    if [ -n "${!v:-}" ] && [ "${!v}" != 0 ]; then
        echo "$v is set, but the topology sets the whole network, so it would be ignored: put it in $TOPOLOGY"
        echo "(an emulated disk: \"disk\": {\"read_bandwidth\": ..., \"write_bandwidth\": ..., \"latency\": ...};"
        echo "links: \"link\", \"wan\", \"wan_overrides\") and unset $v."
        exit 1
    fi
done
export KV_NETWORK
KV_NETWORK=$(topology network)

PIDS=()
for line in "${INSTANCES[@]}"; do
    read -r gpu port site <<< "$line"
    KV_SITE=$site bash "$SCRIPT_DIR/launch_vllm.sh" "$gpu" "$port" &   # (each waits until its instance is ready)
    PIDS+=($!)
done
failed=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || failed=1
done
[ "$failed" = 0 ] || { echo "an instance failed to start (see logs/vllm_<PORT>.log); stop the others with ./cleanup.sh"; exit 1; }
echo "all ${#INSTANCES[@]} instances of $TOPOLOGY are ready"
