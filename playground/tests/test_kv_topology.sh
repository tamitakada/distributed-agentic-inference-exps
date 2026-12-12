#!/usr/bin/env bash
# Topology test with two instances: A and C at two locations, and the virtual location B (no GPU).
# launch_cluster.sh starts both from a topology where A -> B is continuous and the other links are on demand
# over the wan; tests/test_kv_topology.py then checks the recorded contexts, the streams to B and the
# sending of a session's KV to B (see its docstring), and the pool's bookkeeping is checked offline.
#
# Usage: ./tests/test_kv_topology.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_C> <PORT_C>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...) and needs KV_CPU_BYTES
# and KV_POOL_BYTES. Optional: WAN_BANDWIDTH (default 1e9), WAN_LATENCY (default 0.05), PROMPT_TOKENS
# (default 8000), OUT (default results/kv_topology_test).
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root: the paths below are relative to it

UUID_A=$1; PORT_A=$2; UUID_C=$3; PORT_C=$4
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (room of each instance in the pool, bytes)}"
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_topology_test}
POOL=${KV_POOL_NAME:-kvpool}
BW=${WAN_BANDWIDTH:-1e9}; LAT=${WAN_LATENCY:-0.05}
mkdir -p "$OUT"
cat > "$OUT/topology.json" << JSON
{"locations": {"A": {"gpus": [{"id": "$UUID_A", "port": $PORT_A}]}, "B": {"gpus": []},
               "C": {"gpus": [{"id": "$UUID_C", "port": $PORT_C}]}},
 "wan": {"bandwidth": $BW, "latency": $LAT},
 "wan_overrides": {"A->B": {"mode": "continuous", "bandwidth": $BW, "latency": $LAT}}}
JSON
failed=0

./cleanup.sh > /dev/null 2>&1 || true   # fresh pool: network settings are fixed per pool
./launch_cluster.sh "$OUT/topology.json" > /dev/null || { echo "launch failed (see logs/)"; exit 1; }
(cd tests && apptainer exec "$SIF" python3 test_kv_topology.py --url-a "http://127.0.0.1:$PORT_A" \
    --url-c "http://127.0.0.1:$PORT_C" --site-a "A/$PORT_A" --site-c "C/$PORT_C" --pool "$POOL" \
    --bandwidth "$BW" --latency "$LAT" --prompt-tokens "${PROMPT_TOKENS:-8000}" --out "../$OUT/result.json") || failed=1
if grep -q Traceback "logs/vllm_$PORT_A.log" "logs/vllm_$PORT_C.log"; then
    echo "   FAIL a vLLM log has a Traceback (see logs/)"; failed=1
fi
KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true
apptainer exec "$SIF" python3 kvshare/kv_pool.py verify "$POOL" || failed=1
./cleanup.sh > /dev/null 2>&1 || true
echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
