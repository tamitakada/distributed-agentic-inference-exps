#!/usr/bin/env bash
# Test of the static split of the shared pool between two instances (each has its own room, as if
# each site had its own host memory; see kvshare/kv_pool.py).
#
#   1. unit tests (no GPU), incl. the capacity and random stress tests
#   2. for each mode (instant, on_demand, continuous): fresh pool, start A and B, then busy A floods
#      its room while quiet B holds one prompt; tests/test_kv_capacity.py checks that A never takes
#      B's room, that B's prompt is still served from B's copy, and that A's evicted prompt is gone
#   3. after each mode: stop both and check the pool offline (bookkeeping and every chunk's checksum)
#
# Usage: ./tests/test_kv_capacity.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_B> <PORT_B>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...), and needs
# KV_CPU_BYTES and KV_POOL_BYTES. Keep KV_POOL_BYTES small for this test, a few prompts' worth
# (e.g. 2 GiB for Qwen3-4B with the default 4000-token prompts, ~0.6 GB each): A has to fill its
# room 3 times over, and the test refuses to send more than 200 prompts.
# Optional: PROMPT_TOKENS (default 4000), KV_LINK_BANDWIDTH for on_demand/continuous (default 1e10),
# KV_LINK_LATENCY (default 0), OUT (default results/kv_capacity_test).
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root: the paths below are relative to it

UUID_A=$1; PORT_A=$2; UUID_B=$3; PORT_B=$4
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (room of each instance in the shared pool, in bytes: a few prompts worth)}"
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_capacity_test}
POOL=${KV_POOL_NAME:-kvpool}
export KV_LINK_BANDWIDTH=${KV_LINK_BANDWIDTH:-1e10} KV_LINK_LATENCY=${KV_LINK_LATENCY:-0} KV_POOL_VERIFY=1
unset KV_LINKS KV_SITE   # the test relies on the default site names
mkdir -p "$OUT"
failed=0

echo "== 1. unit tests"
apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py 2>&1 | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || { echo "unit tests failed; not starting vLLM"; exit 1; }

for mode in instant on_demand continuous; do
    echo "== 2. $mode"
    ./cleanup.sh > /dev/null 2>&1 || true   # fresh pool: network settings are fixed per pool
    export KV_TRANSFER_MODE=$mode
    ./launch_vllm.sh "$UUID_A" "$PORT_A" > /dev/null && ./launch_vllm.sh "$UUID_B" "$PORT_B" > /dev/null \
        || { echo "launch failed (see logs/)"; exit 1; }
    apptainer exec "$SIF" python3 tests/test_kv_capacity.py "$mode" \
        --url-a "http://127.0.0.1:$PORT_A" --url-b "http://127.0.0.1:$PORT_B" \
        --site-a "instance-$PORT_A" --site-b "instance-$PORT_B" --pool-db "/dev/shm/$POOL.db" \
        --prompt-tokens "${PROMPT_TOKENS:-4000}" --out "$OUT/$mode.json" || failed=1
    if grep -h "checksum mismatch" "logs/vllm_$PORT_A.log" "logs/vllm_$PORT_B.log"; then
        echo "   FAIL checksum mismatches on load (above)"; failed=1
    fi
    echo "== 3. $mode: stop both and check the pool offline"
    KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true
    apptainer exec "$SIF" python3 kvshare/kv_pool.py verify "$POOL" || failed=1
    ./cleanup.sh > /dev/null 2>&1 || true
done

echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
