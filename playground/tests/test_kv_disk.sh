#!/usr/bin/env bash
# Test of the emulated disks (KV_DISK=1) with two instances, in on_demand mode:
#
#   1. unit tests (no GPU), incl. the disk tests
#   2. fresh pool, start A and B with emulated disks; tests/test_kv_disk.py checks that a chunk B gets
#      from A goes network -> B's disk -> read, that A gets its own evicted KV back from its disk, and
#      that every disk operation follows the disk model
#   3. stop both and check the pool's bookkeeping offline
#
# Usage: ./tests/test_kv_disk.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_B> <PORT_B>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...). Defaults for the
# test: a small CPU tier, so A's flood pushes a prompt out of it quickly (KV_CPU_BYTES, default 2 GiB),
# a slow disk, so its timing is visible (KV_DISK_READ_BW 2e8, KV_DISK_WRITE_BW 4e8, KV_DISK_LATENCY 1e-3),
# a 100 GB disk (KV_POOL_BYTES), a 1 GB/s network with 50 ms latency.
# Optional: PROMPT_TOKENS (default 20000), OUT (default results/kv_disk_test).
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root: the paths below are relative to it

UUID_A=$1; PORT_A=$2; UUID_B=$3; PORT_B=$4
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_disk_test}
POOL=${KV_POOL_NAME:-kvpool}
export KV_DISK=1 KV_POOL_VERIFY=0 KV_TRANSFER_MODE=on_demand
export KV_CPU_BYTES=${KV_CPU_BYTES:-$((2 * 2**30))} KV_POOL_BYTES=${KV_POOL_BYTES:-1e11}
export KV_DISK_READ_BW=${KV_DISK_READ_BW:-2e8} KV_DISK_WRITE_BW=${KV_DISK_WRITE_BW:-4e8} KV_DISK_LATENCY=${KV_DISK_LATENCY:-1e-3}
export KV_LINK_BANDWIDTH=${KV_LINK_BANDWIDTH:-1e9} KV_LINK_LATENCY=${KV_LINK_LATENCY:-0.05}
unset KV_LINKS KV_SITE   # the test relies on the default site names
mkdir -p "$OUT"
failed=0

echo "== 1. unit tests"
apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py 2>&1 | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || { echo "unit tests failed; not starting vLLM"; exit 1; }

echo "== 2. on_demand with emulated disks"
./cleanup.sh > /dev/null 2>&1 || true   # fresh pool: network and disk settings are fixed per pool
./launch_vllm.sh "$UUID_A" "$PORT_A" > /dev/null && ./launch_vllm.sh "$UUID_B" "$PORT_B" > /dev/null \
    || { echo "launch failed (see logs/)"; exit 1; }
(cd tests && apptainer exec "$SIF" python3 test_kv_disk.py \
    --url-a "http://127.0.0.1:$PORT_A" --url-b "http://127.0.0.1:$PORT_B" \
    --site-a "instance-$PORT_A" --site-b "instance-$PORT_B" --pool-db "/dev/shm/$POOL.db" \
    --log-a "../logs/vllm_$PORT_A.log" --cpu-bytes "$KV_CPU_BYTES" \
    --prompt-tokens "${PROMPT_TOKENS:-20000}" --out "../$OUT/disk.json") || failed=1
if grep -q Traceback "logs/vllm_$PORT_A.log" "logs/vllm_$PORT_B.log"; then
    echo "   FAIL a vLLM log has a Traceback (see logs/)"; failed=1
fi

echo "== 3. stop both and check the pool offline"
KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true
apptainer exec "$SIF" python3 kvshare/kv_pool.py verify "$POOL" || failed=1
./cleanup.sh > /dev/null 2>&1 || true

echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
