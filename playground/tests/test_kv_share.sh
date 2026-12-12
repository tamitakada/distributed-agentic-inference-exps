#!/usr/bin/env bash
# Step-2 test of the shared KV pool: two instances using one pool at the same time.
#
#   1. start instances A and B on one pool, with checksum verification on (KV_POOL_VERIFY=1)
#   2. live check: KV computed by one instance is loaded from the pool by the other, and reproduces
#      the reference output exactly (both directions)
#   3. stress: both instances store, load and race on the pool concurrently
#   4. stop both, keep the pool, and verify the checksum of every chunk in it
#   5. restart both (empty GPU and CPU caches) and load the stress round's KV from the pool: every
#      chunk must pass its checksum and the output tokens must match the reference. Log-probabilities
#      are compared for information only: that KV was computed in batches during the stress round,
#      which rounds slightly differently from the reference computed alone.
#
# Usage: ./tests/test_kv_share.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_B> <PORT_B>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...), and needs
# KV_POOL_BYTES and KV_CPU_BYTES. Optional: PROMPT_TOKENS (default 4000), OUT (default results/kv_share_test).
# Each instance's KV_POOL_BYTES must hold all 8 test prompts (about 8 x PROMPT_TOKENS tokens of KV): an
# instance keeps a copy of every chunk it loads. Otherwise eviction makes checks fail.
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root: the paths below are relative to it

UUID_A=$1; PORT_A=$2; UUID_B=$3; PORT_B=$4
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (room of each instance in the shared pool, in bytes)}"
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
export KV_POOL_VERIFY=1
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_share_test}
POOL=${KV_POOL_NAME:-kvpool}
mkdir -p "$OUT"
failed=0

launch_both() {
    ./launch_vllm.sh "$UUID_A" "$PORT_A" && ./launch_vllm.sh "$UUID_B" "$PORT_B" || { echo "launch failed"; exit 1; }
}
stop_both() {   # stops the instances, keeps the pool
    KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true
}
run() {   # run one tests/test_kv_share.py command against both instances
    apptainer exec "$SIF" python3 tests/test_kv_share.py "$@" --out "$OUT" \
        --url-a "http://127.0.0.1:$PORT_A" --url-b "http://127.0.0.1:$PORT_B" \
        --pool-db "/dev/shm/$POOL.db" --prompt-tokens "${PROMPT_TOKENS:-4000}" || failed=1
}
check_logs() {   # checksum failures on loads are logged by the tier (logs are replaced on relaunch)
    if grep -h "checksum mismatch" "logs/vllm_$PORT_A.log" "logs/vllm_$PORT_B.log"; then
        echo "   FAIL: checksum mismatches on load (above)"; failed=1
    else
        echo "   no checksum mismatches on load"
    fi
}

echo "== 1. start A and B on a new pool"
./cleanup.sh > /dev/null 2>&1 || true
launch_both

echo "== 2. live check: one instance computes, the other loads from the pool"
run check --seeds 0 1

echo "== 3. stress: concurrent stores, loads and duplicate stores on both instances"
run stress --seeds 10 11 12 13 14 15
check_logs

echo "== 4. stop both and verify every chunk in the pool"
stop_both
apptainer exec "$SIF" python3 kvshare/kv_pool.py verify "$POOL" || failed=1

echo "== 5. restart both and load the stress round's KV from the pool"
launch_both
run check --tokens-only --seeds 10 11 12 13 14 15
check_logs
stop_both

echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
