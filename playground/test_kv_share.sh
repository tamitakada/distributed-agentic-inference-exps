#!/usr/bin/env bash
# Step-2 test of the shared KV pool: two instances using one pool at the same time.
#
#   1. start instances A and B on one pool
#   2. live check: KV computed by one instance is loaded from the pool by the other, and reproduces
#      the reference output exactly (both directions)
#   3. stress: both instances store, load and race on the pool concurrently
#   4. restart both (empty GPU and CPU caches, pool kept) and check, prompt by prompt, that the KV
#      written during the stress round reproduces the reference output exactly
#
# Usage: ./test_kv_share.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_B> <PORT_B>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...), and needs
# KV_POOL_BYTES and KV_CPU_BYTES. Optional: PROMPT_TOKENS (default 4000), OUT (default results/kv_share_test).
# The pool must hold all 8 test prompts (about 8 x PROMPT_TOKENS tokens of KV), or eviction makes checks fail.
set -uo pipefail

UUID_A=$1; PORT_A=$2; UUID_B=$3; PORT_B=$4
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (shared pool size in bytes)}"
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_share_test}
mkdir -p "$OUT"
failed=0

launch_both() {
    ./launch_vllm.sh "$UUID_A" "$PORT_A" && ./launch_vllm.sh "$UUID_B" "$PORT_B" || { echo "launch failed"; exit 1; }
}
run() {   # run one test_kv_share.py command against both instances
    apptainer exec "$SIF" python3 test_kv_share.py "$@" --out "$OUT" \
        --url-a "http://127.0.0.1:$PORT_A" --url-b "http://127.0.0.1:$PORT_B" \
        --pool-db "/dev/shm/${KV_POOL_NAME:-kvpool}.db" --prompt-tokens "${PROMPT_TOKENS:-4000}" || failed=1
}

echo "== 1. start A and B on a new pool"
./cleanup.sh > /dev/null 2>&1 || true
launch_both

echo "== 2. live check: one instance computes, the other loads from the pool"
run check --seeds 0 1

echo "== 3. stress: concurrent stores, loads and duplicate stores on both instances"
run stress --seeds 10 11 12 13 14 15

echo "== 4. restart both (pool kept) and check the KV written during the stress round"
KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true
launch_both
run check --seeds 10 11 12 13 14 15
KEEP_KV_POOL=1 ./cleanup.sh > /dev/null 2>&1 || true

echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
