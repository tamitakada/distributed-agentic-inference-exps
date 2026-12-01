#!/usr/bin/env bash
# Step-1 test of the shared KV pool: is KV loaded from the pool used, and is it correct?
#
#   1. start a fresh instance and send a prompt; it is computed from scratch and its KV goes to the pool
#   2. wait until the pool holds that KV, then stop the instance but keep the pool
#   3. start a new instance (empty GPU and CPU caches) and send the same prompt
#   4. PASS if the new instance took the prompt's KV from the pool and generated identical output
#
# Usage: ./test_kv_pool.sh <DEVICE_UUID> <PORT>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...), and needs
# KV_POOL_BYTES and KV_CPU_BYTES. Optional: PROMPT_TOKENS (default 8000), OUT (default results/kv_pool_test).
set -euo pipefail

DEVICE_UUID=$1
PORT=$2
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (shared pool size in bytes)}"
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_pool_test}
POOL_DB=/dev/shm/${KV_POOL_NAME:-kvpool}.db
mkdir -p "$OUT"

probe() {   # send the test prompt, save the result as $OUT/$1.json
    apptainer exec "$SIF" python3 check_kv_pool.py --url "http://127.0.0.1:$PORT" --out "$OUT/$1.json" \
        --prompt-tokens "${PROMPT_TOKENS:-8000}"
}
pool_chunks() {   # number of complete chunks in the pool
    apptainer exec "$SIF" python3 -c "import sqlite3; print(sqlite3.connect('$POOL_DB').execute(
        'SELECT COUNT(*) FROM chunks WHERE ready = 1').fetchone()[0])" 2> /dev/null || echo 0
}

echo "== 1. cold run on a fresh instance (pool removed first)"
./cleanup.sh || true
./launch_vllm.sh "$DEVICE_UUID" "$PORT"
probe cold

echo "== 2. waiting until the pool stops growing"
previous=-1
for _ in $(seq 30); do
    chunks=$(pool_chunks)
    [ "$chunks" -gt 0 ] && [ "$chunks" -eq "$previous" ] && break
    previous=$chunks
    sleep 2
done
echo "pool holds $chunks chunks"
KEEP_KV_POOL=1 ./cleanup.sh || true

echo "== 3. same prompt on a new instance"
./launch_vllm.sh "$DEVICE_UUID" "$PORT"
probe warm
KEEP_KV_POOL=1 ./cleanup.sh || true

echo "== 4. result"
apptainer exec "$SIF" python3 - "$OUT/cold.json" "$OUT/warm.json" << 'EOF'
import json, sys
cold, warm = (json.load(open(path)) for path in sys.argv[1:])
same = cold["output_token_ids"] == warm["output_token_ids"]
used_pool = warm["connector_hit_tokens"] > 0
print(f"cold: {cold['latency_s']:.2f}s | warm: {warm['latency_s']:.2f}s, "
      f"{warm['connector_hit_tokens']:.0f} of {warm['prompt_tokens']} prompt tokens loaded from the pool")
if not same:
    first = next(i for i, (a, b) in enumerate(zip(cold["output_token_ids"], warm["output_token_ids"])) if a != b)
    print(f"outputs differ from token {first} of {len(cold['output_token_ids'])}")
print("PASS" if same and used_pool else "FAIL: " + ("output differs " if not same else "")
      + ("nothing was loaded from the pool" if not used_pool else ""))
sys.exit(0 if same and used_pool else 1)
EOF
