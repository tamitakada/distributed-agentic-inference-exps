#!/usr/bin/env bash
# Step-1 test of the shared KV pool: is KV loaded from the pool used, and is it correct?
#
#   1. start a fresh instance and send a prompt twice: "cold" computes it from scratch (its KV goes to
#      the pool); "gpu_warm" reuses that KV from vLLM's own GPU prefix cache
#   2. wait until the pool holds the KV, then stop the instance but keep the pool
#   3. start a new instance (empty GPU and CPU caches) and send the same prompt: "pool_warm"
#   4. PASS if pool_warm loaded the KV from the pool and matches gpu_warm exactly (tokens and
#      log-probabilities). Both reuse the same KV bytes and recompute the same tail, so any difference
#      means the pool returned wrong data. cold vs. warm is shown for information only: computing the
#      whole prompt is a differently shaped computation, which can round slightly differently.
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

echo "== 1. cold run, then the same prompt from the GPU prefix cache (pool removed first)"
./cleanup.sh || true
./launch_vllm.sh "$DEVICE_UUID" "$PORT"
probe cold
probe gpu_warm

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

echo "== 3. same prompt on a new instance, served from the pool"
./launch_vllm.sh "$DEVICE_UUID" "$PORT"
probe pool_warm
KEEP_KV_POOL=1 ./cleanup.sh || true

echo "== 4. result"
apptainer exec "$SIF" python3 - "$OUT/cold.json" "$OUT/gpu_warm.json" "$OUT/pool_warm.json" << 'EOF'
import json, sys
cold, gpu, pool = (json.load(open(path)) for path in sys.argv[1:])

def compare(a, b):
    """Returns (first differing token or None, largest logprob difference)."""
    first = next((i for i, (x, y) in enumerate(zip(a["output_token_ids"], b["output_token_ids"])) if x != y), None)
    return first, max(abs(x - y) for x, y in zip(a["output_logprobs"], b["output_logprobs"]))

for name, run in [("cold", cold), ("gpu_warm", gpu), ("pool_warm", pool)]:
    print(f"{name:9s}: {run['latency_s']:6.2f}s, prompt tokens from GPU cache {run['gpu_cache_hit_tokens']:.0f}, "
          f"from pool {run['connector_hit_tokens']:.0f} (of {run['prompt_tokens']})")
for label, a in [("pool_warm vs gpu_warm", gpu), ("pool_warm vs cold (info only)", cold)]:
    first, lp = compare(a, pool)
    tokens = "identical tokens" if first is None else f"tokens differ from token {first}"
    print(f"{label}: {tokens}, largest logprob difference {lp:.2e}")
if gpu["gpu_cache_hit_tokens"] != pool["connector_hit_tokens"]:
    print("note: the two warm runs reused different numbers of tokens, so tiny differences are possible")

used_pool = pool["connector_hit_tokens"] > 0
first, lp = compare(gpu, pool)
ok = used_pool and first is None and lp == 0
print("PASS" if ok else "FAIL: " + ("nothing was loaded from the pool" if not used_pool
                                    else "the pool's KV does not reproduce the GPU-cache result"))
sys.exit(0 if ok else 1)
EOF
