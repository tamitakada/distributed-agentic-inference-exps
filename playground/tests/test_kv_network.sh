#!/usr/bin/env bash
# Step-3 test of the emulated network between two instances sharing a KV pool.
#
#   1. unit tests (no GPU): pool, link timing with a fake clock, every lookup path of the tier
#   2. for each mode (on_demand, continuous) and each bandwidth: fresh pool, start A and B with that
#      network, run the cases in tests/test_kv_network.py (correctness, transfer timing, waits, queueing,
#      opt-out, streaming), and check vLLM's logs for checksum mismatches
#   3. across bandwidths: the on_demand wait must scale as 1 / bandwidth
#
# Usage: ./tests/test_kv_network.sh <DEVICE_UUID_A> <PORT_A> <DEVICE_UUID_B> <PORT_B>
# Uses the same settings as launch_vllm.sh (SIF, MODEL, MAX_MODEL_LEN, VLLM_ARGS, ...), and needs
# KV_POOL_BYTES and KV_CPU_BYTES. Optional:
#   KV_TEST_BANDWIDTHS  bytes/s to test (default "1e9 1e8"). The continuous "in_flight" case needs a
#                       link slower than A produces KV, or it is skipped; the lowest default does that
#                       for typical models. Each wait is about prompt KV bytes / bandwidth.
#   KV_LINK_LATENCY     seconds (default 0.05); PROMPT_TOKENS (default 4000); OUT (default results/kv_network_test)
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root: the paths below are relative to it

UUID_A=$1; PORT_A=$2; UUID_B=$3; PORT_B=$4
: "${KV_POOL_BYTES:?set KV_POOL_BYTES (room of each instance in the shared pool, in bytes)}"
: "${KV_CPU_BYTES:?set KV_CPU_BYTES (size of the CPU tier of each instance in bytes)}"
SIF=${SIF:-$HOME/vllm.sif}
OUT=${OUT:-results/kv_network_test}
POOL=${KV_POOL_NAME:-kvpool}
BANDWIDTHS=${KV_TEST_BANDWIDTHS:-"1e9 1e8"}
export KV_LINK_LATENCY=${KV_LINK_LATENCY:-0.05} KV_POOL_VERIFY=1
unset KV_LINKS KV_SITE   # the test relies on the default site names and uniform links
mkdir -p "$OUT"
failed=0

echo "== 1. unit tests"
apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py 2>&1 | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || { echo "unit tests failed; not starting vLLM"; exit 1; }

for mode in on_demand continuous; do
    for bandwidth in $BANDWIDTHS; do
        echo "== 2. $mode, bandwidth $bandwidth B/s, latency $KV_LINK_LATENCY s"
        ./cleanup.sh > /dev/null 2>&1 || true   # fresh pool: network settings are fixed per pool
        export KV_TRANSFER_MODE=$mode KV_LINK_BANDWIDTH=$bandwidth
        ./launch_vllm.sh "$UUID_A" "$PORT_A" > /dev/null && ./launch_vllm.sh "$UUID_B" "$PORT_B" > /dev/null \
            || { echo "launch failed (see logs/)"; exit 1; }
        apptainer exec "$SIF" python3 tests/test_kv_network.py "$mode" \
            --url-a "http://127.0.0.1:$PORT_A" --url-b "http://127.0.0.1:$PORT_B" --site-b "instance-$PORT_B" \
            --pool-db "/dev/shm/$POOL.db" --bandwidth "$bandwidth" --latency "$KV_LINK_LATENCY" \
            --prompt-tokens "${PROMPT_TOKENS:-4000}" --out "$OUT/${mode}_$bandwidth.json" || failed=1
        if grep -h "checksum mismatch" "logs/vllm_$PORT_A.log" "logs/vllm_$PORT_B.log"; then
            echo "   FAIL checksum mismatches on load (above)"; failed=1
        fi
        ./cleanup.sh > /dev/null 2>&1 || true
    done
done

echo "== 3. summary"
apptainer exec "$SIF" python3 - "$OUT"/on_demand_*.json << 'EOF' || failed=1
import json, sys
runs = sorted((json.load(open(p)) for p in sys.argv[1:]), key=lambda r: -r["bandwidth"])
print(f"{'bandwidth B/s':>14} {'chunks':>6} {'chunk MB':>8} {'wait s':>8} {'expected s':>10} {'latency s':>9}")
for r in runs:
    p = r.get("pull") or {}
    if p:
        print(f"{r['bandwidth']:14.3g} {p['chunks']:6d} {p['chunk_bytes'] / 1e6:8.2f} {p['wait_s']:8.3f} "
              f"{p['expected_wait_s']:10.3f} {p['latency_s']:9.2f}")
# transmission time x bandwidth = bytes sent, which must not depend on the bandwidth
sent = [(p["wait_s"] - r["latency"]) * r["bandwidth"] / p["chunks"] for r in runs if (p := r.get("pull"))]
ok = len(sent) < 2 or max(sent) / min(sent) < 1.01
print(f"{'OK  ' if ok else 'FAIL'} waits scale as 1 / bandwidth (bytes per chunk implied by each run: "
      f"{', '.join(f'{b / 1e6:.2f} MB' for b in sent)})")
sys.exit(0 if ok else 1)
EOF

echo "== result: $([ "$failed" = 0 ] && echo PASS || echo FAIL)"
exit "$failed"
