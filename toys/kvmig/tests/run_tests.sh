#!/usr/bin/env bash
# End-to-end test on a synthetic session: parse -> profile -> sandbox (local backend) -> deps ->
# replay against two mock vLLM servers -> analyze. No GPU or Apptainer needed.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$T"' EXIT

python3 tests/make_fixture.py "$T/fx"
python3 tests/test_estimator.py
python3 tests/test_prefix_property.py "$T/fx/session.jsonl" 2>/dev/null
python3 -m kvmig profile --trace "$T/fx/session.jsonl" --scale 0.25 > /dev/null
python3 -m kvmig sandbox --backend local --trace "$T/fx/session.jsonl" --repo "$T/fx/repo" --out "$T/events.jsonl" > /dev/null
python3 -m kvmig deps --events "$T/events.jsonl" --trace "$T/fx/session.jsonl" --out "$T/deps" > "$T/deps.txt"; head -4 "$T/deps.txt"
grep -q "util/helpers.py,content" "$T/deps_edges.csv" && echo "deps: cross-agent read of helpers.py detected OK"

# physical-deployment emulation: one mock server per (model, node) = one "GPU" each
python3 tests/mock_vllm.py --port 18101 > /dev/null 2>&1 &                      # sonnet@A (main)
python3 tests/mock_vllm.py --port 18102 > /dev/null 2>&1 &                      # haiku@A  (subagents)
python3 tests/mock_vllm.py --port 18103 --net-delay 0.0005 > /dev/null 2>&1 &   # haiku@B  (move target)
sleep 2
python3 -m kvmig deploy plan --trace "$T/fx/session.jsonl" --move model:claude-haiku-4 \
  --host-a localhost --host-b 127.0.0.1 --base-port 18101 --replay-model mock --out "$T/plan.json"
cat > "$T/deploy.json" <<JSON
{"nodes": {"A": {"host": "localhost"}, "B": {"host": "127.0.0.1"}},
 "models": {"sonnet-4": {"match": ["claude-sonnet-4"], "endpoints": {"A": {"gpu": 0, "port": 18101}}},
            "haiku-4":  {"match": ["claude-haiku-4"],  "endpoints": {"A": {"gpu": 1, "port": 18102},
                                                                     "B": {"gpu": 0, "port": 18103}}}}}
JSON
python3 -m kvmig deploy check --config "$T/deploy.json" --state-dir "$T/state"
python3 - "$T" <<'PY'
import json, sys, subprocess
bad = json.load(open(sys.argv[1] + "/deploy.json"))
bad["models"]["haiku-4"]["endpoints"]["A"]["gpu"] = 0          # same GPU as sonnet-4 on A
json.dump(bad, open(sys.argv[1] + "/bad.json", "w"))
r = subprocess.run([sys.executable, "-m", "kvmig", "deploy", "check", "--config", sys.argv[1] + "/bad.json"],
                   capture_output=True, text=True)
assert r.returncode != 0 and "own GPU" in (r.stdout + r.stderr), r.stdout + r.stderr
print("deploy: shared-GPU config rejected OK")
PY
python3 -m kvmig replay --trace "$T/fx/session.jsonl" --scale 0.25 --deployment "$T/deploy.json" \
  --move model:claude-haiku-4 --conditions C0,C0B,C1,C2,C3 --reps 2 --out "$T/run" | grep -E "skipping|gpu"
python3 - "$T" <<'PY'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1] + "/run/requests.jsonl")]
eps = collections.Counter((r["agent"] == "main", r["endpoint"]) for r in rows if r["kind"] == "call")
assert all(ep.startswith("sonnet-4@A") for (is_main, ep) in eps if is_main), eps
assert {ep for (m, ep) in eps if not m} == {"haiku-4@A", "haiku-4@B"}, eps
print("routing: main only on sonnet-4@A, subagents on haiku-4@A/@B OK")
PY
python3 -m kvmig analyze --run-dir "$T/run" --delta-ms 2 | grep -E "migration-point TTFT +[0-9]"
echo "ALL TESTS PASSED"
