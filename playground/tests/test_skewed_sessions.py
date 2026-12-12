"""Tests of replay/skewed_sessions.py (no GPU):

    python3 tests/test_skewed_sessions.py -v

- the three sizes on a hand-made session (time-weighted, peak, per call)
- the list alternates large / small as --gpus and --large-gpus say, large ones from the top --fraction by size and
  small ones from the bottom, every one eligible (as sample_sessions.py), none twice; too few refused; --warm
- end to end against two mock vLLMs (the routing test's mock): with replay.py --sessions and round_robin, every
  large session runs on GPU 0 and every small one on GPU 1
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "replay"))
from skewed_sessions import session_size, skewed  # noqa: E402


def session(sid, base, calls=2, turns=2, tool=1.0, think=2.0):
    ts, ctx = [], base
    for _ in range(turns):
        cs = []
        for _ in range(calls):
            cs.append({"prompt_tokens": ctx, "cache_read": max(0, ctx - 10), "output_tokens": 10, "tool_idle": tool})
            ctx += 50
        ts.append({"think_time": think, "max_context": max(c["prompt_tokens"] + 10 for c in cs), "calls": cs})
    return {"session_id": sid, "turns": ts}


class SizeTests(unittest.TestCase):
    def test_sizes(self):
        s = {"session_id": "x", "turns": [
            {"think_time": 0, "max_context": 110, "calls": [{"prompt_tokens": 100, "output_tokens": 10, "tool_idle": 1.0},
                                                             {"prompt_tokens": 200, "output_tokens": 10, "tool_idle": 3.0}]},
            {"think_time": 4.0, "max_context": 410, "calls": [{"prompt_tokens": 400, "output_tokens": 10, "tool_idle": 0.0}]}]}
        # contexts 110 (1 s), 210 (3 s), 210 during the 4 s think time, 410 (0 s)
        self.assertAlmostEqual(session_size(s), (110 * 1 + 210 * 3 + 210 * 4) / 8)
        self.assertEqual(session_size(s, "peak"), 410)
        self.assertAlmostEqual(session_size(s, "call_mean"), (110 + 210 + 410) / 3)


class ListTests(unittest.TestCase):
    traces = [session(f"s{i:02d}", 100 * (i + 1)) for i in range(50)]   # sizes grow with i

    def test_alternation_and_pools(self):
        listed = skewed(self.traces, 10, fraction=0.2, seed=3)
        self.assertEqual([g for _, _, g in listed], ["large", "small"] * 5)
        ids = [t["session_id"] for t, _, _ in listed]
        self.assertEqual(len(set(ids)), 10)
        self.assertTrue(all(int(t["session_id"][1:]) >= 40 for t, _, g in listed if g == "large"))   # top 10 of 50
        self.assertTrue(all(int(t["session_id"][1:]) < 10 for t, _, g in listed if g == "small"))
        three = skewed(self.traces, 6, gpus=3, large_gpus=2, fraction=0.2)
        self.assertEqual([g for _, _, g in three], ["large", "large", "small"] * 2)

    def test_eligibility_and_limits(self):
        listed = skewed(self.traces, 4, max_context=3000)   # sessions whose every call fits in 3000
        self.assertTrue(all(max(t["max_context"] for t in tr["turns"]) <= 3000 for tr, _, _ in listed))
        with self.assertRaisesRegex(SystemExit, "raise --fraction"):
            skewed(self.traces, 30, fraction=0.2)   # 15 large wanted, 10 in the top 20%
        warm = skewed(self.traces, 6, warm=2, seed=1)
        self.assertTrue(all(start == 0 for _, start, _ in warm[2:]))


class EndToEndTest(unittest.TestCase):
    def test_round_robin_puts_the_large_sessions_on_gpu_0(self):
        work = tempfile.mkdtemp(prefix="skewed_")
        tree = ast.parse(open(os.path.join(HERE, "test_replay_routing.py")).read())
        mock = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MOCK")
        with open(os.path.join(work, "mock_vllm.py"), "w") as f:
            f.write(ast.literal_eval(mock.value))
        traces = [session(f"s{i:02d}", 60 * (i + 1), calls=2, turns=1, tool=0.1, think=0.1) for i in range(40)]
        with open(os.path.join(work, "traces.jsonl"), "w") as f:
            f.writelines(json.dumps(t) + "\n" for t in traces)
        script = os.path.join(HERE, "..", "replay", "skewed_sessions.py")
        subprocess.run([sys.executable, script, "--trace", "traces.jsonl", "-n", "12", "--out", "list.txt",
                        "--fraction", "0.3"], cwd=work, check=True, capture_output=True)
        ports = [18611, 18612]
        mocks = [subprocess.Popen([sys.executable, "mock_vllm.py", str(p), "4096"], cwd=work, stderr=subprocess.DEVNULL)
                 for p in ports]
        try:
            time.sleep(2)
            run = subprocess.run([sys.executable, os.path.join(HERE, "..", "replay", "replay.py"), "--trace", "traces.jsonl",
                                  "--sessions", "list.txt", "--out-dir", "out", "--mean-interarrival", "0.2", "--duration", "60",
                                  *[a for p in ports for a in ("--url", f"http://127.0.0.1:{p}")]],
                                 cwd=work, capture_output=True, text=True, timeout=120)
        finally:
            for m in mocks:
                m.terminate()
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        listed = [line.split()[0] for line in open(os.path.join(work, "list.txt")) if not line.startswith("#")]
        events = [json.loads(line) for line in open(os.path.join(work, "out", "events.jsonl"))]
        placed = {e["session_id"]: e["instance"] for e in events if e["event"] == "session_start"}
        self.assertEqual(len(placed), 12)
        self.assertEqual({sid: placed[sid] for sid in listed}, {sid: k % 2 for k, sid in enumerate(listed)})


if __name__ == "__main__":
    unittest.main()
