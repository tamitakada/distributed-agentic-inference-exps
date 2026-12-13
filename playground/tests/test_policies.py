"""Tests of the policy API (replay/policies/), no GPU and no server:

    python3 tests/test_policies.py -v

- registering: a policy needs a Router subclass, a name, and route_session; names are unique; route_turn and
  route_call default to staying; migrates() says whether a policy overrides either; load() finds the built-ins
- round_robin and least_loaded decide by their rules (ties, the session itself not counted)
- Cluster bookkeeping: statuses, counts per worker, assignments, removal
- power: each worker's card and each location's cards (MIG slices of one card counted once) over the last 3
  complete windows, read from growing gpu_<PORT>.csv files (a half-written last line waits); latest metrics;
  each location's cap in force
"""
import argparse
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
import policies  # noqa: E402
from policies import Cluster, Router, register  # noqa: E402

ARGS = argparse.Namespace(seed=0)
INSTANCES = [{"url": "http://127.0.0.1:8100", "location": "A", "gpu": "MIG-1"},
             {"url": "http://127.0.0.1:8101", "location": "A", "gpu": "MIG-2"},
             {"url": "http://127.0.0.1:8102", "location": "C", "gpu": "GPU-c"}]


class RegistryTests(unittest.TestCase):
    def tearDown(self):
        for name in [n for n in policies.POLICIES if n.startswith("t_")]:
            del policies.POLICIES[name]

    def test_a_policy_needs_a_name_and_route_session(self):
        class NoName(Router):
            def route_session(self, session, state):
                return 0

        class NoSession(Router):
            name = "t_no_session"

        with self.assertRaisesRegex(ValueError, "name"):
            register(NoName)
        with self.assertRaisesRegex(TypeError, "route_session"):
            register(NoSession)
        with self.assertRaisesRegex(TypeError, "subclass"):
            register(object)

    def test_names_are_unique_and_defaults_stay(self):
        @register
        class Mine(Router):
            name = "t_mine"

            def route_session(self, session, state):
                return 1

        class Other(Mine):
            name = "t_mine"

        with self.assertRaisesRegex(ValueError, "two policies"):
            register(Other)
        session = policies.Session(0, "s", 0.0, worker=2)
        self.assertEqual(Mine(ARGS).route_turn(session, None, None), 2)
        self.assertEqual(Mine(ARGS).route_call(session, None, None), 2)
        self.assertFalse(Mine.migrates())

        class Mover(Mine):
            name = "t_mover"

            def route_call(self, session, call, state):
                return 0
        self.assertTrue(register(Mover).migrates())

    def test_load_finds_the_built_ins(self):
        found = policies.load()
        self.assertFalse(found["round_robin"].migrates())
        self.assertTrue(found["least_loaded"].migrates())


class PolicyTests(unittest.TestCase):
    def setUp(self):
        policies.load()
        self.cluster = Cluster(INSTANCES[:2] + [{"url": "http://127.0.0.1:8102", "location": "C"}])

    def place(self, policy, index, status="tool"):
        session = self.cluster.add_session(index, f"s{index}")
        self.cluster.assign(session, policy.route_session(session, self.cluster))
        session.status = status
        return session

    def test_round_robin(self):
        rr = policies.POLICIES["round_robin"](ARGS)
        self.assertEqual([self.place(rr, i).worker for i in range(5)], [0, 1, 2, 0, 1])

    def test_least_loaded(self):
        ll = policies.POLICIES["least_loaded"](ARGS)
        a = self.place(ll, 0)                       # all empty: the lowest index
        self.assertEqual(a.worker, 0)
        b = self.place(ll, 1, status="think")       # 0 has one active: worker 1; (b is between turns)
        self.assertEqual(b.worker, 1)
        self.assertEqual(self.place(ll, 2).worker, 1)   # b does not count: 1 and 2 tie at zero, the lowest
        self.assertEqual(ll.route_turn(b, None, self.cluster), 2)   # 0 and 1 have one active each
        self.assertEqual(ll.route_call(a, None, self.cluster), 0)   # without a itself: 0 is empty, a stays


class ClusterTests(unittest.TestCase):
    def test_statuses_counts_and_moves(self):
        cluster = Cluster(INSTANCES)
        s = cluster.add_session(7, "abc")
        cluster.assign(s, 1)
        turn = cluster.turn_arrived(s, 0, 500)
        self.assertEqual((turn.session, turn.index, turn.context_tokens, s.turn_arrived_at), (7, 0, 500, turn.arrived_at))
        cluster.call_sent(s, 0, 500)
        w = cluster.workers[1]
        self.assertEqual((s.status, w.active_sessions, w.calls_in_flight, w.waiting_calls), ("llm_waiting", 1, 1, 1))
        cluster.tokens_received(s, 3)
        self.assertEqual((s.status, s.context_tokens, w.waiting_calls, w.active_context_tokens), ("llm_decoding", 503, 0, 503))
        cluster.call_done(s)
        self.assertEqual((s.status, w.calls_in_flight, w.active_sessions, s.calls_done), ("tool", 0, 1, 1))
        call = cluster.call_arrived(s, 1, 900)
        self.assertEqual((call.session, call.turn, call.index, call.prompt_tokens), (7, 0, 1, 900))
        cluster.assign(s, 2)
        self.assertEqual((s.location, list(cluster.workers[2].sessions), cluster.workers[1].sessions), ("C", [7], {}))
        self.assertEqual([w for _, w in s.assignments], [1, 2])
        cluster.turn_ended(s)
        self.assertEqual((s.status, s.active, s.call, s.turns_done, cluster.workers[2].active_sessions), ("think", False, None, 1, 0))
        cluster.remove(s)
        self.assertEqual((cluster.sessions, cluster.workers[2].sessions), ({}, {}))
        self.assertEqual(sorted(cluster.locations), ["A", "C"])


class PowerTests(unittest.TestCase):
    def write(self, path, rows, partial=""):
        with open(path, "a") as f:
            for row in rows:
                f.write(",".join(str(x) for x in row) + "\n")
            f.write(partial)

    def test_windows_per_worker_and_location(self):
        out = tempfile.mkdtemp()
        start = time.time() - 200   # windows of 60 s: 0-60, 60-120, 120-180 complete; 180-240 running
        header = [["time", "power_w", "requests_waiting"]]
        self.write(f"{out}/gpu_8100.csv", header + [[start + t, 100 + (t >= 60) * 100, 2] for t in range(0, 199, 2)])
        self.write(f"{out}/gpu_8101.csv", header + [[start + t + 1, 100 + (t >= 60) * 100, 0] for t in range(0, 199, 2)])
        self.write(f"{out}/gpu_8102.csv", header + [[start + t, 50, 5] for t in range(60, 199)],
                   partial=f"{start + 199},9")   # (a line still being written)
        card_of = {8100: "GPU-card", 8101: "GPU-card", 8102: "GPU-c"}   # 8100 and 8101: slices of one card
        caps = {"A": [(0, 400.0), (150, 250.0)]}
        cluster = Cluster(INSTANCES, ["B"], start, 60.0, out, caps, card_of)
        a0, c = cluster.workers[0], cluster.workers[2]
        self.assertEqual(a0.power_w, [100.0, 200.0, 200.0])
        self.assertEqual(c.power_w, [None, 50.0, 50.0])                 # no samples in the first window
        self.assertEqual(c.metrics["requests_waiting"], 5.0)           # the last complete line
        self.assertEqual(cluster.locations["A"].power_w, [100.0, 200.0, 200.0])   # one card, counted once
        self.assertEqual(cluster.locations["B"].power_w, [None, None, None])
        self.assertTrue(cluster.locations["B"].virtual)
        self.assertEqual(cluster.locations["A"].cap_w, 250.0)
        self.assertIsNone(cluster.locations["C"].cap_w)
        self.write(f"{out}/gpu_8102.csv", [], partial="9,5\n")        # the line is finished
        self.assertEqual(c.metrics["power_w"], 99.0)

    def test_growing_file_with_the_samplers_line_endings(self):
        """gpu_sampler.py writes with csv.writer (\r\n line ends); reads at any moment while it grows must
        give whole rows only, each once."""
        import csv as csvmod
        import random
        out = tempfile.mkdtemp()
        start = time.time() - 200
        rows = [["time", "power_w", "requests_running", "prefix_cache_hits_total"]] + \
            [[start + t, 200 + t % 7, t % 3, 1000 * t] for t in range(200)]
        with open(f"{out}/all.csv", "w", newline="") as f:
            csvmod.writer(f).writerows(rows)
        with open(f"{out}/all.csv", "rb") as f:
            data = f.read()
        self.assertIn(b"\r\n", data)
        cluster = Cluster(INSTANCES[:1], out_dir=out, start=start, window_s=60.0)
        rng, pos = random.Random(1), 0
        with open(f"{out}/gpu_8100.csv", "wb") as f:
            while pos < len(data):
                step = rng.randint(1, 300)
                f.write(data[pos:pos + step])
                f.flush()
                pos += step
                m = cluster.workers[0].metrics
                if m:
                    t = round(m["time"] - start)
                    self.assertEqual((m["power_w"], m["prefix_cache_hits_total"]), (200 + t % 7, 1000 * t))
        samples = cluster.power.samples[8100]
        self.assertEqual(len(samples), len({t for t, _ in samples}))   # each row once
        self.assertEqual(cluster.workers[0].metrics["time"], start + 199)

    def test_no_samples(self):
        cluster = Cluster(INSTANCES, out_dir=tempfile.mkdtemp())
        self.assertEqual((cluster.workers[0].power_w, cluster.workers[0].metrics), ([None] * 3, {}))


class PowerDrainTests(unittest.TestCase):
    """power_drain's choice of GPUs: A has two GPUs, a 400 W cap, and its last 3 windows were all above it;
    GPU 0 draws 300 W now and holds little context, GPU 1 draws 250 W and holds a lot (idle: 80 W each)."""

    def decide(self, order, cap=400.0):
        policies.load()
        out = tempfile.mkdtemp()
        start = time.time() - 200
        for port, now_w in ((8100, 300), (8101, 250)):
            with open(f"{out}/gpu_{port}.csv", "w", newline="") as f:
                f.write("time,power_w\r\n")
                for t in range(0, 199):
                    f.write(f"{start + t},{now_w}\r\n")
        topo = {"locations": {"A": {"gpus": [{"id": "GPU-0", "port": 8100}, {"id": "GPU-1", "port": 8101}]},
                              "B": {"gpus": []}}, "wan": {"bandwidth": 1e9}}
        args = argparse.Namespace(seed=0, power_caps="caps.json", power_cap_random=False, migrate="call", topo=topo,
                                  drain_to=None, drain_idle_w=80.0, drain_order=order, out_dir=out)
        policy = policies.POLICIES["power_drain"](args)
        instances = [{"url": "http://127.0.0.1:8100", "location": "A"}, {"url": "http://127.0.0.1:8101", "location": "A"}]
        cluster = Cluster(instances, ["B"], start, 60.0, out, {"A": [(0, cap)]})
        told = []
        cluster.on_leave = lambda session, location: told.append((session, location))
        for index, worker, context in ((0, 0, 1_000), (1, 0, 2_000), (2, 1, 50_000)):
            session = cluster.add_session(index, f"s{index}")
            cluster.assign(session, worker)
            session.context_tokens = context
        new = cluster.add_session(3, "s3")
        placed = policy.route_session(new, cluster)   # (a decision: the policy looks at the windows)
        with open(f"{out}/power_drain.jsonl") as f:
            entry = [json.loads(line) for line in f][-1]
        return entry, sorted(told), placed

    def test_orders(self):
        entry, told, placed = self.decide("power")
        self.assertEqual((entry["workers"], entry["projected_w"]), ([0], 330.0))   # 550 - (300 - 80)
        self.assertEqual((told, placed), ([(0, "B"), (1, "B")], 1))   # GPU 0's sessions leave; new ones go to GPU 1
        entry, told, placed = self.decide("largest")
        self.assertEqual((entry["workers"], entry["projected_w"], entry["context_tokens"]), ([1], 380.0, {"0": 3000, "1": 50000}))
        self.assertEqual((told, placed), ([(2, "B")], 0))
        entry, told, _ = self.decide("smallest")
        self.assertEqual((entry["workers"], told), ([0], [(0, "B"), (1, "B")]))
        entry, told, _ = self.decide("largest", cap=150.0)   # one is not enough: both, the largest first
        self.assertEqual((entry["workers"], told), ([1, 0], [(0, "B"), (1, "B"), (2, "B")]))


if __name__ == "__main__":
    unittest.main()
