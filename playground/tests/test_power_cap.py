"""Unit tests of the power caps and the power_cap policy (no servers, no GPU).

    python3 tests/test_power_cap.py -v
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from replay import (PowerMonitor, Router, cap_at, power_cap_schedule, prefill_joules,  # noqa: E402
                    recent_power)

PROFILE = {"prefill": [{"prompt_tokens": 1000, "joules_per_token": 0.010},
                       {"prompt_tokens": 9000, "joules_per_token": 0.006}]}


class Events:
    def __init__(self):
        self.records = []

    def write(self, **record):
        self.records.append(record)


class ScheduleTests(unittest.TestCase):
    def test_steps_from_a_file_and_the_last_cap_holds(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump([[[100, 300], [50, 260]], [[10, 400]]], f)
        schedules = power_cap_schedule(2, 1000, 0, f.name)
        self.assertEqual(schedules, [[(0.0, 300.0), (100.0, 260.0)], [(0.0, 400.0)]])
        self.assertEqual([cap_at(schedules[0], t) for t in (0, 99.9, 100, 5000)], [300, 300, 260, 260])
        with self.assertRaises(SystemExit):
            power_cap_schedule(3, 1000, 0, f.name)                  # not one list per instance

    def test_random_steps_stay_in_their_bounds_and_cover_the_run(self):
        schedules = power_cap_schedule(2, 3600, 7, base=250, flex=(0, 200), step_seconds=(120, 600))
        for schedule in schedules:
            starts = [t for t, _ in schedule]
            self.assertEqual(starts[0], 0)
            self.assertTrue(all(120 <= b - a <= 600 for a, b in zip(starts, starts[1:])))
            self.assertTrue(all(250 <= cap <= 450 for _, cap in schedule))
            self.assertGreater(starts[-1] + 600, 3600)
        self.assertNotEqual(schedules[0], schedules[1])                  # each instance its own caps
        self.assertEqual(schedules, power_cap_schedule(2, 3600, 7))      # the same for every run with this seed
        self.assertNotEqual(schedules, power_cap_schedule(2, 3600, 8))


class MeasureTests(unittest.TestCase):
    def test_recent_power_averages_the_window(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("time,power_w,energy_j\n10,100,0\n20,200,0\n30,400,0\n")
        self.assertEqual(recent_power(f.name, 20), 300)
        self.assertIsNone(recent_power(f.name, 31))
        self.assertIsNone(recent_power(f.name + ".missing", 0))

    def test_prefill_joules_interpolates_and_holds_at_the_ends(self):
        self.assertEqual(prefill_joules(PROFILE, 500), 0.010)
        self.assertAlmostEqual(prefill_joules(PROFILE, 5000), 0.008)
        self.assertEqual(prefill_joules(PROFILE, 20000), 0.006)


class PolicyTests(unittest.TestCase):
    """Instance 0 draws `power0`, instance 1 `power1`; caps 300 W each; now = 1000 s after the start."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.router = Router(3, "power_cap")
        self.events = Events()

    def monitor(self, powers, caps=(300, 300, 300), **kwargs):
        paths = []
        for i, power in enumerate(powers):
            paths.append(os.path.join(self.dir, f"gpu_{i}.csv"))
            with open(paths[-1], "w") as f:
                f.write("time,power_w\n" + "".join(f"{t},{power}\n" for t in range(900, 1100)))
        return PowerMonitor(self.router, [[(0, c)] for c in caps], 0, paths, [PROFILE] * 3, self.events,
                            **{"window": 30, "cooldown": 60, "delta": 60, **kwargs})

    def session(self, name, instance, context, uncached_per_call, calls=6, in_turn=True):
        """A session pinned to `instance`, with `calls` calls of `uncached_per_call` in the last minute."""
        self.router.assigned[instance].add(name)
        self.router.pinned[name] = instance
        if in_turn:
            self.router.turn_started(name, instance, context)
        for k in range(calls):
            self.router.prefill_done(name, uncached_per_call, now=950 + k)

    def offload(self):
        return [r for r in self.events.records if r["event"] == "power_offload"]

    def test_moves_the_most_prefill_power_first_until_the_excess_is_covered(self):
        # each session's prefill power: tokens/s over 60 s x 0.010 J/token: 6 x 1000 / 60 x 0.01 = 1 W, ...
        self.session("small", 0, 10_000, 1000)            # 1 W
        self.session("big", 0, 50_000, 6000)              # 6 x 6000 / 60 x 0.0075 = 4.5 W
        self.session("mid", 0, 30_000, 3000)              # 6 x 3000 / 60 x 0.009 = 2.7 W
        self.monitor([304, 250, 400], rank="prefill").check(1000)   # 4 W over; instance 2 is over its own cap
        decision = self.offload()[0]
        self.assertEqual([m["session"] for m in decision["moves"]], ["big"])   # 4.5 W >= 4 W: enough
        self.assertEqual(decision["targets"], [1])
        self.assertEqual(self.router.pinned["big"], 1)
        self.assertTrue(decision["cap_met_estimate"])

    def test_context_rank_moves_the_smallest_context_first(self):
        self.session("small", 0, 10_000, 1000)            # 1 W
        self.session("big", 0, 50_000, 6000)              # 4.5 W
        self.session("mid", 0, 30_000, 3000)              # 2.7 W
        self.monitor([303.5, 250, 250], rank="context").check(1000)   # 3.5 W over: 1 + 2.7 W is enough
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["small", "mid"])

    def test_binned_rank_takes_the_smallest_bin_first_then_the_most_prefill(self):
        self.session("a", 0, 10_000, 1000)                # bin 0, 1 W
        self.session("b", 0, 20_000, 3000)                # bin 0, 2.7 W
        self.session("c", 0, 40_000, 6000)                # bin 1, 4.5 W
        self.monitor([303, 250, 250], rank="binned", bins=(32_000, 64_000)).check(1000)   # 3 W over
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["b", "a"])   # 2.7 + 1 >= 3

    def test_round_robin_over_the_instances_under_their_caps(self):
        for name in ["a", "b", "c"]:
            self.session(name, 0, 10_000, 3000)           # 2.7 W each
        self.monitor([308, 250, 250], rank="prefill").check(1000)
        self.assertEqual([m["to"] for m in self.offload()[0]["moves"]], [1, 2, 1])

    def test_nothing_moves_when_no_other_instance_is_under_its_cap(self):
        self.session("a", 0, 10_000, 3000)
        self.monitor([350, 320, 300]).check(1000)          # instance 2 is at its cap, not under it
        decision = self.offload()[0]
        self.assertEqual((decision["targets"], decision["moves"]), ([], []))
        self.assertEqual(self.router.pinned["a"], 0)

    def test_an_instance_under_its_cap_is_left_alone(self):
        self.session("a", 0, 10_000, 3000)
        self.monitor([299, 250, 250]).check(1000)
        self.assertEqual(self.offload(), [])

    def test_recently_ended_turns_count_within_delta(self):
        self.session("recent", 0, 10_000, 3000, in_turn=False)
        self.router.turn_ended_at["recent"] = (950, 10_000)            # 50 s ago
        self.session("old", 0, 10_000, 3000, in_turn=False)
        self.router.turn_ended_at["old"] = (900, 10_000)               # 100 s ago
        self.monitor([320, 250, 250], rank="prefill").check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["recent"])

    def test_a_session_without_recent_prefills_is_not_moved(self):
        self.session("quiet", 0, 5_000, 1000)
        self.router.prefills["quiet"].clear()
        self.router.prefill_done("quiet", 1000, now=800)                # more than 60 s ago
        self.session("busy", 0, 50_000, 3000)
        self.monitor([320, 250, 250], rank="context").check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["busy"])

    def test_cooldowns(self):
        self.session("a", 0, 10_000, 3000)
        self.session("b", 0, 20_000, 3000)
        m = self.monitor([302, 250, 250], rank="prefill")
        m.check(1000)                                                  # moves one session (2.7 W >= 2 W)
        moved = self.offload()[0]["moves"][0]["session"]
        m.check(1030)                                                  # instance 0 in cooldown: not checked
        self.assertEqual(len(self.offload()), 1)
        self.router.pin(moved, 0)                                      # (say it came back)
        m.quiet_until[0] = 0
        m.check(1040)                                                  # it moved 40 s ago: not again
        self.assertNotIn(moved, [x["session"] for x in self.offload()[1]["moves"]])

    def test_sessions_run_where_they_are_pinned(self):
        r = Router(2, "power_cap")
        self.assertEqual([r.start_session(s, 1000, 1000) for s in "abc"], [0, 1, 0])   # round robin
        r.turn_started("a", 0, 1000)
        self.assertEqual(r.next_call("a", 0, 1000), 0)                 # pinned: stays
        r.pin("a", 1)
        self.assertEqual(r.next_call("a", 0, 1000), 1)                 # moved by the monitor: its next call goes there
        self.assertEqual(r.active, [{}, {"a": 1000}])
        r.turn_ended("a", 1)
        self.assertEqual(r.next_turn("a", 1, 1000), 1)
        self.assertEqual(r.assigned, [{"c"}, {"b", "a"}])


if __name__ == "__main__":
    unittest.main()
