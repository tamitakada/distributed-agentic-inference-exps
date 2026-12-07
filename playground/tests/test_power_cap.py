"""Unit tests of the power caps and the power_cap policy (no servers, no GPU).

    python3 tests/test_power_cap.py -v
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from replay import (PowerMonitor, Router, cap_at, power_cap_schedule, power_model,  # noqa: E402
                    prefill_joules, recent_power)

PROFILE = {"prefill": [{"prompt_tokens": 1000, "joules_per_token": 0.010},
                       {"prompt_tokens": 9000, "joules_per_token": 0.006}]}   # (no idle, floor or peak: prefill only)
# idle 87 W, decode floor 240 W (the median of its decode P50s), 0.01 J per uncached token above it, peak 400 W
FULL = {"idle_w": 87, "decode": [{"batch": 1, "context": 8000, "p50_w": 230}, {"batch": 2, "context": 8000, "p50_w": 240},
                                 {"batch": 4, "context": 8000, "p50_w": 250}],
        "prefill": [{"prompt_tokens": 1000, "joules_per_token": 0.5, "energy_j": 6800, "seconds": 20, "tokens": 200_000,
                     "mean_w": 400}]}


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
        same = dict(base=250, flex=(0, 200), step_seconds=(120, 600))
        self.assertEqual(schedules, power_cap_schedule(2, 3600, 7, **same))      # the same for every run with this seed
        self.assertNotEqual(schedules, power_cap_schedule(2, 3600, 8, **same))

    def test_random_steps_last_10_to_15_minutes_by_default(self):
        for schedule in power_cap_schedule(2, 7200, 0):
            starts = [t for t, _ in schedule]
            self.assertTrue(all(600 <= b - a <= 900 for a, b in zip(starts, starts[1:])))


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

    def test_power_model(self):
        model = power_model(FULL)
        self.assertEqual((model["idle_w"], model["floor_w"], model["peak_w"]), (87, 240, 400))
        # joules per token above the floor, from the energy: (6800 - 240 x 20) / 200,000 (not the 0.5 given)
        self.assertAlmostEqual(prefill_joules(model, 1000), 0.01)
        model = power_model(PROFILE)                                      # without them: as given, no limits
        self.assertEqual((model["idle_w"], model["floor_w"], model["peak_w"]), (None, None, None))
        self.assertEqual(prefill_joules(model, 1000), 0.010)

    def test_recent_means_of_the_other_columns(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("time,power_w,requests_waiting,kv_cache_usage_pct\n10,100,0,50\n20,200,2,\n")
        from replay import recent_means
        self.assertEqual(recent_means(f.name, 0), {"time": 15, "power_w": 150, "requests_waiting": 1,
                                                   "kv_cache_usage_pct": 50})


class PolicyTests(unittest.TestCase):
    """Instance 0 draws `power0`, instance 1 `power1`; caps 300 W each; now = 1000 s after the start."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.router = Router(3, "power_cap")
        self.events = Events()

    def monitor(self, powers, caps=(300, 300, 300), columns=None, profile=PROFILE, **kwargs):
        """columns: {instance: {column: value}} of other gpu_sampler columns, held over the window."""
        paths = []
        for i, power in enumerate(powers):
            extra = (columns or {}).get(i, {})
            paths.append(os.path.join(self.dir, f"gpu_{i}.csv"))
            with open(paths[-1], "w") as f:
                f.write(",".join(["time", "power_w", *extra]) + "\n")
                f.write("".join(",".join(map(str, [t, power, *extra.values()])) + "\n" for t in range(900, 1100)))
        return PowerMonitor(self.router, [[(0, c)] for c in caps], 0, paths, [profile] * 3, self.events,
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
        self.assertEqual(decision["outcome"], "moved")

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
        self.assertEqual((decision["targets"], decision["moves"], decision["outcome"]), ([], [], "no_target"))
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
        self.monitor([302, 250, 250], rank="prefill").check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["recent"])

    def test_a_session_without_recent_prefills_is_not_moved(self):
        self.session("quiet", 0, 5_000, 1000)
        self.router.prefills["quiet"].clear()
        self.router.prefill_done("quiet", 1000, now=800)                # more than 60 s ago
        self.session("busy", 0, 50_000, 3000)
        self.monitor([302, 250, 250], rank="context").check(1000)      # "quiet": 0 W, below --power-min-move-w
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

    def test_nothing_moves_if_the_plan_does_not_cover_the_excess(self):
        self.session("a", 0, 10_000, 3000)                # 2.7 W
        self.session("b", 0, 20_000, 3000)                # 2.7 W
        self.monitor([310, 250, 250], rank="prefill").check(1000)      # 10 W over: 5.4 W would not do
        decision = self.offload()[0]
        self.assertEqual((decision["outcome"], decision["moves"], decision["planned_w"]), ("not_enough", [], 5.4))
        self.assertEqual([m["session"] for m in decision["plan"]], ["a", "b"])   # (the plan is logged)
        self.assertEqual((self.router.pinned["a"], self.router.pinned["b"]), (0, 0))

    def test_sessions_below_the_minimum_benefit_are_skipped(self):
        self.session("tiny", 0, 10_000, 100, calls=1)    # 100 / 60 x 0.01 = 0.017 W
        self.session("a", 0, 20_000, 3000)                # 2.7 W
        self.monitor([302, 250, 250], rank="context").check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["a"])
        self.events.records.clear()
        self.router.pin("a", 0)                                          # (back, and a fresh monitor)
        self.monitor([302, 250, 250], rank="context", min_move_w=0).check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["tiny", "a"])

    def test_at_most_max_moves_sessions_per_decision(self):
        for name in ["a", "b", "c"]:
            self.session(name, 0, 10_000, 3000)           # 2.7 W each
        self.monitor([305, 250, 250], rank="prefill", max_moves=1).check(1000)   # 5 W over: one is not enough
        self.assertEqual(self.offload()[0]["outcome"], "not_enough")
        self.events.records.clear()
        self.monitor([305, 250, 250], rank="prefill", max_moves=2).check(1000)
        self.assertEqual(len(self.offload()[0]["moves"]), 2)

    def test_no_move_onto_an_instance_without_room(self):
        self.session("a", 0, 10_000, 3000)
        columns = {1: {"kv_cache_usage_pct": 95, "requests_waiting": 0},   # KV cache nearly full
                   2: {"kv_cache_usage_pct": 40, "requests_waiting": 3}}   # requests waiting
        self.monitor([302, 250, 250], columns=columns).check(1000)
        self.assertEqual(self.offload()[0]["outcome"], "no_target")
        self.events.records.clear()
        columns[2]["requests_waiting"] = 0.5                               # (less than one on average)
        self.monitor([302, 250, 250], columns=columns).check(1000)
        self.assertEqual(([m["to"] for m in self.offload()[0]["moves"]], self.offload()[0]["targets"]), ([2], [2]))

    def test_moved_contexts_use_up_a_targets_room(self):
        # targets at 70% and 80% of a 100k-token cache, up to 90%: room for 20k and 10k tokens
        sized = {**PROFILE, "c_max": 100_000}
        self.session("a", 0, 15_000, 3000)                # 2.7 W each
        self.session("b", 0, 8_000, 3000)
        self.session("c", 0, 12_000, 3000)
        columns = {1: {"kv_cache_usage_pct": 70}, 2: {"kv_cache_usage_pct": 80}}
        self.monitor([305, 250, 250], columns=columns, profile=sized, rank="context").check(1000)   # 5 W over
        decision = self.offload()[0]
        # b (8k) -> 1 (12k left); c (12k): 2 has 10k, so 1 again (0 left); enough (5.4 W); a is not needed
        self.assertEqual([(m["session"], m["to"]) for m in decision["moves"]], [("b", 1), ("c", 1)])
        self.assertEqual(decision["target_room_tokens"], {1: 20_000, 2: 10_000})

    def test_a_session_that_fits_nowhere_is_skipped(self):
        sized = {**PROFILE, "c_max": 100_000}
        self.session("big", 0, 30_000, 6000)              # 4.5 W, but 30k tokens fit on no target
        self.session("a", 0, 5_000, 3000)                 # 2.7 W
        columns = {1: {"kv_cache_usage_pct": 70}, 2: {"kv_cache_usage_pct": 80}}
        self.monitor([302, 250, 250], columns=columns, profile=sized, rank="prefill").check(1000)
        self.assertEqual([m["session"] for m in self.offload()[0]["moves"]], ["a"])
        self.events.records.clear()
        self.router.pin("a", 0)
        self.monitor([304, 250, 250], columns=columns, profile=sized, rank="prefill").check(1000)   # 4 W: a is not enough
        self.assertEqual((self.offload()[0]["outcome"], [m["session"] for m in self.offload()[0]["plan"]]),
                         ("not_enough", ["a"]))

    def test_the_round_robin_does_not_advance_when_nothing_moves(self):
        self.session("a", 0, 10_000, 3000)
        m = self.monitor([310, 250, 250])                 # 10 W over: not enough
        m.check(1000)
        self.assertEqual(m.turn, 0)

    def test_nothing_happens_before_ready(self):
        self.session("a", 0, 10_000, 3000)
        warming = {"yes"}
        m = self.monitor([302, 250, 250], ready=lambda: not warming)
        m.check(1000)
        self.assertEqual((self.offload(), self.router.pinned["a"]), ([], 0))
        warming.clear()
        m.check(1000)
        self.assertEqual(self.offload()[0]["outcome"], "moved")

    def test_prefill_saving_counts_up_to_peak_minus_floor(self):
        capped = {**FULL, "prefill": [{**FULL["prefill"][0], "mean_w": 260}]}   # at most 20 W of prefill above 240
        for name in ["a", "b"]:
            self.session(name, 0, 10_000, 10_000)        # 6 x 10,000 / 60 x 0.01 J = 10 W each
        self.monitor([300, 250, 250], caps=(270, 300, 300), profile=capped, rank="prefill").check(1000)   # 30 W over
        decision = self.offload()[0]
        # 10 + 10 W, but no more than peak - floor = 260 - 240 = 20 W of prefill to take away: not 30 W
        self.assertEqual((decision["outcome"], decision["planned_w"], decision["plan_kind"]), ("not_enough", 20.0, "prefill"))

    def test_a_cap_below_the_floor_empties_the_instance(self):
        for name in ["a", "b"]:
            self.session(name, 0, 10_000, 0, calls=0)    # in a turn, no recent prefills
        self.session("ended", 0, 10_000, 0, calls=0, in_turn=False)
        self.router.turn_ended_at["ended"] = (990, 10_000)
        self.monitor([245, 200, 200], caps=(150, 300, 300), profile=FULL, rank="context").check(1000)
        decision = self.offload()[0]
        self.assertEqual((decision["outcome"], decision["plan_kind"], decision["planned_w"]), ("moved", "empty", 158.0))
        self.assertEqual(sorted(m["session"] for m in decision["moves"]), ["a", "b", "ended"])   # 245 -> 87 W
        self.assertEqual([m["to"] for m in decision["moves"]], [1, 2, 1])

    def test_no_emptying_if_a_session_in_a_turn_cannot_move(self):
        for name in ["a", "b"]:
            self.session(name, 0, 10_000, 0, calls=0)
        m = self.monitor([245, 200, 200], caps=(150, 300, 300), profile=FULL)
        m.moved_at["b"] = 990                             # moved 10 s ago: not a candidate
        m.check(1000)
        self.assertEqual((self.offload()[0]["outcome"], self.router.pinned["a"]), ("not_enough", 0))

    def test_no_emptying_if_everyone_does_not_fit(self):
        for name in ["a", "b"]:
            self.session(name, 0, 15_000, 0, calls=0)
        sized = {**FULL, "c_max": 100_000}
        columns = {1: {"kv_cache_usage_pct": 70}, 2: {"kv_cache_usage_pct": 80}}   # room for 20k and 10k tokens
        self.monitor([245, 200, 200], caps=(150, 300, 300), columns=columns, profile=sized).check(1000)
        self.assertEqual(self.offload()[0]["outcome"], "not_enough")

    def test_no_emptying_when_the_cap_is_not_below_the_floor(self):
        for name in ["a", "b"]:
            self.session(name, 0, 10_000, 0, calls=0)
        self.monitor([260, 200, 200], caps=(245, 300, 300), profile=FULL).check(1000)   # 245 W >= floor 240 W
        self.assertEqual((self.offload()[0]["outcome"], self.offload()[0]["plan"]), ("not_enough", []))

    def test_no_emptying_when_even_idle_is_over_the_cap(self):
        self.session("a", 0, 10_000, 0, calls=0)
        self.monitor([245, 200, 200], caps=(80, 300, 300), profile=FULL).check(1000)    # idle is 87 W
        self.assertEqual(self.offload()[0]["outcome"], "not_enough")

    # ---- placement ----

    def test_a_new_session_goes_where_there_is_most_headroom(self):
        self.session("a", 0, 10_000, 0, calls=0)
        self.session("b", 1, 10_000, 0, calls=0)
        self.session("c", 2, 10_000, 0, calls=0)
        m = self.monitor([280, 250, 260], caps=(300, 300, 300))
        self.assertEqual(m.place("new", 6000, now=1000), 1)
        event = [r for r in self.events.records if r["event"] == "power_place"][0]
        # its first prefill, 6000 uncached tokens over 60 s: 100 tokens/s x 0.0075 J = 0.75 W
        self.assertEqual([o["headroom_w"] for o in event["options"]], [19.2, 49.2, 39.2])
        self.assertEqual((event["session"], event["instance"], event["context_tokens"]), ("new", 1, 6000))

    def test_sessions_placed_but_not_yet_measured_count(self):
        profile = {"prefill": [{"prompt_tokens": 1000, "joules_per_token": 0.01}]}   # 60,000 tokens: 10 W
        self.session("a", 0, 10_000, 0, calls=0)
        self.session("b", 1, 10_000, 0, calls=0)
        m = self.monitor([250, 255, 400], caps=(300, 300, 300), profile=profile)
        self.assertEqual(m.place("s1", 60_000, now=1000), 0)        # headroom 40 vs 35 W
        self.router.pinned["s1"] = 0
        self.assertEqual(m.place("s2", 60_000, now=1001), 1)        # 0: 250 + 10 (s1's prefill) + 10: 30 < 35 W
        self.router.prefill_done("s1", 60_000, now=1002)           # s1's first call is done: in the measured
        self.assertEqual(m.place("s3", 60_000, now=1003), 0)        # power from now on, no longer added

    def test_an_instance_with_nothing_running_counts_at_least_the_decode_floor(self):
        self.session("a", 0, 10_000, 0, calls=0)
        m = self.monitor([250, 88, 300], caps=(300, 280, 200), profile=FULL)   # 1 idle at 88 W: 240 W once it runs
        self.assertEqual(m.place("new", 100, now=1000), 0)          # headroom about 50 W vs 40 W (not 192 W)

    def test_room_comes_before_headroom(self):
        sized = {**PROFILE, "c_max": 100_000}
        columns = {1: {"kv_cache_usage_pct": 85}, 2: {"requests_waiting": 2}}   # 5k tokens of room; none
        m = self.monitor([290, 200, 200], caps=(300, 300, 300), columns=columns, profile=sized)
        self.assertEqual(m.place("big", 10_000, now=1000), 0)
        self.assertEqual(m.place("small", 1_000, now=1000), 1)
        columns = {i: {"kv_cache_usage_pct": 95} for i in range(3)}            # no room anywhere: most headroom
        m = self.monitor([290, 200, 210], caps=(300, 300, 300), columns=columns, profile=sized)
        self.assertEqual(m.place("x", 10_000, now=1000), 1)

    def test_round_robin_before_ready_or_without_readings(self):
        m = self.monitor([290, 200, 200], ready=lambda: False)
        self.assertIsNone(m.place("x", 1000, now=1000))
        m = self.monitor([290, 200, 200])
        self.assertIsNone(m.place("x", 1000, now=5000))             # (no samples in the window)

    def test_the_router_places_new_sessions_with_the_monitor(self):
        r = Router(2, "power_cap")
        r.placer = lambda session, context: {"a": 1, "b": None}[session]
        self.assertEqual([r.start_session(s, 1000, 1000) for s in "ab"], [1, 1])   # b: round robin (2nd session)
        self.assertEqual((r.pinned, r.assigned), ({"a": 1, "b": 1}, [set(), {"a", "b"}]))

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
