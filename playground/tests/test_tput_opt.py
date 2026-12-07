"""Unit tests of the routing policies' decision rules: tput_opt's estimate and rule, least_context, and
least_loaded's tie-break (no servers, no GPU).

    python3 tests/test_tput_opt.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from replay import TIE, Router, decode_throughput, waiting_context  # noqa: E402  (needs the path above)

# step time 40 ms at an empty batch, 60 ms with a full KV cache of 100,000 tokens
PROFILE = {"c_max": 100_000, "t_min_s": 0.040, "t_max_s": 0.060}
FLAT = {"c_max": 100_000, "t_min_s": 0.050, "t_max_s": 0.050}   # context does not matter


def router(*active, profiles=None):
    """A tput_opt router whose instances have sessions in a turn with these contexts (oldest first)."""
    r = Router(len(active), "tput_opt", profiles=profiles or [PROFILE] * len(active))
    for i, contexts in enumerate(active):
        for k, c in enumerate(contexts):
            r.turn_started(f"r{i}-{k}", i, c)
    return r


class EstimateTests(unittest.TestCase):
    def test_idle_instance_makes_nothing(self):
        self.assertEqual(decode_throughput(PROFILE, []), 0.0)

    def test_one_sequence(self):
        self.assertAlmostEqual(decode_throughput(PROFILE, [50_000]), 1 / 0.050)   # 40 + 20 * 0.5 ms

    def test_more_sequences_make_more_tokens_but_each_step_is_longer(self):
        self.assertAlmostEqual(decode_throughput(PROFILE, [10_000, 20_000, 30_000]), 3 / 0.052)

    def test_sequences_that_do_not_fit_wait_first_come_first_served(self):
        # 60k + 30k fit; the third (20k) would exceed 100k and waits, even though a later small one would fit
        self.assertAlmostEqual(decode_throughput(PROFILE, [60_000, 30_000, 20_000, 5_000]), 2 / 0.058)

    def test_waiting_context_is_what_does_not_fit(self):
        self.assertEqual(waiting_context(PROFILE, [60_000, 30_000, 20_000, 5_000]), 25_000)   # FCFS: 5k waits too
        self.assertEqual(waiting_context(PROFILE, [60_000, 30_000]), 0)

    def test_a_single_sequence_larger_than_the_cache_makes_nothing(self):
        self.assertEqual(decode_throughput(PROFILE, [150_000]), 0.0)


class DecisionTests(unittest.TestCase):
    def test_goes_where_the_total_is_highest(self):
        r = router([30_000, 30_000], [])
        self.assertEqual(r.best_throughput(home=0, context=30_000), 1)   # 2 + 1 sequences beats 3 + 0
        busy_alone, spread_out = (sum(p) for p in r.last_plans)
        self.assertGreater(spread_out, busy_alone)

    def test_a_full_instance_gains_nothing(self):
        r = router([90_000], [40_000, 40_000])
        self.assertEqual(r.best_throughput(home=0, context=20_000), 1)    # on 0 it would wait

    def test_ties_go_to_the_most_even_plan(self):
        r = router([10_000], [], profiles=[FLAT, FLAT])                    # 2/T + 0 vs 1/T + 1/T: same total
        self.assertEqual(r.best_throughput(home=0, context=10_000), 1)
        self.assertEqual(r.last_plans, [[2 / 0.05, 0.0], [1 / 0.05, 1 / 0.05]])

    def test_totals_within_one_percent_are_tied(self):
        slightly_slower = {**FLAT, "t_min_s": 0.05 * (1 + TIE / 2), "t_max_s": 0.05 * (1 + TIE / 2)}
        r = router([10_000], [], profiles=[FLAT, slightly_slower])        # the even plan is 0.5% lower in total
        self.assertEqual(r.best_throughput(home=0, context=10_000), 1)

    def test_a_total_more_than_one_percent_higher_wins_over_balance(self):
        much_slower = {**FLAT, "t_min_s": 0.05 * (1 + 3 * TIE), "t_max_s": 0.05 * (1 + 3 * TIE)}
        r = router([10_000], [], profiles=[FLAT, much_slower])            # the even plan is ~1.5% lower in total
        self.assertEqual(r.best_throughput(home=0, context=10_000), 0)

    def test_when_both_caches_are_full_the_smaller_backlog_wins(self):
        r = router([100_000, 50_000], [100_000, 10_000])                   # nothing gains: every plan ties
        self.assertEqual(r.best_throughput(home=None, context=20_000), 1)   # a new session: 30k waiting < 70k
        self.assertEqual(r.best_throughput(home=0, context=20_000), 1)      # backlog comes before staying put
        self.assertEqual(r.last_waiting, [70_000, 30_000])

    def test_new_sessions_spread_out_when_every_cache_is_full(self):
        r = router([100_000], [100_000])
        chosen = []
        for k in range(6):                                                   # the regression seen in a real run:
            i = r.start_session(k, peak_context=40_000, context=40_000)       # all new sessions went to instance 0
            r.call_started(i, f"new{k}", 40_000)
            chosen.append(i)
        self.assertEqual(chosen, [0, 1, 0, 1, 0, 1])

    def test_balance_comes_before_backlog(self):
        r = router([10_000], [], profiles=[FLAT, FLAT])
        self.assertEqual(r.best_throughput(home=0, context=10_000), 1)      # no backlog anywhere: as before

    def test_full_ties_stay_home(self):
        r = router([], [])
        self.assertEqual(r.best_throughput(home=1, context=10_000), 1)
        self.assertEqual(r.best_throughput(home=0, context=10_000), 0)
        self.assertEqual(r.best_throughput(home=None, context=10_000), 0)   # a new session: the lowest index

    def test_a_faster_instance_is_preferred(self):
        fast = {"c_max": 100_000, "t_min_s": 0.020, "t_max_s": 0.030}
        self.assertEqual(router([], [], profiles=[PROFILE, fast]).best_throughput(home=0, context=10_000), 1)

    def test_any_number_of_instances(self):
        r = router([10_000, 10_000], [10_000], [], [10_000])
        self.assertEqual(r.best_throughput(home=0, context=10_000), 2)    # the idle one
        self.assertEqual(len(r.last_plans), 4)
        self.assertTrue(all(len(plan) == 4 for plan in r.last_plans))

    def test_context_follows_the_calls_of_a_turn(self):
        r = router([], [])
        r.turn_started("s", 0, 90_000)                                     # the turn's first prompt
        r.call_started(0, "s", 90_000)
        r.call_progress(0, "s", 4_000)                                     # tokens stream in
        self.assertEqual(r.active[0], {"s": 94_000})
        self.assertAlmostEqual(decode_throughput(PROFILE, list(r.active[0].values())), 1 / (0.040 + 0.020 * 0.94))
        r.call_finished(0, "s")
        self.assertEqual(r.in_flight, [0, 0])                              # no call in progress...
        self.assertEqual(r.active[0], {"s": 94_000})                       # ...but still in its turn (tools)
        r.call_started(0, "s", 96_000)                                     # next call: prompt includes tool output
        self.assertEqual(r.active[0], {"s": 96_000})
        r.call_finished(0, "s")
        r.turn_ended("s", 0)
        self.assertEqual(r.active[0], {})

    def test_a_session_waiting_on_tools_still_counts(self):
        r = Router(2, "tput_opt", profiles=[PROFILE, PROFILE])
        r.turn_started("busy", 0, 50_000)                                  # in a turn, no call running right now
        self.assertEqual(r.in_flight, [0, 0])
        self.assertEqual(r.best_throughput(home=0, context=30_000), 1)    # so instance 1 is the idle one
        self.assertGreater(r.last_plans[1][0], 0)

    def test_order_of_sessions_is_by_turn_start(self):
        r = router([], [])
        r.turn_started("old", 0, 60_000)
        r.turn_started("new", 0, 50_000)
        r.call_started(0, "old", 61_000)                                   # a later call keeps its place
        self.assertEqual(list(r.active[0]), ["old", "new"])                # (oldest first: who waits if full)

    def test_a_session_ending_mid_turn_is_forgotten(self):
        r = router([], [])
        first = r.start_session(3, peak_context=10_000, context=10_000)
        r.turn_started(3, first, 10_000)
        r.end_session(3, first)                                            # cut by the time limit
        self.assertEqual(r.active, [{}, {}])

    def test_least_loaded_still_counts_calls_not_sessions(self):
        r = Router(2, "least_loaded")
        r.turn_started("a", 0, 1_000)                                      # in a turn but waiting on tools
        r.turn_started("b", 1, 1_000)
        r.call_started(1, "b", 1_000)                                      # b's call is running
        self.assertEqual(r.in_flight, [0, 1])
        self.assertEqual(r.choose(home=1, context=1_000), 0)

    def test_sessions_are_tracked_per_instance(self):
        r = router([], [])
        first = r.start_session(7, peak_context=50_000, context=20_000)
        self.assertEqual(r.assigned[first], {7})
        r.turn_started("x", first, 20_000)
        moved = r.next_turn(7, first, 20_000)                              # the other instance is idle: move
        self.assertNotEqual(moved, first)
        self.assertEqual((r.assigned[first], r.assigned[moved]), (set(), {7}))
        r.end_session(7, moved)
        self.assertEqual(r.assigned, [set(), set()])


class LeastPolicyTests(unittest.TestCase):
    def test_least_loaded_stays_put_on_a_tie(self):
        r = Router(2, "least_loaded")
        r.call_started(0, "a", 1_000)
        r.call_started(1, "b", 1_000)
        self.assertEqual(r.choose(home=1, context=1_000), 1)               # 1 call each: stay (was: instance 0)
        self.assertEqual(r.choose(home=0, context=1_000), 0)
        r.call_finished(0, "a")
        self.assertEqual(r.choose(home=1, context=1_000), 0)               # strictly fewer: move

    def test_least_context_goes_by_size_not_count(self):
        r = Router(2, "least_context")
        r.turn_started("big", 0, 150_000)                                 # one big session...
        for k in range(3):
            r.turn_started(f"small{k}", 1, 10_000)                         # ...against three small ones
        self.assertEqual(r.active_context, [150_000, 30_000])
        self.assertEqual(r.choose(home=0, context=5_000), 1)
        least_loaded = Router(2, "least_loaded")
        least_loaded.turn_started("big", 0, 150_000)
        for k in range(3):
            least_loaded.turn_started(f"small{k}", 1, 10_000)
        self.assertEqual(least_loaded.start_session("new", 5_000, 5_000), 0)   # by count, it picks the big one

    def test_least_loaded_places_by_live_sessions(self):
        r = Router(2, "least_loaded", live_window=600)
        r.turn_started("a", 0, 1_000)                                      # in a turn on 0
        r.last_seen["b"] = (1000, 1)                                       # last turn ended on 1, 100 s ago
        r.last_seen["c"] = (1000, 1)
        r.last_seen["old"] = (300, 0)                                      # 800 s ago: presumed gone
        self.assertEqual(r.live_sessions(now=1100), [1, 2])
        self.assertEqual(r.live_sessions(now=1700), [1, 0])                # b and c presumed gone too
        r.last_seen["a"] = (100, 1)                                        # (in a turn: counted where it runs)
        self.assertEqual(r.live_sessions(now=1100), [1, 2])

    def test_least_loaded_never_learns_that_a_session_ended(self):
        r = Router(2, "least_loaded", live_window=600)
        first = r.start_session("a", 1_000, 1_000)
        self.assertEqual(first, 0)
        self.assertEqual(r.live_sessions(), [1, 0])                        # placed: live before its turn starts
        self.assertEqual(r.start_session("b", 1_000, 1_000), 1)
        r.turn_started("a", 0, 1_000)
        r.turn_ended("a", 0)
        r.end_session("a", 0)                                              # its trace is over: the router can't tell
        self.assertEqual(r.live_sessions(), [1, 1])
        self.assertEqual(r.start_session("c", 1_000, 1_000), 0)            # tie: the lowest index
        self.assertEqual(Router(2, "threshold").start_session("x", 1, 1), 0)   # threshold places the same way

    def test_least_context_ties(self):
        r = Router(2, "least_context")
        self.assertEqual(r.choose(home=1, context=1_000), 1)               # equal: stay put
        self.assertEqual(r.start_session("new", 1_000, 1_000), 0)           # a new session: the lowest index

    def test_active_means_routed_and_not_finished(self):
        r = Router(2, "least_context")
        r.turn_started("queued", 0, 40_000)                                # routed, its call not sent/started yet
        self.assertEqual(r.active_context, [40_000, 0])                    # (queued in vLLM, or waiting for KV)
        r.call_started(0, "queued", 40_000)
        r.call_progress(0, "queued", 500)                                  # decoding: its context grows
        self.assertEqual(r.active_context, [40_500, 0])
        r.call_finished(0, "queued")                                       # waiting on a tool: still active
        self.assertEqual(r.active_context, [40_500, 0])
        r.turn_ended("queued", 0)                                          # between turns: not active
        self.assertEqual(r.active_context, [0, 0])

    def test_least_context_follows_sessions_moving(self):
        r = Router(2, "least_context")
        first = r.start_session(1, 50_000, 50_000)
        r.turn_started(1, first, 50_000)
        r.turn_ended(1, first)
        r.turn_started("other", first, 20_000)                             # the session's home is busier now
        moved = r.next_turn(1, first, 60_000)
        self.assertEqual((first, moved), (0, 1))
        self.assertEqual(r.assigned, [set(), {1}])


class RouteEveryCallTests(unittest.TestCase):
    def test_the_session_does_not_count_against_its_own_instance(self):
        r = Router(2, "least_context")
        r.turn_started("s", 0, 100_000)                                    # s is mid-turn on instance 0
        r.turn_started("other", 1, 50_000)
        self.assertEqual(r.next_call("s", 0, 100_000), 0)                  # without s, 0 is the lighter one
        self.assertEqual(r.active, [{"s": 100_000}, {"other": 50_000}])

    def test_a_call_moves_to_the_lighter_instance_with_the_session(self):
        r = Router(2, "least_context")
        r.assigned = [{"s"}, set()]
        for k, c in [("a", 60_000), ("s", 30_000), ("b", 40_000)]:
            r.turn_started(k, 0, c)
        self.assertEqual(r.next_call("s", 0, 30_000), 1)
        self.assertEqual(r.active, [{"a": 60_000, "b": 40_000}, {"s": 30_000}])
        self.assertEqual(r.assigned, [set(), {"s"}])

    def test_staying_keeps_the_session_s_place_in_line(self):
        r = Router(2, "tput_opt", profiles=[PROFILE, PROFILE])
        for k in ["first", "s", "last"]:
            r.turn_started(k, 0, 10_000)
        r.turn_started("x", 1, 200_000)
        self.assertEqual(r.next_call("s", 0, 10_000), 0)
        self.assertEqual(list(r.active[0]), ["first", "s", "last"])     # (oldest first: who waits if full)

    def test_sticky_and_placement_only_never_move_a_call(self):
        for r in [Router(2, "sticky"), Router(2, "least_context", placement_only=True)]:
            r.turn_started("s", 0, 400_000)
            self.assertEqual(r.next_call("s", 0, 400_000), 0)


class PlacementOnlyTests(unittest.TestCase):
    def test_later_turns_stay_where_the_session_was_placed(self):
        for policy, profiles in [("least_loaded", None), ("least_context", None), ("threshold", None),
                                 ("tput_opt", [PROFILE, PROFILE])]:
            r = Router(2, policy, move_threshold=1, profiles=profiles, placement_only=True)
            first = r.start_session("s", 10_000, 10_000)
            for k in range(5):                                             # pile everything onto its instance
                r.turn_started(f"busy{k}", first, 80_000)
                r.call_started(first, f"busy{k}", 80_000)
            self.assertEqual(r.next_turn("s", first, 10_000), first, policy)
            moving = Router(2, policy, move_threshold=1, profiles=profiles)   # (without it, the same state moves)
            moving.active, moving.calls = r.active, r.calls
            self.assertNotEqual(moving.choose(first, 10_000), first, policy)

    def test_new_sessions_are_still_placed_by_the_policy(self):
        r = Router(2, "least_context", placement_only=True)
        r.turn_started("big", 0, 150_000)
        self.assertEqual(r.start_session("new", 5_000, 5_000), 1)


if __name__ == "__main__":
    unittest.main()
