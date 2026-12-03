"""Unit tests of the tput_opt policy's estimate and decision rule (no servers, no GPU).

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
    """A tput_opt router whose instances have calls in progress with these contexts (oldest first)."""
    r = Router(len(active), "tput_opt", profiles=profiles or [PROFILE] * len(active))
    for i, contexts in enumerate(active):
        for k, c in enumerate(contexts):
            r.call_started(i, f"r{i}-{k}", c)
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

    def test_context_grows_as_tokens_stream(self):
        r = router([95_000], [])
        r.call_progress(0, "r0-0", 4_000)                                  # 99,000: still fits
        self.assertEqual(r.active[0], {"r0-0": 99_000})
        self.assertAlmostEqual(decode_throughput(PROFILE, list(r.active[0].values())), 1 / (0.040 + 0.020 * 0.99))
        r.call_finished(0, "r0-0")
        self.assertEqual(r.in_flight, [0, 0])

    def test_sessions_are_tracked_per_instance(self):
        r = router([], [])
        first = r.start_session(7, peak_context=50_000, context=20_000)
        self.assertEqual(r.assigned[first], {7})
        r.call_started(first, "x", 20_000)
        moved = r.next_turn(7, first, 20_000)                              # the other instance is idle: move
        self.assertNotEqual(moved, first)
        self.assertEqual((r.assigned[first], r.assigned[moved]), (set(), {7}))
        r.end_session(7, moved)
        self.assertEqual(r.assigned, [set(), set()])


if __name__ == "__main__":
    unittest.main()
