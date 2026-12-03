"""Unit tests of the session start schedule (replay.py --slots; no servers, no GPU).

    python3 tests/test_slots.py -v
"""
import heapq
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from replay import idle_time, start_times  # noqa: E402  (needs the path above)


def session(*turns):
    """A trace session; each turn: (think_time, max_context, [tool_idle of each call])."""
    return {"session_id": "s", "turns": [{"think_time": think, "max_context": ctx,
                                          "calls": [{"tool_idle": idle} for idle in idles]}
                                         for think, ctx, idles in turns]}


def sessions(n, seed=0):
    rng = random.Random(seed)
    return [session(*[(0 if t == 0 else rng.uniform(0, 50), 1000, [rng.uniform(0, 20) for _ in range(3)])
                      for t in range(rng.randint(1, 4))]) for _ in range(n)]


class IdleTimeTests(unittest.TestCase):
    def test_think_and_tool_times_add_up(self):
        self.assertEqual(idle_time(session((0, 10, [1, 2]), (30, 10, [4])), max_model_len=100), 37)

    def test_stops_at_the_clipped_turn_after_its_think_time(self):
        # the replay waits the think time, then sees the turn does not fit and ends the session
        s = session((0, 10, [1, 2]), (30, 500, [4]), (5, 10, [6]))
        self.assertEqual(idle_time(s, max_model_len=100), 33)


class StartTimeTests(unittest.TestCase):
    def test_without_slots_it_is_the_poisson_process_as_before(self):
        order = sessions(50)
        rng = random.Random(7)
        expected, t = [], 0.0
        for i in range(50):               # what replay.py did before --slots existed
            expected.append((t, None))
            if i < 49:
                t += rng.expovariate(1 / 10)
        self.assertEqual(start_times(order, 10, random.Random(7)), expected)

    def test_the_first_slots_sessions_start_as_poisson(self):
        order = sessions(50)
        without = start_times(order, 10, random.Random(7))
        with_slots = start_times(order, 10, random.Random(7), slots=8)
        self.assertEqual([t for t, _ in with_slots[:8]], [t for t, _ in without[:8]])
        self.assertEqual([slot for _, slot in with_slots[:8]], list(range(8)))

    def test_each_later_session_takes_the_slot_that_frees_up_first(self):
        order = sessions(200)
        schedule = start_times(order, 10, random.Random(7), slots=8)
        ramp_end = schedule[7][0]
        ends = {}                                              # slot -> when its latest session frees it
        for i, ((start, slot), trace) in enumerate(zip(schedule, order)):
            if i >= 8:
                self.assertEqual(start, max(ends[slot], ramp_end), f"session {i}")
                self.assertEqual(ends[slot], min(ends.values()), f"session {i} took the first slot to free up")
            ends[slot] = start + idle_time(trace, 10**9)

    def test_never_more_than_slots_sessions_if_calls_take_no_time(self):
        order = sessions(300)
        schedule = start_times(order, 5, random.Random(1), slots=10)
        live = []                                              # heap of end times of the live sessions
        for (start, _), trace in zip(schedule, order):
            while live and live[0] <= start:
                heapq.heappop(live)
            heapq.heappush(live, start + idle_time(trace, 10**9))
            self.assertLessEqual(len(live), 10)
        times = [t for t, _ in schedule]
        self.assertEqual(times, sorted(times))                 # in order: the replay starts them one after another

    def test_a_slot_freed_during_the_poisson_start_waits_for_its_end(self):
        quick = session((0, 10, [1]))                          # ends 1 s after it starts
        long = session((0, 10, [1000]))
        order = [quick, long, long, quick]
        rng = random.Random(3)
        schedule = start_times(order, 100, rng, slots=3)
        self.assertEqual(schedule[3], (schedule[2][0], 0))   # slot 0 was free long before; starts after session 2

    def test_clipping_is_taken_into_account(self):
        s = session((0, 10, [5]), (20, 500, [100]))           # clipped at turn 1 when max_model_len < 500
        order = [s, s]
        self.assertEqual(start_times(order, 1, random.Random(0), slots=1, max_model_len=100)[1], (25, 0))
        self.assertEqual(start_times(order, 1, random.Random(0), slots=1, max_model_len=1000)[1], (125, 0))


if __name__ == "__main__":
    unittest.main()
