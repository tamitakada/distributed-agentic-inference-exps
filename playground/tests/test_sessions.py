"""Unit tests of session lists: replay.py --sessions (read_session_list, sessions_from_list) and
replay/sample_sessions.py (no servers, no GPU).

    python3 tests/test_sessions.py -v
"""
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from replay import read_session_list, sessions_from_list  # noqa: E402  (needs the path above)
from sample_sessions import main as sample_main, sample  # noqa: E402


def trace(session_id, contexts, think=10.0, tool=5.0):
    """A trace session whose turn k reaches contexts[k] tokens (one call per turn)."""
    return {"session_id": session_id, "turns": [
        {"think_time": 0 if k == 0 else think, "max_context": c,
         "calls": [{"prompt_tokens": c - 10, "cache_read": 0, "output_tokens": 10, "tool_idle": tool}]}
        for k, c in enumerate(contexts)]}


TRACES = [trace("a", [100, 200, 300]), trace("b", [1000, 5000]), trace("c", [50]), trace("d", [9000, 100, 200])]


def write(text):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
    return f.name


class ReadTests(unittest.TestCase):
    def test_ids_and_start_turns_in_order(self):
        path = write("# made by hand\n\nb 1\na\n  c   0  \n")
        self.assertEqual(read_session_list(path), [("b", 1), ("a", 0), ("c", 0)])

    def test_malformed_lines_and_empty_lists_are_refused(self):
        for text in ["a x\n", "a 1 2\n", "a -1\n", "# nothing\n"]:
            with self.assertRaises(SystemExit, msg=text):
                read_session_list(write(text))


class FromListTests(unittest.TestCase):
    def test_the_listed_sessions_in_order_with_their_start_turns(self):
        order, first = sessions_from_list([("d", 2), ("a", 0), ("b", 1)], TRACES, TRACES, max_model_len=10_000)
        self.assertEqual(([t["session_id"] for t in order], first), (["d", "a", "b"], [2, 0, 1]))

    def test_every_problem_is_named(self):
        kept = [t for t in TRACES if t["session_id"] != "b"]                  # (as if left out by --max-context)
        with self.assertRaises(SystemExit) as refused:
            sessions_from_list([("a", 0), ("a", 1), ("zzz", 0), ("b", 0), ("c", 3), ("d", 0)], TRACES, kept,
                               max_model_len=8000)
        message = str(refused.exception)
        for problem in ["a: listed more than once", "zzz: not in the trace", "b: left out by --max-context",
                        "c: start turn 3, but it has 1 turns", "d: its start turn 0 needs 9000 tokens"]:
            self.assertIn(problem, message)
        self.assertIn("5 of the 6 listed sessions", message)

    def test_token_scale_applies_before_the_length_check(self):
        order, _ = sessions_from_list([("d", 0)], TRACES, TRACES, max_model_len=8000, token_scale=0.5)
        self.assertLessEqual(order[0]["turns"][0]["max_context"], 8000)


class SampleTests(unittest.TestCase):
    def many(self, n=200, seed=1):
        rng = random.Random(seed)
        return [trace(f"s{i}", sorted(rng.randint(100, 50_000) for _ in range(rng.randint(1, 6)))) for i in range(n)]

    def test_n_different_sessions_that_fit(self):
        traces = self.many()
        listed = sample(traces, 40, seed=3, max_context=30_000)
        self.assertEqual(len({i for i, _ in listed}), 40)
        by_id = {t["session_id"]: t for t in traces}
        self.assertTrue(all(max(t["max_context"] for t in by_id[i]["turns"]) <= 30_000 for i, _ in listed))
        self.assertEqual(listed, sample(traces, 40, seed=3, max_context=30_000))      # the same for the same seed
        self.assertNotEqual(listed, sample(traces, 40, seed=4, max_context=30_000))

    def test_only_the_first_k_start_warm_at_a_turn_that_fits(self):
        traces = self.many()
        listed = sample(traces, 30, seed=2, max_model_len=20_000, warm=10)
        by_id = {t["session_id"]: t for t in traces}
        self.assertTrue(all(t == 0 for _, t in listed[10:]))
        self.assertTrue(any(t > 0 for _, t in listed[:10]))
        self.assertTrue(all(by_id[i]["turns"][t]["max_context"] <= 20_000 for i, t in listed))
        # and replay.py takes the list as it is
        sessions_from_list(listed, traces, traces, max_model_len=20_000)

    def test_too_many_is_refused(self):
        with self.assertRaises(SystemExit):
            sample(self.many(10), 5, max_context=200)          # (sessions reach far beyond 200 tokens)

    def test_the_written_file_runs_as_given(self):
        traces = self.many()
        path = write("".join(json.dumps(t) + "\n" for t in traces))
        out = path + ".list"
        sample_main(["--trace", path, "-n", "25", "--out", out, "--max-context", "40000", "--token-scale", "0.5",
                     "--max-model-len", "16000", "--warm", "5", "--seed", "9"])
        listed = read_session_list(out)
        self.assertEqual(len(listed), 25)
        kept = [t for t in traces if max(x["max_context"] for x in t["turns"]) * 0.5 <= 40_000]   # replay's filter
        order, first = sessions_from_list(listed, traces, kept, max_model_len=16_000, token_scale=0.5)
        self.assertEqual(len(order), 25)
        with open(out) as f:
            self.assertTrue(f.readline().startswith("# sample_sessions.py"))


if __name__ == "__main__":
    unittest.main()
