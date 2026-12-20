from replay.ingest.validate import CHECKS, check_session

from .helpers import assistant, text, tool_results, tool_use, usage, user_text, write


def _checks(problems):
    return [p.check for p in problems]


def test_valid_session(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2)),
    ])
    problems, valid = check_session(path)
    assert problems == []
    assert len(valid.main_lines) == 2
    assert not valid.needs_estimates


def test_reports_every_problem_in_a_stage(tmp_path):
    first = user_text(0, "x", uuid="u1")
    path = write(tmp_path / "t.jsonl", [
        first,
        {"type": "brand-new-line"},
        dict(first),                                        # repeats the first line's uuid
        assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2)),
    ])
    problems, valid = check_session(path)
    assert valid is None
    assert _checks(problems) == ["known_types", "unique_lines"]


def test_a_later_stage_waits_for_the_earlier_ones(tmp_path):
    # Missing usage (stage 2) and a human prompt before the previous call ended
    # (stage 3): only the first is reported, since timing needs complete usage.
    no_usage = assistant(5, "m1", [text("a")], usage(10, 0, 0, 2))
    del no_usage["message"]["usage"]
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        no_usage,
        user_text(3, "next"),
        assistant(6, "m2", [text("c")], usage(0, 10, 30, 2)),
    ])
    problems, _ = check_session(path)
    assert _checks(problems) == ["usage_complete"]


def test_stage_three_finds_negative_gaps(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("a")], usage(10, 0, 0, 2)),
        assistant(5, "m1", [tool_use("t1")], usage(10, 0, 0, 5)),
        user_text(3, "next"),
        tool_results(3, ("t1", "r")),
        assistant(6, "m2", [text("b")], usage(0, 10, 30, 2)),
    ])
    problems, _ = check_session(path)
    assert _checks(problems) == ["timestamps_ordered"]


def test_every_check_is_listed():
    assert len(CHECKS) == len(set(CHECKS))
