"""Tests for scripts/filter_swechat.py against a small fake SWE-chat snapshot."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "filter_swechat.py"
sys.path.insert(0, str(SCRIPT.parent))  # so spawned workers can import the module
spec = importlib.util.spec_from_file_location("filter_swechat", SCRIPT)
fs = importlib.util.module_from_spec(spec)
sys.modules["filter_swechat"] = fs
spec.loader.exec_module(fs)

USAGE = {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5, "output_tokens": 20}


def ts(i):
    return f"2026-03-01T12:00:{i:02d}.000Z"


def assistant(i, msg_id, blocks, usage=USAGE, model="claude-x"):
    return {"type": "assistant", "timestamp": ts(i), "requestId": f"req_{msg_id}",
            "message": {"id": msg_id, "model": model, "role": "assistant", "content": blocks, "usage": usage}}


def user(i, blocks):
    return {"type": "user", "timestamp": ts(i), "message": {"role": "user", "content": blocks}}


def tool_use(tid, name="Bash", inp=None):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp or {}}


def tool_result(tid):
    return {"type": "tool_result", "tool_use_id": tid, "content": "ok"}


def simple_transcript(prefix="m"):
    """user -> assistant(tool_use, streamed as 2 lines) -> tool_result -> assistant."""
    return [
        user(0, [{"type": "text", "text": "hi"}]),
        assistant(1, f"{prefix}1", [{"type": "text", "text": "running"}], usage={**USAGE, "output_tokens": 3}),
        assistant(2, f"{prefix}1", [tool_use(f"{prefix}_t1")]),
        user(3, [tool_result(f"{prefix}_t1")]),
        assistant(4, f"{prefix}2", [{"type": "text", "text": "done"}]),
    ]


def with_spawn(tid, isolation=None):
    inp = {"subagent_type": "Explore", "prompt": "look"}
    if isolation:
        inp["isolation"] = isolation
    return [
        user(0, [{"type": "text", "text": "hi"}]),
        assistant(1, "s1", [tool_use(tid, "Agent", inp)]),
        user(9, [tool_result(tid)]),
        assistant(10, "s2", [{"type": "text", "text": "done"}]),
    ]


def write_jsonl(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "swe-chat"
    sessions, tasks = [], []

    def add(sid, lines, agent="Claude Code", repo="r1", cp="cp1"):
        if lines is not None:
            write_jsonl(root / "transcripts" / f"{sid}.jsonl", lines)
        sessions.append({"session_id": sid, "agent": agent, "repo_id": repo, "canonical_checkpoint_pk": cp,
                         "transcript_path": f"transcripts/{sid}.jsonl", "model": "claude-x"})

    def add_task(sid, tid, lines, in_flight=False):
        rel = f"transcripts_subagent/a_{tid}__{tid}.jsonl" if lines is not None else ""
        if lines is not None:
            write_jsonl(root / rel, lines)
        tasks.append({"session_id": sid, "tool_use_id": tid, "transcript_path": rel, "in_flight": in_flight})

    add("ok_plain", simple_transcript())
    add("ok_sub_shared", with_spawn("sp1"));  add_task("ok_sub_shared", "sp1", simple_transcript("x"))
    add("ok_sub_worktree", with_spawn("sp2", "worktree")); add_task("ok_sub_worktree", "sp2", simple_transcript("y"))
    add("bad_codex", simple_transcript(), agent="Codex")
    add("bad_missing_file", None)
    usage_gap = simple_transcript(); usage_gap[-1]["message"]["usage"] = {"input_tokens": 1}
    add("bad_usage", usage_gap)
    no_ts = simple_transcript(); del no_ts[0]["timestamp"]
    add("bad_timestamp", no_ts)
    add("bad_unmatched_tool", simple_transcript()[:3] + [assistant(5, "m9", [{"type": "text", "text": "x"}])])
    add("bad_one_request", [user(0, [{"type": "text", "text": "hi"}]), assistant(1, "only", [])])
    add("bad_spawn_unlinked", with_spawn("sp3"))                         # no subagent_tasks row -> unknown isolation
    add("bad_sub_no_transcript", with_spawn("sp4")); add_task("bad_sub_no_transcript", "sp4", None)
    add("bad_sub_in_flight", with_spawn("sp5")); add_task("bad_sub_in_flight", "sp5", simple_transcript("z"), True)
    add("bad_orphan_task", simple_transcript()); add_task("bad_orphan_task", "sp6", simple_transcript("w"))
    bad_sub = simple_transcript("v"); bad_sub[-1]["message"]["usage"] = {}
    add("bad_sub_invalid", with_spawn("sp7")); add_task("bad_sub_invalid", "sp7", bad_sub)
    add("bad_no_repo", simple_transcript(), repo="r_missing")
    add("bad_no_commit", simple_transcript(), cp="cp_nocommit")
    # A streamed duplicate line and a synthetic error message must not break counting.
    synth = simple_transcript() + [assistant(6, "err", [], usage={}, model="<synthetic>")]
    add("ok_with_synthetic", synth)

    # Undecodable lines: usable by default (at most one bad line), dropped by --reject-bad-lines.
    add("ok_bad_tail", simple_transcript())
    with open(root / "transcripts" / "ok_bad_tail.jsonl", "a") as f:
        f.write('{"type": "assistant", "timest')

    add("ok_bad_mid", simple_transcript())
    path = root / "transcripts" / "ok_bad_mid.jsonl"
    lines = path.read_text().splitlines()
    lines.insert(2, "not json")
    path.write_text("\n".join(lines) + "\n")

    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sessions).to_parquet(root / "sessions.parquet")
    pd.DataFrame([{"session_id": s["session_id"], "transcript_path": s["transcript_path"]} for s in sessions]
                 ).to_parquet(root / "session_logs.parquet")
    pd.DataFrame([{"repo_id": "r1", "url": "https://github.com/o/r1"}]).to_parquet(root / "repositories.parquet")
    pd.DataFrame([{"checkpoint_pk": "cp1", "commit_sha": "abc123"}, {"checkpoint_pk": "cp_nocommit", "commit_sha": None}]
                 ).to_parquet(root / "commits.parquet")
    pd.DataFrame(tasks).to_parquet(root / "subagent_tasks.parquet")
    return root


def run(snapshot, tmp_path, *extra):
    out = tmp_path / "out"
    assert fs.main([str(snapshot), "--out", str(out), "--workers", "1", *extra]) == 0
    df = pd.read_csv(out / "per_session.csv")
    summary = json.loads((out / "summary.json").read_text())
    usable = set((out / "usable_sessions.txt").read_text().split())
    return df, summary, usable


def test_usable_set(snapshot, tmp_path):
    df, summary, usable = run(snapshot, tmp_path)
    assert usable == {"ok_plain", "ok_sub_shared", "ok_sub_worktree", "ok_with_synthetic", "ok_bad_tail",
                      "ok_bad_mid"}
    assert summary["usable_sessions"] == 6
    assert summary["total_sessions"] == 19
    assert summary["claude_code_sessions"] == 18


def test_each_bad_session_fails_the_right_check(snapshot, tmp_path):
    df, _, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    expect = {
        "bad_codex": "claude_code", "bad_missing_file": "transcript_present", "bad_usage": "usage_complete",
        "bad_timestamp": "timestamps_complete", "bad_unmatched_tool": "tools_paired",
        "bad_one_request": "min_requests", "bad_spawn_unlinked": "subagents_linked",
        "bad_sub_no_transcript": "subagents_linked", "bad_sub_in_flight": "subagents_linked",
        "bad_orphan_task": "subagents_linked", "bad_sub_invalid": "subagents_valid",
        "bad_no_repo": "repo_known", "bad_no_commit": "commit_known",
    }
    for sid, check in expect.items():
        assert row.loc[sid, check] in (False, 0), (sid, check)


def test_streamed_lines_counted_once_and_synthetic_ignored(snapshot, tmp_path):
    df, _, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["ok_plain", "n_requests"] == 2
    assert row.loc["ok_with_synthetic", "n_requests"] == 2
    assert row.loc["ok_with_synthetic", "synthetic_calls"] == 1


def test_isolation_and_usable_stats(snapshot, tmp_path):
    df, summary, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["ok_sub_worktree", "n_worktree_subagents"] == 1
    assert row.loc["ok_sub_shared", "n_worktree_subagents"] == 0
    stats = summary["usable_stats"]
    assert stats["with_subagents"] == 2 and stats["with_worktree_subagents"] == 1


def test_funnel_is_monotone_and_ends_at_usable(snapshot, tmp_path):
    _, summary, _ = run(snapshot, tmp_path)
    remaining = [f["remaining"] for f in summary["funnel"]]
    assert remaining == sorted(remaining, reverse=True)
    assert remaining[-1] == summary["usable_sessions"]


def test_relaxing_unmatched_tools(snapshot, tmp_path):
    _, _, usable = run(snapshot, tmp_path, "--max-unmatched-tools", "1")
    assert "bad_unmatched_tool" in usable


def test_limit_and_parallel(snapshot, tmp_path):
    out = tmp_path / "out2"
    assert fs.main([str(snapshot), "--out", str(out), "--workers", "2", "--limit", "3"]) == 0
    assert json.loads((out / "summary.json").read_text())["total_sessions"] == 3


def test_bad_lines_reported_and_rejected_with_flag(snapshot, tmp_path):
    df, summary, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["ok_bad_tail", "bad_lines"] == 1
    assert row.loc["ok_bad_tail", "bad_lines_tail_only"] in (True, 1)
    assert row.loc["ok_bad_mid", "bad_lines_tail_only"] in (False, 0)
    assert summary["bad_lines"] == {
        "usable_by_default": 6,
        "with_bad_lines": 2,
        "bad_final_line_only": 1,
        "bad_line_mid_file": 1,
        "usable_if_reject_bad_lines": 4,
    }

    _, strict_summary, strict_usable = run(snapshot, tmp_path, "--reject-bad-lines")
    assert strict_usable == usable - {"ok_bad_tail", "ok_bad_mid"}
    assert strict_summary["usable_sessions"] == 4
    assert [f["check"] for f in strict_summary["funnel"]][2:4] == ["parses", "no_bad_lines"]


def test_bad_line_in_subagent_transcript_counts(snapshot, tmp_path):
    sub = snapshot / "transcripts_subagent" / "a_sp1__sp1.jsonl"
    with open(sub, "a") as f:
        f.write("{truncated")

    df, _, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["ok_sub_shared", "bad_lines"] == 1
    assert row.loc["ok_sub_shared", "no_bad_lines"] in (False, 0)
