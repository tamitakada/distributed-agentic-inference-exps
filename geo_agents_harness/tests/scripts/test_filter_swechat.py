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


def assistant(i, msg_id, blocks, usage=USAGE, model="claude-x", stop_reason="end_turn"):
    message = {"id": msg_id, "model": model, "role": "assistant", "content": blocks, "usage": usage}
    if stop_reason is not None:
        message["stop_reason"] = stop_reason

    return {"type": "assistant", "timestamp": ts(i), "requestId": f"req_{msg_id}", "message": message}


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


def inline(i, parent_tid, msg_id, usage=USAGE):
    """A progress line carrying one inline subagent assistant message."""
    return {"type": "progress", "timestamp": ts(i), "parentToolUseID": parent_tid,
            "data": {"type": "agent_progress", "agentId": f"agent-{parent_tid}",
                     "message": {"type": "assistant", "timestamp": ts(i),
                                 "message": {"id": msg_id, "content": [], "usage": usage}}}}


def spawn_result_line(i, tid, *, status="completed", final_usage=USAGE, is_error=False):
    """The parent's tool_result for a spawn, with Claude Code's toolUseResult."""
    block = {"type": "tool_result", "tool_use_id": tid, "content": "subagent output"}
    if is_error:
        block["is_error"] = True
        return {**user(i, [block]), "toolUseResult": "Sibling tool call errored"}

    tool_use_result = {"status": status, "agentId": f"agent-{tid}"}
    if final_usage is not None:
        tool_use_result["usage"] = final_usage

    return {**user(i, [block]), "toolUseResult": tool_use_result}


def spawn_session(spawns, results, inline_records=()):
    """Main transcript: one assistant message making ``spawns``, then inline records, then results.

    spawns: (tool_use_id, input) pairs. results: spawn_result_line(...) lines.
    """
    return [
        user(0, [{"type": "text", "text": "hi"}]),
        assistant(1, "s1", [tool_use(tid, "Agent", inp) for tid, inp in spawns]),
        *inline_records,
        *results,
        assistant(20, "s2", [{"type": "text", "text": "done"}]),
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

    # Inline subagents (agent_progress lines) and background subagents.
    explore = {"subagent_type": "Explore", "prompt": "look"}
    add("ok_inline", spawn_session(
        [("in1", explore)],
        [spawn_result_line(9, "in1")],
        [inline(3, "in1", "x1"), inline(4, "in1", "x1"), inline(5, "in1", "x2")],
    ))
    no_cache = {"input_tokens": 10, "output_tokens": 1}
    add("bad_inline_no_cache", spawn_session(
        [("in2", explore)],
        [spawn_result_line(9, "in2")],
        [inline(3, "in2", "y1", usage=no_cache)],
    ))
    add("bad_inline_no_final_usage", spawn_session(
        [("in3", explore)],
        [spawn_result_line(9, "in3", final_usage=None)],
        [inline(3, "in3", "z1")],
    ))
    add("bad_background_no_log", spawn_session(
        [("bg1", explore)],
        [spawn_result_line(2, "bg1", status="async_launched", final_usage=None)],
    ))
    add("ok_failed_launch", spawn_session(
        [("fl1", explore)],
        [spawn_result_line(2, "fl1", is_error=True)],
    ))
    add("ok_background_dedicated", spawn_session(
        [("bg2", {**explore, "run_in_background": True})],
        [spawn_result_line(2, "bg2", status="async_launched", final_usage=None)],
    ))
    add_task("ok_background_dedicated", "bg2", simple_transcript("b"))
    add("ok_mixed", spawn_session(
        [("mx1", explore), ("mx2", explore)],
        [spawn_result_line(9, "mx1"), spawn_result_line(9, "mx2")],
        [inline(3, "mx2", "q1")],
    ))
    add_task("ok_mixed", "mx1", simple_transcript("d"))

    # A tool result timestamped before its call's stream ended: the tool ran while the
    # model was still streaming (valid). A human prompt before the previous call ended,
    # or a subagent ending after its parent resumed, is out of order (invalid).
    add("ok_tool_overlap", [
        user(0, [{"type": "text", "text": "hi"}]),
        assistant(1, "o1", [{"type": "text", "text": "running"}]),
        assistant(5, "o1", [tool_use("o_t1")]),
        user(3, [tool_result("o_t1")]),
        assistant(6, "o2", [{"type": "text", "text": "done"}]),
    ])
    add("bad_human_before_end", [
        user(0, [{"type": "text", "text": "hi"}]),
        assistant(1, "h1", [{"type": "text", "text": "a"}]),
        assistant(4, "h1", [{"type": "text", "text": "b"}]),
        user(3, [{"type": "text", "text": "next"}]),
        assistant(5, "h2", [{"type": "text", "text": "done"}]),
    ])
    add("ok_results_out_of_order", spawn_session(
        [("po1", explore), ("po2", explore)],
        [spawn_result_line(9, "po1"), spawn_result_line(8, "po2")],
    ))
    add_task("ok_results_out_of_order", "po1", [
        user(2, [{"type": "text", "text": "look"}]),
        assistant(9, "pa1", [{"type": "text", "text": "found"}]),
    ])
    add_task("ok_results_out_of_order", "po2", [
        user(2, [{"type": "text", "text": "look"}]),
        assistant(7, "pb1", [{"type": "text", "text": "found"}]),
    ])
    # A bookkeeping line's timestamp that doesn't parse: ingest rejects it, so the filter does too.
    bad_ts = simple_transcript()
    bad_ts.insert(3, {"type": "progress", "timestamp": "not a time", "data": {"type": "hook_progress"}})
    add("bad_progress_timestamp", bad_ts)
    add("bad_join_before_end", spawn_session(
        [("jb1", explore)],
        [spawn_result_line(9, "jb1")],
    ))
    add_task("bad_join_before_end", "jb1", [
        user(2, [{"type": "text", "text": "look"}]),
        assistant(25, "jj1", [{"type": "text", "text": "found"}]),
    ])

    # A transcript that re-appends earlier history (same uuid twice) is invalid.
    repeated = simple_transcript()
    for i, line in enumerate(repeated):
        line["uuid"] = f"u{i}"

    add("bad_repeated_lines", repeated + [dict(repeated[1]), dict(repeated[2])])

    # Calls are identified by message.id only: a missing id, or an id that reappears after
    # another call started, is invalid (in the main transcript and in inline records).
    no_id = simple_transcript()
    del no_id[4]["message"]["id"]
    add("bad_missing_id", no_id)
    split = simple_transcript()
    add("bad_split_call", split + [assistant(5, "m1", [{"type": "text", "text": "again"}])])
    inline_no_id = inline(3, "ni1", "x1")
    del inline_no_id["data"]["message"]["message"]["id"]
    add("bad_inline_missing_id", spawn_session(
        [("ni1", explore)],
        [spawn_result_line(9, "ni1")],
        [inline_no_id],
    ))

    # A prompt that shrinks without a compaction is invalid; after a compaction it's fine.
    small = {**USAGE, "cache_read_input_tokens": 10}
    shrink = simple_transcript()
    shrink[-1]["message"]["usage"] = small
    add("bad_context_shrink", shrink)

    compacted = simple_transcript()
    compacted[-1]["message"]["usage"] = small
    compacted.insert(4, {"type": "system", "subtype": "compact_boundary", "timestamp": ts(3)})
    add("ok_shrink_after_compaction", compacted)

    add("bad_inline_shrink", spawn_session(
        [("in4", explore)],
        [spawn_result_line(9, "in4")],
        [inline(3, "in4", "w1"), inline(4, "in4", "w2", usage=small)],
    ))

    # A dedicated log whose parent also holds inline records: compared, never rejected.
    add("ok_sources_agree", spawn_session(
        [("ag1", explore)],
        [spawn_result_line(9, "ag1")],
        [inline(3, "ag1", "k1")],
    ))
    add_task("ok_sources_agree", "ag1", simple_transcript("k"))
    add("ok_sources_disagree", spawn_session(
        [("dg1", explore)],
        [spawn_result_line(9, "dg1")],
        [inline(3, "dg1", "j1", usage={**USAGE, "cache_read_input_tokens": 10})],
    ))
    add_task("ok_sources_disagree", "dg1", simple_transcript("j"))

    # A main-agent call without a stop_reason has a non-final output count: invalid.
    unfinished = simple_transcript()
    del unfinished[-1]["message"]["stop_reason"]
    add("bad_unfinished_output", unfinished)

    # Any undecodable line rejects the session, at the end of the file or mid-file.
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
    assert usable == {"ok_plain", "ok_sub_shared", "ok_sub_worktree", "ok_with_synthetic", "ok_inline",
                      "ok_failed_launch", "ok_background_dedicated", "ok_mixed", "ok_shrink_after_compaction",
                      "ok_sources_agree", "ok_sources_disagree", "ok_tool_overlap",
                      "ok_results_out_of_order"}
    assert summary["usable_sessions"] == 13
    assert summary["total_sessions"] == 41
    assert summary["claude_code_sessions"] == 40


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
    assert stats["with_subagents"] == 8 and stats["with_worktree_subagents"] == 1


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


def test_any_bad_line_rejects_the_session(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    for sid in ("ok_bad_tail", "ok_bad_mid"):
        assert sid not in usable
        assert row.loc[sid, "parses"] in (False, 0)
        assert row.loc[sid, "bad_lines"] == 1


def test_bad_line_in_subagent_transcript_counts(snapshot, tmp_path):
    sub = snapshot / "transcripts_subagent" / "a_sp1__sp1.jsonl"
    with open(sub, "a") as f:
        f.write("{truncated")

    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["ok_sub_shared", "bad_lines"] == 1
    assert row.loc["ok_sub_shared", "subagents_valid"] in (False, 0)
    assert "ok_sub_shared" not in usable


def test_subagent_sources_and_modes(snapshot, tmp_path):
    df, _, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    expect_mode = {
        "ok_plain": "single", "ok_failed_launch": "single", "ok_inline": "inline",
        "ok_sub_shared": "dedicated", "ok_background_dedicated": "dedicated", "ok_mixed": "mixed",
    }
    for sid, mode in expect_mode.items():
        assert row.loc[sid, "agent_mode"] == mode, sid

    assert row.loc["ok_inline", "subagent_requests"] == 3        # 2 inline calls + the final call
    assert row.loc["ok_failed_launch", "n_failed_launches"] == 1
    assert row.loc["ok_background_dedicated", "n_background_subagents"] == 1


def test_subagent_problems(snapshot, tmp_path):
    df, _, _ = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    expect = {
        "bad_inline_no_cache": ("subagents_valid", "inline_incomplete"),
        "bad_inline_no_final_usage": ("subagents_valid", "inline_incomplete"),
        "bad_background_no_log": ("subagents_linked", "missing_background"),
        "bad_spawn_unlinked": ("subagents_linked", "missing_foreground"),
        "bad_sub_in_flight": ("subagents_linked", "missing_in_flight"),
        "bad_orphan_task": ("subagents_linked", "orphan_task_rows"),
        "bad_sub_invalid": ("subagents_valid", "dedicated_invalid"),
    }
    for sid, (check, reason) in expect.items():
        assert row.loc[sid, check] in (False, 0), sid
        assert row.loc[sid, reason] >= 1, sid


def test_multi_agent_summary(snapshot, tmp_path):
    _, summary, _ = run(snapshot, tmp_path)
    multi = summary["multi_agent"]
    assert multi["usable_by_mode"] == {"single": 5, "inline": 1, "dedicated": 6, "mixed": 1}
    assert multi["rejected_only_for_subagents"] == 9
    assert multi["rejected_sessions_with"]["missing_background"] == 1
    assert multi["rejected_sessions_with"]["inline_incomplete"] == 2


def test_repeated_lines_reject_the_session(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert "bad_repeated_lines" not in usable
    assert row.loc["bad_repeated_lines", "unique_lines"] in (False, 0)
    assert row.loc["ok_plain", "unique_lines"] in (True, 1)


def test_calls_need_a_message_id_that_does_not_reappear(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    for sid in ("bad_missing_id", "bad_split_call", "bad_inline_missing_id"):
        assert sid not in usable
        assert row.loc[sid, "calls_identified"] in (False, 0)

    assert row.loc["ok_plain", "calls_identified"] in (True, 1)
    assert row.loc["ok_inline", "calls_identified"] in (True, 1)


def test_negative_gaps(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert "ok_tool_overlap" in usable
    assert row.loc["ok_tool_overlap", "tools_overlapping_stream"] == 1
    assert row.loc["ok_tool_overlap", "negative_gaps"] == 0
    assert "ok_results_out_of_order" in usable         # results written in spawn order, not time order
    for sid in ("bad_human_before_end", "bad_join_before_end"):
        assert sid not in usable
        assert row.loc[sid, "timestamps_ordered"] in (False, 0)
        assert row.loc[sid, "negative_gaps"] == 1

    assert row.loc["ok_plain", "timestamps_ordered"] in (True, 1)
    assert "bad_progress_timestamp" not in usable
    assert row.loc["bad_progress_timestamp", "timestamps_complete"] in (False, 0)
    assert row.loc["ok_inline", "timestamps_ordered"] in (True, 1)


def test_context_shrink_rejects_unless_compacted(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert row.loc["bad_context_shrink", "no_context_rewrites"] in (False, 0)
    assert "bad_context_shrink" not in usable
    assert row.loc["ok_shrink_after_compaction", "no_context_rewrites"] in (True, 1)
    assert row.loc["bad_inline_shrink", "inline_rewrites"] == 1
    assert row.loc["bad_inline_shrink", "subagents_valid"] in (False, 0)


def test_main_call_without_stop_reason_rejects_session(snapshot, tmp_path):
    df, _, usable = run(snapshot, tmp_path)
    row = df.set_index("session_id")
    assert "bad_unfinished_output" not in usable
    assert row.loc["bad_unfinished_output", "outputs_final"] in (False, 0)
    assert row.loc["bad_unfinished_output", "calls_without_stop"] == 1
    assert row.loc["ok_plain", "outputs_final"] in (True, 1)


def test_dedicated_vs_inline_disagreement_warns_without_rejecting(snapshot, tmp_path, capsys):
    df, summary, usable = run(snapshot, tmp_path)
    err_and_out = "".join(capsys.readouterr())
    row = df.set_index("session_id")

    assert row.loc["ok_sources_agree", "source_disagreements"] == 0
    assert row.loc["ok_sources_disagree", "source_disagreements"] == 1
    assert row.loc["ok_sources_disagree", "source_diff_calls"] == 0
    assert row.loc["ok_sources_disagree", "source_diff_tokens"] == 90         # prompt 115 vs 25 on call j1
    assert {"ok_sources_agree", "ok_sources_disagree"} <= usable
    assert summary["source_disagreements"] == {"subagents": 1, "sessions": 1}

    assert "WARNING: session ok_sources_disagree: the dedicated log and the inline record disagree" in err_and_out
    assert "prompt-token difference on calls in both: 90" in err_and_out
    assert "WARNING: session ok_sources_agree" not in err_and_out
