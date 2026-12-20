import json
from collections import Counter

import ctok
import pytest

from replay.ingest import IngestError, build_session
from replay.ingest.claude_code import read_lines, split_calls, tokenizer_version, wrapper_overhead
from replay.ir import GapKind, SandboxKind, dumps, errors, loads, validate

from .helpers import (
    agent_progress, assistant, spawn_result, task_notification, text, tool_results, tool_use, usage, user_text, write,
)



def sizes(session, call_id):
    """(segment id, kind, tokens) for each segment of a call's prompt."""
    return [
        (sid, session.segments[sid].kind.value, session.segments[sid].tokens)
        for sid in session.llm_calls[call_id].input_segments
    ]


def assert_exact(session):
    """Every call's segments sum to its recorded prompt, and the session validates cleanly."""
    for call in session.llm_calls.values():
        assert session.prompt_tokens(call.id) == call.recorded.prompt_tokens, call.id

    issues = validate(session)
    assert errors(issues) == [], issues
    assert not [i for i in issues if i.code.endswith("token_mismatch")], issues


# --------------------------------------------------------------------------- reading lines

def test_streamed_lines_merge_and_synthetic_skipped(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(2, "m1", [text("thinking...")], usage(100, 0, 12000, 3)),
        assistant(3, "m1", [tool_use("t1")], usage(100, 0, 12000, 150)),
        tool_results(5, ("t1", "y" * 400)),
        assistant(6, "err", [text("API error")], {}, model="<synthetic>"),
        assistant(7, "m2", [text("done")], usage(0, 12100, 550, 80)),
    ])
    s, report = build_session("s", path)
    assert list(s.llm_calls) == ["main/0", "main/1"]
    assert s.llm_calls["main/0"].output_tokens == 150            # last streamed line wins
    assert s.tool_calls["t1"].issued_by == "main/0"
    assert report.skipped_lines["synthetic"] == 1
    assert s.metadata["claude_code_version"] == "2.1.180"
    assert s.metadata["cwd"] == "/repo"


def test_new_content_is_one_segment_labeled_by_its_kinds(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "<system-reminder>todo list changed</system-reminder>"),
        user_text(0, "caveat text", isMeta=True),
        assistant(1, "m1", [tool_use("t1")], usage(10, 0, 100, 5)),
        tool_results(2, ("t1", "y" * 40)),
        user_text(2, "<system-reminder>a file changed</system-reminder>"),
        assistant(3, "m2", [tool_use("t2")], usage(0, 110, 50, 5)),
        user_text(4, "<system-reminder>only a reminder</system-reminder>"),
        assistant(5, "m3", [text("ok")], usage(0, 160, 30, 5)),
        user_text(9, "now fix the bug"),
        assistant(10, "m4", [text("ok")], usage(0, 190, 40, 5)),
    ])
    s, _ = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/0") == [("main/0.in", "injected", 110)]          # no cache read: all fresh
    assert sizes(s, "main/1")[-1] == ("main/1.in", "tool_result", 50)       # everything it didn't read from cache
    assert sizes(s, "main/2")[-1] == ("main/2.in", "injected", 30)
    assert sizes(s, "main/3")[-1] == ("main/3.in", "user_prompt", 40)


def test_inline_sidechain_lines_skipped_in_main(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "hi"),
        assistant(1, "side", [text("x")], usage(1, 0, 1, 1), isSidechain=True),
        assistant(2, "m1", [text("ok")], usage(10, 0, 100, 5)),
    ])
    s, report = build_session("s", path)
    assert list(s.llm_calls) == ["main/0"]
    assert report.skipped_lines["sidechain"] == 1


# --------------------------------------------------------------------------- single agent

@pytest.fixture
def main_only(tmp_path):
    return write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("t1", command="ls")], usage(100, 0, 12000, 150)),
        tool_results(5, ("t1", "y" * 400)),
        assistant(7, "m2", [text("done")], usage(0, 12100, 550, 80)),
        user_text(67, "z" * 40),                                    # user thinks for 60 s
        # growth = 80 (m2 output) + 40 (prompt) + 1000 unexplained -> PADDING
        assistant(70, "m3", [text("ok")], usage(1120, 12650, 0, 50)),
    ])


def test_prompt_is_cached_prefix_of_donor_then_fresh(main_only):
    # Each call reads the whole previous prompt from cache, then adds what it didn't read.
    s, report = build_session("s1", main_only)
    assert_exact(s)
    assert sizes(s, "main/0") == [("main/0.in", "user_prompt", 12100)]
    assert sizes(s, "main/1") == [("main/0.in", "user_prompt", 12100), ("main/1.in", "tool_result", 550)]
    assert sizes(s, "main/2") == [
        ("main/0.in", "user_prompt", 12100),
        ("main/1.in", "tool_result", 550),
        ("main/2.in", "user_prompt", 1120),
    ]
    assert report.warm_prefix_tokens == 0
    assert report.calls == 3


def test_gaps_and_tool_calls(main_only):
    s, _ = build_session("s1", main_only)
    assert s.llm_calls["main/0"].gaps == ()

    (tool_gap,) = s.llm_calls["main/1"].gaps
    assert (tool_gap.on, tool_gap.kind, tool_gap.gap_s) == ("main/0", GapKind.TOOL, pytest.approx(2.0))

    (human_gap,) = s.llm_calls["main/2"].gaps
    assert (human_gap.on, human_gap.kind, human_gap.gap_s) == ("main/1", GapKind.HUMAN, pytest.approx(60.0))

    tc = s.tool_calls["t1"]
    assert tc.issued_by == "main/0"
    assert tc.recorded_duration_s == pytest.approx(2.0)
    assert tc.input == {"command": "ls"}


def test_partial_cache_read_splits_the_donor_segment(tmp_path):
    # m2 read only the first 5000 of m1's 12100 tokens: m1's fresh segment is split there.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("t1")], usage(100, 0, 12000, 150)),
        tool_results(5, ("t1", "y" * 400)),
        assistant(7, "m2", [text("done")], usage(7300, 5000, 0, 80)),
    ])
    s, report = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/0") == [("main/0.in.0", "user_prompt", 5000), ("main/0.in.1", "user_prompt", 7100)]
    assert sizes(s, "main/1") == [("main/0.in.0", "user_prompt", 5000), ("main/1.in", "tool_result", 7300)]
    assert report.unanswered_tool_uses == 0


def test_cache_read_without_a_donor_comes_from_the_warm_prefix(tmp_path):
    # The first call read 12000 cached tokens that an earlier session wrote.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 12000, 0, 50)),
    ])
    s, report = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/0") == [("warm", "warm", 12000), ("main/0.in", "user_prompt", 100)]
    assert (report.warm_prefix_tokens, report.warm_calls) == (12000, 1)


def test_warm_prefix_is_split_for_shorter_reads(tmp_path):
    # main/0 read 12000 warm tokens; the subagent's first call read 15000, more than
    # main/0's whole prompt, so it also reads from the warm prefix, which grows to 15000.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 12000, 0, 60)),
        tool_results(9, ("sp1", "a" * 100)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 160, 30)),
    ])
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(5, "x1", [text("found")], usage(90, 15000, 0, 50), isSidechain=True),
    ])
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc")})
    assert_exact(s)
    assert (report.warm_prefix_tokens, report.warm_calls) == (15000, 2)
    assert sizes(s, "main/0")[0] == ("warm.0", "warm", 12000)
    assert sizes(s, "agent-abc/0")[:2] == [("warm.0", "warm", 12000), ("warm.1", "warm", 3000)]
    assert sizes(s, "main/1")[:2] == [("warm.0", "warm", 12000), ("main/0.in", "user_prompt", 100)]


def test_compaction_reuses_the_cached_prefix(tmp_path):
    # After the compaction, m2 read 12000 cached tokens: the first 12000 of m1's prompt.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
        {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-03-01T12:00:10.000Z"},
        user_text(11, "s" * 500, isCompactSummary=True),
        user_text(20, "q" * 20),
        assistant(22, "m2", [text("ok")], usage(520, 12000, 0, 10)),
    ])
    s, _ = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/1") == [("main/0.in.0", "user_prompt", 12000), ("main/1.in", "user_prompt", 520)]


def test_compaction_without_cache_read_shares_nothing(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
        {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-03-01T12:00:10.000Z"},
        user_text(11, "s" * 500, isCompactSummary=True),
        assistant(22, "m2", [text("ok")], usage(520, 0, 12000, 10)),
    ])
    s, _ = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/1") == [("main/1.in", "compaction_summary", 12520)]


def test_shrinking_context_is_valid(tmp_path):
    # m3's prompt is smaller than m2's: only its first 12000 tokens are reused.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
        user_text(5, "w" * 1000),
        assistant(8, "m2", [text("ok")], usage(1150, 12100, 0, 20)),     # 13250
        user_text(9, "q" * 30),
        assistant(11, "m3", [text("ok")], usage(500, 12000, 0, 20)),       # shrinks to 12500
    ])
    s, _ = build_session("s", path)
    assert_exact(s)
    assert sizes(s, "main/2") == [("main/0.in.0", "user_prompt", 12000), ("main/2.in", "user_prompt", 500)]


@pytest.mark.parametrize("position", ["end", "middle"])
def test_bad_line_rejects_transcript(tmp_path, position):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
    ])
    lines = path.read_text().splitlines()
    if position == "end":
        lines.append('{"type": "assistant", "timest')
    else:
        lines.insert(1, "not json")

    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(IngestError, match="not a JSON object"):
        build_session("s", path)


def test_assistant_line_without_message_id_raises(tmp_path):
    line = assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2))
    del line["message"]["id"]
    path = write(tmp_path / "t.jsonl", [user_text(0, "x"), line])
    with pytest.raises(IngestError, match="no message.id"):
        build_session("s", path)


def test_call_id_reappearing_after_another_call_raises(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("a")], usage(10, 0, 0, 2)),
        assistant(2, "m2", [text("b")], usage(12, 0, 0, 2)),
        assistant(3, "m1", [text("c")], usage(10, 0, 0, 2)),
    ])
    with pytest.raises(IngestError, match="m1 reappears"):
        build_session("s", path)


def _overlap_session(tmp_path, next_input):
    """m1 streams until t=5; next_input (timestamped t=3) comes before m2."""
    return write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("a")], usage(10, 0, 0, 2)),
        assistant(5, "m1", [tool_use("t1")], usage(10, 0, 0, 5)),
        next_input,
        assistant(6, "m2", [text("b")], usage(0, 10, 30, 2)),
    ])


def test_tool_result_before_stream_end_is_a_zero_tool_gap(tmp_path):
    # The tool ran while the model was still streaming: valid, and m2 waits 0s after m1.
    s, report = build_session("s", _overlap_session(tmp_path, tool_results(3, ("t1", "r" * 40))))
    assert_exact(s)
    assert [(g.kind, g.gap_s) for g in s.llm_calls["main/1"].gaps] == [(GapKind.TOOL, 0.0)]
    assert report.tools_overlapping_stream == 1


def test_human_prompt_before_previous_call_ended_raises(tmp_path):
    path = _overlap_session(tmp_path, user_text(3, "next"))
    with pytest.raises(IngestError, match="human gap .* is negative"):
        build_session("s", path)


@pytest.mark.parametrize("line, message", [
    ({"type": "brand-new-line", "timestamp": "2026-03-01T12:00:00Z"}, "unknown line type 'brand-new-line'"),
    ({"type": "system", "subtype": "new_marker"}, "unknown system subtype 'new_marker'"),
    ({"type": "progress", "data": {"type": "new_progress"}}, "unknown progress type 'new_progress'"),
    ({"type": "attachment", "attachment": {"type": "new_attachment"}}, "unknown attachment type 'new_attachment'"),
    ({"type": "user", "message": {"content": [{"type": "document"}]}}, "unknown user content block 'document'"),
    ({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t",
                                               "content": [{"type": "document"}]}]}},
     "unknown tool_result content block 'document'"),
    ({"type": "assistant", "message": {"id": "m", "content": [{"type": "redacted_thinking"}]}},
     "unknown assistant content block 'redacted_thinking'"),
    ({"type": "progress", "parentToolUseID": "sp1",
      "data": {"type": "agent_progress", "message": {"type": "user", "message": {"content": [{"type": "x"}]}}}},
     r"\(inline record\): unknown user content block 'x'"),
])
def test_unknown_types_raise(tmp_path, line, message):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2)),
        line,
    ])
    with pytest.raises(IngestError, match=f"line 3.*{message}"):
        build_session("s", path)


def test_timestamp_that_does_not_parse_raises(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        {**user_text(0, "x"), "timestamp": "yesterday"},
        assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2)),
    ])
    with pytest.raises(IngestError, match="timestamp 'yesterday' doesn't parse"):
        build_session("s", path)


def test_call_without_usage_raises(tmp_path):
    line = assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2))
    del line["message"]["usage"]
    path = write(tmp_path / "t.jsonl", [user_text(0, "x"), line])
    with pytest.raises(IngestError, match="no usage"):
        build_session("s", path)


def test_missing_usage_raises(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("ok")], {"input_tokens": 1}),
    ])
    with pytest.raises(IngestError, match="usage"):
        build_session("s", path)


# --------------------------------------------------------------------------- subagents

def _with_subagent(tmp_path, *, isolation=None, background=False):
    spawn_args = {"subagent_type": "Explore", "prompt": "look"}
    if isolation:
        spawn_args["isolation"] = isolation

    if background:
        spawn_args["run_in_background"] = True

    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", **spawn_args)], usage(100, 0, 12000, 60)),
        tool_results(9.2, ("sp1", "a" * 500)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4, "x1", [tool_use("g1", "Grep", pattern="foo")], usage(90, 0, 1500, 50), isSidechain=True),
        tool_results(4.5, ("g1", "r" * 2000), isSidechain=True),
        assistant(9, "x2", [text("found")], usage(0, 1590, 2050, 450), isSidechain=True),
    ])
    return build_session("s", main, {"sp1": (sub, "agent-abc")})


def test_subagent_structure_and_gaps(tmp_path):
    s, report = _with_subagent(tmp_path)
    assert_exact(s)

    agent = s.agents["agent-abc"]
    assert agent.role == "Explore"
    assert agent.parent_id == "main"
    assert agent.spawned_by_tool_call == "sp1"
    assert agent.isolation is SandboxKind.SHARED
    assert sizes(s, "agent-abc/0") == [("agent-abc/0.in", "user_prompt", 1590)]

    (spawn,) = s.llm_calls["agent-abc/0"].gaps
    assert (spawn.on, spawn.kind, spawn.gap_s) == ("main/0", GapKind.SPAWN, pytest.approx(0.5))

    gaps = {g.kind: g for g in s.llm_calls["main/1"].gaps}
    assert (gaps[GapKind.OTHER].on, gaps[GapKind.OTHER].gap_s) == ("main/0", 0.0)   # no fixed wait
    assert (gaps[GapKind.JOIN].on, gaps[GapKind.JOIN].gap_s) == ("agent-abc/1", pytest.approx(0.2))

    assert s.tool_calls["sp1"].spawns_agent == "agent-abc"
    assert s.tool_calls["g1"].issued_by == "agent-abc/0"
    assert s.topological_order() == ["main/0", "agent-abc/0", "agent-abc/1", "main/1"]
    assert report.unanswered_tool_uses == 0


def test_worktree_isolation(tmp_path):
    s, _ = _with_subagent(tmp_path, isolation="worktree")
    assert s.agents["agent-abc"].isolation is SandboxKind.WORKTREE


def test_background_subagent_has_no_join(tmp_path):
    s, _ = _with_subagent(tmp_path, background=True)
    assert [g.kind for g in s.llm_calls["main/1"].gaps] == [GapKind.TOOL]
    assert s.tool_calls["sp1"].background


def test_parallel_subagents_take_cached_tokens_from_what_they_wait_on(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [
            tool_use("sp1", "Agent", subagent_type="Explore"),
            tool_use("sp2", "Agent", subagent_type="Explore"),
        ], usage(100, 0, 12000, 60)),
        tool_results(10, ("sp1", "a" * 100), ("sp2", "b" * 100)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 260, 30)),
    ])
    subagents = {}
    # sp2's first call read 1500 cached tokens that sp1 wrote: the Explore hidden prefix.
    for tool_use_id, start, first_usage in (("sp1", 3.2, usage(90, 0, 1500, 50)),
                                            ("sp2", 3.3, usage(90, 1500, 0, 50))):
        path = write(tmp_path / f"{tool_use_id}.jsonl", [
            user_text(start, "t" * 90, isSidechain=True),
            assistant(start + 2, f"{tool_use_id}-x1", [text("ok")], first_usage, isSidechain=True),
        ])
        subagents[tool_use_id] = (path, None)

    s, _ = build_session("s", main, subagents)
    assert_exact(s)

    # sp2's 1500 cached tokens come from main/0, which it waits on (sp1 runs alongside it,
    # so sp1's prompt isn't guaranteed to be cached when sp2 starts).
    assert sizes(s, "sub-sp2/0") == [("main/0.in.0", "user_prompt", 1500), ("sub-sp2/0.in", "user_prompt", 90)]
    assert sizes(s, "sub-sp1/0") == [("sub-sp1/0.in", "user_prompt", 1590)]

    joins = sorted(g.on for g in s.llm_calls["main/1"].gaps if g.kind is GapKind.JOIN)
    assert joins == ["sub-sp1/0", "sub-sp2/0"]


def test_missing_subagent_transcript_raises(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [tool_use("sp1", "Agent")], usage(1, 0, 100, 5)),
    ])
    with pytest.raises(IngestError, match="no subagent transcript"):
        build_session("s", main)


def test_roundtrip_after_ingest(tmp_path):
    s, _ = _with_subagent(tmp_path)
    back = loads(dumps(s))
    assert back.llm_calls == s.llm_calls
    assert back.segments == s.segments


# --------------------------------------------------------------------------- spawn outcomes

def test_depth_counts_subagent_levels(tmp_path):
    _, report = build_session("s", write(tmp_path / "solo.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("ok")], usage(10, 0, 0, 2)),
    ]))
    assert report.depth == 0

    _, report = _with_subagent(tmp_path)
    assert report.depth == 1


def test_nested_subagent(tmp_path):
    # main spawns sp1 (agent-abc), which spawns sp2 (agent-def); both have dedicated logs.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        tool_results(9.2, ("sp1", "a" * 500)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4, "x1", [tool_use("sp2", "Agent", subagent_type="Explore")], usage(90, 0, 1500, 50),
                  isSidechain=True),
        tool_results(7, ("sp2", "n" * 300), isSidechain=True),
        assistant(9, "x2", [text("found")], usage(0, 1590, 300, 450), isSidechain=True),
    ])
    nested = write(tmp_path / "nested.jsonl", [
        user_text(4.5, "t" * 90, isSidechain=True),
        assistant(5.5, "y1", [text("done")], usage(90, 0, 1500, 50), isSidechain=True),
    ])
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc"), "sp2": (nested, "agent-def")})
    assert_exact(s)
    assert report.depth == 2
    assert report.dedicated_subagents == 2
    assert s.agents["agent-abc"].parent_id == "main"
    assert s.agents["agent-def"].parent_id == "agent-abc"
    assert s.tool_calls["sp2"].spawns_agent == "agent-def"
    assert [g.kind for g in s.llm_calls["agent-def/0"].gaps] == [GapKind.SPAWN]
    assert GapKind.JOIN in [g.kind for g in s.llm_calls["agent-abc/1"].gaps]


def test_parallel_results_written_out_of_time_order(tmp_path):
    # sp1 finishes at 9 and sp2 at 7.9, but Claude Code writes sp1's result first. m2
    # starts once both results exist (9.2), so neither JOIN is negative.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [
            tool_use("sp1", "Agent", subagent_type="Explore"),
            tool_use("sp2", "Agent", subagent_type="Explore"),
        ], usage(100, 0, 12000, 60)),
        tool_results(9.2, ("sp1", "a" * 100)),
        tool_results(8.0, ("sp2", "b" * 100)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 260, 30)),
    ])
    subagents = {
        "sp1": (_sub_transcript(tmp_path, "sub1", 8, "p"), None),
        "sp2": (_sub_transcript(tmp_path, "sub2", 6.9, "q"), None),
    }
    s, _ = build_session("s", main, subagents)
    assert_exact(s)
    joins = sorted(round(g.gap_s, 3) for g in s.llm_calls["main/1"].gaps if g.kind is GapKind.JOIN)
    assert joins == [0.2, 1.3]


def _sub_transcript(tmp_path, name, start, prefix):
    return write(tmp_path / f"{name}.jsonl", [
        user_text(start, "t" * 90, isSidechain=True),
        assistant(start + 1, f"{prefix}1", [text("found")], usage(90, 0, 1500, 50), isSidechain=True),
    ])


def test_failed_launch_is_not_a_subagent(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        spawn_result(4, "sp1", "e" * 50, is_error=True),
        assistant(6, "m2", [text("done")], usage(0, 12100, 110, 30)),
    ])
    s, report = build_session("s", main)
    assert_exact(s)
    assert list(s.agents) == ["main"]
    assert report.failed_launches == 1
    assert s.tool_calls["sp1"].spawns_agent is None
    assert [g.kind for g in s.llm_calls["main/1"].gaps] == [GapKind.TOOL]


def test_async_subagent_joins_at_its_notification(tmp_path):
    # The launch result arrives at once; the parent keeps working, and only the call
    # that receives the <task-notification> waits on the subagent.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        spawn_result(3.5, "sp1", "a" * 40, status="async_launched", agent_id="agent-abc"),
        assistant(5, "m2", [tool_use("t1")], usage(0, 12100, 100, 20)),
        tool_results(6, ("t1", "y" * 200)),
        assistant(8, "m3", [text("waiting")], usage(0, 12200, 220, 10)),
        task_notification(15, "agent-abc"),
        assistant(17, "m4", [text("done")], usage(140, 12420, 0, 30)),     # + m3 output + notification
    ])
    sub = _sub_transcript(tmp_path, "sub", 3.2, "x")
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc")})
    assert_exact(s)
    assert report.background_subagents == 1
    assert s.tool_calls["sp1"].background

    # m2 only waited for the launch acknowledgment
    assert [g.kind for g in s.llm_calls["main/1"].gaps] == [GapKind.TOOL]

    # m4 receives the notification: injected content, a JOIN on the subagent, no human pause
    gaps = {g.kind: g for g in s.llm_calls["main/3"].gaps}
    assert set(gaps) == {GapKind.OTHER, GapKind.JOIN}
    assert gaps[GapKind.JOIN].on == "agent-abc/0"
    assert gaps[GapKind.JOIN].gap_s == pytest.approx(15 - 4.2)
    kinds = [kind for _, kind, _ in sizes(s, "main/3")]
    assert kinds[-1] == "injected"


def test_background_subagent_without_notification_has_no_join(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore", run_in_background=True)],
                  usage(100, 0, 12000, 60)),
        spawn_result(3.5, "sp1", "a" * 40, status="async_launched"),
        assistant(5, "m2", [text("done")], usage(0, 12100, 100, 20)),
    ])
    sub = _sub_transcript(tmp_path, "sub", 3.2, "x")
    s, _ = build_session("s", main, {"sp1": (sub, None)})
    assert_exact(s)
    assert all(g.kind is not GapKind.JOIN for call in s.llm_calls.values() for g in call.gaps)


# --------------------------------------------------------------------------- inline subagents

def _inline_records(tid, start, first_cache_read=0):
    """Two inline subagent calls (a Grep, then a Read) as forwarded into the parent.

    Like real records, they have no stop_reason: their output counts aren't final.
    """
    return [
        agent_progress(tid, user_text(start, "t" * 90)),
        agent_progress(tid, assistant(start + 1, f"{tid}-x1", [tool_use(f"{tid}-g1", "Grep")],
                                      usage(90, first_cache_read, 1500 - first_cache_read, 1), stop_reason=None)),
        agent_progress(tid, tool_results(start + 1.5, (f"{tid}-g1", "r" * 2000))),
        agent_progress(tid, assistant(start + 3, f"{tid}-x2", [tool_use(f"{tid}-r1", "Read")],
                                      usage(0, 1590, 2050, 1), stop_reason=None)),
        agent_progress(tid, tool_results(start + 3.5, (f"{tid}-r1", "f" * 300))),
    ]


def test_inline_subagent_from_progress_records(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *_inline_records("sp1", 3.5),
        # The final call isn't forwarded; its usage is in the tool result.
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 3640, 350, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    s, report = build_session("s", main)
    assert_exact(s)
    assert report.inline_subagents == 1
    assert report.dedicated_subagents == 0

    sub = s.agents["agent-sp1"]
    assert (sub.role, sub.parent_id, sub.spawned_by_tool_call) == ("Explore", "main", "sp1")
    calls = s.llm_calls_of("agent-sp1")
    assert [c.id for c in calls] == ["agent-sp1/0", "agent-sp1/1", "agent-sp1/2"]
    assert calls[-1].recorded.output_tokens == 450                      # final call from the tool result
    # starts at the last forwarded tool result (7.0 s), ends when the parent gets the result (9.0 s)
    assert calls[-1].recorded_end - calls[-1].recorded_start == pytest.approx(2.0)

    (spawn,) = calls[0].gaps
    assert (spawn.on, spawn.kind, spawn.gap_s) == ("main/0", GapKind.SPAWN, pytest.approx(0.5))
    join = next(g for g in s.llm_calls["main/1"].gaps if g.kind is GapKind.JOIN)
    assert (join.on, join.gap_s) == ("agent-sp1/2", 0.0)        # parent resumes as the result arrives
    assert s.tool_calls["sp1-g1"].issued_by == "agent-sp1/0"


def test_parallel_inline_subagents_are_separated(tmp_path):
    records_1 = _inline_records("sp1", 3.5)
    records_2 = _inline_records("sp2", 3.6, first_cache_read=1500)     # read the prefix sp1 cached
    interleaved = [line for pair in zip(records_1, records_2) for line in pair]
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore"),
                            tool_use("sp2", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *interleaved,
        spawn_result(9, "sp1", "a" * 100, final_usage=usage(0, 3640, 350, 450)),
        spawn_result(9.5, "sp2", "b" * 100, final_usage=usage(0, 3640, 350, 400)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 260, 30)),
    ])
    s, report = build_session("s", main)
    assert_exact(s)
    assert report.inline_subagents == 2
    for tid in ("sp1", "sp2"):
        assert len(s.llm_calls_of(f"agent-{tid}")) == 3

    joins = sorted(g.on for g in s.llm_calls["main/1"].gaps if g.kind is GapKind.JOIN)
    assert joins == ["agent-sp1/2", "agent-sp2/2"]
    assert s.llm_calls["agent-sp1/0"].input_segments == ("agent-sp1/0.in",)
    assert s.llm_calls["agent-sp2/0"].input_segments[0] == "main/0.in.0"          # its 1500 cached tokens


def test_inline_subagent_without_final_usage_raises(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *_inline_records("sp1", 3.5),
        spawn_result(9, "sp1", "a" * 500),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    with pytest.raises(IngestError, match="no final usage"):
        build_session("s", main)


def test_inline_subagent_without_cache_fields_raises(tmp_path):
    # Claude Code 2.1.42 forwarded only input/output tokens: prompt sizes can't be recovered.
    record = agent_progress("sp1", assistant(4.5, "x1", [text("ok")], {"input_tokens": 90, "output_tokens": 1}))
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        agent_progress("sp1", user_text(3.5, "t" * 90)),
        record,
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 1590, 0, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    with pytest.raises(IngestError, match="usage is missing fields"):
        build_session("s", main)


# --------------------------------------------------------------------------- dedicated vs inline

def _dedicated_and_inline(tmp_path, inline_second_call_usage):
    """A spawn with a dedicated transcript and an inline copy in the parent.

    The dedicated transcript has 3 calls; the inline copy has the first 2 (the
    final call comes from the tool result).
    """
    dedicated_lines = [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4.5, "sp1-x1", [tool_use("sp1-g1", "Grep")], usage(90, 0, 1500, 1), stop_reason=None,
                  isSidechain=True),
        tool_results(5, ("sp1-g1", "r" * 2000), isSidechain=True),
        assistant(6.5, "sp1-x2", [tool_use("sp1-r1", "Read")], usage(0, 1590, 2050, 1), stop_reason=None,
                  isSidechain=True),
        tool_results(7, ("sp1-r1", "f" * 300), isSidechain=True),
        assistant(8.5, "sp1-x3", [text("found")], usage(0, 3640, 350, 450), stop_reason=None, isSidechain=True),
    ]
    sub = write(tmp_path / "sub.jsonl", dedicated_lines)
    inline_lines = [
        agent_progress("sp1", user_text(3.5, "t" * 90)),
        agent_progress("sp1", assistant(4.5, "sp1-x1", [tool_use("sp1-g1", "Grep")], usage(90, 0, 1500, 1),
                                        stop_reason=None)),
        agent_progress("sp1", tool_results(5, ("sp1-g1", "r" * 2000))),
        agent_progress("sp1", assistant(6.5, "sp1-x2", [tool_use("sp1-r1", "Read")], inline_second_call_usage,
                                        stop_reason=None)),
    ]
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *inline_lines,
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 3640, 350, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    return build_session("s", main, {"sp1": (sub, "agent-abc")})


def test_dedicated_log_is_used_over_inline_copy(tmp_path, capsys):
    # The inline copy is 50 tokens off on the second call; ingest uses the dedicated
    # log and leaves the comparison to the filter script.
    s, report = _dedicated_and_inline(tmp_path, usage(0, 1590, 2000, 1))
    assert_exact(s)
    assert report.dedicated_subagents == 1
    assert report.inline_subagents == 0
    assert len(s.llm_calls_of("agent-abc")) == 3
    assert s.llm_calls["agent-abc/1"].recorded.prompt_tokens == 3640          # the dedicated value
    assert "WARNING" not in capsys.readouterr().err

def test_inline_outputs_estimated_from_next_call_growth(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *_inline_records("sp1", 3.5),
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 3640, 350, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    s, report = build_session("s", main)
    assert_exact(s)
    calls = s.llm_calls_of("agent-sp1")

    # (a): next prompt growth, minus the next call's new content counted with ctok, minus
    # the fitted wrapper overhead (one new piece each). If that leaves nothing, (b) applies:
    # ctok's count of the visible output.
    overhead = report.wrapper_overhead_tokens
    assert report.calibration_steps == 1
    growth_estimates = [
        round(2050 - ctok.token_count("r" * 2000, "3.0") - overhead),   # 3640 - 1590, minus the Grep result
        round(350 - ctok.token_count("f" * 300, "3.0") - overhead),     # 3990 - 3640, minus the Read result
    ]
    visible = [ctok.token_count(json.dumps({}), "3.0")] * 2             # each call's only output: a tool_use
    expected = [g if g > 0 else v for g, v in zip(growth_estimates, visible)]
    assert [c.recorded.output_tokens for c in calls] == [1, 1, 450]
    assert [c.output_tokens for c in calls] == [max(1, e) for e in expected] + [450]
    assert [c.output_estimated for c in calls] == [True, True, False]
    assert report.estimated_outputs == 2
    assert not any(c.output_estimated for c in s.llm_calls_of("main"))


def test_output_estimated_from_visible_output_when_no_next_call(tmp_path):
    # A background subagent's only call: no next call and no final usage, so the
    # estimate is ctok's count of what the call visibly generated.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore", run_in_background=True)],
                  usage(100, 0, 12000, 100)),
        spawn_result(3.5, "sp1", "a" * 40, status="async_launched"),
        assistant(5, "m2", [text("q" * 200)], usage(0, 12100, 140, 50)),
    ])
    answer = "The handler is defined in src/server/routes.py and registered in app.py. " * 8
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.2, "t" * 90, isSidechain=True),
        assistant(4.2, "x1", [text(answer)], usage(90, 0, 1500, 3), stop_reason=None, isSidechain=True),
    ])
    s, _ = build_session("s", main, {"sp1": (sub, "agent-abc")})
    assert_exact(s)
    (call,) = s.llm_calls_of("agent-abc")
    assert call.output_estimated
    assert call.output_tokens == ctok.token_count(answer, "3.0")


def test_tokenizer_version_by_model():
    assert tokenizer_version("claude-opus-4-6") == "3.0"
    assert tokenizer_version("claude-haiku-4-5-20251001") == "3.0"
    assert tokenizer_version("anthropic/claude-haiku-4.5") == "3.0"
    assert tokenizer_version("claude-opus-4-7") == "4.7"
    assert tokenizer_version("claude-sonnet-5") == "4.8"
    with pytest.raises(IngestError, match="doesn't identify a Claude version"):
        tokenizer_version("exact-dodo")


def test_wrapper_overhead_fitted_on_main_tool_loop_steps(tmp_path):
    # Each step: output 100 tokens comes back, plus a tool result, plus a 30-token wrapper.
    result = "def handler(request):\n    return render(request, 'index.html')\n" * 6
    result_tokens = ctok.token_count(result, "3.0")
    lines = [user_text(0, "x" * 100)]
    prompt = 12100
    for k in range(12):
        lines.append(assistant(2 * k + 1, f"m{k}", [tool_use(f"t{k}", command="ls")],
                               usage(0, prompt, 0, 100)))
        lines.append(tool_results(2 * k + 2, (f"t{k}", result)))
        prompt += 100 + result_tokens + 30

    lines.append(assistant(30, "end", [text("done")], usage(0, prompt, 0, 10)))
    path = write(tmp_path / "main.jsonl", lines)
    overhead, steps = wrapper_overhead(split_calls(read_lines(path, Counter()), Counter()))
    assert steps == 12
    assert overhead == pytest.approx(30.0)


def test_dedicated_final_call_uses_parent_usage(tmp_path):
    s, report = _dedicated_and_inline(tmp_path, usage(0, 1590, 2050, 1))
    calls = s.llm_calls_of("agent-abc")
    assert calls[-1].output_tokens == 450
    assert not calls[-1].output_estimated
    assert all(c.output_estimated for c in calls[:-1])


def test_repeated_line_rejects_transcript(tmp_path):
    first = user_text(0, "x" * 100, uuid="u1")
    path = write(tmp_path / "t.jsonl", [
        first,
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150), uuid="u2"),
        first,
    ])
    with pytest.raises(IngestError, match="repeats uuid u1"):
        build_session("s", path)


def test_first_calls_without_cache_reads_are_all_fresh(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore"),
                            tool_use("sp2", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        *_inline_records("sp1", 3.5),
        *_inline_records("sp2", 3.6),
        spawn_result(9, "sp1", "a" * 100, final_usage=usage(0, 3640, 350, 450)),
        spawn_result(9.5, "sp2", "b" * 100, final_usage=usage(0, 3640, 350, 400)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 260, 30)),
    ])
    s, report = build_session("s", main)
    assert_exact(s)
    for tid in ("sp1", "sp2"):
        assert s.llm_calls[f"agent-{tid}/0"].input_segments == (f"agent-{tid}/0.in",)
    assert report.warm_prefix_tokens == 0


def test_main_call_without_stop_reason_rejects_session(tmp_path):
    # Its output count is from the start of streaming, not final.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("a long answer " * 50)], usage(100, 0, 12000, 8), stop_reason=None),
        user_text(9, "thanks"),
        assistant(10, "m2", [text("ok")], usage(0, 12100, 20, 5)),
    ])
    with pytest.raises(IngestError, match="no stop_reason"):
        build_session("s", path)


def test_subagent_calls_without_stop_reason_are_estimated_not_rejected(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 1590, 2050, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4, "x1", [tool_use("g1", "Grep")], usage(90, 0, 1500, 1), stop_reason=None, isSidechain=True),
        tool_results(4.5, ("g1", "r" * 2000), isSidechain=True),
        assistant(9, "x2", [text("found")], usage(0, 1590, 2050, 3), stop_reason=None, isSidechain=True),
    ])
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc")})
    assert_exact(s)
    assert report.estimated_outputs == 1


def test_subagent_call_with_stop_reason_keeps_its_count(tmp_path):
    # x1 streamed to the end (stop_reason set), so its 40 output tokens are final.
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        spawn_result(9, "sp1", "a" * 500, final_usage=usage(0, 1590, 2050, 450)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    sub = write(tmp_path / "sub.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4, "x1", [tool_use("g1", "Grep")], usage(90, 0, 1500, 40), stop_reason="tool_use",
                  isSidechain=True),
        tool_results(4.5, ("g1", "r" * 2000), isSidechain=True),
        assistant(9, "x2", [text("found")], usage(0, 1590, 2050, 3), stop_reason=None, isSidechain=True),
    ])
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc")})
    assert_exact(s)
    first, last = s.llm_calls_of("agent-abc")
    assert (first.output_tokens, first.output_estimated) == (40, False)
    assert (last.output_tokens, last.output_estimated) == (450, False)
    assert report.estimated_outputs == 0


def test_tool_reference_content_is_not_counted(tmp_path):
    from replay.ingest.claude_code import counted_content
    line = tool_results(1, ("t1", "x"))
    line["message"]["content"][0]["content"] = [{"type": "tool_reference", "tool_name": "WebFetch"}]
    assert counted_content([line], "3.0") is None
    assert counted_content([tool_results(1, ("t1", "x"))], "3.0") is not None
