import pytest

from replay.ingest import IngestConfig, IngestError, allocate, build_session
from replay.ir import GapKind, SandboxKind, dumps, errors, loads, validate

from .helpers import (
    assistant, spawn_result, task_notification, text, tool_results, tool_use, usage, user_text, write,
)

CFG = IngestConfig(chars_per_token=1.0)   # 1 char = 1 token, so sizes are easy to check by hand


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


# --------------------------------------------------------------------------- token splitting

def test_allocate_sums_exactly():
    assert allocate([1, 1, 1], 10) == [4, 3, 3]
    assert sum(allocate([5, 3, 2], 7)) == 7
    assert allocate([1, 2], 0) == [0, 0]
    assert allocate([0, 0], 4) == [2, 2]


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
    s, report = build_session("s", path, config=CFG)
    assert list(s.llm_calls) == ["main/0", "main/1"]
    assert s.llm_calls["main/0"].output_tokens == 150            # last streamed line wins
    assert s.tool_calls["t1"].issued_by == "main/0"
    assert report.skipped_lines["synthetic"] == 1
    assert s.metadata["claude_code_version"] == "2.1.180"
    assert s.metadata["cwd"] == "/repo"


def test_meta_and_reminder_text_is_injected(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "<system-reminder>todo list changed</system-reminder>"),
        user_text(0, "caveat text", isMeta=True),
        user_text(1, "fix the bug"),
        assistant(2, "m1", [text("ok")], usage(10, 0, 100, 5)),
    ])
    s, _ = build_session("s", path, config=CFG)
    kinds = [kind for _, kind, _ in sizes(s, "main/0")[1:]]
    assert kinds == ["injected", "injected", "user_prompt"]


def test_inline_sidechain_lines_skipped_in_main(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "hi"),
        assistant(1, "side", [text("x")], usage(1, 0, 1, 1), isSidechain=True),
        assistant(2, "m1", [text("ok")], usage(10, 0, 100, 5)),
    ])
    s, report = build_session("s", path, config=CFG)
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


def test_segments_and_exact_totals(main_only):
    s, report = build_session("s1", main_only, config=CFG)
    assert_exact(s)
    assert sizes(s, "main/0") == [
        ("hidden.main", "system_prompt", 12000),
        ("main/0.in0", "user_prompt", 100),
    ]
    assert sizes(s, "main/1")[2:] == [
        ("main/0.out", "assistant_output", 150),
        ("main/1.in0", "tool_result", 400),
    ]
    assert sizes(s, "main/2")[4:] == [
        ("main/1.out", "assistant_output", 80),
        ("main/2.pad", "padding", 1000),
        ("main/2.in0", "user_prompt", 40),
    ]
    assert s.llm_calls["main/0"].output_segment == "main/0.out"
    assert s.llm_calls["main/2"].output_segment is None              # last call: nothing comes back
    assert report.padding_tokens == 1000
    assert report.hidden_tokens == 12000
    assert report.calls == 3
    assert report.cache_read_above_structure == 0


def test_gaps_and_tool_calls(main_only):
    s, _ = build_session("s1", main_only, config=CFG)
    assert s.llm_calls["main/0"].gaps == ()

    (tool_gap,) = s.llm_calls["main/1"].gaps
    assert (tool_gap.on, tool_gap.kind, tool_gap.gap_s) == ("main/0", GapKind.TOOL, pytest.approx(2.0))

    (human_gap,) = s.llm_calls["main/2"].gaps
    assert (human_gap.on, human_gap.kind, human_gap.gap_s) == ("main/1", GapKind.HUMAN, pytest.approx(60.0))

    tc = s.tool_calls["t1"]
    assert tc.issued_by == "main/0"
    assert tc.result_segment == "main/1.in0"
    assert tc.recorded_duration_s == pytest.approx(2.0)
    assert tc.input == {"command": "ls"}


def test_stripped_output_shrinks_assistant_segment(tmp_path):
    # growth 450 < output 150 + tool result 400: only 50 of the output came back.
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("t1")], usage(100, 0, 12000, 150)),
        tool_results(5, ("t1", "y" * 400)),
        assistant(7, "m2", [text("done")], usage(0, 12100, 450, 80)),
    ])
    s, _ = build_session("s", path, config=CFG)
    assert_exact(s)
    assert sizes(s, "main/1")[2:] == [
        ("main/0.out", "assistant_output", 50),
        ("main/1.in0", "tool_result", 400),
    ]


def test_compaction_starts_new_epoch(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
        {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-03-01T12:00:10.000Z"},
        user_text(11, "s" * 500, isCompactSummary=True),
        user_text(20, "q" * 20),
        assistant(22, "m2", [text("ok")], usage(520, 12000, 0, 10)),
    ])
    s, report = build_session("s", path, config=CFG)
    assert_exact(s)
    assert s.llm_calls["main/1"].context_epoch == 1
    assert report.compactions == 1
    assert s.llm_calls["main/0"].output_segment is None              # output didn't survive compaction
    assert sizes(s, "main/1") == [
        ("hidden.main", "system_prompt", 12000),
        ("main/1.in0", "compaction_summary", 500),
        ("main/1.in1", "user_prompt", 20),
    ]


def test_shrinking_context_without_marker_is_a_rewrite(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [text("ok")], usage(100, 0, 12000, 150)),
        user_text(5, "w" * 1000),
        assistant(8, "m2", [text("ok")], usage(1150, 12100, 0, 20)),     # 13250
        user_text(9, "q" * 30),
        assistant(11, "m3", [text("ok")], usage(500, 12000, 0, 20)),       # shrinks to 12500
    ])
    s, report = build_session("s", path, config=CFG)
    assert_exact(s)
    assert report.rewrites == 1
    assert s.llm_calls["main/2"].context_epoch == 1
    assert sizes(s, "main/2") == [
        ("hidden.main", "system_prompt", 12000),
        ("main/2.rewritten", "padding", 470),
        ("main/2.in0", "user_prompt", 30),
    ]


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
        build_session("s", path, config=CFG)


def test_missing_usage_raises(tmp_path):
    path = write(tmp_path / "t.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [text("ok")], {"input_tokens": 1}),
    ])
    with pytest.raises(IngestError, match="usage"):
        build_session("s", path, config=CFG)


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
    return build_session("s", main, {"sp1": (sub, "agent-abc")}, config=CFG)


def test_subagent_structure_and_gaps(tmp_path):
    s, report = _with_subagent(tmp_path)
    assert_exact(s)

    agent = s.agents["agent-abc"]
    assert agent.role == "Explore"
    assert agent.parent_id == "main"
    assert agent.spawned_by_tool_call == "sp1"
    assert agent.isolation is SandboxKind.SHARED
    assert sizes(s, "agent-abc/0") == [
        ("hidden.Explore", "system_prompt", 1500),
        ("agent-abc/0.in0", "user_prompt", 90),
    ]

    (spawn,) = s.llm_calls["agent-abc/0"].gaps
    assert (spawn.on, spawn.kind, spawn.gap_s) == ("main/0", GapKind.SPAWN, pytest.approx(0.5))

    gaps = {g.kind: g for g in s.llm_calls["main/1"].gaps}
    assert (gaps[GapKind.OTHER].on, gaps[GapKind.OTHER].gap_s) == ("main/0", 0.0)   # no fixed wait
    assert (gaps[GapKind.JOIN].on, gaps[GapKind.JOIN].gap_s) == ("agent-abc/1", pytest.approx(0.2))

    assert s.tool_calls["sp1"].spawns_agent == "agent-abc"
    assert s.tool_calls["g1"].issued_by == "agent-abc/0"
    assert s.topological_order() == ["main/0", "agent-abc/0", "agent-abc/1", "main/1"]
    assert report.cache_read_above_structure == 0
    assert report.unanswered_tool_uses == 0


def test_worktree_isolation(tmp_path):
    s, _ = _with_subagent(tmp_path, isolation="worktree")
    assert s.agents["agent-abc"].isolation is SandboxKind.WORKTREE


def test_background_subagent_has_no_join(tmp_path):
    s, _ = _with_subagent(tmp_path, background=True)
    assert [g.kind for g in s.llm_calls["main/1"].gaps] == [GapKind.TOOL]
    assert s.tool_calls["sp1"].background


def test_parallel_subagents_share_hidden_prefix(tmp_path):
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
    for tool_use_id, start in (("sp1", 3.2), ("sp2", 3.3)):
        path = write(tmp_path / f"{tool_use_id}.jsonl", [
            user_text(start, "t" * 90, isSidechain=True),
            assistant(start + 2, f"{tool_use_id}-x1", [text("ok")], usage(90, 0, 1500, 50), isSidechain=True),
        ])
        subagents[tool_use_id] = (path, None)

    s, _ = build_session("s", main, subagents, config=CFG)
    assert_exact(s)

    first_segments = {s.llm_calls[f"sub-{t}/0"].input_segments[0] for t in ("sp1", "sp2")}
    assert first_segments == {"hidden.Explore"}

    joins = sorted(g.on for g in s.llm_calls["main/1"].gaps if g.kind is GapKind.JOIN)
    assert joins == ["sub-sp1/0", "sub-sp2/0"]


def test_missing_subagent_transcript_raises(tmp_path):
    main = write(tmp_path / "main.jsonl", [
        user_text(0, "x"),
        assistant(1, "m1", [tool_use("sp1", "Agent")], usage(1, 0, 100, 5)),
    ])
    with pytest.raises(IngestError, match="no subagent transcript"):
        build_session("s", main, config=CFG)


def test_roundtrip_after_ingest(tmp_path):
    s, _ = _with_subagent(tmp_path)
    back = loads(dumps(s))
    assert back.llm_calls == s.llm_calls
    assert back.segments == s.segments


# --------------------------------------------------------------------------- spawn outcomes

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
    s, report = build_session("s", main, config=CFG)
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
    s, report = build_session("s", main, {"sp1": (sub, "agent-abc")}, config=CFG)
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
    s, _ = build_session("s", main, {"sp1": (sub, None)}, config=CFG)
    assert_exact(s)
    assert all(g.kind is not GapKind.JOIN for call in s.llm_calls.values() for g in call.gaps)
