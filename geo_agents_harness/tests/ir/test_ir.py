from dataclasses import replace

import pytest

from replay.ir import (
    Gap, GapKind, LLMCall, Segment, SegmentKind, Session, errors, loads, dumps,
    scale_tokens, validate,
)


# ---- model -------------------------------------------------------------------

def test_fixture_is_valid(session):
    issues = validate(session)
    assert issues == [], issues


def test_prompt_tokens_match_recorded(session):
    for r in session.llm_calls.values():
        assert session.prompt_tokens(r.id) == r.recorded.prompt_tokens, r.id


def test_topological_order_respects_gaps(session):
    order = session.topological_order()
    pos = {rid: i for i, rid in enumerate(order)}
    for r in session.llm_calls.values():
        for d in r.gaps:
            assert pos[d.on] < pos[r.id]
    assert order == ["m0", "m1", "x0", "x1", "m2", "m3"]


def test_roots_and_children(session):
    assert [r.id for r in session.roots()] == ["m0"]
    assert session.children()["m1"] == ["x0"]


def test_shared_prefix_pairs(session):
    pairs = {rid: (prev, tok) for rid, prev, tok in session.iter_shared_prefix_pairs()}
    assert pairs["m1"] == ("m0", 12120)
    assert pairs["x1"] == ("x0", 1590)
    assert pairs["m3"] == ("m2", 13160)
    # x0 shares nothing with main-agent llm_calls (different system prompt)
    assert "x0" not in pairs


def test_shared_prefix_matches_recorded_cache_reads(session):
    # In this fixture every follow-up hit the cache on its full shared prefix,
    # so structural sharing should equal the recorded cache_read counts.
    for rid, _, tok in session.iter_shared_prefix_pairs():
        assert tok == session.llm_calls[rid].recorded.cache_read_input_tokens, rid


def test_duplicate_ids_rejected(session):
    with pytest.raises(ValueError, match="duplicate segment"):
        session.add_segment(Segment("sys", SegmentKind.SYSTEM_PROMPT, 1))


# ---- validation --------------------------------------------------------------

def _codes(s):
    return {i.code for i in validate(s)}


def test_detects_cycle(session):
    session.llm_calls["m0"] = replace(session.llm_calls["m0"], gaps=(Gap("m3", GapKind.OTHER, 0),))
    assert "dag.cycle" in _codes(session)


def test_detects_unknown_segment_and_dep(session):
    session.llm_calls["m1"] = replace(
        session.llm_calls["m1"],
        input_segments=("sys", "nope"),
        gaps=(Gap("ghost", GapKind.TOOL, 1),),
    )
    codes = _codes(session)
    assert {"llm_call.unknown_segment", "dep.unknown_llm_call"} <= codes


def test_detects_negative_gap(session):
    session.llm_calls["m1"] = replace(session.llm_calls["m1"], gaps=(Gap("m0", GapKind.TOOL, -1),))
    assert "dep.negative_gap" in _codes(session)


def test_detects_bad_seq(session):
    session.llm_calls["m3"] = replace(session.llm_calls["m3"], seq=7)
    assert "agent.bad_seq" in _codes(session)


def test_warns_on_token_mismatch(session):
    session.segments["r_bash"] = replace(session.segments["r_bash"], tokens=5000)
    issues = validate(session)
    assert "llm_call.token_mismatch" in {i.code for i in issues}
    assert errors(issues) == []  # a warning, not an error


def test_warns_on_non_append_context(session):
    m2 = session.llm_calls["m2"]
    session.llm_calls["m2"] = replace(m2, input_segments=("sys", "tools", "u0", "a1", "r_agent"))
    assert "llm_call.non_append_context" in _codes(session)


def test_non_append_allowed_across_compaction(session):
    session.add_segment(Segment("summary", SegmentKind.COMPACTION_SUMMARY, 900))
    m3 = session.llm_calls["m3"]
    session.llm_calls["m3"] = replace(m3, input_segments=("sys", "tools", "summary", "u1"), context_epoch=1,
                                     recorded=None)
    assert "llm_call.non_append_context" not in _codes(session)


def test_requires_single_root_agent(session):
    from replay.ir import Agent
    session.add_agent(Agent("Z", "main"))
    assert "agent.main_count" in _codes(session)


# ---- scaling -----------------------------------------------------------------

def test_scale_preserves_structure(session):
    half = scale_tokens(session, 0.5)
    assert validate(half, token_slack=8) == []
    for r in session.llm_calls.values():
        assert half.llm_calls[r.id].input_segments == r.input_segments
        assert half.llm_calls[r.id].gaps == r.gaps
    assert half.segments["tools"].tokens == 4500
    assert half.llm_calls["x1"].output_tokens == 225
    assert half.metadata["token_scale"] == {"input": 0.5, "output": 0.5}
    # the original is untouched
    assert session.segments["tools"].tokens == 9000


def test_scale_preserves_hit_ratio(session):
    tiny = scale_tokens(session, 0.1)
    for (rid, _, tok), (_, _, tok_s) in zip(session.iter_shared_prefix_pairs(), tiny.iter_shared_prefix_pairs()):
        full = session.prompt_tokens(rid)
        full_s = tiny.prompt_tokens(rid)
        assert abs(tok / full - tok_s / full_s) < 0.01, rid


def test_scale_min_tokens_and_composition(session):
    s = scale_tokens(session, 0.001)
    assert all(seg.tokens >= 1 for seg in s.segments.values())
    s2 = scale_tokens(scale_tokens(session, 0.5), 0.5, output_scale=0.2)
    assert s2.metadata["token_scale"] == {"input": 0.25, "output": 0.1}


def test_scale_rejects_bad_factor(session):
    with pytest.raises(ValueError):
        scale_tokens(session, 0)


# ---- serde -------------------------------------------------------------------

def test_roundtrip(session):
    back = loads(dumps(session))
    assert back.segments == session.segments
    assert back.agents == session.agents
    assert back.llm_calls == session.llm_calls
    assert back.tool_calls == session.tool_calls
    assert validate(back) == []


def test_output_estimated_roundtrip_and_default(session):
    assert session.llm_calls["m0"].output_estimated is False

    session.llm_calls["x0"] = replace(session.llm_calls["x0"], output_estimated=True)
    back = loads(dumps(session))
    assert back.llm_calls["x0"].output_estimated is True


def test_files_without_output_estimated_still_load(session):
    import json
    d = json.loads(dumps(session))
    for call in d["llm_calls"]:
        del call["output_estimated"]

    back = loads(json.dumps(d))
    assert all(not c.output_estimated for c in back.llm_calls.values())


def test_roundtrip_file(session, tmp_path):
    from replay.ir import load, save
    p = tmp_path / "s.json"
    save(session, p)
    assert load(p).llm_calls == session.llm_calls


def test_rejects_unknown_format_version(session):
    import json
    d = json.loads(dumps(session))
    d["format_version"] = 99
    with pytest.raises(ValueError, match="format_version"):
        loads(json.dumps(d))
