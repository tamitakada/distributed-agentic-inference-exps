"""Structural and consistency checks for a Session.

``validate(session)`` never raises. It returns a list of Issues so ingest can
report problems across thousands of sessions and decide what to drop.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from .model import Session


class Severity(str, Enum):
    ERROR       = "error"           # the session cannot be replayed correctly
    WARNING     = "warning"         # replayable, but fidelity may suffer


@dataclass(frozen=True)
class Issue:
    severity    : Severity
    code        : str
    message     : str
    ref         : str | None = None # id of the offending object


def validate(session: Session, *, token_tolerance: float = 0.02, token_slack: int = 64) -> list[Issue]:
    """Check a session.

    token_tolerance / token_slack: a llm_call's segment total may differ from
    its recorded prompt tokens by max(token_slack, token_tolerance * recorded)
    before a warning is raised.
    """
    issues: list[Issue] = []
    err = lambda code, msg, ref=None: issues.append(Issue(Severity.ERROR, code, msg, ref))
    warn = lambda code, msg, ref=None: issues.append(Issue(Severity.WARNING, code, msg, ref))

    # --- segments -------------------------------------------------------------
    for s in session.segments.values():
        if s.tokens < 0:
            err("segment.negative_tokens", f"segment has {s.tokens} tokens", s.id)
        elif s.tokens == 0:
            warn("segment.empty", "segment has 0 tokens", s.id)

    # --- agents ---------------------------------------------------------------
    mains = [a for a in session.agents.values() if a.parent_id is None]
    if len(mains) != 1:
        err("agent.main_count", f"expected exactly 1 root agent, found {len(mains)}")
    
    for a in session.agents.values():
        if a.parent_id is not None and a.parent_id not in session.agents:
            err("agent.unknown_parent", f"parent {a.parent_id!r} not found", a.id)
        if a.spawned_by_tool_call is not None and a.spawned_by_tool_call not in session.tool_calls:
            err("agent.unknown_spawn_call", f"tool call {a.spawned_by_tool_call!r} not found", a.id)
        if a.parent_id is not None and a.spawned_by_tool_call is None:
            warn("agent.no_spawn_call", "subagent is not linked to a spawning tool call", a.id)

    # --- llm_calls -------------------------------------------------------------
    by_agent: dict[str, list[int]] = defaultdict(list)
    for r in session.llm_calls.values():
        if r.agent_id not in session.agents:
            err("llm_call.unknown_agent", f"agent {r.agent_id!r} not found", r.id)
        by_agent[r.agent_id].append(r.seq)

        if not r.input_segments:
            err("llm_call.empty_prompt", "llm_call has no input segments", r.id)
        if len(set(r.input_segments)) != len(r.input_segments):
            err("llm_call.duplicate_segment", "a segment appears twice in one prompt", r.id)
        for sid in r.input_segments:
            if sid not in session.segments:
                err("llm_call.unknown_segment", f"segment {sid!r} not found", r.id)
        if r.output_segment is not None and r.output_segment not in session.segments:
            err("llm_call.unknown_output_segment", f"segment {r.output_segment!r} not found", r.id)
        if r.output_tokens < 0:
            err("llm_call.negative_output", f"output_tokens={r.output_tokens}", r.id)

        for d in r.gaps:
            if d.on not in session.llm_calls:
                err("dep.unknown_llm_call", f"depends on unknown llm_call {d.on!r}", r.id)
            elif d.on == r.id:
                err("dep.self", "llm_call depends on itself", r.id)
            if d.gap_s < 0:
                err("dep.negative_gap", f"gap of {d.gap_s}s on {d.on!r}", r.id)

        if r.recorded_start is not None and r.recorded_end is not None and r.recorded_end < r.recorded_start:
            warn("llm_call.end_before_start", "recorded_end precedes recorded_start", r.id)

        if r.recorded is not None and all(s in session.segments for s in r.input_segments):
            have, want = session.prompt_tokens(r.id), r.recorded.prompt_tokens
            if abs(have - want) > max(token_slack, token_tolerance * want):
                warn("llm_call.token_mismatch", f"segments sum to {have}, recorded prompt is {want}", r.id)

    for agent_id, seqs in by_agent.items():
        if sorted(seqs) != list(range(len(seqs))):
            err("agent.bad_seq", f"llm_call seqs are not 0..{len(seqs) - 1}: {sorted(seqs)[:10]}", agent_id)
    for a in session.agents.values():
        if a.id not in by_agent:
            warn("agent.no_llm_calls", "agent has no llm_calls", a.id)

    # Within an agent and epoch, context should only grow: each llm_call's prompt
    # starts with the previous llm_call's prompt. A violation isn't fatal
    # (Claude Code can rewrite context), but it costs prefix-cache hits, so flag it.
    for agent_id in by_agent:
        prev = None
        for r in session.llm_calls_of(agent_id):
            if prev is not None and prev.context_epoch == r.context_epoch:
                n = len(prev.input_segments)
                if r.input_segments[:n] != prev.input_segments:
                    warn("llm_call.non_append_context",
                         f"prompt does not extend previous llm_call {prev.id!r} in the same epoch", r.id)
            prev = r

    # --- tool calls -----------------------------------------------------------
    for tc in session.tool_calls.values():
        if tc.issued_by not in session.llm_calls:
            err("tool.unknown_issuer", f"issuing llm_call {tc.issued_by!r} not found", tc.id)
        if tc.result_segment is not None and tc.result_segment not in session.segments:
            err("tool.unknown_result_segment", f"segment {tc.result_segment!r} not found", tc.id)
        if tc.spawns_agent is not None and tc.spawns_agent not in session.agents:
            err("tool.unknown_spawned_agent", f"agent {tc.spawns_agent!r} not found", tc.id)
        if tc.recorded_duration_s is not None and tc.recorded_duration_s < 0:
            err("tool.negative_duration", f"duration {tc.recorded_duration_s}s", tc.id)

    # --- DAG ------------------------------------------------------------------
    if not any(i.code.startswith("dep.unknown") for i in issues):
        try:
            session.topological_order()
        except ValueError as e:
            err("dag.cycle", str(e))
    if session.llm_calls and not session.roots():
        err("dag.no_roots", "no llm_call without dependencies")

    return issues


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity is Severity.ERROR]
