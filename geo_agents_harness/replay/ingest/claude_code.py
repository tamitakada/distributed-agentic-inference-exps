"""Parse a validated Claude Code session into an IR Session.

build_session() first runs validate.py, which raises IngestError for an invalid
session; the parsing below assumes valid input and raises nothing. Ingest is
offline: every transcript is read in full first, then each call's sizes, gaps
and links are worked out by looking ahead.

Calls
-----
A streamed response spans several ``assistant`` lines sharing ``message.id``;
they form one call. The ``user`` and ``attachment`` lines before it are its new
input. Their content only decides what the call waited for (a human prompt,
tool results, subagents) and feeds the subagent output estimate
(output_estimate.py); prompt sizes come from recorded usage.

Prompts
-------
The replay sends synthetic tokens, so only which tokens repeat an earlier
prompt matters: that is what a serving engine serves from its prefix cache.
Call k's prompt is the first N tokens of a donor prompt, where N is its
recorded cache_read, then a fresh segment for the rest of its recorded prompt
(``input + cache_read + cache_creation``). The donor is the nearest call that
call k waits on, directly or through other calls, whose prompt has at least N
tokens, so the engine has seen it when call k arrives. Without one, the N
tokens were cached before the session (e.g. by an earlier session) and come
from the session's WARM segment, which the replay pre-loads. Segments that a
later prompt cuts into are split at the cut.

Gaps
----
A call waits on the previous call of its agent (HUMAN when it has a typed
prompt, TOOL when it has tool results, else OTHER), on subagents it joins
(JOIN), and a subagent's first call waits on the call that spawned it (SPAWN).
Claude Code runs a tool as soon as its tool_use block has streamed, so a TOOL
or SPAWN gap can come out negative: it is 0.

Subagents
---------
A spawn is an Agent/Task tool_use; its tool_result decides how it is modeled:

* ``is_error``: it never ran; no subagent.
* foreground: the parent call receiving the tool_result waits on the
  subagent's last call (JOIN).
* background (``run_in_background``, or status ``async_launched``): the parent
  call receiving the matching ``<task-notification>`` waits on it, if any.

A subagent's lines come from its dedicated transcript when there is one
(whether it agrees with an inline copy is checked by scripts/filter_swechat.py).
Otherwise they come from ``agent_progress`` lines in the parent transcript
(older Claude Code), which stop before the final call; that call is added from
the parent's tool_result (``toolUseResult.usage``).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..ir import Agent, Gap, GapKind, LLMCall, Segment, SegmentKind, Session, ToolCall
from .output_estimate import subagent_outputs, wrapper_overhead
from .transcript import (
    ContentKind, IngestError, call_record, call_times, compacted, is_background, message, new_content,
    notified_agents, raw_gaps, role, spawn_outcomes, spawns, split_calls, subagent_lines, tool_uses,
)
from .validate import ValidSession, validate_session

__all__ = ["IngestError", "IngestReport", "build_session", "parse_session"]


@dataclass
class IngestReport:
    """Stats from parsing a single session's transcript"""

    calls                       : int       = 0     # total num LLM calls across all agents
    prompt_tokens               : int       = 0     # total num prompt tokens across all LLM calls
    warm_prefix_tokens          : int       = 0     # size of the warm prefix: cache read that no earlier call in the session wrote
    warm_calls                  : int       = 0     # calls whose cached tokens come from the warm prefix
    tools_overlapping_stream    : int       = 0     # tool/spawn gaps that are 0: the tool finished before the call's stream ended
    unanswered_tool_uses        : int       = 0
    failed_launches             : int       = 0     # total spawns whose tool_result is error: never ran
    background_subagents        : int       = 0     # num distinct subagents executed asynchronously
    dedicated_subagents         : int       = 0     # num distinct subagents with dedicated transcripts available
    inline_subagents            : int       = 0     # num distinct subagents with transcripts embedded in parent
    estimated_outputs           : int       = 0     # subagent calls whose output_tokens is an estimate
    wrapper_overhead_tokens     : float     = 0.0   # fitted per new piece, used for estimate (a)
    calibration_steps           : int       = 0     # main-agent steps the overhead was fitted on
    depth                       : int       = 0     # deepest subagent level: 0 = main agent only, 1 = its subagents, ...
    skipped_lines               : Counter   = field(default_factory=Counter)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "skipped_lines"}
        d["skipped_lines"] = dict(self.skipped_lines)
        return d


def build_session(session_id: str, main: str | Path,
                  subagents: dict[str, tuple[str | Path, str | None]] | None = None, *,
                  source: str = "", metadata: dict | None = None) -> tuple[Session, IngestReport]:
    """Build a Session from a main transcript and its subagent transcripts.

    subagents: spawn tool_use_id -> (transcript path, agent id or None), for
    subagents with dedicated transcripts. With no agent id, the subagent is
    named ``sub-{tool_use_id}``. Other spawns are rebuilt from inline records in
    the parent transcript.

    Raises IngestError if the session is invalid (see validate.py).
    """
    return parse_session(session_id, validate_session(main, subagents), source=source, metadata=metadata)


def parse_session(session_id: str, valid: ValidSession, *, source: str = "",
                  metadata: dict | None = None) -> tuple[Session, IngestReport]:
    """Build a Session from transcripts that passed validation (validate.check_session)."""
    report = IngestReport(skipped_lines=Counter(valid.skipped))
    session = Session(id=session_id, source=source, metadata=dict(metadata or {}))

    overhead = 0.0
    if valid.needs_estimates:
        overhead, steps = wrapper_overhead(split_calls(valid.main_lines, Counter()))
        report.wrapper_overhead_tokens = overhead
        report.calibration_steps = steps

    _add_agent(session, report, "main", "main", valid.main_lines, valid.subagents, overhead=overhead)
    _build_prompts(session, report)

    versions = Counter(line["version"] for line in valid.main_lines if isinstance(line.get("version"), str))
    cwd = next((line["cwd"] for line in valid.main_lines if isinstance(line.get("cwd"), str)), None)
    session.metadata.setdefault("claude_code_version", versions.most_common(1)[0][0] if versions else None)
    session.metadata.setdefault("cwd", cwd)
    session.metadata["ingest"] = report.as_dict()
    return session, report


# --------------------------------------------------------------------------- agents

def _add_agent(session: Session, report: IngestReport, agent_id: str, agent_role: str,
               lines: list[dict], subagents: dict[str, tuple[list[dict], str]], *,
               parent_id: str | None = None, spawn: dict | None = None,
               spawn_call_id: str | None = None, spawn_end: float | None = None,
               final_usage: object = None, overhead: float = 0.0, depth: int = 0) -> None:
    """Add one agent, its calls, its tool calls and (recursively) its subagents.

    Each call gets one fresh segment, ``{call id}.in``, for the prompt tokens it
    didn't read from cache; _build_prompts() puts the cached part in front later.

    depth: 0 for the main agent, 1 for its subagents, and so on.
    subagents: spawn tool_use_id -> (transcript lines, agent id), for the whole session.
    final_usage: for a subagent, the final call's usage from the parent's tool result.
    """
    report.depth = max(report.depth, depth)
    calls = split_calls(lines, report.skipped_lines)
    session.add_agent(Agent(
        id=agent_id,
        role=agent_role,
        parent_id=parent_id,
        spawned_by_tool_call=(spawn or {}).get("id"),
        model=message(calls[0][1][0]).get("model"),
    ))

    ids = [f"{agent_id}/{k}" for k in range(len(calls))]
    records = [call_record(out) for _, out in calls]
    contents = [new_content(inp) for inp, _ in calls]
    starts, ends = call_times(calls)

    outputs = [r.output_tokens for r in records]
    estimated = [False] * len(calls)
    if parent_id is not None:
        # For estimate (a): call k's prompt grew from call k-1's.
        appends = [k > 0 and not compacted(calls[k][0]) and records[k].prompt_tokens >= records[k - 1].prompt_tokens
                   for k in range(len(calls))]
        outputs, estimated = subagent_outputs(calls, records, appends, final_usage, overhead)
        report.estimated_outputs += sum(estimated)

    joins, background_done, spawned = _add_subagents(session, report, agent_id, lines, calls, ids, ends,
                                                     subagents, overhead, depth)

    answered = set()                                 # tool_use_ids with a tool_result
    results: dict[str, float | None] = {}            # tool_use_id -> the result's timestamp
    for k, cid in enumerate(ids):
        fresh = records[k].prompt_tokens - records[k].cache_read_input_tokens
        if fresh > 0:
            session.add_segment(Segment(f"{cid}.in", SegmentKind.FRESH, fresh))

        for kind, t, tool_use_id in contents[k]:
            if kind is ContentKind.TOOL_RESULT and tool_use_id:
                answered.add(tool_use_id)
                results[tool_use_id] = t

        notified = [background_done[a] for a in notified_agents(calls[k][0]) if a in background_done]
        gaps = raw_gaps(k, ids, contents[k], starts, ends, joins, notified, spawn_call_id, spawn_end)
        session.add_llm_call(LLMCall(
            id=cid,
            agent_id=agent_id,
            seq=k,
            input_segments=(),                       # set by _build_prompts()
            output_tokens=outputs[k],
            gaps=tuple(_gap(report, *g) for g in gaps),
            recorded=records[k],
            recorded_start=starts[k],
            recorded_end=ends[k],
            model=message(calls[k][1][0]).get("model"),
            output_estimated=estimated[k],
        ))
        report.calls += 1
        report.prompt_tokens += records[k].prompt_tokens

    for (_, out), cid, end in zip(calls, ids, ends):
        for tool_use in tool_uses(out):
            if tool_use["id"] not in answered:
                report.unanswered_tool_uses += 1

            result_ts = results.get(tool_use["id"])
            session.add_tool_call(ToolCall(
                id=tool_use["id"],
                name=str(tool_use.get("name")),
                issued_by=cid,
                input=tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {},
                recorded_duration_s=max(0.0, result_ts - end) if result_ts is not None and end is not None else None,
                spawns_agent=spawned.get(tool_use["id"]),
                background=tool_use["id"] in spawned and tool_use["id"] not in joins,
            ))


def _add_subagents(session: Session, report: IngestReport, agent_id: str, lines: list[dict],
                   calls: list[tuple[list[dict], list[dict]]], ids: list[str], ends: list[float | None],
                   subagents: dict[str, tuple[list[dict], str]], overhead: float, depth: int
                   ) -> tuple[dict, dict, dict[str, str]]:
    """Add the subagents an agent spawned. The agent waits on a subagent's last call:

    foreground: at the call receiving the spawn's tool_result (joins, by tool_use_id)
    background: at the call receiving its <task-notification> (background_done, by agentId)

    Returns (joins, background_done, spawned: tool_use_id -> subagent id).
    """
    outcomes = spawn_outcomes(lines)
    joins: dict[str, tuple[str, float | None]] = {}
    background_done: dict[str, tuple[str, float | None]] = {}
    spawned: dict[str, str] = {}
    for k, spawn in spawns(calls):
        outcome = outcomes.get(spawn["id"], {})
        if outcome.get("errored"):
            report.failed_launches += 1
            continue

        sub_lines, sub_id, dedicated = subagent_lines(lines, spawn, outcome, subagents)
        if dedicated:
            report.dedicated_subagents += 1
        else:
            report.inline_subagents += 1

        _add_agent(session, report, sub_id, role(spawn), sub_lines, subagents, parent_id=agent_id, spawn=spawn,
                   spawn_call_id=ids[k], spawn_end=ends[k], final_usage=outcome.get("usage"),
                   overhead=overhead, depth=depth + 1)
        spawned[spawn["id"]] = sub_id
        last = session.llm_calls_of(sub_id)[-1]
        if is_background(spawn, outcome):
            report.background_subagents += 1
            background_done[outcome.get("agent_id") or sub_id] = (last.id, last.recorded_end)
        else:
            joins[spawn["id"]] = (last.id, last.recorded_end)

    return joins, background_done, spawned


def _gap(report: IngestReport, on: str, kind: GapKind, start: float | None, prev_end: float | None) -> Gap:
    """A gap from prev_end to start. Validation guarantees only a TOOL or SPAWN
    gap can be negative: the tool finished before its call did, so it is 0."""
    if start is None or prev_end is None:
        return Gap(on, kind, 0.0)

    if start < prev_end:
        report.tools_overlapping_stream += 1
        return Gap(on, kind, 0.0)

    return Gap(on, kind, start - prev_end)


# --------------------------------------------------------------------------- prompts

def _donor(session: Session, call_id: str, need: int) -> str | None:
    """The nearest call that call_id waits on, directly or through other calls,
    whose prompt has at least `need` tokens; None if there is none."""
    seen = set()
    queue = deque(g.on for g in session.llm_calls[call_id].gaps)
    while queue:
        cid = queue.popleft()
        if cid in seen:
            continue

        seen.add(cid)
        call = session.llm_calls[cid]
        if call.recorded.prompt_tokens >= need:
            return cid

        queue.extend(g.on for g in call.gaps)

    return None


def _truncate(ranges: list[tuple[str, int, int]], tokens: int) -> list[tuple[str, int, int]]:
    """The first `tokens` tokens of a prompt given as (owner, start, end) ranges."""
    out = []
    for owner, start, end in ranges:
        if tokens <= 0:
            break

        take = min(end - start, tokens)
        out.append((owner, start, start + take))
        tokens -= take

    return out


def _build_prompts(session: Session, report: IngestReport) -> None:
    """Give every call its input segments (see "Prompts" above).

    A prompt is worked out first as ranges of token streams: each call's fresh
    segment is one stream (owner: the call id) and the warm prefix is another
    (owner: "warm"). Then each stream is split at every point a range starts or
    ends, and each prompt becomes the list of pieces its ranges cover.
    """
    ranges: dict[str, list[tuple[str, int, int]]] = {}
    for cid in session.topological_order():
        call = session.llm_calls[cid]
        need = call.recorded.cache_read_input_tokens
        prefix = []
        if need > 0:
            donor = _donor(session, cid, need)
            if donor is None:
                report.warm_prefix_tokens = max(report.warm_prefix_tokens, need)
                report.warm_calls += 1
                prefix = [("warm", 0, need)]
            else:
                prefix = _truncate(ranges[donor], need)

        fresh = call.recorded.prompt_tokens - need
        ranges[cid] = prefix + ([(cid, 0, fresh)] if fresh > 0 else [])

    if report.warm_prefix_tokens:
        session.add_segment(Segment("warm", SegmentKind.WARM, report.warm_prefix_tokens))

    # Split each stream at every cut a prompt makes in it.
    cuts: dict[str, set[int]] = {}
    for prompt in ranges.values():
        for owner, start, end in prompt:
            cuts.setdefault(owner, set()).update((start, end))

    pieces: dict[str, tuple[list[int], list[str]]] = {}     # owner -> (sorted cuts, piece segment ids)
    for owner, points in cuts.items():
        base = "warm" if owner == "warm" else f"{owner}.in"
        segment = session.segments[base]
        points = sorted(points | {0, segment.tokens})
        if len(points) == 2:
            pieces[owner] = (points, [base])
            continue

        del session.segments[base]
        ids = []
        for i, (start, end) in enumerate(zip(points, points[1:])):
            ids.append(session.add_segment(Segment(f"{base}.{i}", segment.kind, end - start)).id)

        pieces[owner] = (points, ids)

    for cid, prompt in ranges.items():
        segments = []
        for owner, start, end in prompt:
            points, ids = pieces[owner]
            segments += ids[bisect_left(points, start):bisect_left(points, end)]

        session.llm_calls[cid] = replace(session.llm_calls[cid], input_segments=tuple(segments))
