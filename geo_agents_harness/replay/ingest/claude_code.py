"""Build an IR Session directly from Claude Code JSONL transcripts.

Ingest is offline: every transcript of a session is read in full first, so each
call's sizes, gaps and links are worked out by looking ahead in the line list,
and the IR objects are created once with everything they need.

Transcript lines used
---------------------
* ``user`` lines: prompt text, ``tool_result`` blocks, and text Claude Code
  inserted (``isMeta: true``, or text starting with ``<system-reminder>`` etc.).
* ``assistant`` lines: model output. One API response can span several lines
  sharing ``message.id``; they form one call. ``model == "<synthetic>"`` marks
  local error messages that never reached the API, and those lines are skipped.
* ``system`` lines with ``subtype: "compact_boundary"`` and user lines with
  ``isCompactSummary: true`` mark a context compaction.
* ``attachment`` lines: content attached to the prompt (files, reminders).

How prompts are built
---------------------
1. Every call's segments sum exactly to its recorded usage
   (``input + cache_read + cache_creation``).
2. For call k, ``growth = prompt_k - prompt_{k-1}`` is split into call k-1's
   output coming back into context (at most its ``output_tokens``) and the new
   content since call k-1, which shares the rest in proportion to its
   character counts.
3. Growth well beyond what the new content could explain goes into a PADDING
   segment instead of inflating a known piece.
4. The hidden prefix (system prompt + tool definitions) is whatever the first
   call holds beyond its visible content. It is one segment per agent role,
   reused by later subagents of the same role when it fits.
5. A compaction, or a prompt that shrinks without one (a "rewrite"), starts a
   new context epoch.

Character counts only split known totals; they never set a total.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..ir import (
    Agent, Gap, GapKind, LLMCall, LLMCallRecord, SandboxKind, Segment, SegmentKind, Session, ToolCall,
)

SPAWN_TOOLS = {"Task", "Agent"}
USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")

# Size stand-in for an image block, in characters (converted to tokens like text).
IMAGE_CHARS = 5000

# Text that Claude Code inserts into user messages rather than the user typing it.
INJECTED_PREFIXES = ("<system-reminder>", "<command-", "<local-command-", "Caveat:")


class IngestError(ValueError):
    """The transcript can't be turned into a replayable session."""


@dataclass
class IngestConfig:
    chars_per_token: float = 3.5

    # Growth beyond the new content's estimated size goes into a PADDING segment
    # when it exceeds max(padding_min_tokens, padding_ratio * estimate).
    padding_min_tokens: int = 32
    padding_ratio: float = 0.25

    # Allowed recorded cache_read above the structural shared prefix before a
    # call is counted in IngestReport.cache_read_above_structure.
    cache_check_slack: int = 64


@dataclass
class IngestReport:
    calls: int = 0
    prompt_tokens: int = 0
    hidden_tokens: int = 0
    padding_tokens: int = 0
    injected_tokens: int = 0
    compactions: int = 0
    rewrites: int = 0                       # context shrank with no compaction marker
    clipped_gaps: int = 0                   # negative recorded gaps set to 0
    unanswered_tool_uses: int = 0
    cache_read_above_structure: int = 0
    skipped_lines: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "skipped_lines"}
        d["skipped_lines"] = dict(self.skipped_lines)
        return d


# --------------------------------------------------------------------------- reading lines

def read_lines(path: str | Path, skipped: Counter, *, is_subagent: bool = False) -> list[dict]:
    """All usable JSON lines of a transcript, in order.

    Any line that isn't a JSON object rejects the transcript: a lost line could
    be a prompt, a tool result or part of a call, which would skew the session.

    In a main transcript, ``isSidechain`` lines belong to a subagent written
    inline (an older format) and are skipped. In a subagent transcript every
    line is a sidechain line, so they are kept.
    """
    lines = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue

            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None

            if not isinstance(obj, dict):
                raise IngestError(f"{Path(path).name}: line {number} is not a JSON object")

            if obj.get("isSidechain") and not is_subagent:
                skipped["sidechain"] += 1
            elif obj.get("type") == "assistant" and _message(obj).get("model") == "<synthetic>":
                skipped["synthetic"] += 1
            else:
                lines.append(obj)

    return lines


def split_calls(lines: list[dict], skipped: Counter) -> list[tuple[list[dict], list[dict]]]:
    """Group lines into API calls.

    Each call is ``(input_lines, assistant_lines)``: the lines since the previous
    call, and the call's own assistant lines (several when streamed).
    """
    calls = []
    pending = []
    for line in lines:
        if line.get("type") != "assistant":
            pending.append(line)
            continue

        if calls and _call_key(calls[-1][1][-1]) == _call_key(line):
            calls[-1][1].append(line)
        else:
            calls.append((pending, [line]))
            pending = []

    if pending:
        skipped["trailing_lines"] += len(pending)

    return calls


def _message(line: dict) -> dict:
    return line.get("message") or {}


def _call_key(line: dict) -> str:
    return _message(line).get("id") or line.get("requestId") or line.get("uuid") or ""


def _ts(line: dict) -> float | None:
    value = line.get("timestamp")
    if not isinstance(value, str) or not value:
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _last_ts(lines: list[dict]) -> float | None:
    stamps = [t for t in map(_ts, lines) if t is not None]
    return stamps[-1] if stamps else None


def _chars(content: object) -> int:
    """Characters in a message or tool_result content (string or list of blocks)."""
    if content is None:
        return 0

    if isinstance(content, str):
        return len(content)

    if not isinstance(content, list):
        return len(json.dumps(content))

    total = 0
    for block in content:
        if isinstance(block, str):
            total += len(block)
        elif isinstance(block, dict) and block.get("type") == "image":
            total += IMAGE_CHARS
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            total += len(block["text"])
        elif isinstance(block, dict):
            total += _chars(block.get("content"))

    return total


def _text_kind(text: str, is_meta: bool) -> SegmentKind:
    if is_meta or text.lstrip().startswith(INJECTED_PREFIXES):
        return SegmentKind.INJECTED

    return SegmentKind.USER_PROMPT


def new_content(input_lines: list[dict]) -> list[tuple[SegmentKind, int, float | None, str | None]]:
    """What a call's prompt gained since the previous call, in order.

    Each entry is ``(kind, chars, timestamp, tool_use_id)``; tool_use_id is set
    only for tool results.
    """
    content = []
    for line in input_lines:
        ts = _ts(line)
        if line.get("type") == "attachment":
            content.append((SegmentKind.INJECTED, _chars(line.get("attachment")), ts, None))
            continue

        if line.get("type") != "user":
            continue

        body = _message(line).get("content")
        is_meta = bool(line.get("isMeta"))
        if line.get("isCompactSummary"):
            content.append((SegmentKind.COMPACTION_SUMMARY, _chars(body), ts, None))
        elif isinstance(body, str):
            content.append((_text_kind(body, is_meta), len(body), ts, None))
        elif isinstance(body, list):
            for block in body:
                if not isinstance(block, dict):
                    continue

                if block.get("type") == "tool_result":
                    content.append((SegmentKind.TOOL_RESULT, _chars(block.get("content")), ts,
                                    block.get("tool_use_id")))
                elif block.get("type") == "text":
                    text = block.get("text") or ""
                    content.append((_text_kind(text, is_meta), len(text), ts, None))
                elif block.get("type") == "image":
                    content.append((SegmentKind.USER_PROMPT, IMAGE_CHARS, ts, None))

    return content


def _compacted(input_lines: list[dict]) -> bool:
    return any(
        (line.get("type") == "system" and line.get("subtype") == "compact_boundary")
        or line.get("isCompactSummary")
        for line in input_lines
    )


def _tool_uses(assistant_lines: list[dict]) -> list[dict]:
    return [
        block
        for line in assistant_lines
        for block in _message(line).get("content") or []
        if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id")
    ]


def _record(assistant_lines: list[dict], call_id: str) -> LLMCallRecord:
    """Usage of a call: the last streamed line that carries usage has the final counts."""
    usage = {}
    for line in assistant_lines:
        if _message(line).get("usage"):
            usage = _message(line)["usage"]

    if not all(isinstance(usage.get(f), int) for f in USAGE_FIELDS):
        raise IngestError(f"call {call_id}: usage is missing fields")

    return LLMCallRecord(**{f: usage[f] for f in USAGE_FIELDS})


# --------------------------------------------------------------------------- token splitting

def estimate_tokens(chars: int, cfg: IngestConfig) -> int:
    if chars <= 0:
        return 1

    return max(1, math.ceil(chars / cfg.chars_per_token))


def allocate(weights: list[int], total: int) -> list[int]:
    """Split ``total`` into integers proportional to ``weights`` (largest remainder).

    The result sums to ``total``, or is all zeros when total <= 0.
    """
    if total <= 0 or not weights:
        return [0] * len(weights)

    if sum(weights) <= 0:
        weights = [1] * len(weights)

    raw = [total * w / sum(weights) for w in weights]
    out = [math.floor(x) for x in raw]
    short = total - sum(out)
    by_remainder = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in by_remainder[:short]:
        out[i] += 1

    return out


def _add_segment(session: Session, report: IngestReport, sid: str, kind: SegmentKind, tokens: int) -> str:
    session.add_segment(Segment(sid, kind, tokens))
    if kind is SegmentKind.PADDING:
        report.padding_tokens += tokens
    elif kind is SegmentKind.INJECTED:
        report.injected_tokens += tokens

    return sid


def _add_content(session: Session, report: IngestReport, cfg: IngestConfig, prefix: str,
                 content: list[tuple], total: int, results: dict[str, tuple[str, float | None]]) -> list[str]:
    """Create segments for ``content`` that sum to exactly ``total`` tokens.

    Tool-result segments are recorded in ``results`` (tool_use_id -> segment id, ts).
    """
    if total <= 0:
        return []

    if not content:
        return [_add_segment(session, report, f"{prefix}.pad", SegmentKind.PADDING, total)]

    estimates = [estimate_tokens(chars, cfg) for _, chars, _, _ in content]
    excess = total - sum(estimates)
    ids = []
    if excess > max(cfg.padding_min_tokens, cfg.padding_ratio * sum(estimates)):
        ids.append(_add_segment(session, report, f"{prefix}.pad", SegmentKind.PADDING, excess))
        sizes = estimates
    else:
        sizes = allocate(estimates, total)

    for i, ((kind, _, ts, tool_use_id), tokens) in enumerate(zip(content, sizes)):
        if tokens <= 0:
            continue

        sid = _add_segment(session, report, f"{prefix}.in{i}", kind, tokens)
        ids.append(sid)
        if kind is SegmentKind.TOOL_RESULT and tool_use_id:
            results[tool_use_id] = (sid, ts)

    return ids


def _hidden_prefix(session: Session, report: IngestReport, agent_id: str, role: str,
                   first_prompt: int, first_estimate: int, first_pieces: int) -> str:
    """Hidden prefix segment for an agent: reuse the role's segment when it fits."""
    shared = f"hidden.{role}"
    if shared in session.segments and first_prompt - session.segments[shared].tokens >= first_pieces:
        return shared

    sid = shared if shared not in session.segments else f"hidden.{agent_id}"
    tokens = max(1, first_prompt - first_estimate)
    report.hidden_tokens += tokens
    return _add_segment(session, report, sid, SegmentKind.SYSTEM_PROMPT, tokens)


def _gap(report: IngestReport, on: str, kind: GapKind, start: float | None, prev_end: float | None) -> Gap:
    if start is None or prev_end is None:
        return Gap(on, kind, 0.0)

    if start < prev_end:
        report.clipped_gaps += 1
        return Gap(on, kind, 0.0)

    return Gap(on, kind, start - prev_end)


# --------------------------------------------------------------------------- building

def _add_agent(session: Session, report: IngestReport, cfg: IngestConfig, agent_id: str, role: str,
               lines: list[dict], subagents: dict[str, tuple[list[dict], str]], *,
               parent_id: str | None = None, spawn: dict | None = None,
               spawn_call_id: str | None = None, spawn_end: float | None = None) -> None:
    """Add one agent, its calls, its tool calls and (recursively) its subagents.

    subagents: spawn tool_use_id -> (transcript lines, agent id), for the whole session.
    """
    calls = split_calls(lines, report.skipped_lines)
    if not calls:
        raise IngestError(f"agent {agent_id!r}: transcript has no API calls")

    spawn_input = (spawn or {}).get("input") or {}
    session.add_agent(Agent(
        id=agent_id,
        role=role,
        parent_id=parent_id,
        spawned_by_tool_call=(spawn or {}).get("id"),
        model=_message(calls[0][1][0]).get("model"),
        isolation=SandboxKind.WORKTREE if spawn_input.get("isolation") == "worktree" else SandboxKind.SHARED,
    ))

    # Look ahead over the whole transcript first.
    ids = [f"{agent_id}/{k}" for k in range(len(calls))]
    records = [_record(out, cid) for (_, out), cid in zip(calls, ids)]
    contents = [new_content(inp) for inp, _ in calls]
    compacted = [_compacted(inp) for inp, _ in calls]
    prompts = [r.prompt_tokens for r in records]
    estimates = [sum(estimate_tokens(chars, cfg) for _, chars, _, _ in c) for c in contents]
    starts = [_last_ts(inp) or _ts(out[0]) for inp, out in calls]
    ends = [_last_ts(out) for _, out in calls]
    appends = [k > 0 and not compacted[k] and prompts[k] >= prompts[k - 1] for k in range(len(calls))]

    # How much of each call's output comes back into the next call's prompt.
    returned = [0] * len(calls)
    for k in range(len(calls) - 1):
        if appends[k + 1]:
            growth = prompts[k + 1] - prompts[k]
            returned[k] = min(records[k].output_tokens, max(0, growth - estimates[k + 1]))

    # Subagents spawned by this agent that it waits for: tool_use_id -> (last call id, end ts).
    joins = {}
    for (_, out), cid, end in zip(calls, ids, ends):
        for tool_use in _tool_uses(out):
            if tool_use.get("name") not in SPAWN_TOOLS:
                continue

            if tool_use["id"] not in subagents:
                raise IngestError(f"spawn {tool_use['id']!r} has no subagent transcript")

            sub_lines, sub_id = subagents[tool_use["id"]]
            sub_input = tool_use.get("input") or {}
            _add_agent(session, report, cfg, sub_id, str(sub_input.get("subagent_type") or "general-purpose"),
                       sub_lines, subagents, parent_id=agent_id, spawn=tool_use, spawn_call_id=cid,
                       spawn_end=end)
            if not sub_input.get("run_in_background"):
                last = session.llm_calls_of(sub_id)[-1]
                joins[tool_use["id"]] = (last.id, last.recorded_end)

    # Build the calls.
    results: dict[str, tuple[str, float | None]] = {}
    prompt: tuple[str, ...] = ()
    hidden = ""
    epoch = 0
    for k, cid in enumerate(ids):
        content = contents[k]
        if k == 0:
            hidden = _hidden_prefix(session, report, agent_id, role, prompts[0], estimates[0], len(content))
            body = _add_content(session, report, cfg, cid, content, prompts[0] - session.segments[hidden].tokens,
                                results)
            prompt = (hidden, *body)
        elif appends[k]:
            tail = []
            if returned[k - 1] > 0:
                tail.append(f"{ids[k - 1]}.out")

            growth = prompts[k] - prompts[k - 1]
            tail += _add_content(session, report, cfg, cid, content, growth - returned[k - 1], results)
            prompt = (*prompt, *tail)
        elif compacted[k]:
            epoch += 1
            report.compactions += 1
            room = prompts[k] - session.segments[hidden].tokens
            prompt = (hidden, *_add_content(session, report, cfg, cid, content, room, results))
        else:
            # Shrank without a compaction marker: keep the new content, pad the rewritten history.
            epoch += 1
            report.rewrites += 1
            room = prompts[k] - session.segments[hidden].tokens
            new_tokens = min(estimates[k], room)
            body = []
            if room - new_tokens > 0:
                body.append(_add_segment(session, report, f"{cid}.rewritten", SegmentKind.PADDING,
                                         room - new_tokens))

            body += _add_content(session, report, cfg, cid, content, new_tokens, results)
            prompt = (hidden, *body)

        output_segment = None
        if returned[k] > 0:
            output_segment = _add_segment(session, report, f"{cid}.out", SegmentKind.ASSISTANT_OUTPUT, returned[k])

        session.add_llm_call(LLMCall(
            id=cid,
            agent_id=agent_id,
            seq=k,
            input_segments=prompt,
            output_tokens=records[k].output_tokens,
            output_segment=output_segment,
            gaps=_call_gaps(report, k, ids, content, starts, ends, joins, spawn_call_id, spawn_end),
            recorded=records[k],
            recorded_start=starts[k],
            recorded_end=ends[k],
            model=_message(calls[k][1][0]).get("model"),
            context_epoch=epoch,
        ))
        report.calls += 1
        report.prompt_tokens += prompts[k]

    # Tool calls issued by this agent.
    for (_, out), cid, end in zip(calls, ids, ends):
        for tool_use in _tool_uses(out):
            result_segment, result_ts = results.get(tool_use["id"], (None, None))
            if result_segment is None:
                report.unanswered_tool_uses += 1

            duration = None
            if result_ts is not None and end is not None:
                duration = max(0.0, result_ts - end)

            tool_input = tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {}
            is_spawn = tool_use.get("name") in SPAWN_TOOLS
            session.add_tool_call(ToolCall(
                id=tool_use["id"],
                name=str(tool_use.get("name")),
                issued_by=cid,
                input=tool_input,
                recorded_duration_s=duration,
                result_segment=result_segment,
                spawns_agent=subagents[tool_use["id"]][1] if is_spawn else None,
                background=bool(tool_input.get("run_in_background")),
            ))


def _call_gaps(report: IngestReport, k: int, ids: list[str], content: list[tuple],
               starts: list[float | None], ends: list[float | None],
               joins: dict[str, tuple[str, float | None]], spawn_call_id: str | None,
               spawn_end: float | None) -> tuple[Gap, ...]:
    """What call k waits for, and for how long."""
    if k == 0:
        if spawn_call_id is None:
            return ()

        return (_gap(report, spawn_call_id, GapKind.SPAWN, starts[0], spawn_end),)

    prev = ids[k - 1]
    has_user_prompt = any(kind is SegmentKind.USER_PROMPT for kind, _, _, _ in content)
    results = [(ts, tool_use_id) for kind, _, ts, tool_use_id in content if kind is SegmentKind.TOOL_RESULT]
    joined = [tool_use_id for _, tool_use_id in results if tool_use_id in joins]
    other_result_times = [ts for ts, tool_use_id in results if tool_use_id not in joins and ts is not None]
    has_other_results = len(joined) < len(results)

    if has_user_prompt:
        gaps = [_gap(report, prev, GapKind.HUMAN, starts[k], ends[k - 1])]
    elif has_other_results:
        last_result = max(other_result_times, default=starts[k])
        gaps = [_gap(report, prev, GapKind.TOOL, last_result, ends[k - 1])]
    elif joined:
        # Only waiting on subagents: their JOIN gaps carry the timing.
        gaps = [Gap(prev, GapKind.OTHER, 0.0)]
    else:
        gaps = [_gap(report, prev, GapKind.OTHER, starts[k], ends[k - 1])]

    for tool_use_id in joined:
        last_id, last_end = joins[tool_use_id]
        gaps.append(_gap(report, last_id, GapKind.JOIN, starts[k], last_end))

    return tuple(gaps)


def build_session(session_id: str, main: str | Path,
                  subagents: dict[str, tuple[str | Path, str | None]] | None = None, *,
                  source: str = "", metadata: dict | None = None,
                  config: IngestConfig | None = None) -> tuple[Session, IngestReport]:
    """Build a Session from a main transcript and its subagent transcripts.

    subagents: spawn tool_use_id -> (transcript path, agent id or None). With no
    agent id, the subagent is named ``sub-{tool_use_id}``.

    Raises IngestError when a call lacks usage or a spawn has no transcript.
    """
    cfg = config or IngestConfig()
    report = IngestReport()
    session = Session(id=session_id, source=source, metadata=dict(metadata or {}))

    main_lines = read_lines(main, report.skipped_lines)
    sub_lines = {
        tool_use_id: (read_lines(path, report.skipped_lines, is_subagent=True), agent_id or f"sub-{tool_use_id}")
        for tool_use_id, (path, agent_id) in (subagents or {}).items()
    }
    _add_agent(session, report, cfg, "main", "main", main_lines, sub_lines)

    # A call can't read more from the cache than it shares with the previous call
    # of its agent (or, for a first call, its hidden prefix).
    for agent in session.agents.values():
        prev = None
        for call in session.llm_calls_of(agent.id):
            if prev is None:
                shared = session.segments[call.input_segments[0]].tokens
            else:
                shared = session.shared_prefix_tokens(prev.input_segments, call.input_segments)

            if call.recorded.cache_read_input_tokens > shared + cfg.cache_check_slack:
                report.cache_read_above_structure += 1

            prev = call

    versions = Counter(line["version"] for line in main_lines if isinstance(line.get("version"), str))
    cwd = next((line["cwd"] for line in main_lines if isinstance(line.get("cwd"), str)), None)
    session.metadata.setdefault("claude_code_version", versions.most_common(1)[0][0] if versions else None)
    session.metadata.setdefault("cwd", cwd)
    session.metadata["ingest"] = report.as_dict()
    return session, report
