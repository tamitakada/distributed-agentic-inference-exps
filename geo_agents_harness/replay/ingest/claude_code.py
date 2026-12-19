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

Main-agent output counts
------------------------
A main-agent call whose response has no ``stop_reason`` didn't finish streaming
as recorded, so its output_tokens isn't final. Such a session is invalid
(IngestError). Subagent calls are different: their counts are rarely final in
the traces, so most are estimated (see below).

How prompts are built
---------------------
Segment sizes come only from recorded token counts:

1. Every call's segments sum exactly to its recorded usage
   (``input + cache_read + cache_creation``).
2. Call k's prompt is call k-1's prompt, then call k-1's output coming back
   into context (its output_tokens, capped at the growth), then one segment for
   everything new since call k-1 (the rest of the growth). How that new content
   divides among tool results, prompts and inserted text isn't recorded, and it
   doesn't change what a serving engine computes, so it isn't split.
3. A shared prefix is only created where a recorded cache_read shows one: the
   first call of an agent, or the first call after a compaction, that read
   cached tokens. The hidden prefix of a role (system prompt + tool
   definitions) is the smallest such cache_read among that role's agents in the
   session, and every agent of that role whose first prompt is at least that
   long starts with it. Without such evidence, a first call is one segment.
4. A compaction starts a new context epoch: the hidden prefix (if known), then
   one segment for the rest. A prompt that shrinks without a compaction makes
   the session invalid (IngestError).

Subagents
---------
A spawn is an Agent/Task tool_use. Its tool_result decides how it is modeled:

* ``is_error`` (e.g. "Sibling tool call errored"): it never ran; no subagent.
* foreground: the parent's call that receives the spawn's tool_result waits on
  the subagent's last call (JOIN).
* background (``run_in_background``, or a result with status
  ``async_launched``): the tool_result only acknowledges the launch. The parent
  waits on the subagent's last call at the call that receives the matching
  ``<task-notification>`` message, if any.

A subagent's lines come from its dedicated transcript when there is one.
Otherwise they come from the parent transcript: older Claude Code versions
forward each subagent message as a ``progress`` line with
``data.type == "agent_progress"`` and ``parentToolUseID`` set to the spawn.
Those records stop before the subagent's final call, so a final call is added
from the parent's tool_result (``toolUseResult.usage``, with the result text as
its output and the result's timestamp as its end).

Subagent output tokens: Claude Code usually records a subagent call's usage
from the start of streaming, so its output_tokens isn't final (in dedicated
transcripts and inline records alike). A call that has a ``stop_reason`` did
finish streaming as recorded, so its count is used. The final call's count
comes from the parent's tool result. Every other subagent call gets an
estimate, marked ``output_estimated``:

  (a) when the next call extends this one's context: the next call's prompt
      growth, minus its new content counted with ctok (an offline
      reconstruction of Claude's tokenizer), minus a per-piece message-wrapper
      overhead; otherwise
  (b) ctok's count of the call's visible output (text, thinking, tool inputs),
      a lower bound since transcripts hold summarized or omitted thinking.

The overhead is fitted per session on the main agent's tool-loop steps, where
output_tokens is final: the median of (growth - output - counted content) per
new piece. Estimates are never below the recorded (partial) count. The final
call's output comes from the parent's tool result when its prompt matches.

When a subagent has both, the dedicated transcript is used. Whether the two
agree is checked by scripts/filter_swechat.py, not here.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import ctok

from ..ir import (
    Agent, Gap, GapKind, LLMCall, LLMCallRecord, SandboxKind, Segment, SegmentKind, Session, ToolCall,
)

SPAWN_TOOLS = {"Task", "Agent"}
USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")

# Size stand-in for an image block when counting new content with ctok (for the
# subagent output estimate). Transcripts don't keep image dimensions, and
# Claude's image cost is about (width x height) / 750 tokens, so a fixed size is assumed.
IMAGE_TOKENS = 1600

# Model name -> Claude tokenizer generation, as ctok names them.
MODEL_VERSION = re.compile(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:[-.](\d{1,2})(?!\d))?")

# Text that Claude Code inserts into user messages rather than the user typing it.
INJECTED_PREFIXES = ("<system-reminder>", "<command-", "<local-command-", "Caveat:", "<task-notification>")

# Every type this module knows how to treat. Anything else is an IngestError, so a
# new or unhandled format is reported instead of silently skipped. Lists come from
# what the SWE-chat transcripts contain.
LINE_TYPES = {
    "user", "assistant", "attachment", "system", "progress",
    # Claude Code bookkeeping, never sent to the model:
    "queue-operation", "file-history-snapshot", "file-history-delta", "pr-link", "bridge-session",
    "last-prompt", "atis-latch", "ai-title", "mode",
}
# microcompact_boundary is deliberately absent: a microcompaction rewrites the
# prompt in place, and nothing here models that yet.
SYSTEM_SUBTYPES = {"compact_boundary", "stop_hook_summary", "turn_duration", "api_error", "local_command"}
PROGRESS_TYPES = {"agent_progress", "bash_progress", "hook_progress", "mcp_progress", "waiting_for_task"}
ATTACHMENT_TYPES = {
    "hook_success", "hook_system_message", "hook_additional_context", "deferred_tools_delta",
    "agent_listing_delta", "mcp_instructions_delta", "skill_listing", "auto_mode", "total_tokens_reminder",
    "output_style", "diagnostics", "edited_text_file", "queued_command", "file", "compact_file_reference",
    "date_change",
}
USER_BLOCKS = {"text", "tool_result", "image"}
# tool_reference (from ToolSearch) is deliberately absent: it stands for a tool
# definition the transcript doesn't include, so its content can't be counted.
TOOL_RESULT_BLOCKS = {"text", "image"}
ASSISTANT_BLOCKS = {"text", "thinking", "tool_use"}

# A background subagent's completion reaches its parent as a user message
# "<task-notification><task-id>{agentId}</task-id>...".
TASK_ID = re.compile(r"<task-id>([^<]+)</task-id>")


class IngestError(ValueError):
    """The transcript can't be turned into a replayable session."""


@dataclass
class IngestReport:
    """Stats from parsing a single session's transcript"""

    calls                       : int       = 0     # total num LLM calls across all agents
    prompt_tokens               : int       = 0     # total num prompt tokens across all LLM calls
    hidden_tokens               : int       = 0     # total num tokens hidden from transcript (e.g. system prompt, tool defs)
    shared_roles                : int       = 0     # roles whose hidden prefix a cache_read revealed
    compactions                 : int       = 0     # total compaction events across all agents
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


# --------------------------------------------------------------------------- reading lines

def read_lines(path: str | Path, skipped: Counter, *, is_subagent: bool = False) -> list[dict]:
    """All usable JSON lines of a session transcript, in order.

    Any line that isn't a JSON object rejects the transcript: a lost line could
    be a prompt, a tool result or part of a call, which would skew the session.
    So does a line repeating an earlier line's uuid: some transcripts re-append
    earlier history, and those sessions are invalid.
    """
    lines = []
    seen_uuids = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw: continue

            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None

            if not isinstance(obj, dict):
                raise IngestError(f"{Path(path).name}: line {number} is not a JSON object")

            if obj.get("uuid") in seen_uuids:
                raise IngestError(f"{Path(path).name}: line {number} repeats uuid {obj['uuid']}")

            if obj.get("uuid"):
                seen_uuids.add(obj["uuid"])

            _check_types(obj, f"{Path(path).name}: line {number}")

            # isSidechain marks subagent output and should not be counted
            # within primary agent's actions
            if obj.get("isSidechain") and not is_subagent:
                skipped["sidechain"] += 1

            # <synthetic> marker is inserted for messages NOT LLM generated,
            # e.g. API error message
            elif obj.get("type") == "assistant" and _message(obj).get("model") == "<synthetic>":
                skipped["synthetic"] += 1
            
            else:
                lines.append(obj)

    return lines


def _require(value: object, known: set[str], what: str, where: str) -> None:
    if value not in known:
        raise IngestError(f"{where}: unknown {what} {value!r}")


def _check_types(line: dict, where: str) -> None:
    """Raise IngestError if the line, or a block in it, has a type this module doesn't handle."""
    kind = line.get("type")
    _require(kind, LINE_TYPES, "line type", where)
    if kind == "system":
        _require(line.get("subtype"), SYSTEM_SUBTYPES, "system subtype", where)
    elif kind == "progress":
        data = line.get("data") or {}
        _require(data.get("type"), PROGRESS_TYPES, "progress type", where)
        if data.get("type") == "agent_progress":
            _check_types(data.get("message") or {}, f"{where} (inline record)")
    elif kind == "attachment":
        _require((line.get("attachment") or {}).get("type"), ATTACHMENT_TYPES, "attachment type", where)
    elif kind in ("user", "assistant"):
        content = _message(line).get("content")
        if isinstance(content, str):
            return

        for block in content or []:
            block = block if isinstance(block, dict) else {}
            if kind == "assistant":
                _require(block.get("type"), ASSISTANT_BLOCKS, "assistant content block", where)
                continue

            _require(block.get("type"), USER_BLOCKS, "user content block", where)
            inner = block.get("content") if block.get("type") == "tool_result" else None
            for item in inner if isinstance(inner, list) else []:
                item = item if isinstance(item, dict) else {}
                _require(item.get("type"), TOOL_RESULT_BLOCKS, "tool_result content block", where)


def split_calls(lines: list[dict], skipped: Counter) -> list[tuple[list[dict], list[dict]]]:
    """Group lines into API calls.

    Each call is ``(input_lines, assistant_lines)``: the lines since the previous
    call, and the call's own assistant lines (several when streamed). A call is
    identified by ``message.id``; an assistant line without one, or an id that
    reappears after another call started, makes the session invalid (IngestError).
    """
    calls: list[tuple[list[dict], list[dict]]] = []
    pending: list[dict] = []
    started: set[str] = set()
    for line in lines:
        if line.get("type") != "assistant":
            pending.append(line)
            continue

        call_id = _message(line).get("id")
        if not call_id:
            raise IngestError(f"assistant line {line.get('uuid')} has no message.id")

        # check if line's call ID matches the most recently started call's ID
        if calls and _message(calls[-1][1][-1]).get("id") == call_id:
            calls[-1][1].append(line)
            continue

        if call_id in started:
            raise IngestError(f"call {call_id} reappears after another call started")

        started.add(call_id)                # else, next call ID starts
        calls.append((pending, [line]))     # flush pending lines (input since prev call)
        pending = []

    if pending:
        skipped["trailing_lines"] += len(pending)

    return calls


def _message(line: dict) -> dict:
    return line.get("message") or {}


def _ts(line: dict) -> float | None:
    """A line's timestamp, or None if it has none: some line types never do
    (e.g. file-history-snapshot, ai-title). One that doesn't parse is an IngestError."""
    value = line.get("timestamp")
    if value is None:
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        raise IngestError(f"line {line.get('uuid')}: timestamp {value!r} doesn't parse") from None


def _latest_ts(lines: list[dict]) -> float | None:
    """The latest timestamp among lines. Claude Code writes parallel results in
    spawn order, not completion order, so the last line isn't always the latest."""
    return max((t for t in map(_ts, lines) if t is not None), default=None)


def _last_ts(lines: list[dict]) -> float | None:
    stamps = [t for t in map(_ts, lines) if t is not None]
    return stamps[-1] if stamps else None


def _text_and_images(content: object) -> tuple[str, int]:
    """Text in a message or tool_result content (string or list of blocks), and its image count."""
    if content is None:
        return "", 0

    if isinstance(content, str):
        return content, 0

    if not isinstance(content, list):
        return json.dumps(content), 0

    texts = []
    images = 0
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict) and block.get("type") == "image":
            images += 1
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            texts.append(block["text"])
        elif isinstance(block, dict):
            text, inner_images = _text_and_images(block.get("content"))
            texts.append(text)
            images += inner_images

    return "".join(texts), images


def _text_kind(text: str, is_meta: bool) -> SegmentKind:
    if is_meta or text.lstrip().startswith(INJECTED_PREFIXES):
        return SegmentKind.INJECTED

    return SegmentKind.USER_PROMPT


def _content_pieces(input_lines: list[dict]) -> list[tuple[SegmentKind, str, int, float | None, str | None]]:
    """What a call's prompt gained since the previous call, in order.

    Each entry is ``(kind, text, images, timestamp, tool_use_id)``; tool_use_id
    is set only for tool results.
    """
    pieces = []
    for line in input_lines:
        ts = _ts(line)
        if line.get("type") == "attachment":
            text, images = _text_and_images(line.get("attachment"))
            pieces.append((SegmentKind.INJECTED, text, images, ts, None))
            continue

        if line.get("type") != "user":
            continue

        body = _message(line).get("content")
        is_meta = bool(line.get("isMeta"))
        if line.get("isCompactSummary"):
            text, images = _text_and_images(body)
            pieces.append((SegmentKind.COMPACTION_SUMMARY, text, images, ts, None))
        elif isinstance(body, str):
            pieces.append((_text_kind(body, is_meta), body, 0, ts, None))
        elif isinstance(body, list):
            for block in body:
                if not isinstance(block, dict):
                    continue

                if block.get("type") == "tool_result":
                    text, images = _text_and_images(block.get("content"))
                    pieces.append((SegmentKind.TOOL_RESULT, text, images, ts, block.get("tool_use_id")))
                elif block.get("type") == "text":
                    text = block.get("text") or ""
                    pieces.append((_text_kind(text, is_meta), text, 0, ts, None))
                elif block.get("type") == "image":
                    pieces.append((SegmentKind.USER_PROMPT, "", 1, ts, None))

    return pieces


def new_content(input_lines: list[dict]) -> list[tuple[SegmentKind, float | None, str | None]]:
    """What a call's prompt gained since the previous call, as ``(kind, timestamp, tool_use_id)``."""
    return [(kind, ts, tool_use_id) for kind, _, _, ts, tool_use_id in _content_pieces(input_lines)]


def _content_kind(content: list[tuple]) -> SegmentKind:
    """Label for a call's new-content segment: the most telling kind among its pieces."""
    kinds = {kind for kind, _, _ in content}
    for kind in (SegmentKind.USER_PROMPT, SegmentKind.COMPACTION_SUMMARY, SegmentKind.TOOL_RESULT):
        if kind in kinds:
            return kind

    return SegmentKind.INJECTED


def tokenizer_version(model: str | None) -> str:
    """The ctok tokenizer version for a Claude model name.

    Raises IngestError for a model name that doesn't identify a Claude version
    (e.g. an internal code name).
    """
    match = MODEL_VERSION.search(model or "")
    if match is None:
        raise IngestError(f"model {model!r} doesn't identify a Claude version, so it can't be tokenized")

    version = float(f"{match.group(1)}.{match.group(2) or 0}")
    if version < 4.7:
        return "3.0"

    if version < 4.8:
        return "4.7"

    return "4.8"


def counted_content(input_lines: list[dict], version: str) -> tuple[int, int]:
    """(tokens, pieces) of a call's new content, counted with ctok."""
    pieces = _content_pieces(input_lines)
    tokens = sum(ctok.token_count(text, version) + images * IMAGE_TOKENS for _, text, images, _, _ in pieces)
    return tokens, len(pieces)


def _compacted(input_lines: list[dict]) -> bool:
    return any(
        (line.get("type") == "system" and line.get("subtype") == "compact_boundary")
        or line.get("isCompactSummary")
        for line in input_lines
    )


def _tool_uses(assistant_lines: list[dict]) -> list[dict]:
    """All tool invocations in [assistant_lines], marked by type `tool_use`."""
    return [block for line in assistant_lines 
            for block in (line.get("message") or {}).get("content") or []
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id")]


def _spawn_outcomes(lines: list[dict]) -> dict[str, dict]:
    """What each tool_result in a transcript says, keyed by tool_use_id.

    For spawns, Claude Code adds ``toolUseResult`` with the subagent's status,
    agentId and (for completed foreground subagents) the final call's usage.
    """
    outcomes = {}
    for line in lines:
        body = _message(line).get("content")
        if line.get("type") != "user" or not isinstance(body, list):
            continue

        info = line.get("toolUseResult") if isinstance(line.get("toolUseResult"), dict) else {}
        for block in body:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id"):
                outcomes[block["tool_use_id"]] = {
                    "errored": bool(block.get("is_error")),
                    "async": info.get("status") == "async_launched" or bool(info.get("isAsync")),
                    "agent_id": info.get("agentId"),
                    "usage": info.get("usage"),
                    "content": block.get("content"),
                    "timestamp": line.get("timestamp"),
                }

    return outcomes


def _inline_records(parent_lines: list[dict], tool_use_id: str) -> list[dict]:
    """A subagent's messages unwrapped from agent_progress records in its parent's transcript."""
    lines = []
    for line in parent_lines:
        data = line.get("data") or {}
        if line.get("type") != "progress" or data.get("type") != "agent_progress":
            continue

        if line.get("parentToolUseID") != tool_use_id:
            continue

        inner = data.get("message") or {}
        lines.append({
            "type": inner.get("type"),
            "timestamp": inner.get("timestamp") or line.get("timestamp"),
            "message": inner.get("message") or {},
            "uuid": inner.get("uuid"),
        })

    return lines


def _inline_subagent(parent_lines: list[dict], tool_use_id: str, outcome: dict) -> list[dict] | None:
    """A subagent's lines rebuilt from its parent's transcript, or None if there is no record.

    The final call, which the records don't include, is added from the spawn's tool_result.
    """
    lines = _inline_records(parent_lines, tool_use_id)
    if not lines:
        return None

    model = next((_message(line).get("model") for line in lines if _message(line).get("model")), None)

    if not isinstance(outcome.get("usage"), dict):
        raise IngestError(f"inline subagent {tool_use_id!r}: the parent's tool result has no final usage")

    lines.append({
        "type": "assistant",
        "timestamp": outcome.get("timestamp"),
        "message": {
            "id": f"{tool_use_id}/final",
            "model": model,
            "content": [{"type": "text", "text": _text_of(outcome.get("content"))}],
            "usage": outcome["usage"],
        },
    })
    return lines


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(b.get("text") or "" for b in content if isinstance(b, dict))

    return ""


def _notified_agents(input_lines: list[dict]) -> list[str]:
    """Agent ids named by <task-notification> messages among a call's input lines."""
    agent_ids = []
    for line in input_lines:
        if line.get("type") != "user":
            continue

        body = _message(line).get("content")
        texts = [body] if isinstance(body, str) else [
            block.get("text") or "" for block in body or [] if isinstance(block, dict)
        ]
        for text in texts:
            if text.lstrip().startswith("<task-notification>"):
                agent_ids += TASK_ID.findall(text)

    return agent_ids


def _visible_output(assistant_lines: list[dict]) -> str:
    """What a call visibly generated: text, thinking text and tool_use inputs."""
    parts = []
    for line in assistant_lines:
        for block in _message(line).get("content") or []:
            if not isinstance(block, dict):
                continue

            if block.get("type") == "text":
                parts.append(block.get("text") or "")
            elif block.get("type") == "thinking":
                parts.append(block.get("thinking") or "")
            elif block.get("type") == "tool_use":
                parts.append(json.dumps(block.get("input") or {}))

    return "".join(parts)


@dataclass(frozen=True)
class ToolLoopStep:
    """A main-agent call followed by a call that extends its context with tool results only.

    The main agent's output_tokens is final, so these steps are where the subagent
    output estimate can be fitted and checked.
    """

    call: int               # index of the first call among the transcript's calls
    output_tokens: int      # the first call's recorded (final) output
    growth: int             # next prompt - this prompt
    content_tokens: int     # the next call's new content, counted with ctok
    pieces: int             # number of new content pieces
    version: str            # ctok tokenizer version of the first call's model


def tool_loop_steps(calls: list[tuple[list[dict], list[dict]]]) -> list[ToolLoopStep]:
    """The main agent's tool-loop steps: no user prompt or compaction in between, and growth >= 0.

    calls: the main agent's LLM calls, from split_calls().
    """
    steps = []
    for k in range(len(calls) - 1):
        (_, out), (next_inp, next_out) = calls[k], calls[k + 1]

        record = _build_call_record(out, str(k))
        next_record = _build_call_record(next_out, str(k + 1))

        growth = next_record.prompt_tokens - record.prompt_tokens
        user_prompt = any(kind is SegmentKind.USER_PROMPT for kind, _, _ in new_content(next_inp))
        if _compacted(next_inp) or user_prompt or growth < 0:
            continue

        version = tokenizer_version(_message(out[0]).get("model"))
        tokens, pieces = counted_content(next_inp, version)
        steps.append(ToolLoopStep(k, record.output_tokens, growth, tokens, pieces, version))

    return steps


def fit_overhead(steps: list[ToolLoopStep]) -> float:
    """Message-wrapper tokens per new piece: the median of (growth - output - content) / pieces."""
    if not steps:
        return 0.0

    per_piece = sorted((s.growth - s.output_tokens - s.content_tokens) / max(1, s.pieces) for s in steps)
    return per_piece[len(per_piece) // 2]


def growth_estimate(growth: int, content_tokens: int, pieces: int, overhead: float) -> int:
    """Estimate (a) of a call's output: what the next prompt gained beyond its new content."""
    return round(growth - content_tokens - overhead * pieces)


def wrapper_overhead(calls: list[tuple[list[dict], list[dict]]]) -> tuple[float, int]:
    """(tokens per new piece, steps used) fitted on the main agent's tool-loop steps.

    With no steps the overhead is 0; with few it is noisier. Neither rejects the
    session: per-call estimates are meant to be read in aggregate.
    """
    steps = tool_loop_steps(calls)
    return fit_overhead(steps), len(steps)


def _build_call_record(assistant_lines: list[dict], call_id: str) -> LLMCallRecord:
    """Usage of a call: the last streamed line that carries usage has the final counts."""
    usages = [line.get("message").get("usage") for line in assistant_lines
              if line.get("message") and line.get("message").get("usage")]
    if not usages:
        raise IngestError(f"call {call_id}: no usage")

    usage = usages[-1]
    if not all(isinstance(usage.get(f), int) for f in USAGE_FIELDS):
        raise IngestError(f"call {call_id}: usage is missing fields")

    return LLMCallRecord(**{f: usage[f] for f in USAGE_FIELDS})


# --------------------------------------------------------------------------- token splitting

def _add_segment(session: Session, sid: str, kind: SegmentKind, tokens: int) -> str:
    session.add_segment(Segment(sid, kind, tokens))
    return sid


def _subagent_lines(parent_lines: list[dict], tool_use: dict, outcome: dict,
                    subagents: dict[str, tuple[list[dict], str]]) -> tuple[list[dict], str, bool]:
    """(lines, agent id, from a dedicated transcript) for a spawn that ran."""
    tid = tool_use["id"]
    if tid in subagents:
        sub_lines, sub_id = subagents[tid]
        return sub_lines, sub_id, True

    sub_lines = _inline_subagent(parent_lines, tid, outcome)
    if sub_lines is None:
        raise IngestError(f"spawn {tid!r} has no subagent transcript or inline record")

    return sub_lines, outcome.get("agent_id") or f"sub-{tid}", False


def _hidden_prefix_sizes(main_lines: list[dict], subagents: dict[str, tuple[list[dict], str]]) -> dict[str, int]:
    """Hidden prefix size per agent role, from recorded cache reads.

    Evidence is the cache_read of an agent's first call, or of a call right after
    a compaction, when it read cached tokens: that many leading tokens were
    shared with an earlier prompt. A role's hidden prefix is the smallest such
    value among its agents; roles without evidence get none.
    """
    evidence: dict[str, list[int]] = {}
    pending = [("main", main_lines)]
    while pending:
        role, lines = pending.pop()
        calls = split_calls(lines, Counter())
        for k, (inp, out) in enumerate(calls):
            if k == 0 or _compacted(inp):
                read = _build_call_record(out, f"{role}/{k}").cache_read_input_tokens
                if read > 0:
                    evidence.setdefault(role, []).append(read)

        outcomes = _spawn_outcomes(lines)
        for _, out in calls:
            for tool_use in _tool_uses(out):
                outcome = outcomes.get(tool_use["id"], {})
                if tool_use.get("name") not in SPAWN_TOOLS or outcome.get("errored"):
                    continue

                sub_lines, _, _ = _subagent_lines(lines, tool_use, outcome, subagents)
                pending.append((_role(tool_use), sub_lines))

    return {role: min(values) for role, values in evidence.items()}


def _role(spawn: dict) -> str:
    return str((spawn.get("input") or {}).get("subagent_type") or "general-purpose")


def _gap(report: IngestReport, on: str, kind: GapKind, start: float | None, prev_end: float | None) -> Gap:
    """A gap from prev_end to start.

    Claude Code runs a tool (a spawn included) as soon as its tool_use block has
    streamed, so a tool can finish before the call that made it does: a TOOL or
    SPAWN gap that comes out negative is 0. Any other negative gap means the
    timestamps are out of order, and the session is invalid (IngestError).
    """
    if start is None or prev_end is None:
        return Gap(on, kind, 0.0)

    if start >= prev_end:
        return Gap(on, kind, start - prev_end)

    if kind in (GapKind.TOOL, GapKind.SPAWN):
        report.tools_overlapping_stream += 1
        return Gap(on, kind, 0.0)

    raise IngestError(f"{kind.name.lower()} gap on {on} is negative ({start - prev_end:.3f}s): "
                      "timestamps are out of order")


# --------------------------------------------------------------------------- building

def _add_agent(session: Session, report: IngestReport, agent_id: str, role: str,
               lines: list[dict], subagents: dict[str, tuple[list[dict], str]], *,
               parent_id: str | None = None, spawn: dict | None = None,
               spawn_call_id: str | None = None, spawn_end: float | None = None,
               final_usage: dict | None = None, overhead: float = 0.0,
               hidden_sizes: dict[str, int] | None = None, depth: int = 0) -> None:
    """Add one agent, its calls, its tool calls and (recursively) its subagents.

    depth: 0 for the main agent, 1 for its subagents, and so on.
    subagents: spawn tool_use_id -> (transcript lines, agent id), for the whole session.
    final_usage: for a subagent, the final call's usage from the parent's tool result.
    hidden_sizes: hidden prefix size per role, from _hidden_prefix_sizes().
    """
    hidden_sizes = hidden_sizes or {}
    report.depth = max(report.depth, depth)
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
    records = [_build_call_record(out, cid) for (_, out), cid in zip(calls, ids)]
    contents = [new_content(inp) for inp, _ in calls]
    compacted = [_compacted(inp) for inp, _ in calls]
    prompts = [r.prompt_tokens for r in records]
    if parent_id is None:
        for (_, out), cid in zip(calls, ids):
            if not any(_message(line).get("stop_reason") for line in out):
                raise IngestError(f"call {cid}: no stop_reason, so its output count isn't final")
    starts = [_latest_ts(inp) or _ts(out[0]) for inp, out in calls]      # a call starts once all its input exists
    ends = [_last_ts(out) for _, out in calls]
    appends = [k > 0 and not compacted[k] and prompts[k] >= prompts[k - 1] for k in range(len(calls))]
    for k in range(1, len(calls)):
        if not compacted[k] and prompts[k] < prompts[k - 1]:
            raise IngestError(f"call {ids[k]}: context shrank without a compaction")

    # How much of each call's output comes back into the next call's prompt.
    outputs = [r.output_tokens for r in records]
    estimated = [False] * len(calls)
    if parent_id is not None:
        outputs, estimated = _subagent_outputs(records, calls, prompts, appends, final_usage, overhead)
        report.estimated_outputs += sum(estimated)

    returned = [0] * len(calls)
    for k in range(len(calls) - 1):
        if appends[k + 1]:
            returned[k] = min(outputs[k], prompts[k + 1] - prompts[k])

    # Subagents spawned by this agent. The parent waits on a subagent's last call:
    #   foreground: at the call receiving the spawn's tool_result (joins, by tool_use_id)
    #   background: at the call receiving its <task-notification> (background_done, by agentId)
    outcomes = _spawn_outcomes(lines)
    joins: dict[str, tuple[str, float | None]] = {}
    background_done: dict[str, tuple[str, float | None]] = {}
    spawned: dict[str, str] = {}                 # tool_use_id -> subagent id
    background_spawns: set[str] = set()
    for (_, out), cid, end in zip(calls, ids, ends):
        for tool_use in _tool_uses(out):
            if tool_use.get("name") not in SPAWN_TOOLS:
                continue

            tid = tool_use["id"]
            outcome = outcomes.get(tid, {})
            if outcome.get("errored"):
                report.failed_launches += 1
                continue

            sub_lines, sub_id, dedicated = _subagent_lines(lines, tool_use, outcome, subagents)
            if dedicated:
                report.dedicated_subagents += 1
            else:
                report.inline_subagents += 1

            sub_input = tool_use.get("input") or {}
            _add_agent(session, report, sub_id, _role(tool_use), sub_lines, subagents, parent_id=agent_id,
                       spawn=tool_use, spawn_call_id=cid, spawn_end=end, final_usage=outcome.get("usage"),
                       overhead=overhead, hidden_sizes=hidden_sizes, depth=depth + 1)
            spawned[tid] = sub_id
            last = session.llm_calls_of(sub_id)[-1]
            if sub_input.get("run_in_background") or outcome.get("async"):
                background_spawns.add(tid)
                report.background_subagents += 1
                background_done[outcome.get("agent_id") or sub_id] = (last.id, last.recorded_end)
            else:
                joins[tid] = (last.id, last.recorded_end)

    notified = [
        [background_done[a] for a in _notified_agents(inp) if a in background_done]
        for inp, _ in calls
    ]

    # Build the calls.
    hidden = None
    if role in hidden_sizes and prompts[0] >= hidden_sizes[role]:
        hidden = f"hidden.{role}"
        if hidden not in session.segments:
            _add_segment(session, hidden, SegmentKind.SYSTEM_PROMPT, hidden_sizes[role])
            report.hidden_tokens += hidden_sizes[role]
            report.shared_roles += 1

    answered = set()                                 # tool_use_ids with a tool_result
    results: dict[str, tuple[str | None, float | None]] = {}
    prompt: tuple[str, ...] = ()
    epoch = 0
    for k, cid in enumerate(ids):
        content = contents[k]
        if k == 0 or not appends[k]:
            # A first call, or the first call after a compaction: the hidden prefix
            # (when known and it fits), then one segment for the rest.
            if k > 0:
                epoch += 1
                report.compactions += 1

            head = (hidden,) if hidden is not None and prompts[k] >= session.segments[hidden].tokens else ()
            new_tokens = prompts[k] - sum(session.segments[s].tokens for s in head)
            prompt = head
        else:
            # Extends the previous prompt: the previous output coming back, then what's new.
            if returned[k - 1] > 0:
                prompt = (*prompt, f"{ids[k - 1]}.out")

            new_tokens = prompts[k] - prompts[k - 1] - returned[k - 1]

        new_segment = None
        if new_tokens > 0:
            new_segment = _add_segment(session, f"{cid}.in", _content_kind(content), new_tokens)
            prompt = (*prompt, new_segment)

        for kind, ts, tool_use_id in content:
            if kind is SegmentKind.TOOL_RESULT and tool_use_id:
                answered.add(tool_use_id)
                results[tool_use_id] = (new_segment, ts)

        output_segment = None
        if returned[k] > 0:
            output_segment = _add_segment(session, f"{cid}.out", SegmentKind.ASSISTANT_OUTPUT, returned[k])

        session.add_llm_call(LLMCall(
            id=cid,
            agent_id=agent_id,
            seq=k,
            input_segments=prompt,
            output_tokens=outputs[k],
            output_segment=output_segment,
            gaps=_call_gaps(report, k, ids, content, starts, ends, joins, notified[k], spawn_call_id,
                            spawn_end),
            recorded=records[k],
            recorded_start=starts[k],
            recorded_end=ends[k],
            model=_message(calls[k][1][0]).get("model"),
            context_epoch=epoch,
            output_estimated=estimated[k],
        ))
        report.calls += 1
        report.prompt_tokens += prompts[k]

    # Tool calls issued by this agent.
    for (_, out), cid, end in zip(calls, ids, ends):
        for tool_use in _tool_uses(out):
            if tool_use["id"] not in answered:
                report.unanswered_tool_uses += 1

            result_segment, result_ts = results.get(tool_use["id"], (None, None))
            duration = None
            if result_ts is not None and end is not None:
                duration = max(0.0, result_ts - end)

            tool_input = tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {}
            session.add_tool_call(ToolCall(
                id=tool_use["id"],
                name=str(tool_use.get("name")),
                issued_by=cid,
                input=tool_input,
                recorded_duration_s=duration,
                result_segment=result_segment,
                spawns_agent=spawned.get(tool_use["id"]),
                background=tool_use["id"] in background_spawns,
            ))


def _subagent_outputs(records: list[LLMCallRecord], calls: list[tuple[list[dict], list[dict]]],
                      prompts: list[int], appends: list[bool], final_usage: dict | None,
                      overhead: float) -> tuple[list[int], list[bool]]:
    """Output tokens for a subagent's calls, and which of them are estimates."""
    outputs = []
    estimated = []
    last = len(calls) - 1
    for k, record in enumerate(records):
        if k == last and isinstance(final_usage, dict) and isinstance(final_usage.get("output_tokens"), int):
            final_prompt = sum(final_usage.get(f) or 0 for f in USAGE_FIELDS[:3])
            if final_prompt == prompts[k]:
                outputs.append(final_usage["output_tokens"])
                estimated.append(False)
                continue

        if any(_message(line).get("stop_reason") for line in calls[k][1]):
            outputs.append(record.output_tokens)           # streamed to the end: the count is final
            estimated.append(False)
            continue

        version = tokenizer_version(_message(calls[k][1][0]).get("model"))
        guess = 0
        if k < last and appends[k + 1]:
            tokens, pieces = counted_content(calls[k + 1][0], version)
            guess = growth_estimate(prompts[k + 1] - prompts[k], tokens, pieces, overhead)

        if guess <= 0:
            guess = ctok.token_count(_visible_output(calls[k][1]), version)

        outputs.append(max(1, record.output_tokens, guess))
        estimated.append(True)

    return outputs, estimated


def _call_gaps(report: IngestReport, k: int, ids: list[str], content: list[tuple],
               starts: list[float | None], ends: list[float | None],
               joins: dict[str, tuple[str, float | None]], notified: list[tuple[str, float | None]],
               spawn_call_id: str | None, spawn_end: float | None) -> tuple[Gap, ...]:
    """What call k waits for, and for how long.

    notified: (last call id, end ts) of background subagents whose completion
    notification is among call k's new content.
    """
    if k == 0:
        if spawn_call_id is None:
            return ()

        return (_gap(report, spawn_call_id, GapKind.SPAWN, starts[0], spawn_end),)

    prev = ids[k - 1]
    has_user_prompt = any(kind is SegmentKind.USER_PROMPT for kind, _, _ in content)
    results = [(ts, tool_use_id) for kind, ts, tool_use_id in content if kind is SegmentKind.TOOL_RESULT]
    joined = [joins[tool_use_id] for _, tool_use_id in results if tool_use_id in joins] + notified
    other_results = [(ts, tool_use_id) for ts, tool_use_id in results if tool_use_id not in joins]
    other_result_times = [ts for ts, _ in other_results if ts is not None]
    has_other_results = bool(other_results)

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

    for last_id, last_end in joined:
        gaps.append(_gap(report, last_id, GapKind.JOIN, starts[k], last_end))

    return tuple(gaps)


def build_session(session_id: str, main: str | Path,
                  subagents: dict[str, tuple[str | Path, str | None]] | None = None, *,
                  source: str = "", metadata: dict | None = None) -> tuple[Session, IngestReport]:
    """Build a Session from a main transcript and its subagent transcripts.

    subagents: spawn tool_use_id -> (transcript path, agent id or None), for
    subagents with dedicated transcripts. With no agent id, the subagent is
    named ``sub-{tool_use_id}``. Other spawns are rebuilt from inline records in
    the parent transcript.

    Raises IngestError when a call lacks usage or a spawn that ran has neither a
    dedicated transcript nor an inline record.
    """
    report = IngestReport()
    session = Session(id=session_id, source=source, metadata=dict(metadata or {}))

    main_lines = read_lines(main, report.skipped_lines)
    sub_lines = {
        tool_use_id: (read_lines(path, report.skipped_lines, is_subagent=True), agent_id or f"sub-{tool_use_id}")
        for tool_use_id, (path, agent_id) in (subagents or {}).items()
    }

    main_calls = split_calls(main_lines, Counter())

    # all subagent spawn calls made by main agent
    spawns = [t for _, out in main_calls for t in _tool_uses(out)
              if t.get("name") in SPAWN_TOOLS]
    if spawns:
        # NOTE: since output tok counts are NOT accurately reported for subagents,
        # construct an estimate from main agent output tok count trends

        overhead, steps = wrapper_overhead(main_calls)
        report.wrapper_overhead_tokens = overhead
        report.calibration_steps = steps
    else:
        overhead = 0.0

    hidden_sizes = _hidden_prefix_sizes(main_lines, sub_lines)
    _add_agent(session, report, "main", "main", main_lines, sub_lines, overhead=overhead,
               hidden_sizes=hidden_sizes)

    versions = Counter(line["version"] for line in main_lines if isinstance(line.get("version"), str))
    cwd = next((line["cwd"] for line in main_lines if isinstance(line.get("cwd"), str)), None)
    session.metadata.setdefault("claude_code_version", versions.most_common(1)[0][0] if versions else None)
    session.metadata.setdefault("cwd", cwd)
    session.metadata["ingest"] = report.as_dict()
    return session, report
