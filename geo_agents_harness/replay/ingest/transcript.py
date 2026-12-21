"""Reading Claude Code JSONL transcripts: shared by validation and parsing.

Nothing here checks anything or builds IR objects. validate.py checks a
session with these helpers first, so claude_code.py can parse it with the same
helpers assuming the data is valid.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from enum import Enum
from pathlib import Path

from ..ir import GapKind, LLMCallRecord

SPAWN_TOOLS = {"Task", "Agent"}
USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")

# Text that Claude Code inserts into user messages rather than the user typing it.
INJECTED_PREFIXES = ("<system-reminder>", "<command-", "<local-command-", "Caveat:", "<task-notification>")

# A background subagent's completion reaches its parent as a user message
# "<task-notification><task-id>{agentId}</task-id>...".
TASK_ID = re.compile(r"<task-id>([^<]+)</task-id>")


class IngestError(ValueError):
    """The transcript can't be turned into a replayable session."""


class ContentKind(str, Enum):
    """What a piece of a call's new input is."""

    USER_PROMPT         = "user_prompt"             # typed by the user
    INJECTED            = "injected"                # inserted by Claude Code (reminders, attachments, ...)
    TOOL_RESULT         = "tool_result"
    COMPACTION_SUMMARY  = "compaction_summary"


# --------------------------------------------------------------------------- lines

def load(path: str | Path) -> list[tuple[int, object]]:
    """Every non-blank line of a transcript as (line number, parsed JSON or None if it isn't JSON)."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue

            try:
                out.append((number, json.loads(raw)))
            except json.JSONDecodeError:
                out.append((number, None))

    return out


def keep_lines(loaded: list[tuple[int, object]], skipped: Counter, *, is_subagent: bool = False) -> list[dict]:
    """The lines that describe this agent's calls, in order.

    Drops subagent lines in a main transcript (``isSidechain``, older Claude
    Code) and ``<synthetic>`` assistant lines (local errors that never reached
    the API), counting them in `skipped`.
    """
    lines = []
    for _, obj in loaded:
        if obj.get("isSidechain") and not is_subagent:
            skipped["sidechain"] += 1
        elif obj.get("type") == "assistant" and message(obj).get("model") == "<synthetic>":
            skipped["synthetic"] += 1
        else:
            lines.append(obj)

    return lines


def message(line: dict) -> dict:
    return line.get("message") or {}


def ts(line: dict) -> float | None:
    """A line's timestamp, or None if it has none. Raises ValueError if it doesn't parse."""
    value = line.get("timestamp")
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError(f"timestamp {value!r} isn't a string")

    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def latest_ts(lines: list[dict]) -> float | None:
    """The latest timestamp among lines. Claude Code writes parallel results in
    spawn order, not completion order, so the last line isn't always the latest."""
    return max((t for t in map(ts, lines) if t is not None), default=None)


def last_ts(lines: list[dict]) -> float | None:
    stamps = [t for t in map(ts, lines) if t is not None]
    return stamps[-1] if stamps else None


# --------------------------------------------------------------------------- calls

def split_calls(lines: list[dict], skipped: Counter) -> list[tuple[list[dict], list[dict]]]:
    """Group lines into API calls.

    Each call is ``(input_lines, assistant_lines)``: the lines since the previous
    call, and the call's own assistant lines (several when streamed, sharing a
    ``message.id``). Lines after the last call are counted as trailing_lines.
    """
    calls: list[tuple[list[dict], list[dict]]] = []
    pending: list[dict] = []
    for line in lines:
        if line.get("type") != "assistant":
            pending.append(line)
            continue

        if calls and message(calls[-1][1][-1]).get("id") == message(line).get("id"):
            calls[-1][1].append(line)
            continue

        calls.append((pending, [line]))
        pending = []

    if pending:
        skipped["trailing_lines"] += len(pending)

    return calls


def call_usage(assistant_lines: list[dict]) -> dict | None:
    """The usage of a call: the last streamed line that carries one has the final counts."""
    usages = [message(line).get("usage") for line in assistant_lines if message(line).get("usage")]
    return usages[-1] if usages else None


def call_record(assistant_lines: list[dict]) -> LLMCallRecord:
    usage = call_usage(assistant_lines)
    return LLMCallRecord(**{f: usage[f] for f in USAGE_FIELDS})


def has_stop_reason(assistant_lines: list[dict]) -> bool:
    """The response streamed to the end as recorded, so its output count is final."""
    return any(message(line).get("stop_reason") for line in assistant_lines)


def call_times(calls: list[tuple[list[dict], list[dict]]]) -> tuple[list[float | None], list[float | None]]:
    """(start, end) of each call. A call starts once all its input exists."""
    starts = [latest_ts(inp) or ts(out[0]) for inp, out in calls]
    ends = [last_ts(out) for _, out in calls]
    return starts, ends


# --------------------------------------------------------------------------- content

def text_and_images(content: object) -> tuple[str, int]:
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
            text, inner_images = text_and_images(block.get("content"))
            texts.append(text)
            images += inner_images

    return "".join(texts), images


def text_kind(text: str, is_meta: bool) -> ContentKind:
    if is_meta or text.lstrip().startswith(INJECTED_PREFIXES):
        return ContentKind.INJECTED

    return ContentKind.USER_PROMPT


def content_pieces(input_lines: list[dict]) -> list[tuple[ContentKind, str, int, float | None, str | None]]:
    """What a call's prompt gained since the previous call, in order.

    Each entry is ``(kind, text, images, timestamp, tool_use_id)``; tool_use_id
    is set only for tool results. Only user and attachment lines reach the
    model; other line types are Claude Code bookkeeping.
    """
    pieces = []
    for line in input_lines:
        t = ts(line)
        if line.get("type") == "attachment":
            text, images = text_and_images(line.get("attachment"))
            pieces.append((ContentKind.INJECTED, text, images, t, None))
            continue

        if line.get("type") != "user":
            continue

        body = message(line).get("content")
        is_meta = bool(line.get("isMeta"))
        if line.get("isCompactSummary"):
            text, images = text_and_images(body)
            pieces.append((ContentKind.COMPACTION_SUMMARY, text, images, t, None))
        elif isinstance(body, str):
            pieces.append((text_kind(body, is_meta), body, 0, t, None))
        elif isinstance(body, list):
            for block in body:
                if block.get("type") == "tool_result":
                    text, images = text_and_images(block.get("content"))
                    pieces.append((ContentKind.TOOL_RESULT, text, images, t, block.get("tool_use_id")))
                elif block.get("type") == "text":
                    text = block.get("text") or ""
                    pieces.append((text_kind(text, is_meta), text, 0, t, None))
                elif block.get("type") == "image":
                    pieces.append((ContentKind.USER_PROMPT, "", 1, t, None))

    return pieces


def new_content(input_lines: list[dict]) -> list[tuple[ContentKind, float | None, str | None]]:
    """What a call's prompt gained since the previous call, as ``(kind, timestamp, tool_use_id)``."""
    return [(kind, t, tool_use_id) for kind, _, _, t, tool_use_id in content_pieces(input_lines)]


def compacted(input_lines: list[dict]) -> bool:
    return any(
        (line.get("type") == "system" and line.get("subtype") == "compact_boundary")
        or line.get("isCompactSummary")
        for line in input_lines
    )


def has_tool_reference(line: dict) -> bool:
    """A tool_result in this line holds a tool_reference (a tool definition the transcript doesn't include)."""
    body = message(line).get("content")
    for block in body if line.get("type") == "user" and isinstance(body, list) else []:
        inner = block.get("content") if block.get("type") == "tool_result" else None
        if isinstance(inner, list) and any(x.get("type") == "tool_reference" for x in inner):
            return True

    return False


def visible_output(assistant_lines: list[dict]) -> str:
    """What a call visibly generated: text, thinking text and tool_use inputs."""
    parts = []
    for line in assistant_lines:
        for block in message(line).get("content") or []:
            if block.get("type") == "text":
                parts.append(block.get("text") or "")
            elif block.get("type") == "thinking":
                parts.append(block.get("thinking") or "")
            elif block.get("type") == "tool_use":
                parts.append(json.dumps(block.get("input") or {}))

    return "".join(parts)


def text_of(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(b.get("text") or "" for b in content if isinstance(b, dict))

    return ""


def notified_agents(input_lines: list[dict]) -> list[str]:
    """Agent ids named by <task-notification> messages among a call's input lines."""
    agent_ids = []
    for line in input_lines:
        if line.get("type") != "user":
            continue

        body = message(line).get("content")
        texts = [body] if isinstance(body, str) else [block.get("text") or "" for block in body or []]
        for text in texts:
            if text.lstrip().startswith("<task-notification>"):
                agent_ids += TASK_ID.findall(text)

    return agent_ids


# --------------------------------------------------------------------------- subagents

def tool_uses(assistant_lines: list[dict]) -> list[dict]:
    """All tool invocations in [assistant_lines], marked by type `tool_use`."""
    return [block for line in assistant_lines
            for block in message(line).get("content") or []
            if block.get("type") == "tool_use" and block.get("id")]


def spawns(calls: list[tuple[list[dict], list[dict]]]) -> list[tuple[int, dict]]:
    """(call index, tool_use) of every Agent/Task tool_use, in order."""
    return [(k, t) for k, (_, out) in enumerate(calls) for t in tool_uses(out) if t.get("name") in SPAWN_TOOLS]


def role(spawn: dict) -> str:
    return str((spawn.get("input") or {}).get("subagent_type") or "general-purpose")


def spawn_outcomes(lines: list[dict]) -> dict[str, dict]:
    """What each tool_result in a transcript says, keyed by tool_use_id.

    For spawns, Claude Code adds ``toolUseResult`` with the subagent's status,
    agentId and (for completed foreground subagents) the final call's usage.
    """
    outcomes = {}
    for line in lines:
        body = message(line).get("content")
        if line.get("type") != "user" or not isinstance(body, list):
            continue

        info = line.get("toolUseResult") if isinstance(line.get("toolUseResult"), dict) else {}
        for block in body:
            if block.get("type") == "tool_result" and block.get("tool_use_id"):
                outcomes[block["tool_use_id"]] = {
                    "errored": bool(block.get("is_error")),
                    "async": info.get("status") == "async_launched" or bool(info.get("isAsync")),
                    "agent_id": info.get("agentId"),
                    "usage": info.get("usage"),
                    "content": block.get("content"),
                    "timestamp": line.get("timestamp"),
                }

    return outcomes


def is_background(spawn: dict, outcome: dict) -> bool:
    return bool((spawn.get("input") or {}).get("run_in_background") or outcome.get("async"))


def inline_records(parent_lines: list[dict], tool_use_id: str) -> list[dict]:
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


def inline_subagent(parent_lines: list[dict], tool_use_id: str, outcome: dict) -> list[dict] | None:
    """A subagent's lines rebuilt from its parent's transcript, or None if there is no record.

    The final call, which the records don't include, is added from the spawn's
    tool_result: its usage, its text as output, its timestamp as the end.
    """
    lines = inline_records(parent_lines, tool_use_id)
    if not lines:
        return None

    model = next((message(line).get("model") for line in lines if message(line).get("model")), None)
    lines.append({
        "type": "assistant",
        "timestamp": outcome.get("timestamp"),
        "message": {
            "id": f"{tool_use_id}/final",
            "model": model,
            "content": [{"type": "text", "text": text_of(outcome.get("content"))}],
            "usage": outcome.get("usage"),
        },
    })
    return lines


def subagent_lines(parent_lines: list[dict], spawn: dict, outcome: dict,
                   subagents: dict[str, tuple[list[dict], str]]) -> tuple[list[dict], str, bool] | None:
    """(lines, agent id, from a dedicated transcript) for a spawn that ran, or None if there are none."""
    tid = spawn["id"]
    if tid in subagents:
        lines, agent_id = subagents[tid]
        return lines, agent_id, True

    lines = inline_subagent(parent_lines, tid, outcome)
    if lines is None:
        return None

    return lines, outcome.get("agent_id") or f"sub-{tid}", False


# --------------------------------------------------------------------------- gaps

def raw_gaps(k: int, ids: list[str], content: list[tuple], starts: list[float | None],
             ends: list[float | None], joins: dict[str, tuple[str, float | None]],
             notified: list[tuple[str, float | None]], spawn_call_id: str | None,
             spawn_end: float | None) -> list[tuple[str, GapKind, float | None, float | None]]:
    """What call k waits for: ``(on, kind, start, prev_end)`` per gap, unclamped.

    joins: foreground spawn tool_use_id -> (subagent's last call id, its end).
    notified: (last call id, end) of background subagents whose completion
    notification is among call k's new content.
    """
    if k == 0:
        if spawn_call_id is None:
            return []

        return [(spawn_call_id, GapKind.SPAWN, starts[0], spawn_end)]

    prev = ids[k - 1]
    has_user_prompt = any(kind is ContentKind.USER_PROMPT for kind, _, _ in content)
    results = [(t, tool_use_id) for kind, t, tool_use_id in content if kind is ContentKind.TOOL_RESULT]
    joined = [joins[tool_use_id] for _, tool_use_id in results if tool_use_id in joins] + notified
    other_result_times = [t for t, tool_use_id in results if tool_use_id not in joins]

    if has_user_prompt:
        gaps = [(prev, GapKind.HUMAN, starts[k], ends[k - 1])]
    elif other_result_times:
        last_result = max((t for t in other_result_times if t is not None), default=starts[k])
        gaps = [(prev, GapKind.TOOL, last_result, ends[k - 1])]
    elif joined:
        # Only waiting on subagents: their JOIN gaps carry the timing.
        gaps = [(prev, GapKind.OTHER, None, None)]
    else:
        gaps = [(prev, GapKind.OTHER, starts[k], ends[k - 1])]

    for last_id, last_end in joined:
        gaps.append((last_id, GapKind.JOIN, starts[k], last_end))

    return gaps
