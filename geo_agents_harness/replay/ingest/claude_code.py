"""Parse one Claude Code JSONL transcript into a list of API calls.

This layer only reads the file. It knows the Claude Code line format but
nothing about the IR. ``build.py`` turns the result into IR objects.

What a transcript looks like (the parts used here)
--------------------------------------------------
* ``type: "user"`` lines hold the user's prompt text, tool results
  (``tool_result`` blocks), and meta content Claude Code inserted
  (``isMeta: true``) such as command output and caveats.
* ``type: "assistant"`` lines hold model output. One API response can be
  written as several lines (one per content block) that share
  ``message.id``. Those lines are merged into one call here.
  ``message.model == "<synthetic>"`` marks local error messages that were
  never sent to the API. They are skipped.
* ``type: "system", subtype: "compact_boundary"`` marks a context compaction.
  The next user line with ``isCompactSummary: true`` holds the summary.
* ``type: "attachment"`` lines (newer versions) hold content Claude Code
  attached to the prompt, e.g. file contents or reminders.

Everything a call's prompt gained since the previous call is collected as
``Piece`` objects, in file order, on that call's ``inputs``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..ir import SegmentKind

SPAWN_TOOLS = {"Task", "Agent"}
USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")

# Size stand-in for an image block, in characters (converted to tokens like text).
IMAGE_CHARS = 5000

# Text that Claude Code inserts into user messages rather than the user typing it.
_INJECTED_PREFIXES = ("<system-reminder>", "<command-", "<local-command-", "Caveat:")


@dataclass
class Piece:
    """One piece of new prompt content (a text block, a tool result, ...)."""

    kind: SegmentKind
    chars: int
    ts: float | None = None
    tool_use_id: str | None = None      # set for TOOL_RESULT pieces


@dataclass
class ApiCall:
    key: str                            # message.id (or requestId) shared by streamed lines
    model: str | None
    usage: dict[str, Any]
    start_ts: float | None              # timestamp of the last input line before the call
    end_ts: float | None                # timestamp of the call's last assistant line
    inputs: list[Piece] = field(default_factory=list)
    tool_uses: list[dict[str, Any]] = field(default_factory=list)
    compaction_before: bool = False     # a compaction happened since the previous call

    def usage_complete(self) -> bool:
        return all(isinstance(self.usage.get(k), int) for k in USAGE_FIELDS)


@dataclass
class ParsedTranscript:
    calls: list[ApiCall] = field(default_factory=list)
    version: str | None = None          # Claude Code version (most common on the lines)
    cwd: str | None = None
    skipped: Counter = field(default_factory=Counter)


def parse_ts(v: object) -> float | None:
    if not isinstance(v, str) or not v:
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _content_chars(content: object) -> int:
    """Characters in a message/tool_result content (string or list of blocks)."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        n = 0
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "image":
                    n += IMAGE_CHARS
                elif isinstance(b.get("text"), str):
                    n += len(b["text"])
                elif "content" in b:
                    n += _content_chars(b["content"])
            elif isinstance(b, str):
                n += len(b)
        return n
    if content is None:
        return 0
    return len(json.dumps(content))


def _text_kind(text: str, is_meta: bool) -> SegmentKind:
    if is_meta or text.lstrip().startswith(_INJECTED_PREFIXES):
        return SegmentKind.INJECTED
    return SegmentKind.USER_PROMPT


def parse_transcript(path: str | Path, *, is_subagent: bool = False) -> ParsedTranscript:
    """Parse one transcript file.

    is_subagent: subagent transcripts mark every line ``isSidechain: true``.
    In a main transcript those lines belong to an inline subagent (an older
    format), so they are skipped there and counted in ``skipped["sidechain"]``.
    """
    out = ParsedTranscript()
    versions: Counter = Counter()
    pending: list[Piece] = []
    last_input_ts: float | None = None
    compaction = False
    current: ApiCall | None = None

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                out.skipped["bad_json"] += 1
                continue
            if not isinstance(obj, dict):
                out.skipped["bad_json"] += 1
                continue
            if obj.get("isSidechain") and not is_subagent:
                out.skipped["sidechain"] += 1
                continue
            if isinstance(obj.get("version"), str):
                versions[obj["version"]] += 1
            if out.cwd is None and isinstance(obj.get("cwd"), str):
                out.cwd = obj["cwd"]

            typ = obj.get("type")
            ts = parse_ts(obj.get("timestamp"))

            if typ == "system":
                if obj.get("subtype") == "compact_boundary":
                    compaction = True
                continue

            if typ == "attachment":
                pending.append(Piece(SegmentKind.INJECTED, _content_chars(obj.get("attachment")), ts))
                last_input_ts = ts if ts is not None else last_input_ts
                current = None
                continue

            if typ == "user":
                msg = obj.get("message") or {}
                content = msg.get("content")
                if obj.get("isCompactSummary"):
                    compaction = True
                    pending.append(Piece(SegmentKind.COMPACTION_SUMMARY, _content_chars(content), ts))
                elif isinstance(content, str):
                    pending.append(Piece(_text_kind(content, bool(obj.get("isMeta"))), len(content), ts))
                elif isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "tool_result":
                            pending.append(Piece(SegmentKind.TOOL_RESULT, _content_chars(b.get("content")), ts,
                                                 tool_use_id=b.get("tool_use_id")))
                        elif bt == "text":
                            text = b.get("text") or ""
                            pending.append(Piece(_text_kind(text, bool(obj.get("isMeta"))), len(text), ts))
                        elif bt == "image":
                            pending.append(Piece(SegmentKind.USER_PROMPT, IMAGE_CHARS, ts))
                last_input_ts = ts if ts is not None else last_input_ts
                current = None
                continue

            if typ == "assistant":
                msg = obj.get("message") or {}
                if msg.get("model") == "<synthetic>":
                    out.skipped["synthetic"] += 1
                    continue
                key = msg.get("id") or obj.get("requestId") or obj.get("uuid") or f"line-{len(out.calls)}"
                if current is None or current.key != key:
                    current = ApiCall(
                        key=key, model=msg.get("model"), usage={},
                        start_ts=last_input_ts if last_input_ts is not None else ts, end_ts=ts,
                        inputs=pending, compaction_before=compaction,
                    )
                    out.calls.append(current)
                    pending, compaction = [], False
                if isinstance(msg.get("usage"), dict) and msg["usage"]:
                    current.usage = msg["usage"]        # later streamed lines carry the final counts
                if ts is not None:
                    current.end_ts = ts
                for b in msg.get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id"):
                        current.tool_uses.append(b)
                continue

            out.skipped[f"type:{typ}"] += 1

    if pending:
        out.skipped["trailing_inputs"] += len(pending)
    out.version = versions.most_common(1)[0][0] if versions else None
    return out
