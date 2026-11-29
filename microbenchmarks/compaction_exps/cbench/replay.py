"""Convert a raw Claude Code JSONL transcript (SWE-chat `transcripts/{session_id}.jsonl`)
into OpenHands SDK events, so OpenHands condensers and View semantics apply unchanged.

Mapping
-------
* user text            -> MessageEvent(source="user")
* assistant text only  -> MessageEvent(source="agent")
* assistant tool_use   -> ActionEvent(action=None, tool_call=...)  (one per tool call,
                          sharing llm_response_id, exactly like OpenHands parallel calls)
* user tool_result     -> ReplayToolResultEvent (an ObservationBaseEvent subclass)
* thinking blocks      -> `reasoning_content` on the assistant message; empty /
                          `redacted_thinking` blocks are dropped (counted in stats)
* images               -> replaced with the text "[image omitted]"

The raw transcript is used (not the `conversations` table) because that table truncates
tool results to 10 KB. Claude Code transcripts are a parentUuid DAG (rewinds / edits create
abandoned branches), so the main chain is reconstructed by walking back from the last
message, following `logicalParentUuid` across native compaction boundaries so the whole
session is included. Claude Code's own compaction summaries (`isCompactSummary`) are
dropped, since the history they summarize is already present.

Note: Claude Code's real system prompt and tool schemas are not in the data. We use a
fixed generic system prompt (prompts/agent_system.txt) and synthesize OpenAI-style tool
schemas from the tool calls observed in the session. Both are recorded with every trial.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openhands.sdk.event import ActionEvent, MessageEvent
from openhands.sdk.event.base import N_CHAR_PREVIEW
from openhands.sdk.event.llm_convertible import SystemPromptEvent
from openhands.sdk.event.llm_convertible.observation import ObservationBaseEvent
from openhands.sdk.llm import Message, MessageToolCall, TextContent

DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "agent_system.txt"


class ReplayToolResultEvent(ObservationBaseEvent):
    """A recorded tool result from a foreign harness (no OpenHands Observation type)."""

    content: str
    is_error: bool = False

    def to_llm_message(self) -> Message:
        return Message(
            role="tool",
            content=[TextContent(text=self.content)],
            name=self.tool_name,
            tool_call_id=self.tool_call_id,
        )

    def __str__(self) -> str:
        # Mirrors ObservationEvent.__str__ so the default OpenHands summarizer input
        # (str(event)) has the same shape it would have for native events.
        base_str = f"{self.__class__.__name__} ({self.source})"
        preview = (
            self.content[:N_CHAR_PREVIEW] + "..."
            if len(self.content) > N_CHAR_PREVIEW
            else self.content
        )
        return f"{base_str}\n  Tool: {self.tool_name}\n  Result: {preview}"


@dataclass
class ReplaySession:
    session_id: str
    events: list  # list[LLMConvertibleEvent], SystemPromptEvent first
    tools: list[dict[str, Any]]  # OpenAI chat-completions tool schemas
    system_prompt: str
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Raw transcript handling
# --------------------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> tuple[list[dict], int]:
    entries, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    return entries, bad


def _is_message_entry(e: dict) -> bool:
    return e.get("type") in ("user", "assistant") and isinstance(e.get("message"), dict)


def reconstruct_main_chain(entries: list[dict]) -> tuple[list[dict], str]:
    """Return message entries on the main conversation chain, in order."""
    main = [e for e in entries if not e.get("isSidechain")]
    msg_entries = [e for e in main if _is_message_entry(e)]
    if not msg_entries:
        return [], "empty"
    by_uuid = {e["uuid"]: e for e in main if isinstance(e.get("uuid"), str)}
    if not by_uuid or not isinstance(msg_entries[-1].get("uuid"), str):
        return msg_entries, "linear(no_uuids)"

    chain, seen = [], set()
    cur: dict | None = msg_entries[-1]
    while cur is not None and cur.get("uuid") not in seen:
        seen.add(cur.get("uuid"))
        chain.append(cur)
        parent = cur.get("parentUuid") or cur.get("logicalParentUuid")
        cur = by_uuid.get(parent) if parent else None
    chain.reverse()
    chain_msgs = [e for e in chain if _is_message_entry(e)]

    # Fall back to file order if the DAG walk lost most of the session (broken links).
    if len(chain_msgs) < 0.5 * len(msg_entries):
        return msg_entries, "linear(fallback)"
    return chain_msgs, "dag"


def _blocks(content: Any) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def _tool_result_text(block: dict, stats: dict) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    parts = []
    for b in _blocks(c):
        if b.get("type") == "text":
            parts.append(b.get("text", ""))
        elif b.get("type") == "image":
            stats["images_omitted"] += 1
            parts.append("[image omitted]")
    return "\n".join(parts)


def _json_type(v: Any) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"


def synthesize_tools(observed: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    tools = []
    for name in sorted(observed):
        props = {k: ({"type": t, "items": {}} if t == "array" else {"type": t})
                 for k, t in sorted(observed[name].items())}
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"Claude Code tool `{name}` (schema reconstructed from observed calls).",
                "parameters": {"type": "object", "properties": props},
            },
        })
    return tools


# --------------------------------------------------------------------------------------
# Conversion to OpenHands events
# --------------------------------------------------------------------------------------

def convert_session(
    path: str | Path,
    session_id: str | None = None,
    system_prompt: str | None = None,
) -> ReplaySession:
    path = Path(path)
    session_id = session_id or path.stem
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT_PATH.read_text().strip()

    entries, bad = load_jsonl(path)
    chain, method = reconstruct_main_chain(entries)
    stats: dict[str, Any] = {
        "raw_entries": len(entries), "bad_lines": bad, "chain_method": method,
        "chain_message_entries": len(chain), "user_messages": 0, "assistant_messages": 0,
        "tool_calls": 0, "tool_results": 0, "thinking_kept": 0, "thinking_redacted": 0,
        "images_omitted": 0, "native_compact_summaries_dropped": 0,
        "api_error_messages_dropped": 0, "orphan_tool_results": 0,
    }

    # 1) Merge consecutive assistant entries that belong to the same API message.
    turns: list[tuple[str, str | None, list[dict]]] = []
    for e in chain:
        msg = e["message"]
        if e["type"] == "assistant":
            if e.get("isApiErrorMessage"):
                stats["api_error_messages_dropped"] += 1
                continue
            mid = msg.get("id") or e.get("uuid")
            blocks = _blocks(msg.get("content"))
            if turns and turns[-1][0] == "assistant" and turns[-1][1] == mid:
                turns[-1][2].extend(blocks)
            else:
                turns.append(("assistant", mid, list(blocks)))
        else:
            if e.get("isCompactSummary"):
                stats["native_compact_summaries_dropped"] += 1
                continue
            turns.append(("user", e.get("uuid"), _blocks(msg.get("content"))))

    # 2) Emit OpenHands events.
    events: list = [SystemPromptEvent(
        id="ev-000000", system_prompt=TextContent(text=system_prompt), tools=[]
    )]
    observed_tools: dict[str, dict[str, str]] = {}
    tool_names: dict[str, str] = {}

    def next_id() -> str:
        return f"ev-{len(events):06d}"

    for role, mid, blocks in turns:
        if role == "assistant":
            texts, thoughts, tool_uses = [], [], []
            for b in blocks:
                t = b.get("type")
                if t == "text" and b.get("text", "").strip():
                    texts.append(b["text"])
                elif t == "thinking":
                    if (b.get("thinking") or "").strip():
                        thoughts.append(b["thinking"])
                        stats["thinking_kept"] += 1
                    else:
                        stats["thinking_redacted"] += 1
                elif t == "redacted_thinking":
                    stats["thinking_redacted"] += 1
                elif t == "tool_use":
                    tool_uses.append(b)
            reasoning = "\n\n".join(thoughts) or None
            response_id = str(mid)
            if tool_uses:
                stats["assistant_messages"] += 1
                for i, tu in enumerate(tool_uses):
                    name = str(tu.get("name") or "unknown_tool")
                    call_id = str(tu.get("id") or f"call-{len(events)}")
                    args = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    obs = observed_tools.setdefault(name, {})
                    for k, v in args.items():
                        obs.setdefault(k, _json_type(v))
                    tool_names[call_id] = name
                    events.append(ActionEvent(
                        id=next_id(),
                        thought=[TextContent(text=t) for t in texts] if i == 0 else [],
                        reasoning_content=reasoning if i == 0 else None,
                        action=None,
                        tool_name=name,
                        tool_call_id=call_id,
                        tool_call=MessageToolCall(
                            id=call_id, name=name,
                            arguments=json.dumps(args, ensure_ascii=False),
                            origin="completion",
                        ),
                        llm_response_id=response_id,
                    ))
                    stats["tool_calls"] += 1
            elif texts or reasoning:
                stats["assistant_messages"] += 1
                events.append(MessageEvent(
                    id=next_id(), source="agent", llm_response_id=response_id,
                    llm_message=Message(
                        role="assistant",
                        content=[TextContent(text=t) for t in texts],
                        reasoning_content=reasoning,
                    ),
                ))
        else:
            user_texts = []
            for b in blocks:
                t = b.get("type")
                if t == "tool_result":
                    call_id = str(b.get("tool_use_id"))
                    if call_id not in tool_names:
                        stats["orphan_tool_results"] += 1
                    events.append(ReplayToolResultEvent(
                        id=next_id(),
                        tool_name=tool_names.get(call_id, "unknown_tool"),
                        tool_call_id=call_id,
                        content=_tool_result_text(b, stats),
                        is_error=bool(b.get("is_error")),
                    ))
                    stats["tool_results"] += 1
                elif t == "text" and b.get("text", "").strip():
                    user_texts.append(b["text"])
                elif t == "image":
                    stats["images_omitted"] += 1
                    user_texts.append("[image omitted]")
            if user_texts:
                stats["user_messages"] += 1
                events.append(MessageEvent(
                    id=next_id(), source="user",
                    llm_message=Message(
                        role="user", content=[TextContent(text=t) for t in user_texts]
                    ),
                ))

    stats["events"] = len(events)
    return ReplaySession(
        session_id=session_id, events=events, tools=synthesize_tools(observed_tools),
        system_prompt=system_prompt, stats=stats,
    )
