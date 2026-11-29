"""Render OpenHands events/messages into OpenAI chat-completions dicts.

Uses OpenHands' own `events_to_messages` (which merges parallel tool calls) and
`Message.to_chat_dict` serializer, so the rendered agent context is what an OpenHands
agent would send to a Chat Completions endpoint (including its 50K-char tool-output
truncation). The string serializer is forced so that vLLM sees plain-string content and
the rendered prompt is deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from openhands.sdk.event import ActionEvent, MessageEvent
from openhands.sdk.event.base import LLMConvertibleEvent
from openhands.sdk.llm import Message, TextContent


def messages_to_chat(messages: Sequence[Message], include_reasoning: bool = True) -> list[dict[str, Any]]:
    return [
        m.to_chat_dict(
            cache_enabled=False,
            vision_enabled=False,
            function_calling_enabled=True,
            force_string_serializer=True,
            send_reasoning_content=include_reasoning,
        )
        for m in messages
    ]


def events_to_chat(events: Sequence[LLMConvertibleEvent], include_reasoning: bool = True) -> list[dict[str, Any]]:
    messages = LLMConvertibleEvent.events_to_messages(list(events))
    return messages_to_chat(messages, include_reasoning=include_reasoning)


def _text(contents) -> str:
    return "\n".join(c.text for c in contents if isinstance(c, TextContent))


def full_event_string(event: LLMConvertibleEvent, include_reasoning: bool = False) -> str:
    """Untruncated alternative to OpenHands' `str(event)` (which previews 500 chars and
    omits tool-call arguments). Used when `event_render="full"`."""
    name = event.__class__.__name__
    if isinstance(event, ActionEvent):
        parts = [f"{name} ({event.source})"]
        if include_reasoning and event.reasoning_content:
            parts.append(f"  Reasoning: {event.reasoning_content}")
        thought = _text(event.thought)
        if thought:
            parts.append(f"  Thought: {thought}")
        parts.append(f"  Call: {event.tool_call.name}({event.tool_call.arguments})")
        return "\n".join(parts)
    msg = event.to_llm_message()
    parts = [f"{name} ({event.source})"]
    if include_reasoning and isinstance(event, MessageEvent) and event.reasoning_content:
        parts.append(f"  Reasoning: {event.reasoning_content}")
    if msg.role == "tool":
        parts.append(f"  Tool: {msg.name}")
        parts.append(f"  Result: {_text(msg.content)}")
    else:
        parts.append(f"  {msg.role}: {_text(msg.content)}")
    return "\n".join(parts)


def chat_digest(messages: list[dict[str, Any]]) -> str:
    """Stable hash of a rendered request, so trials can be matched without storing
    multi-megabyte prompts."""
    import hashlib

    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
