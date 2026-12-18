"""JSON (de)serialization for Session. One session per file; stdlib only."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .model import (
    Agent, SandboxKind, Gap, GapKind, LLMCall, Segment, SegmentKind,
    Session, ToolCall, LLMCallRecord,
)

FORMAT_VERSION = 1


def to_dict(s: Session) -> dict[str, Any]:
    return {
        "format_version"    : FORMAT_VERSION,
        "id"                : s.id,
        "source"            : s.source,
        "metadata"          : s.metadata,
        "segments"          : [asdict(x) for x in s.segments.values()],
        "agents"            : [asdict(x) for x in s.agents.values()],
        "llm_calls"         : [asdict(x) for x in s.llm_calls.values()],
        "tool_calls"        : [asdict(x) for x in s.tool_calls.values()],
    }


def from_dict(d: dict[str, Any]) -> Session:
    v = d.get("format_version")
    if v != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {v!r} (expected {FORMAT_VERSION})")
    
    s = Session(id=d["id"], source=d.get("source", ""), metadata=d.get("metadata", {}))
    for x in d["segments"]:
        s.add_segment(Segment(**{**x, "kind": SegmentKind(x["kind"])}))
    for x in d["agents"]:
        s.add_agent(Agent(**{**x, "isolation": SandboxKind(x.get("isolation", "shared"))}))
    for x in d["tool_calls"]:
        s.add_tool_call(ToolCall(**x))
    for x in d["llm_calls"]:
        s.add_llm_call(LLMCall(**{
            **x,
            "input_segments": tuple(x["input_segments"]),
            "gaps": tuple(Gap(on=dd["on"], kind=GapKind(dd["kind"]), gap_s=dd["gap_s"]) for dd in x["gaps"]),
            "recorded": LLMCallRecord(**x["recorded"]) if x.get("recorded") else None,
        }))
    return s


def dumps(s: Session, **kw: Any) -> str:
    return json.dumps(to_dict(s), **kw)


def loads(text: str) -> Session:
    return from_dict(json.loads(text))


def save(s: Session, path: str | Path) -> None:
    Path(path).write_text(dumps(s))


def load(path: str | Path) -> Session:
    return loads(Path(path).read_text())
