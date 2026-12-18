"""Builders for small fake Claude Code transcripts."""

import json
from pathlib import Path


def ts(sec: float) -> str:
    whole = int(sec)
    ms = int(round((sec - whole) * 1000))
    return f"2026-03-01T12:{whole // 60:02d}:{whole % 60:02d}.{ms:03d}Z"


def usage(inp, read, create, out):
    return {"input_tokens": inp, "cache_read_input_tokens": read,
            "cache_creation_input_tokens": create, "output_tokens": out}


def user_text(t, text, **extra):
    return {"type": "user", "timestamp": ts(t), "version": "2.1.180", "cwd": "/repo",
            "message": {"role": "user", "content": text}, **extra}


def tool_results(t, *pairs, **extra):
    """pairs: (tool_use_id, content_text)"""
    return {"type": "user", "timestamp": ts(t),
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tid, "content": text} for tid, text in pairs]}, **extra}


def assistant(t, msg_id, blocks, u, model="claude-x", **extra):
    return {"type": "assistant", "timestamp": ts(t), "requestId": f"req-{msg_id}",
            "message": {"id": msg_id, "model": model, "role": "assistant", "content": blocks, "usage": u},
            **extra}


def tool_use(tid, name="Bash", **inp):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def text(s):
    return {"type": "text", "text": s}


def write(path: Path, lines) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return path
