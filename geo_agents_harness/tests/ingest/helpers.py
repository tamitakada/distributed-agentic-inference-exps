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


def spawn_result(t, tid, content_text, *, status="completed", agent_id=None, final_usage=None, is_error=False):
    """The parent's tool_result for a spawn, with Claude Code's toolUseResult."""
    block = {"type": "tool_result", "tool_use_id": tid, "content": content_text}
    if is_error:
        block["is_error"] = True
        return {"type": "user", "timestamp": ts(t), "message": {"role": "user", "content": [block]},
                "toolUseResult": "Sibling tool call errored"}

    info = {"status": status, "agentId": agent_id or f"agent-{tid}"}
    if status == "async_launched":
        info["isAsync"] = True

    if final_usage is not None:
        info["usage"] = final_usage

    return {"type": "user", "timestamp": ts(t), "message": {"role": "user", "content": [block]},
            "toolUseResult": info}


def agent_progress(parent_tid, inner_line):
    """Wrap a subagent line the way older Claude Code forwards it into the parent transcript."""
    return {
        "type": "progress",
        "timestamp": inner_line["timestamp"],
        "parentToolUseID": parent_tid,
        "toolUseID": f"agent_msg_{parent_tid}",
        "data": {
            "type": "agent_progress",
            "agentId": f"agent-{parent_tid}",
            "message": {
                "type": inner_line["type"],
                "timestamp": inner_line["timestamp"],
                "message": inner_line["message"],
                "uuid": f"u-{inner_line['timestamp']}",
            },
        },
    }


def task_notification(t, agent_id):
    """How a background subagent's completion reaches its parent."""
    return user_text(t, f"<task-notification>\n<task-id>{agent_id}</task-id>\n<status>completed</status>\n"
                        f"<summary>Agent finished</summary>\n</task-notification>")


def assistant(t, msg_id, blocks, u, model="claude-opus-4-6", stop_reason="end_turn", **extra):
    message = {"id": msg_id, "model": model, "role": "assistant", "content": blocks, "usage": u}
    if stop_reason is not None:
        message["stop_reason"] = stop_reason

    return {"type": "assistant", "timestamp": ts(t), "requestId": f"req-{msg_id}", "message": message, **extra}


def tool_use(tid, name="Bash", **inp):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def text(s):
    return {"type": "text", "text": s}


def write(path: Path, lines) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return path
