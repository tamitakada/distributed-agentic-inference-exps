"""Convert SWE-chat (Claude Code sessions only) into a compact replay trace.

Usage:
    python3 traces/prepare_trace.py --data-dir data --out data/traces.jsonl

Reads conversations.parquet. Writes one JSON line per session:

    {"session_id": str,
     "turns": [{"think_time":  seconds the user paused before this turn's prompt (0 for turn 0),
                "max_context": largest prompt+output of any call in the turn (used for clipping),
                "calls": [CALL, ...]}]}

    CALL = {"prompt_tokens": total prompt length of this LLM call,
            "cache_read":    prompt tokens the original API served from its prefix cache,
            "output_tokens": tokens generated,
            "tool_idle":     seconds from the end of this LLM call to the last result of its tool calls}

Subagents are treated like any other tool call: the time until a spawned subagent's result came back
is idle time of the call that spawned it, and the subagent's own LLM calls are not replayed.
"""
import argparse
import json

import pandas as pd

ASSISTANT_SIDE = ["assistant", "tool_use"]
TOKEN_COLS = ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]


def to_seconds(timestamps):
    """Timestamps (strings or datetimes) -> float seconds since the epoch (NaN if unparseable)."""
    t = pd.to_datetime(timestamps, utc=True, errors="coerce", format="mixed")
    return (t - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)


def add_call_keys(rows):
    """Give every row the key of the original API call it belongs to.
    Rows of one API response share a response_id. When that is missing, a run of consecutive
    assistant/tool_use rows (not interrupted by a user or tool_result row) is one call."""
    run_id = (~rows["role"].isin(ASSISTANT_SIDE)).cumsum().astype(str)
    rows["call_key"] = rows["response_id"].fillna("run" + run_id)
    return rows


def build_calls(rows):
    """Rows of one turn -> (list of CALLs, end time, number of tool calls without a recorded result)."""
    calls, tool_owner, answered, last = {}, {}, set(), None
    for r in rows.itertuples(index=False):
        if r.role in ASSISTANT_SIDE:
            c = calls.setdefault(r.call_key, {"input": 0, "cache_read": 0, "output": 0,
                                              "end": r.t, "tool_end": None})
            c["input"] = max(c["input"], r.input_tokens + r.cache_creation_input_tokens + r.cache_read_input_tokens)
            c["cache_read"] = max(c["cache_read"], r.cache_read_input_tokens)
            c["output"] = max(c["output"], r.output_tokens)
            c["end"] = max(c["end"], r.t)
            if r.role == "tool_use":   # any tool, including spawning a subagent
                tool_owner[r.tool_call_id] = c
            last = c
        elif r.role == "tool_result":
            answered.add(r.tool_call_id)
            c = tool_owner.get(r.tool_call_id, last)
            if c is not None:
                c["tool_end"] = max(c["tool_end"] or r.t, r.t)

    result, context_len, end = [], 0, None
    for c in calls.values():
        prompt = c["input"]
        if prompt <= 0 or c["output"] <= 0:   # no usage recorded (e.g. API error): skip
            continue
        tool_end = c["tool_end"] or c["end"]
        result.append({"prompt_tokens": int(prompt),
                       "cache_read": int(min(c["cache_read"], prompt)),
                       "output_tokens": int(c["output"]),
                       "tool_idle": round(max(0.0, tool_end - c["end"]), 3)})
        end = tool_end if end is None else max(end, tool_end)
    return result, end, len(set(tool_owner) - answered)


def max_context(calls):
    return max(c["prompt_tokens"] + c["output_tokens"] for c in calls)


def build_session(rows):
    """All rows of one session -> (list of turns, tool calls without a recorded result).
    A turn starts at each real user prompt."""
    turn_idx = (rows["turn_type"] == "user_prompt").cumsum()
    rows = rows[turn_idx > 0]                      # drop anything before the first prompt
    turns, last_end, unanswered = [], None, 0
    for _, turn_rows in rows.groupby(turn_idx[turn_idx > 0], sort=True):
        calls, end, missing = build_calls(turn_rows)
        unanswered += missing
        if not calls:                              # prompt with no LLM call: fold its time into the next pause
            continue
        prompt_time = turn_rows["t"].iloc[0]
        think = 0.0 if last_end is None else max(0.0, prompt_time - last_end)
        turns.append({"think_time": round(think, 3), "max_context": max_context(calls), "calls": calls})
        last_end = end
    return turns, unanswered


def load_conversations(data_dir):
    cols = ["session_id", "turn_number", "response_id", "role", "turn_type", "timestamp",
            "tool_call_id"] + TOKEN_COLS
    rows = pd.read_parquet(f"{data_dir}/conversations.parquet", columns=cols,
                           filters=[("agent", "==", "Claude Code"),
                                    ("role", "in", ["user", "assistant", "tool_use", "tool_result"])])
    rows["t"] = to_seconds(rows["timestamp"])
    rows = rows.dropna(subset=["t"]).sort_values(["session_id", "turn_number"]).reset_index(drop=True)
    rows[TOKEN_COLS] = rows[TOKEN_COLS].fillna(0).astype(int)
    return add_call_keys(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="directory with the SWE-chat parquet files")
    p.add_argument("--out", default="traces.jsonl")
    args = p.parse_args()

    conversations = load_conversations(args.data_dir)

    n_sessions = n_calls = n_skipped = n_unanswered = 0
    with open(args.out, "w") as f:
        for session_id, rows in conversations.groupby("session_id", sort=False):
            if session_id.startswith("agent-"):   # subagent transcripts (e.g. warm-up calls), not user sessions
                n_skipped += 1
                continue
            turns, unanswered = build_session(rows)
            n_unanswered += unanswered
            if turns:
                f.write(json.dumps({"session_id": session_id, "turns": turns}) + "\n")
                n_sessions += 1
                n_calls += sum(len(t["calls"]) for t in turns)
    print(f"wrote {n_sessions} sessions, {n_calls} LLM calls to {args.out}; skipped {n_skipped} agent-* sessions")
    if n_unanswered:
        print(f"note: {n_unanswered} tool calls have no recorded result; their idle time ends with the call's "
              f"last recorded tool result (0 if none)")


if __name__ == "__main__":
    main()
