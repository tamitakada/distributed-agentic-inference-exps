"""Convert SWE-chat (Claude Code sessions only) into a compact replay trace.

Usage:
    python3 traces/prepare_trace.py --data-dir data --out data/traces.jsonl

Reads conversations.parquet, subagent_tasks.parquet and conversations_subagents.parquet.
Writes one JSON line per session:

    {"session_id": str,
     "turns": [{"think_time":  seconds the user paused before this turn's prompt (0 for turn 0),
                "max_context": largest prompt+output of any call in the turn (used for clipping),
                "calls": [CALL, ...]}]}

    CALL = {"prompt_tokens": total prompt length of this LLM call,
            "cache_read":    prompt tokens the original API served from its prefix cache,
            "output_tokens": tokens generated,
            "tool_idle":     seconds spent in (non-subagent) tool calls after this LLM call,
            "subagents":     [[CALL, ...], ...]}   # subagents launched by this call, run concurrently
"""
import argparse
import json

import pandas as pd

ASSISTANT_SIDE = ["assistant", "tool_use"]
TOKEN_COLS = ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]

# Subagent transcripts only report input_tokens. We assume Anthropic semantics (uncached tokens only),
# i.e. each call's prompt = previous context + recorded input_tokens. Set False to treat it as the total.
SUBAGENT_INPUT_IS_INCREMENTAL = True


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


def build_calls(rows, subagents, incremental_input=False):
    """Rows of one agent loop (a main-agent turn, or one subagent) -> (list of CALLs, end time)."""
    calls, tool_owner, last = {}, {}, None
    for r in rows.itertuples(index=False):
        if r.role in ASSISTANT_SIDE:
            c = calls.setdefault(r.call_key, {"input": 0, "cache_read": 0, "output": 0,
                                              "end": r.t, "tool_end": None, "subagents": []})
            c["input"] = max(c["input"], r.input_tokens + r.cache_creation_input_tokens + r.cache_read_input_tokens)
            c["cache_read"] = max(c["cache_read"], r.cache_read_input_tokens)
            c["output"] = max(c["output"], r.output_tokens)
            c["end"] = max(c["end"], r.t)
            if r.role == "tool_use":
                if r.tool_call_id in subagents:
                    c["subagents"].append(subagents[r.tool_call_id])
                else:
                    tool_owner[r.tool_call_id] = c
            last = c
        elif r.role == "tool_result" and r.tool_call_id not in subagents:
            c = tool_owner.get(r.tool_call_id, last)
            if c is not None:
                c["tool_end"] = max(c["tool_end"] or r.t, r.t)

    result, context_len, end = [], 0, None
    for c in calls.values():
        prompt = context_len + c["input"] if incremental_input else c["input"]
        if prompt <= 0 or c["output"] <= 0:   # no usage recorded (e.g. API error): skip
            continue
        tool_end = c["tool_end"] or c["end"]
        result.append({"prompt_tokens": int(prompt),
                       "cache_read": int(min(c["cache_read"], prompt)),
                       "output_tokens": int(c["output"]),
                       "tool_idle": round(max(0.0, tool_end - c["end"]), 3),
                       "subagents": c["subagents"]})
        context_len = prompt + c["output"]
        end = tool_end if end is None else max(end, tool_end)
    return result, end


def max_context(calls):
    return max(max([c["prompt_tokens"] + c["output_tokens"]] + [max_context(s) for s in c["subagents"]])
               for c in calls)


def build_session(rows, subagents):
    """All rows of one session -> list of turns. A turn starts at each real user prompt."""
    turn_idx = (rows["turn_type"] == "user_prompt").cumsum()
    rows = rows[turn_idx > 0]                      # drop anything before the first prompt
    turns, last_end = [], None
    for _, turn_rows in rows.groupby(turn_idx[turn_idx > 0], sort=True):
        calls, end = build_calls(turn_rows, subagents)
        if not calls:                              # prompt with no LLM call: fold its time into the next pause
            continue
        prompt_time = turn_rows["t"].iloc[0]
        think = 0.0 if last_end is None else max(0.0, prompt_time - last_end)
        turns.append({"think_time": round(think, 3), "max_context": max_context(calls), "calls": calls})
        last_end = end
    return turns


def load_subagents(data_dir):
    """tool_use_id of the parent's spawn call -> list of CALLs of that subagent."""
    tasks = pd.read_parquet(f"{data_dir}/subagent_tasks.parquet", columns=["task_pk", "tool_use_id"])
    rows = pd.read_parquet(f"{data_dir}/conversations_subagents.parquet",
                           columns=["task_pk", "turn_number", "role", "ts", "input_tokens", "output_tokens"])
    rows["t"] = to_seconds(rows["ts"])
    rows = rows.dropna(subset=["t"]).sort_values(["task_pk", "turn_number"]).reset_index(drop=True)
    rows["response_id"] = None                     # not recorded for subagents
    rows["tool_call_id"] = None
    rows["cache_creation_input_tokens"] = 0
    rows["cache_read_input_tokens"] = 0
    rows[TOKEN_COLS] = rows[TOKEN_COLS].fillna(0).astype(int)
    rows = add_call_keys(rows)

    spawn_id = dict(zip(tasks["task_pk"], tasks["tool_use_id"]))
    subagents = {}
    for task_pk, task_rows in rows.groupby("task_pk"):
        calls, _ = build_calls(task_rows, {}, incremental_input=SUBAGENT_INPUT_IS_INCREMENTAL)
        if calls and task_pk in spawn_id:
            subagents[spawn_id[task_pk]] = calls
    return subagents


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


def count_calls(calls):
    return sum(1 + sum(count_calls(s) for s in c["subagents"]) for c in calls)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="directory with the SWE-chat parquet files")
    p.add_argument("--out", default="traces.jsonl")
    args = p.parse_args()

    subagents = load_subagents(args.data_dir)
    conversations = load_conversations(args.data_dir)

    n_sessions = n_calls = n_skipped = 0
    with open(args.out, "w") as f:
        for session_id, rows in conversations.groupby("session_id", sort=False):
            if session_id.startswith("agent-"):   # subagent transcripts (e.g. warm-up calls), not user sessions
                n_skipped += 1
                continue
            turns = build_session(rows, subagents)
            if turns:
                f.write(json.dumps({"session_id": session_id, "turns": turns}) + "\n")
                n_sessions += 1
                n_calls += sum(count_calls(t["calls"]) for t in turns)
    print(f"wrote {n_sessions} sessions, {n_calls} LLM calls "
          f"({len(subagents)} subagents with transcripts available) to {args.out}; "
          f"skipped {n_skipped} agent-* sessions")


if __name__ == "__main__":
    main()
