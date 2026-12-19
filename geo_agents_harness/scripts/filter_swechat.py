#!/usr/bin/env python3
"""Filter SWE-chat down to sessions the replay harness can use, and count them.

Run against a local snapshot of the dataset, e.g.:

    huggingface-cli download SALT-NLP/SWE-chat --repo-type dataset --local-dir data/swe-chat
    python scripts/filter_swechat.py data/swe-chat --out filter_out --workers 8

Outputs (in --out):
    per_session.csv     one row per session: every check (True/False/blank = not evaluated) + stats
    usable_sessions.txt ids of sessions that pass every check
    summary.json        totals, independent failure counts, sequential funnel, stats on usable sessions

A session is usable when ALL of these hold:

  metadata (parquet tables)
    claude_code           sessions.agent is Claude Code
    transcript_present    raw transcript (transcripts/{session_id}.jsonl) exists locally
    repo_known            repo_id resolves to a repository with a URL
    commit_known          the session's canonical checkpoint links to >= 1 commit SHA
                          (needed to materialize repo@commit sandboxes)

  raw transcript (main + every subagent transcript)
    parses                no undecodable line in the main transcript
    unique_lines          no line repeats another line's uuid (some sessions re-append earlier
                          history; those sessions are invalid)
    calls_identified      every assistant line (inline records included) has a message.id, and
                          no call's id reappears after another call started
    no_context_rewrites   no call's prompt is smaller than the previous call's without a
                          compaction in between
    usage_complete        every API call has input/cache_read/cache_creation/output tokens
    outputs_final         every main-agent call ends with a stop_reason; without one, its output
                          count is from the start of streaming, not final
    timestamps_complete   every user/assistant line has a parseable timestamp, and no other line
                          has one that doesn't parse
    timestamps_ordered    no gap that ingest computes is negative, except a tool or spawn gap:
                          Claude Code runs a tool as soon as its tool_use block has streamed, so a
                          tool can finish before the call that made it ends (counted in
                          tools_overlapping_stream). A negative human, join or other gap means the
                          timestamps are out of order. Uses ingest's own helpers, so the replay
                          package must be importable (pip install -e .).
    min_requests          >= --min-requests API calls in the main transcript
    tools_paired          unmatched tool_use blocks (no tool_result) <= --max-unmatched-tools
    subagents_linked      every subagent that ran can be recovered (see "Subagents" below),
                          and every subagent_tasks row for the session matches a spawn
    subagents_valid       every dedicated subagent transcript passes parses/usage/timestamps/
                          tools_paired, and every inline record has prompt-side usage on all
                          of its calls plus final usage in the parent's tool result

Subagents
  A spawn is an Agent/Task tool_use. Spawns whose tool_result has is_error (e.g. "Sibling
  tool call errored") never ran and are ignored. Every other spawn needs one source:

    dedicated   a subagent_tasks row with a stored, finished (not in_flight) transcript
    inline      foreground only: progress lines with data.type "agent_progress" in the
                parent transcript whose parentToolUseID is the spawn (Claude Code 2.1.x
                before dedicated logs). They miss the subagent's final call, so the
                parent's tool result must carry its usage (toolUseResult.usage).

  A spawn is background when its input sets run_in_background or its tool result says
  async_launched. Background subagents leave no inline record, so they need a dedicated log.

  When a subagent has a dedicated log AND inline records in its parent, the two are compared
  (this doesn't reject the session; ingest uses the dedicated log). If they disagree, a WARNING
  is printed with the diff size: calls present in only one source, plus the total prompt-token
  difference on calls in both (the parent's final usage stands in for the inline records'
  missing final call). per_session.csv records source_disagreements, source_diff_calls and
  source_diff_tokens.

  per_session.csv has agent_mode (single / inline / dedicated / mixed) and one count column
  per problem: missing_background, missing_foreground, missing_in_flight, inline_incomplete,
  inline_rewrites (an inline record whose prompt shrinks), dedicated_invalid, orphan_task_rows.

Unknown-format notes: the Claude Code JSONL schema is internal and changed during 2026.
The parser keys on fields that have been stable (type, timestamp, message.id/usage/content,
tool_use/tool_result blocks). Run with --limit 200 first and check per_session.csv
before trusting the full counts.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from replay.ingest.claude_code import IngestError, _latest_ts, _notified_agents, new_content
from replay.ir import SegmentKind

SPAWN_TOOLS = {"Task", "Agent"}
USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
PROMPT_FIELDS = USAGE_FIELDS[:3]

REASON_COLUMNS = [
    "missing_background", "missing_foreground", "missing_in_flight", "inline_incomplete", "inline_rewrites",
    "dedicated_invalid", "orphan_task_rows",
]

FUNNEL_ORDER = [
    "claude_code", "transcript_present", "parses", "unique_lines", "calls_identified", "no_context_rewrites",
    "usage_complete",
    "outputs_final", "timestamps_complete", "timestamps_ordered",
    "min_requests", "tools_paired", "subagents_linked", "subagents_valid", "repo_known", "commit_known",
]


# --------------------------------------------------------------------------- tables

def load_table(root: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load a table stored as {name}.parquet or as shards under a {name}/ directory."""
    files = sorted(set(root.rglob(f"{name}.parquet")) | set(root.rglob(f"{name}/*.parquet"))
                   | set(root.rglob(f"{name}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files for table {name!r} under {root}")
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def resolve(root: Path, rel: object, fallback: Path | None = None) -> Path | None:
    if isinstance(rel, str) and rel:
        for cand in (root / rel, root / rel.lstrip("/")):
            if cand.is_file():
                return cand
    if fallback is not None and fallback.is_file():
        return fallback
    return None


def is_claude_code(agent: object) -> bool:
    return isinstance(agent, str) and "claude" in agent.lower() and "code" in agent.lower()


def truthy(x: object) -> bool:
    if x is None:
        return False
    try:
        if pd.isna(x):
            return False
    except (TypeError, ValueError):
        pass
    return bool(x)


# --------------------------------------------------------------------------- transcript parsing

@dataclass
class CallTimer:
    """Ingest's gap rules, applied to one agent's lines as they are read.

    Feed it the lines ingest keeps for the agent, in order. At each call's first
    line it classifies the gap from the previous call the way ingest does.
    """
    joins: set[str] = field(default_factory=set)              # foreground spawns that ran: results are JOINs
    background_agents: set[str] = field(default_factory=set)  # agent ids of background spawns that ran
    pending: list[dict] = field(default_factory=list)         # input lines of the next call
    key: str | None = None                                    # message id of the current call
    end: float | None = None                                  # last timestamp of the current call
    calls: int = 0
    negative_gaps: int = 0
    tools_overlapping_stream: int = 0
    bad_timestamps: int = 0                                   # input lines whose timestamp doesn't parse
    join_starts: dict[str, float | None] = field(default_factory=dict)      # spawn id -> start of the call taking its result
    notified_starts: dict[str, float | None] = field(default_factory=dict)  # agent id -> start of the call notified of it

    def line(self, obj: dict) -> None:
        if obj.get("type") != "assistant":
            self.pending.append(obj)
            return

        t = _ts(obj.get("timestamp"))
        key = (obj.get("message") or {}).get("id")
        if self.calls and key == self.key:
            if t is not None:
                self.end = t

            return

        try:
            start = _latest_ts(self.pending) or t
            content = new_content(self.pending)
        except IngestError:                # a timestamp that doesn't parse: ingest rejects the session
            self.bad_timestamps += 1
            start, content = t, []

        results = [(ts, tid) for kind, ts, tid in content if kind is SegmentKind.TOOL_RESULT]
        notified = [a for a in _notified_agents(self.pending) if a in self.background_agents]
        if self.calls:
            self._check(start, content, results, notified)

        for _, tid in results:
            if tid in self.joins:
                self.join_starts[tid] = start

        for agent_id in notified:
            self.notified_starts[agent_id] = start

        self.pending = []
        self.calls += 1
        self.key = key
        self.end = t

    def _check(self, start: float | None, content: list, results: list, notified: list) -> None:
        """Ingest's _call_gaps: which gap call k has, and whether it is negative."""
        other_results = [ts for ts, tid in results if tid not in self.joins]
        joined = len(other_results) < len(results) or notified
        if any(kind is SegmentKind.USER_PROMPT for kind, _, _ in content) or not (other_results or joined):
            # HUMAN, or OTHER: from the previous call's end to this call's start
            if start is not None and self.end is not None and start < self.end:
                self.negative_gaps += 1
        elif other_results:
            # TOOL: from the previous call's end to the last tool result
            last = max((ts for ts in other_results if ts is not None), default=start)
            if last is not None and self.end is not None and last < self.end:
                self.tools_overlapping_stream += 1


@dataclass
class TranscriptStats:
    lines: int = 0
    bad_json: int = 0
    repeated_lines: int = 0           # lines whose uuid already appeared in this file
    calls_without_id: int = 0         # assistant lines (inline records included) with no message.id
    split_calls: int = 0              # call ids that reappear after another call started
    context_rewrites: int = 0         # calls whose prompt shrank with no compaction before them
    calls_without_stop: int = 0       # calls with no stop_reason on any of their lines
    call_prompts: dict[str, int | None] = field(default_factory=dict)  # call key -> prompt tokens, in order
    api_calls: int = 0
    synthetic_calls: int = 0          # Claude Code's local error messages (model "<synthetic>")
    calls_missing_usage: int = 0
    lines_missing_ts: int = 0
    tool_uses: int = 0
    unmatched_tool_uses: int = 0
    compactions: int = 0
    sidechain_lines: int = 0
    first_ts: float | None = None
    last_ts: float | None = None
    spawns: list[dict] = field(default_factory=list)   # {"tool_use_id", "subagent_type", "isolation", "background"}
    # spawn tool_use_id -> {"errored", "async", "final_usage_ok"} from the spawn's tool_result
    spawn_results: dict[str, dict] = field(default_factory=dict)
    # spawn tool_use_id -> {"calls": message id -> prompt tokens (in order), "full": ids with prompt-side usage,
    #                       "last": the previous record's message id}
    inline: dict[str, dict] = field(default_factory=dict)
    # spawn tool_use_id -> CallTimer over its inline records
    inline_timers: dict[str, CallTimer] = field(default_factory=dict)
    timer: CallTimer = field(default_factory=CallTimer)


def _ts(v: object) -> float | None:
    if not isinstance(v, str) or not v:
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_transcript(path: Path, is_subagent: bool = False) -> TranscriptStats:
    st = TranscriptStats()
    timer = st.timer
    calls: dict[str, dict] = {}            # call key -> last usage seen (streamed blocks repeat it)
    tool_uses: dict[str, dict] = {}
    results: set[str] = set()
    seen_uuids: set[str] = set()
    stopped: dict[str, bool] = {}           # call key -> a line of the call has a stop_reason
    compacted_before: dict[str, bool] = {}  # call key -> a compaction came before the call
    compaction_pending = False
    last_key = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            st.lines += 1
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None

            if not isinstance(obj, dict):
                st.bad_json += 1
                continue

            if obj.get("uuid") in seen_uuids:
                st.repeated_lines += 1
            elif obj.get("uuid"):
                seen_uuids.add(obj["uuid"])

            typ = obj.get("type")
            msg = obj.get("message") or {}
            synthetic = typ == "assistant" and msg.get("model") == "<synthetic>"
            if not synthetic and not (obj.get("isSidechain") and not is_subagent):
                timer.line(obj)                 # the lines ingest keeps (read_lines)

            if obj.get("isSidechain"):
                st.sidechain_lines += 1
            if (typ == "system" and obj.get("subtype") == "compact_boundary") or obj.get("isCompactSummary"):
                st.compactions += 1
                compaction_pending = True

            if typ == "progress":
                record_inline(st, obj)
                continue

            if typ not in ("user", "assistant"):
                continue

            t = _ts(obj.get("timestamp"))
            if t is None:
                st.lines_missing_ts += 1
            else:
                st.first_ts = t if st.first_ts is None else min(st.first_ts, t)
                st.last_ts = t if st.last_ts is None else max(st.last_ts, t)

            content = msg.get("content")
            blocks = content if isinstance(content, list) else []

            if typ == "assistant":
                if msg.get("model") == "<synthetic>":
                    st.synthetic_calls += 1
                elif not msg.get("id"):
                    st.calls_without_id += 1
                else:
                    key = msg["id"]
                    if key != last_key and key in calls:
                        st.split_calls += 1
                    last_key = key

                    if key not in compacted_before:
                        compacted_before[key] = compaction_pending
                        compaction_pending = False

                    usage = msg.get("usage")
                    if usage or key not in calls:
                        calls[key] = usage or {}

                    stopped[key] = stopped.get(key, False) or bool(msg.get("stop_reason"))
                for b in blocks:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id"):
                        tool_uses[b["id"]] = b
            else:
                for b in blocks:
                    if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id"):
                        results.add(b["tool_use_id"])
                        spawn = tool_uses.get(b["tool_use_id"], {})
                        if spawn.get("name") in SPAWN_TOOLS:
                            result = spawn_result(b, obj.get("toolUseResult"), obj.get("timestamp"))
                            st.spawn_results[b["tool_use_id"]] = result
                            if result["errored"]:
                                continue

                            if (spawn.get("input") or {}).get("run_in_background") or result["async"]:
                                timer.background_agents.add(result["agent_id"])
                            else:
                                timer.joins.add(b["tool_use_id"])

    st.api_calls = len(calls)
    st.call_prompts = {k: prompt_tokens(u) for k, u in calls.items()}
    st.calls_without_stop = sum(1 for done in stopped.values() if not done)
    prompts = [(prompt_tokens(u), compacted_before.get(k, False)) for k, u in calls.items()]
    st.context_rewrites = count_shrinks(prompts)
    st.calls_missing_usage = sum(
        1 for u in calls.values() if not all(isinstance(u.get(k), int) for k in USAGE_FIELDS)
    )
    st.tool_uses = len(tool_uses)
    st.unmatched_tool_uses = sum(1 for tid in tool_uses if tid not in results)
    for tid, b in tool_uses.items():
        if b.get("name") in SPAWN_TOOLS:
            inp = b.get("input") if isinstance(b.get("input"), dict) else {}
            st.spawns.append({
                "tool_use_id": tid,
                "subagent_type": inp.get("subagent_type"),
                "isolation": "worktree" if inp.get("isolation") == "worktree" else "shared",
                "background": bool(inp.get("run_in_background")),
            })
    return st


def is_before(start: float | None, end: float | None) -> bool:
    """A JOIN gap from end to start is negative."""
    return start is not None and end is not None and start < end


def has_fields(usage: object, fields: tuple[str, ...]) -> bool:
    return isinstance(usage, dict) and all(isinstance(usage.get(k), int) for k in fields)


def prompt_tokens(usage: object) -> int | None:
    """Prompt size of a call (input + cache read + cache write), or None if a field is missing."""
    if not has_fields(usage, PROMPT_FIELDS):
        return None

    return sum(usage[k] for k in PROMPT_FIELDS)


def count_shrinks(prompts: list[tuple[int | None, bool]]) -> int:
    """Calls whose prompt is smaller than the previous call's, with no compaction before them.

    prompts: (prompt tokens or None, compaction before this call) in call order.
    """
    shrinks = 0
    previous = None
    for size, compacted in prompts:
        if size is not None and previous is not None and size < previous and not compacted:
            shrinks += 1

        if size is not None:
            previous = size

    return shrinks


def spawn_result(block: dict, tool_use_result: object, timestamp: object = None) -> dict:
    """What a spawn's tool_result says about the subagent."""
    info = tool_use_result if isinstance(tool_use_result, dict) else {}
    return {
        "timestamp": timestamp,
        "agent_id": info.get("agentId"),
        "errored": bool(block.get("is_error")),
        "async": info.get("status") == "async_launched" or bool(info.get("isAsync")),
        "final_usage_ok": has_fields(info.get("usage"), USAGE_FIELDS),
        "final_prompt": prompt_tokens(info.get("usage")),
    }


def source_diff(dedicated: dict[str, int | None], inline: dict[str, int | None],
                final_prompt: int | None) -> tuple[int, int]:
    """(calls in only one source, prompt-token difference on calls in both).

    dedicated, inline: call key -> prompt tokens, in call order. The inline records
    lack the subagent's final call; the parent's final usage stands in for the
    dedicated log's last call.
    """
    inline = dict(inline)
    last = next(reversed(dedicated), None)
    if final_prompt is not None and last is not None and last not in inline:
        inline[last] = final_prompt

    only_one = len(dedicated.keys() ^ inline.keys())
    shared = dedicated.keys() & inline.keys()
    prompt_diff = sum(abs((dedicated[k] or 0) - (inline[k] or 0)) for k in shared)
    return only_one, prompt_diff


def warning_banner(w: dict) -> str:
    rule = "=" * 78
    return "\n".join([
        rule,
        f"WARNING: session {w['session_id']}: the dedicated log and the inline record disagree",
        f"         for the subagent spawned by {w['tool_use_id']}. Ingest uses the dedicated log.",
        f"         calls in only one source: {w['only_one']}",
        f"         prompt-token difference on calls in both: {w['prompt_diff']}",
        rule,
    ])


def record_inline(st: TranscriptStats, obj: dict) -> None:
    """Record one inline subagent message (a progress line with data.type agent_progress)."""
    data = obj.get("data") or {}
    inner = data.get("message") or {}
    if data.get("type") != "agent_progress":
        return

    # Ingest rebuilds the subagent's lines from these records (_inline_records).
    timer = st.inline_timers.setdefault(obj.get("parentToolUseID"), CallTimer())
    timer.line({
        "type": inner.get("type"),
        "timestamp": inner.get("timestamp") or obj.get("timestamp"),
        "message": inner.get("message") or {},
    })
    if inner.get("type") != "assistant":
        return

    msg = inner.get("message") or {}
    key = msg.get("id")
    if not key:
        st.calls_without_id += 1
        return

    record = st.inline.setdefault(obj.get("parentToolUseID"), {"calls": {}, "full": set(), "last": None})
    if key != record["last"] and key in record["calls"]:
        st.split_calls += 1
    record["last"] = key

    size = prompt_tokens(msg.get("usage"))
    if size is not None or key not in record["calls"]:
        record["calls"][key] = size

    if size is not None:
        record["full"].add(key)


def transcript_ok(st: TranscriptStats, max_unmatched: int) -> dict[str, bool]:
    return {
        "parses": st.bad_json == 0 and st.lines > 0,
        "unique_lines": st.repeated_lines == 0,
        "calls_identified": st.calls_without_id == 0 and st.split_calls == 0,
        "no_context_rewrites": st.context_rewrites == 0,
        "usage_complete": st.api_calls > 0 and st.calls_missing_usage == 0,
        "timestamps_complete": st.lines_missing_ts == 0 and st.timer.bad_timestamps == 0,
        "tools_paired": st.unmatched_tool_uses <= max_unmatched,
    }


# --------------------------------------------------------------------------- per-session work

@dataclass
class Job:
    session_id: str
    transcript: str | None
    tasks: list[dict]          # {"tool_use_id", "path", "in_flight"}
    min_requests: int
    max_unmatched: int


def evaluate(job: Job) -> dict:
    row: dict = {"session_id": job.session_id}
    if job.transcript is None:
        return row
    main = parse_transcript(Path(job.transcript))
    ok = transcript_ok(main, job.max_unmatched)
    row.update(ok)
    row["min_requests"] = main.api_calls >= job.min_requests
    row["outputs_final"] = main.calls_without_stop == 0
    row["calls_without_stop"] = main.calls_without_stop
    row.update({
        "n_requests": main.api_calls, "n_tool_uses": main.tool_uses,
        "unmatched_tool_uses": main.unmatched_tool_uses, "bad_json": main.bad_json,
        "calls_missing_usage": main.calls_missing_usage, "lines_missing_ts": main.lines_missing_ts,
        "synthetic_calls": main.synthetic_calls, "n_compactions": main.compactions,
        "sidechain_lines": main.sidechain_lines,
        "duration_s": (main.last_ts - main.first_ts) if main.first_ts is not None else None,
    })

    # Subagents: every one that ran must come from a dedicated log or an inline record.
    # Walk breadth-first so spawns made inside dedicated subagent transcripts are covered too.
    tasks_by_id = {t["tool_use_id"]: t for t in job.tasks}
    seen_tasks: set[str] = set()
    pending = [(spawn, main) for spawn in main.spawns]
    transcripts = [main]                 # every transcript read for this session, for bad-line counts
    sources: Counter = Counter()         # dedicated / inline / failed_launch
    problems: Counter = Counter()        # REASON_COLUMNS
    n_worktree, n_background, sub_requests = 0, 0, 0
    disagreements = []                   # dedicated logs whose inline copy differs
    timers = [main.timer]                # every agent's CallTimer, for gap counts
    negative_joins = 0
    while pending:
        spawn, parent = pending.pop()
        tid = spawn["tool_use_id"]
        result = parent.spawn_results.get(tid, {})
        task = tasks_by_id.get(tid)
        if task is not None:
            seen_tasks.add(tid)

        if result.get("errored"):
            sources["failed_launch"] += 1
            continue

        background = spawn["background"] or result.get("async", False)
        if task is not None and task["path"] is not None and not task["in_flight"]:
            sources["dedicated"] += 1
            sub = parse_transcript(Path(task["path"]), is_subagent=True)
            transcripts.append(sub)
            timers.append(sub.timer)
            if background:
                join_start = parent.timer.notified_starts.get(result.get("agent_id"))
            else:
                join_start = parent.timer.join_starts.get(tid)

            negative_joins += is_before(join_start, sub.timer.end)
            sub_requests += sub.api_calls
            if not all(transcript_ok(sub, job.max_unmatched).values()):
                problems["dedicated_invalid"] += 1

            if tid in parent.inline:
                only_one, prompt_diff = source_diff(sub.call_prompts, parent.inline[tid]["calls"],
                                                    result.get("final_prompt"))
                if only_one or prompt_diff:
                    disagreements.append({"session_id": job.session_id, "tool_use_id": tid,
                                          "only_one": only_one, "prompt_diff": prompt_diff})

            pending.extend((nested, sub) for nested in sub.spawns)
        elif not background and tid in parent.inline:
            sources["inline"] += 1
            record = parent.inline[tid]
            sub_requests += len(record["calls"]) + 1          # + the final call from the tool result
            if record["full"] != set(record["calls"]) or not result.get("final_usage_ok"):
                problems["inline_incomplete"] += 1

            if count_shrinks([(size, False) for size in record["calls"].values()]):
                problems["inline_rewrites"] += 1

            # Ingest adds the final call from the tool result, at the result's timestamp.
            timer = parent.inline_timers[tid]
            timer.line({"type": "assistant", "timestamp": result.get("timestamp"),
                        "message": {"id": f"{tid}/final"}})
            timers.append(timer)
            negative_joins += is_before(parent.timer.join_starts.get(tid), timer.end)
        elif task is not None and task["in_flight"]:
            problems["missing_in_flight"] += 1
            continue
        elif background:
            problems["missing_background"] += 1
            continue
        else:
            problems["missing_foreground"] += 1
            continue

        n_worktree += spawn["isolation"] == "worktree"
        n_background += background

    problems["orphan_task_rows"] = len(set(tasks_by_id) - seen_tasks)
    negative_gaps = sum(t.negative_gaps for t in timers) + negative_joins
    if any(t.bad_timestamps for t in timers):
        row["timestamps_complete"] = False
    row["timestamps_ordered"] = negative_gaps == 0
    row["negative_gaps"] = negative_gaps
    row["tools_overlapping_stream"] = sum(t.tools_overlapping_stream for t in timers)

    if sources["dedicated"] + sources["inline"] == 0:
        agent_mode = "single"
    elif sources["inline"] == 0:
        agent_mode = "dedicated"
    elif sources["dedicated"] == 0:
        agent_mode = "inline"
    else:
        agent_mode = "mixed"

    linked_problems = ("missing_background", "missing_foreground", "missing_in_flight", "orphan_task_rows")
    row["bad_lines"] = sum(t.bad_json for t in transcripts)
    row.update({
        "subagents_linked": not any(problems[k] for k in linked_problems),
        "subagents_valid": not (problems["inline_incomplete"] or problems["inline_rewrites"]
                                or problems["dedicated_invalid"]),
        "agent_mode": agent_mode,
        "n_subagents": sources["dedicated"] + sources["inline"],
        "n_dedicated_subagents": sources["dedicated"],
        "n_inline_subagents": sources["inline"],
        "n_failed_launches": sources["failed_launch"],
        "n_worktree_subagents": n_worktree,
        "n_background_subagents": n_background,
        "subagent_requests": sub_requests,
    })
    row.update({k: problems[k] for k in REASON_COLUMNS})
    row["source_disagreements"] = len(disagreements)
    row["source_diff_calls"] = sum(d["only_one"] for d in disagreements)
    row["source_diff_tokens"] = sum(d["prompt_diff"] for d in disagreements)
    row["_warnings"] = disagreements
    return row


# --------------------------------------------------------------------------- main

def build_jobs(root: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, list[Job]]:
    sessions = load_table(root, "sessions", ["session_id", "agent", "repo_id", "canonical_checkpoint_pk",
                                             "transcript_path", "model"])
    logs = load_table(root, "session_logs", ["session_id", "transcript_path"])
    repos = load_table(root, "repositories", ["repo_id", "url"])
    commits = load_table(root, "commits", ["checkpoint_pk", "commit_sha"])
    try:
        tasks = load_table(root, "subagent_tasks", ["session_id", "tool_use_id", "transcript_path", "in_flight"])
    except FileNotFoundError:
        print("warning: no subagent_tasks table; every subagent spawn will count as unlinked", file=sys.stderr)
        tasks = pd.DataFrame(columns=["session_id", "tool_use_id", "transcript_path", "in_flight"])

    if args.limit:
        sessions = sessions.head(args.limit)

    log_path = dict(zip(logs["session_id"], logs["transcript_path"]))
    repo_url = dict(zip(repos["repo_id"], repos["url"]))
    commit_cps = set(commits.loc[commits["commit_sha"].map(truthy), "checkpoint_pk"])
    tasks_by_session: dict[str, list[dict]] = defaultdict(list)
    for t in tasks.itertuples(index=False):
        tasks_by_session[t.session_id].append({
            "tool_use_id": t.tool_use_id,
            "path": str(p) if (p := resolve(root, t.transcript_path)) else None,
            "in_flight": truthy(t.in_flight),
        })

    meta_rows, jobs = [], []
    for s in sessions.itertuples(index=False):
        sid = s.session_id
        rel = log_path.get(sid) or getattr(s, "transcript_path", None)
        path = resolve(root, rel, fallback=root / "transcripts" / f"{sid}.jsonl")
        cc = is_claude_code(s.agent)
        meta_rows.append({
            "session_id": sid, "agent": s.agent, "model": getattr(s, "model", None),
            "claude_code": cc,
            "transcript_present": path is not None,
            "repo_known": truthy(repo_url.get(s.repo_id)),
            "commit_known": s.canonical_checkpoint_pk in commit_cps,
        })
        # Parse transcripts only for Claude Code sessions: other agents use other formats.
        jobs.append(Job(sid, str(path) if (path and cc) else None, tasks_by_session.get(sid, []),
                        args.min_requests, args.max_unmatched_tools))
    return pd.DataFrame(meta_rows), jobs


def passes(df: pd.DataFrame, checks: list[str]) -> pd.Series:
    return df[checks].fillna(False).astype(bool).all(axis=1)


def multi_agent_summary(df: pd.DataFrame) -> dict:
    """Usable sessions by agent mode, and why multi-agent sessions were rejected.

    Rejections count sessions that pass every check except the two subagent checks,
    so each reason shows what that rule alone costs. A session can have several reasons.
    """
    usable = passes(df, FUNNEL_ORDER)
    other_checks = [c for c in FUNNEL_ORDER if c not in ("subagents_linked", "subagents_valid")]
    rejected = passes(df, other_checks) & ~usable
    kinds = df.loc[usable, "agent_mode"].value_counts()
    return {
        "usable_by_mode": {k: int(kinds.get(k, 0)) for k in ("single", "inline", "dedicated", "mixed")},
        "rejected_only_for_subagents": int(rejected.sum()),
        "rejected_sessions_with": {c: int((rejected & (df[c].fillna(0) > 0)).sum()) for c in REASON_COLUMNS},
    }


def summarize(df: pd.DataFrame, checks: list[str]) -> dict:
    usable = passes(df, checks)
    funnel, mask = [], pd.Series(True, index=df.index)
    for c in checks:
        mask &= df[c].fillna(False).astype(bool)
        funnel.append({"check": c, "remaining": int(mask.sum())})
    cc = df["claude_code"].astype(bool)
    independent = {
        c: int((df.loc[cc, c].notna() & ~df.loc[cc, c].fillna(True).astype(bool)).sum()) for c in checks
    }
    u = df[usable]

    def med(col: str) -> float | None:
        vals = u[col].dropna()
        return float(statistics.median(vals)) if len(vals) else None

    return {
        "total_sessions": int(len(df)),
        "claude_code_sessions": int(cc.sum()),
        "usable_sessions": int(usable.sum()),
        "funnel": funnel,
        "independent_failures_among_claude_code": independent,
        "multi_agent": multi_agent_summary(df),
        "usable_stats": {
            "with_subagents": int((u["n_subagents"] > 0).sum()) if len(u) else 0,
            "with_worktree_subagents": int((u["n_worktree_subagents"] > 0).sum()) if len(u) else 0,
            "with_background_subagents": int((u["n_background_subagents"] > 0).sum()) if len(u) else 0,
            "with_compactions": int((u["n_compactions"] > 0).sum()) if len(u) else 0,
            "total_main_requests": int(u["n_requests"].sum()) if len(u) else 0,
            "total_subagent_requests": int(u["subagent_requests"].sum()) if len(u) else 0,
            "median_requests": med("n_requests"),
            "median_duration_s": med("duration_s"),
            "distinct_models": sorted(map(str, u["model"].dropna().unique()))[:20] if len(u) else [],
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="local snapshot of SALT-NLP/SWE-chat")
    ap.add_argument("--out", type=Path, default=Path("filter_out"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0, help="only look at the first N sessions")
    ap.add_argument("--min-requests", type=int, default=2)
    ap.add_argument("--max-unmatched-tools", type=int, default=0,
                    help="allowed tool_use blocks with no tool_result (e.g. 1 for an interrupted last call)")
    args = ap.parse_args(argv)
    checks = list(FUNNEL_ORDER)

    meta, jobs = build_jobs(args.data_dir, args)
    todo = [j for j in jobs if j.transcript is not None]
    print(f"{len(meta)} sessions, parsing {len(todo)} Claude Code transcripts with {args.workers} workers...",
          file=sys.stderr)
    if args.workers > 1:
        # spawn, not fork: pandas/pyarrow threads make fork() deadlock-prone
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(evaluate, todo, chunksize=16))
    else:
        rows = [evaluate(j) for j in todo]

    warnings = [w for r in rows for w in r.pop("_warnings", [])]
    df = meta.merge(pd.DataFrame(rows or [{"session_id": None}]), on="session_id", how="left")
    for c in checks + REASON_COLUMNS + ["agent_mode", "n_dedicated_subagents", "n_inline_subagents",
                                        "n_failed_launches", "bad_lines", "n_subagents",
                       "source_disagreements", "source_diff_calls", "source_diff_tokens",
                       "negative_gaps", "tools_overlapping_stream",
                       "n_worktree_subagents", "n_background_subagents", "n_compactions", "n_requests",
                       "subagent_requests", "duration_s"]:
        if c not in df.columns:
            df[c] = None

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "per_session.csv", index=False)
    summary = summarize(df, checks)
    summary["source_disagreements"] = {
        "subagents": len(warnings),
        "sessions": len({w["session_id"] for w in warnings}),
    }
    usable_ids = df.loc[passes(df, checks), "session_id"]
    (args.out / "usable_sessions.txt").write_text("\n".join(map(str, usable_ids)) + ("\n" if len(usable_ids) else ""))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'check':<22}{'remaining':>10}")
    for f in summary["funnel"]:
        print(f"{f['check']:<22}{f['remaining']:>10}")
    print(f"\nusable: {summary['usable_sessions']} of {summary['total_sessions']} sessions "
          f"({summary['claude_code_sessions']} Claude Code)")
    print("independent failures among Claude Code sessions:")
    for c, n in summary["independent_failures_among_claude_code"].items():
        if n:
            print(f"  {c:<22}{n:>8}")
    multi = summary["multi_agent"]
    print("\nusable sessions by agent mode:")
    for mode, n in multi["usable_by_mode"].items():
        print(f"  {mode:<22}{n:>8}")

    print(f"\nrejected only for subagent reasons: {multi['rejected_only_for_subagents']}")
    print("  sessions with each problem (a session can have several):")
    for reason, n in multi["rejected_sessions_with"].items():
        print(f"    {reason:<24}{n:>8}")

    for w in warnings:
        print("\n" + warning_banner(w))

    print(f"\ndedicated log vs inline record disagreements: {len(warnings)} subagents in "
          f"{summary['source_disagreements']['sessions']} sessions")
    print(f"\nwrote {args.out}/per_session.csv, usable_sessions.txt, summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
