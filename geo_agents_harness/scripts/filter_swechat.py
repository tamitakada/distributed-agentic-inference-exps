#!/usr/bin/env python3
"""Filter SWE-chat down to sessions the replay harness can use, and count them.

Run against a local snapshot of the dataset, with the replay package
importable (pip install -e .), e.g.:

    huggingface-cli download SALT-NLP/SWE-chat --repo-type dataset --local-dir data/swe-chat
    python scripts/filter_swechat.py data/swe-chat --out filter_out --workers 8

Outputs (in --out):
    per_session.csv     one row per session: every check (True/False/blank = not evaluated) + stats
    usable_sessions.txt ids of sessions that pass every check
    summary.json        totals, independent failure counts, sequential funnel, stats on usable sessions

A session is usable when ALL of these hold:

  metadata (parquet tables, located with replay.ingest.swechat.SweChatIndex like ingest does)
    claude_code         sessions.agent is Claude Code
    transcript_present  the raw transcript exists locally
    repo_known          repo_id resolves to a repository with a URL
    commit_known        the session's canonical checkpoint links to >= 1 commit SHA

  transcripts: replay.ingest.validate.check_session, the same validation ingest runs
    (parses, unique_lines, known_types, timestamps_complete, calls_identified, has_calls,
    usage_complete, outputs_final, subagents_linked, timestamps_ordered, tokenizable; see
    that module). Its checks run in stages: when one stage fails, later stages are blank.

  the parsed session (only for sessions that pass validation; parsed with ingest's parser)
    min_requests        >= --min-requests API calls by the main agent
    tools_paired        tool_use blocks with no tool_result <= --max-unmatched-tools
    tasks_complete      every subagent_tasks row for the session matches a spawn, and no
                        dedicated transcript ingest uses was still running when recorded

When a subagent has a dedicated transcript AND inline records in its parent, the two are
compared (this doesn't reject the session; ingest uses the dedicated transcript). If they
disagree, a WARNING is printed with the diff size: calls present in only one source, plus
the total prompt-token difference on calls in both (the parent's final usage stands in for
the inline records' missing final call). per_session.csv records source_disagreements,
source_diff_calls and source_diff_tokens.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from replay.ingest import IngestError, parse_session
from replay.ingest.swechat import SweChatIndex
from replay.ingest.transcript import inline_records, message, spawn_outcomes
from replay.ingest.validate import CHECKS, STAGES, ValidSession, check_session

PROMPT_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
SESSION_CHECKS = ["min_requests", "tools_paired", "tasks_complete"]
SUBAGENT_CHECKS = ["subagents_linked", "tasks_complete"]
FUNNEL_ORDER = ["claude_code", "transcript_present", *CHECKS, *SESSION_CHECKS, "repo_known", "commit_known"]


@dataclass(frozen=True)
class Job:
    session_id: str
    transcript: str                                  # main transcript path
    subagents: dict[str, tuple[str, str | None]]     # spawn tool_use_id -> (dedicated transcript path, agent id)
    task_ids: frozenset[str]                         # every subagent_tasks row's tool_use_id
    in_flight: frozenset[str]                        # rows whose subagent was still running
    min_requests: int
    max_unmatched: int


# --------------------------------------------------------------------------- one session

def evaluate(job: Job) -> dict:
    """Checks and stats for one session (run in a worker)."""
    row: dict = {"session_id": job.session_id}
    problems, valid = check_session(job.transcript, job.subagents)

    # A stage after the first failing one wasn't run: its checks are blank.
    failed = {p.check for p in problems}
    reached = next((i for i, stage in enumerate(STAGES) if failed & set(stage)), len(STAGES) - 1)
    for i, stage in enumerate(STAGES):
        for check in stage:
            row[check] = (check not in failed) if i <= reached else None

    row["bad_lines"] = sum(p.check == "parses" for p in problems)
    row["negative_gaps"] = sum(p.check == "timestamps_ordered" for p in problems)
    row["first_problem"] = f"{problems[0].check}: {problems[0].message}" if problems else None
    row["_warnings"] = []
    if valid is None:
        return row

    session, report = parse_session(job.session_id, valid)
    main_calls = session.llm_calls_of("main")
    spawn_ids = {tc.id for tc in session.tool_calls.values() if tc.name in ("Agent", "Task")}
    used_in_flight = job.in_flight & set(job.subagents)
    row["min_requests"] = len(main_calls) >= job.min_requests
    row["tools_paired"] = report.unanswered_tool_uses <= job.max_unmatched
    row["tasks_complete"] = not (job.task_ids - spawn_ids) and not used_in_flight

    starts = [c.recorded_start for c in main_calls if c.recorded_start is not None]
    ends = [c.recorded_end for c in main_calls if c.recorded_end is not None]
    subagents = report.dedicated_subagents + report.inline_subagents
    if subagents == 0:
        agent_mode = "single"
    elif report.inline_subagents == 0:
        agent_mode = "dedicated"
    elif report.dedicated_subagents == 0:
        agent_mode = "inline"
    else:
        agent_mode = "mixed"

    warnings = source_disagreements(job.session_id, valid)
    row.update({
        "agent_mode": agent_mode,
        "n_requests": len(main_calls),
        "subagent_requests": report.calls - len(main_calls),
        "n_subagents": subagents,
        "n_dedicated_subagents": report.dedicated_subagents,
        "n_inline_subagents": report.inline_subagents,
        "n_failed_launches": report.failed_launches,
        "n_background_subagents": report.background_subagents,
        "subagent_depth": report.depth,
        "estimated_outputs": report.estimated_outputs,
        "warm_prefix_tokens": report.warm_prefix_tokens,
        "unmatched_tool_uses": report.unanswered_tool_uses,
        "tools_overlapping_stream": report.tools_overlapping_stream,
        "synthetic_lines": valid.skipped["synthetic"],
        "sidechain_lines": valid.skipped["sidechain"],
        "n_compactions": sum(1 for line in valid.main_lines
                             if line.get("type") == "system" and line.get("subtype") == "compact_boundary"),
        "duration_s": max(ends) - min(starts) if starts and ends else None,
        "source_disagreements": len(warnings),
        "source_diff_calls": sum(w["only_one"] for w in warnings),
        "source_diff_tokens": sum(w["prompt_diff"] for w in warnings),
        "_warnings": warnings,
    })
    return row


def prompt_tokens(usage: object) -> int | None:
    """Prompt size of a call (input + cache read + cache write), or None if a field is missing."""
    if not isinstance(usage, dict) or not all(isinstance(usage.get(f), int) for f in PROMPT_FIELDS):
        return None

    return sum(usage[f] for f in PROMPT_FIELDS)


def call_prompts(lines: list[dict]) -> dict[str, int | None]:
    """Call id -> prompt tokens, in call order: the last line of a call with full prompt-side usage."""
    prompts: dict[str, int | None] = {}
    for line in lines:
        if line.get("type") != "assistant":
            continue

        size = prompt_tokens(message(line).get("usage"))
        if size is not None or message(line)["id"] not in prompts:
            prompts[message(line)["id"]] = size

    return prompts


def source_diff(dedicated: dict[str, int | None], inline: dict[str, int | None],
                final_prompt: int | None) -> tuple[int, int]:
    """(calls in only one source, prompt-token difference on calls in both).

    dedicated, inline: call id -> prompt tokens, in call order. The inline records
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


def source_disagreements(session_id: str, valid: ValidSession) -> list[dict]:
    """Dedicated subagent transcripts whose inline copy in the parent transcript disagrees."""
    parents = [valid.main_lines] + [lines for lines, _ in valid.subagents.values()]
    warnings = []
    for tid, (lines, _) in valid.subagents.items():
        for parent in parents:
            records = inline_records(parent, tid)
            if not records:
                continue

            final_prompt = prompt_tokens(spawn_outcomes(parent).get(tid, {}).get("usage"))
            only_one, prompt_diff = source_diff(call_prompts(lines), call_prompts(records), final_prompt)
            if only_one or prompt_diff:
                warnings.append({"session_id": session_id, "tool_use_id": tid,
                                 "only_one": only_one, "prompt_diff": prompt_diff})

    return warnings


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


# --------------------------------------------------------------------------- the dataset

def is_claude_code(agent: object) -> bool:
    return isinstance(agent, str) and "claude" in agent.lower() and "code" in agent.lower()


def build_jobs(root: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, list[Job]]:
    index = SweChatIndex(root)
    session_ids = index.session_ids()
    if args.limit:
        session_ids = session_ids[:args.limit]

    meta_rows, jobs = [], []
    for sid in session_ids:
        meta = index.meta[sid]
        try:
            path = index.main_transcript(sid)
        except IngestError:
            path = None

        cc = is_claude_code(meta.get("agent"))
        meta_rows.append({
            "session_id": sid,
            "agent": meta.get("agent"),
            "model": meta.get("model"),
            "claude_code": cc,
            "transcript_present": path is not None,
            "repo_known": bool(index.repo_url.get(meta.get("repo_id"))),
            "commit_known": bool(index.commits.get(meta.get("canonical_checkpoint_pk"))),
        })
        # Only Claude Code transcripts are checked: other agents use other formats.
        if path is not None and cc:
            subagents = {tid: (str(p), agent_id) for tid, (p, agent_id) in index.subagents.get(sid, {}).items()}
            jobs.append(Job(sid, str(path), subagents, frozenset(index.task_ids.get(sid, ())),
                            frozenset(index.in_flight.get(sid, ())), args.min_requests, args.max_unmatched_tools))

    return pd.DataFrame(meta_rows), jobs


def passes(df: pd.DataFrame, checks: list[str]) -> pd.Series:
    return df[checks].fillna(False).astype(bool).all(axis=1)


def multi_agent_summary(df: pd.DataFrame) -> dict:
    """Usable sessions by agent mode, and sessions rejected only by subagent checks.

    A rejected session counts when no other check failed. Checks left blank (not
    run, because an earlier validation stage failed) don't count as failures.
    """
    usable = passes(df, FUNNEL_ORDER)
    other_checks = [c for c in FUNNEL_ORDER if c not in SUBAGENT_CHECKS]
    rejected = df["claude_code"].astype(bool) & ~(df[other_checks] == False).any(axis=1) & ~usable
    kinds = df.loc[usable, "agent_mode"].value_counts()
    return {
        "usable_by_mode": {k: int(kinds.get(k, 0)) for k in ("single", "inline", "dedicated", "mixed")},
        "rejected_only_for_subagents": int(rejected.sum()),
        "rejected_sessions_failing": {c: int((rejected & (df[c] == False)).sum()) for c in SUBAGENT_CHECKS},
    }


def summarize(df: pd.DataFrame) -> dict:
    usable = passes(df, FUNNEL_ORDER)
    funnel, mask = [], pd.Series(True, index=df.index)
    for c in FUNNEL_ORDER:
        mask &= df[c].fillna(False).astype(bool)
        funnel.append({"check": c, "remaining": int(mask.sum())})

    cc = df["claude_code"].astype(bool)
    independent = {c: int((df.loc[cc, c] == False).sum()) for c in FUNNEL_ORDER}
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

    meta, jobs = build_jobs(args.data_dir, args)
    print(f"{len(meta)} sessions, checking {len(jobs)} Claude Code transcripts with {args.workers} workers...",
          file=sys.stderr)
    if args.workers > 1:
        # spawn, not fork: pandas/pyarrow threads make fork() deadlock-prone
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(evaluate, jobs, chunksize=16))
    else:
        rows = [evaluate(j) for j in jobs]

    warnings = [w for r in rows for w in r.pop("_warnings", [])]
    df = meta.merge(pd.DataFrame(rows or [{"session_id": None}]), on="session_id", how="left")
    for c in FUNNEL_ORDER + ["agent_mode", "n_subagents", "n_background_subagents", "n_compactions",
                             "n_requests", "subagent_requests", "duration_s"]:
        if c not in df.columns:
            df[c] = None

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "per_session.csv", index=False)
    summary = summarize(df)
    summary["source_disagreements"] = {
        "subagents": len(warnings),
        "sessions": len({w["session_id"] for w in warnings}),
    }
    usable_ids = df.loc[passes(df, FUNNEL_ORDER), "session_id"]
    (args.out / "usable_sessions.txt").write_text("\n".join(map(str, usable_ids)) + ("\n" if len(usable_ids) else ""))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'check':<22}{'remaining':>10}")
    for f in summary["funnel"]:
        print(f"{f['check']:<22}{f['remaining']:>10}")

    print(f"\nusable: {summary['usable_sessions']} of {summary['total_sessions']} sessions "
          f"({summary['claude_code_sessions']} Claude Code)")
    print("independent failures among Claude Code sessions (later validation stages are only run "
          "when earlier ones pass):")
    for c, n in summary["independent_failures_among_claude_code"].items():
        if n:
            print(f"  {c:<22}{n:>8}")

    multi = summary["multi_agent"]
    print("\nusable sessions by agent mode:")
    for mode, n in multi["usable_by_mode"].items():
        print(f"  {mode:<22}{n:>8}")

    print(f"\nrejected only by subagent checks: {multi['rejected_only_for_subagents']}")
    for check, n in multi["rejected_sessions_failing"].items():
        print(f"  {check:<22}{n:>8}")

    for w in warnings:
        print("\n" + warning_banner(w))

    print(f"\ndedicated log vs inline record disagreements: {len(warnings)} subagents in "
          f"{summary['source_disagreements']['sessions']} sessions")
    print(f"\nwrote {args.out}/per_session.csv, usable_sessions.txt, summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
