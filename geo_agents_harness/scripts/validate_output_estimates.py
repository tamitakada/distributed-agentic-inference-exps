#!/usr/bin/env python3
"""Check the subagent output-token estimate against main-agent calls, and plot its error CDF.

Subagent output_tokens isn't final in the traces, so ingest estimates it (see
replay/ingest/claude_code.py). The main agent's output_tokens IS final, so the
same estimator is run on the main agent's tool-loop steps (a call followed by a
call that adds only tool results) and compared with the recorded value.

For each session, the wrapper overhead is fitted on half of its steps and the
estimate is scored on the other half (and vice versa), so no step is scored with
an overhead fitted on itself. --in-sample fits on all steps instead, as ingest does.

    python scripts/validate_output_estimates.py data/swe-chat --ir-dir ir/ --out validation/ --workers 8

Sessions come from --ir-dir (one {session_id}.json per ingested session) or
--sessions (a file with one id per line). Outputs, in --out:

    steps.csv                      one row per scored step: session, call, true and estimated output, % error
    summary.json                   counts and error percentiles
    output_estimate_error_cdf.png  CDF of |% error| across all scored steps

Needs matplotlib, pandas and pyarrow, plus this package (pip install -e .).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ctok

from replay.ingest.output_estimate import fit_overhead, growth_estimate, tool_loop_steps
from replay.ingest.transcript import IngestError, split_calls, visible_output
from replay.ingest.validate import validate_session
from replay.ingest.swechat import SweChatIndex

THRESHOLDS = (10, 25, 50)            # % error marks reported and labeled on the plot

# Chart colors: series slot 1, secondary ink, gridline, baseline, primary ink.
SERIES = "#257de0"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
INK_1 = "#191919"


def score_session(job: tuple[str, str, bool]) -> tuple[str, list[dict], str | None]:
    """(session id, scored steps, error). Runs in a worker process."""
    session_id, path, in_sample = job
    try:
        calls = split_calls(validate_session(path).main_lines, Counter())
        steps = tool_loop_steps(calls)
    except (IngestError, OSError) as e:
        return session_id, [], str(e)

    if len(steps) < 2:
        return session_id, [], f"only {len(steps)} tool-loop steps"

    rows = []
    for parity in (0, 1):
        scored = [s for i, s in enumerate(steps) if i % 2 == parity]
        fitted_on = steps if in_sample else [s for i, s in enumerate(steps) if i % 2 != parity]
        overhead = fit_overhead(fitted_on)
        for step in scored:
            estimate = growth_estimate(step.growth, step.content_tokens, step.pieces, overhead)
            source = "growth"
            if estimate <= 0:
                # Same fallback as ingest: the visible output, a lower bound.
                estimate = ctok.token_count(visible_output(calls[step.call][1]), step.version)
                source = "visible output"

            rows.append({
                "session_id": session_id,
                "call": step.call,
                "true_output": step.output_tokens,
                "estimate": estimate,
                "pct_error": 100.0 * (estimate - step.output_tokens) / step.output_tokens,
                "estimate_source": source,
                "overhead": overhead,
            })

    rows.sort(key=lambda r: r["call"])
    return session_id, rows, None


def session_ids(args: argparse.Namespace) -> list[str]:
    if args.sessions:
        return args.sessions.read_text().split()

    return sorted(p.stem for p in args.ir_dir.glob("*.json"))


def percentile(sorted_values: list[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(q * (len(sorted_values) - 1)))]


def summarize(rows: list[dict], sessions: int, failed: dict[str, str]) -> dict:
    absolute = sorted(abs(r["pct_error"]) for r in rows)
    signed = sorted(r["pct_error"] for r in rows)
    return {
        "sessions_scored": sessions - len(failed),
        "sessions_skipped": len(failed),
        "steps_scored": len(rows),
        "steps_from_visible_output": sum(1 for r in rows if r["estimate_source"] == "visible output"),
        "median_abs_pct_error": percentile(absolute, 0.5),
        "p90_abs_pct_error": percentile(absolute, 0.9),
        "median_signed_pct_error": percentile(signed, 0.5),
        "share_within": {f"{t}%": sum(1 for a in absolute if a <= t) / len(absolute) for t in THRESHOLDS},
    }


def plot_cdf(rows: list[dict], summary: dict, path: Path, x_max: float, title_note: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    absolute = sorted(abs(r["pct_error"]) for r in rows)
    n = len(absolute)
    shares = [100.0 * (i + 1) / n for i in range(n)]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.step(absolute, shares, where="post", color=SERIES, linewidth=2)

    # Direct labels at the thresholds instead of a legend (one series).
    for t in THRESHOLDS:
        share = 100.0 * summary["share_within"][f"{t}%"]
        ax.plot([t], [share], marker="o", markersize=6, color=SERIES, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3)
        ax.annotate(f"{share:.0f}% within {t}%", (t, share), xytext=(8, -14), textcoords="offset points",
                    fontsize=9, color=INK_1)

    beyond = sum(1 for a in absolute if a > x_max) / n
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 100)
    ax.set_xlabel("|estimate - true| / true output tokens (%)", color=INK_2, fontsize=9)
    ax.set_ylabel("Share of main-agent calls (%)", color=INK_2, fontsize=9)
    ax.set_title(f"Output-token estimate error, {n:,} main-agent tool-loop calls", loc="left",
                 color=INK_1, fontsize=11, pad=20)
    ax.text(0, 1.015, f"{title_note}; {beyond:.1%} of calls are off by more than {x_max:.0f}% (beyond the axis)",
            transform=ax.transAxes, fontsize=8, color=INK_2, va="bottom")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)

    ax.tick_params(colors=INK_2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path, help="local snapshot of SALT-NLP/SWE-chat")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ir-dir", type=Path, help="ingest output folder: sessions are its *.json files")
    source.add_argument("--sessions", type=Path, help="file with one session id per line")
    ap.add_argument("--out", type=Path, default=Path("validation"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0, help="only the first N sessions")
    ap.add_argument("--in-sample", action="store_true", help="fit the overhead on all of a session's steps")
    ap.add_argument("--x-max", type=float, default=100.0, help="right edge of the plot, in %% error")
    args = ap.parse_args(argv)

    ids = session_ids(args)
    if args.limit:
        ids = ids[:args.limit]

    index = SweChatIndex(args.data_dir)
    jobs, failed = [], {}
    for sid in ids:
        try:
            jobs.append((sid, str(index.main_transcript(sid)), args.in_sample))
        except IngestError as e:
            failed[sid] = str(e)

    print(f"scoring {len(jobs)} sessions with {args.workers} workers...", file=sys.stderr)
    rows = []
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(score_session, jobs, chunksize=4))
    else:
        results = [score_session(job) for job in jobs]

    for sid, session_rows, error in results:
        if error:
            failed[sid] = error
        rows += session_rows

    if not rows:
        print("no steps to score", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "steps.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows, len(ids), failed)
    summary["skipped"] = failed
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    note = "overhead fitted in-sample" if args.in_sample else "overhead fitted on the other half of each session"
    plot_cdf(rows, summary, args.out / "output_estimate_error_cdf.png", args.x_max, note)

    print(f"\nscored {summary['steps_scored']:,} steps from {summary['sessions_scored']} sessions "
          f"({summary['sessions_skipped']} skipped)")
    print(f"  median |error| {summary['median_abs_pct_error']:.1f}%, p90 {summary['p90_abs_pct_error']:.1f}%, "
          f"median signed {summary['median_signed_pct_error']:+.1f}%")
    for label, share in summary["share_within"].items():
        print(f"  within {label:>4}: {share:.0%}")

    print(f"\nwrote {args.out}/steps.csv, summary.json, output_estimate_error_cdf.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
