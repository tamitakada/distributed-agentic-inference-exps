"""Plot decode throughput over time and latency CDFs from one or more results folders.

Usage: python3 plot_results.py RESULTS_DIR [RESULTS_DIR ...] [--out plots] [--bin 10]

Writes to --out:
  throughput.png         decode tokens/s over time, the total of each folder (one line per folder)
  throughput_<name>.png  for each folder: its total and each instance's decode tokens/s over time
  call_cdf.png     CDF of per-call TTFT and TPOT (time per output token after the first)
  turn_cdf.png     CDF of per-turn LLM latency: the sum of the end-to-end latencies of a turn's calls
                   (tool and think time come from the trace, so they are left out)
  live_sessions.png  sessions running at each session start (with --slots: how far above the slots)
  power_<name>.png   for each folder with power caps: each location's power (its GPUs' aggregate mean over
                     --bin seconds, as replay/cap_compliance.py computes it) and its cap over time, with the
                     sessions moved away to a virtual location
Throughput counts every call's output tokens, including the tokens a call generated before it was cut
off (partial calls, e.g. aborted at the end of the run). The latency CDFs only count calls with status
"ok"; turns with any other call are left out. For a run with a
measurement_start event (replay.py --warm-start), the CDFs only count calls and turns that started at or
after it and are not warm-up (calls marked warmup: the first call of each warm-started session), and the
plots over time mark it with a dotted vertical line. Needs matplotlib.
"""
import argparse
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay"))
from cap_compliance import compliance  # noqa: E402


def load(folder):
    calls = [json.loads(line) for line in open(os.path.join(folder, "calls.jsonl"))]
    events = [json.loads(line) for line in open(os.path.join(folder, "events.jsonl"))]
    config = json.load(open(os.path.join(folder, "config.json")))
    marks = [e["time"] for e in events if e["event"] == "measurement_start"]
    measure_from = marks[0] if marks else config["start_time"]
    measured = [c for c in calls if c["start_time"] >= measure_from and not c.get("warmup")]
    return ([c for c in measured if c["status"] == "ok"], calls, config["start_time"], events, config.get("slots"),
            measure_from - config["start_time"], measured, folder, config)


def throughput(calls, start, width):
    """Decode tokens/s per time bin, per instance: each call's tokens spread evenly over its decode."""
    bins = collections.defaultdict(lambda: collections.defaultdict(float))
    for c in calls:
        t0, t1 = c["start_time"] + c["ttft_s"] - start, c["start_time"] + c["e2e_s"] - start
        tokens = c["output_tokens"] - 1   # the first token comes with the prefill
        if tokens <= 0 or t1 <= t0:
            continue
        rate, t = tokens / (t1 - t0), t0
        while t < t1:   # split the decode interval at bin edges
            edge = min(t1, (int(t // width) + 1) * width)
            bins[c["instance"]][int(t // width)] += rate * (edge - t)
            t = edge
    return bins


def total(bins):
    summed = collections.defaultdict(float)
    for per_instance in bins.values():
        for b, tokens in per_instance.items():
            summed[b] += tokens
    return summed


def plot_lines(path, title, lines, width, marks=()):
    """One throughput figure; lines: (label, {bin: tokens}, style); marks: times for a dotted vertical line."""
    xs = sorted({b for _, ys, _ in lines for b in ys})
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, ys, style in lines:
        ax.plot([b * width for b in xs], [ys.get(b, 0) / width for b in xs], style, label=label)
    for t in marks:
        ax.axvline(t, color="gray", linestyle=":", linewidth=1)
    ax.set(xlabel="time since start (s)", ylabel="decode tokens/s", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cdf(ax, values, label):
    values = sorted(values)
    if values:
        ax.plot(values, [(i + 1) / len(values) for i in range(len(values))], label=label)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--out", default="plots")
    p.add_argument("--bin", type=float, default=10.0, help="throughput bin width in seconds (default 10)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = {}
    for f in args.folders:   # named after the folder (with a number if two folders have the same name)
        name = os.path.basename(os.path.normpath(f))
        runs[name if name not in runs else f"{name}_{len(runs)}"] = load(f)

    totals, marks = [], {name: [run[5]] if run[5] > 0 else [] for name, run in runs.items()}
    for name, (_, every, start, _, _, _, _, _, _) in runs.items():
        bins = throughput([c for c in every if c.get("output_tokens") and c["ttft_s"] is not None], start, args.bin)
        totals.append((name, total(bins), "-"))
        plot_lines(os.path.join(args.out, f"throughput_{name}.png"), f"Decode throughput: {name}",
                   [("total", total(bins), "-")] + [(f"instance {i}", bins[i], "--") for i in sorted(bins)], args.bin,
                   marks[name])
    plot_lines(os.path.join(args.out, "throughput.png"), "Decode throughput (total)", totals, args.bin,
               sorted({t for ts in marks.values() for t in ts}))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, (ok, _, _, _, _, _, _, _, _) in runs.items():
        cdf(ax1, [c["ttft_s"] for c in ok], name)
        cdf(ax2, [c["tpot_s"] for c in ok if c["tpot_s"] is not None], name)   # (none for 1-token outputs)
    ax1.set(xlabel="TTFT (s)", ylabel="fraction of calls", title="Per-call TTFT")
    ax2.set(xlabel="TPOT (s per output token)", ylabel="fraction of calls", title="Per-call TPOT")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "call_cdf.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (_, _, _, _, _, _, measured, _, _) in runs.items():
        turns = collections.defaultdict(list)
        for c in measured:
            turns[(c["session"], c["turn"])].append(c)
        cdf(ax, [sum(c["e2e_s"] for c in cs) for cs in turns.values()
                 if all(c["status"] == "ok" for c in cs) and min(c["call"] for c in cs if c["agent"] == "main") == 0], name)
    ax.set(xlabel="LLM latency per turn (s)", ylabel="fraction of turns", title="Per-turn LLM latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "turn_cdf.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(9, 4))
    for name, (_, _, start, events, slots, measure_from, _, _, _) in runs.items():
        starts = [e for e in events if e["event"] == "session_start" and "live_sessions" in e]
        line, = ax.step([e["time"] - start for e in starts], [e["live_sessions"] for e in starts], where="post", label=name)
        if slots:
            ax.axhline(slots, color=line.get_color(), linestyle=":", linewidth=1)
        if measure_from > 0:
            ax.axvline(measure_from, color=line.get_color(), linestyle=":", linewidth=1)
    ax.set(xlabel="time since start (s)", ylabel="live sessions",
           title="Live sessions (dotted: --slots, and the measurement start)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "live_sessions.png"), dpi=150)
    for name, (_, _, start, events, _, _, _, folder, config) in runs.items():
        schedules = config.get("power_cap_schedules")
        if not schedules:
            continue
        windows = compliance(folder, args.bin)   # (each location's power, its cards counted once)
        locations = sorted({w["location"] for w in windows})
        if not locations:
            print(f"{name}: no power samples (gpu_<PORT>.csv) to plot against the caps")
            continue
        fig, axes = plt.subplots(len(locations), 1, figsize=(9, 2.6 * len(locations)), sharex=True, squeeze=False)
        for ax, location in zip(axes[:, 0], locations):
            mine = [w for w in windows if w["location"] == location]
            ax.plot([w["window_start_s"] for w in mine], [w["power_w"] for w in mine], label="power")
            if schedules.get(location):
                steps = schedules[location] + [[config["duration"], schedules[location][-1][1]]]
                ax.step([t for t, _ in steps], [c for _, c in steps], where="post", color="red", label="cap")
            for e in events:
                if e["event"] == "virtual_move" and e["from_location"] == location:
                    ax.axvline(e["time"] - start, color="gray", linestyle=":", linewidth=1)
            ax.set(ylabel="W", title=f"location {location}")
        axes[0, 0].legend()
        axes[-1, 0].set(xlabel=f"time since start (s); power averaged over {args.bin:g} s; dotted: sessions moved to "
                               f"a virtual location")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"power_{name}.png"), dpi=150)
        plt.close(fig)

    print(f"wrote throughput.png, {', '.join(f'throughput_{n}.png' for n in runs)}, call_cdf.png, turn_cdf.png, "
          f"live_sessions.png to {args.out}/")


if __name__ == "__main__":
    main()
