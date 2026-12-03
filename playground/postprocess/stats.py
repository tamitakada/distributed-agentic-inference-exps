import argparse, os
import pandas as pd
import numpy as np

import collections
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def get_migration_stats(df):
    sessions = df["session_id"].unique()
    for sid in sessions:
        events = df[df["session_id"]==sid]
        migrations = events[events["event"]=="migration_end"]
        
        print(f"[{sid}] n_migrations={len(migrations)}")
        
        mig_time = 0
        for i, row in migrations.iterrows():
            start_time = events[(events["event"]=="turn_start")&
                                (events["turn"]==row["turn"])]["time"]
            mig_time += row["time"] - start_time.iloc[0]
        
        if mig_time > 0:
            print(f"[{sid}] mean_migration_time={mig_time / len(migrations)}")


def load(folder):
    calls = [json.loads(line) for line in open(os.path.join(folder, "calls.jsonl"))]
    start = json.load(open(os.path.join(folder, "config.json")))["start_time"]
    return [c for c in calls if c["status"] == "ok"], calls, start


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
    runs = {os.path.basename(os.path.normpath(f)): load(f) for f in args.folders}

    fig, ax = plt.subplots(figsize=(9, 4))
    for name, (ok, _, start) in runs.items():
        bins = throughput(ok, start, args.bin)
        total = collections.defaultdict(float)
        for per_instance in bins.values():
            for b, tokens in per_instance.items():
                total[b] += tokens
        xs = sorted(total)
        ax.plot([b * args.bin for b in xs], [total[b] / args.bin for b in xs], label=f"{name} total")
        if len(runs) == 1:
            for instance in sorted(bins):
                ys = bins[instance]
                ax.plot([b * args.bin for b in xs], [ys.get(b, 0) / args.bin for b in xs], "--",
                        label=f"instance {instance}")
    ax.set(xlabel="time since start (s)", ylabel="decode tokens/s", title="Decode throughput")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "throughput.png"), dpi=150)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, (ok, _, _) in runs.items():
        cdf(ax1, [c["ttft_s"] for c in ok], name)
        cdf(ax2, [c["e2e_s"] for c in ok], name)
    ax1.set(xlabel="TTFT (s)", ylabel="fraction of calls", title="Per-call TTFT", xscale="log")
    ax2.set(xlabel="end-to-end latency (s)", ylabel="fraction of calls", title="Per-call latency", xscale="log")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "call_cdf.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (_, every, _) in runs.items():
        turns = collections.defaultdict(list)
        for c in every:
            turns[(c["session"], c["turn"])].append(c)
        cdf(ax, [sum(c["e2e_s"] for c in cs) for cs in turns.values() if all(c["status"] == "ok" for c in cs)], name)
    ax.set(xlabel="LLM latency per turn (s)", ylabel="fraction of turns", title="Per-turn LLM latency", xscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "turn_cdf.png"), dpi=150)
    print(f"wrote throughput.png, call_cdf.png, turn_cdf.png to {args.out}/")


if __name__ == "__main__":
    main()


#if __name__ == "__main__":
#    ap = argparse.ArgumentParser()
#    
#    ap.add_argument("--path", "-p", nargs="+", required=True)
#    
#    args = ap.parse_args()
#    
#    df = pd.read_json(os.path.join(args.path[0], "events.jsonl"), lines=True)
#    df = df.sort_values("time")
#    df["time"] -= df["time"].min()
#
#    get_migration_stats(df)
