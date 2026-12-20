"""Statistics and figures for replay results.

Overhead definitions (all paired within a rep, against C0 = all agents on A):
  migration TTFT   : TTFT of a moved agent's first call on B (C2/C3: call k; C1/C1c: every call
                     of a moved agent) minus TTFT of the same (agent, call) in C0
  moved-agent TTFT : same, for all calls a moved agent serves on B
  makespan         : session wall time minus C0's
  node offset      : C0B - C0 (A/A control: hardware/network asymmetry, not migration)
Equivalence (TOST at alpha=0.05) holds when the 90% bootstrap CI of the mean difference lies
inside (-delta, +delta).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COND_ORDER = ["C0", "C0B", "C1", "C1c", "C2", "C3"]
TEXT, TEXT2 = "#191919", "#666666"


def boot_ci(x, stat=np.mean, n=10000, alpha=0.10, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = stat(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def describe(name, d, delta):
    m, lo, hi = boot_ci(d)
    med, mlo, mhi = boot_ci(d, np.median)
    eq = bool(lo > -delta and hi < delta) if not np.isnan(lo) else None
    return {"metric": name, "n": int(np.sum(~np.isnan(np.asarray(d, float)))),
            "mean_ms": m * 1e3, "ci90_lo_ms": lo * 1e3, "ci90_hi_ms": hi * 1e3,
            "median_ms": med * 1e3, "median_ci90_lo_ms": mlo * 1e3, "median_ci90_hi_ms": mhi * 1e3,
            "p95_abs_ms": float(np.nanpercentile(np.abs(d), 95)) * 1e3 if len(d) else np.nan,
            "equivalent_within_delta": eq}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig analyze")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--delta-ms", type=float, default=2.0, help="equivalence margin")
    ap.add_argument("--block-size", type=int, default=16)
    a = ap.parse_args(argv)
    rd = Path(a.run_dir)
    req = pd.read_json(rd / "requests.jsonl", lines=True)
    runs = pd.read_json(rd / "runs.jsonl", lines=True)
    delta = a.delta_ms / 1e3
    calls = req[req.kind == "call"].copy()
    base = calls[calls.cond == "C0"].set_index(["rep", "agent", "call"])

    baseB = calls[calls.cond == "C0B"].set_index(["rep", "agent", "call"])

    def paired(df, col="ttft", ref=None):
        ref = base if ref is None else ref
        j = df.join(ref[[col]], on=["rep", "agent", "call"], rsuffix="_ref")
        return (j[col] - j[col + "_ref"]).to_numpy()

    results = []
    conds = [c for c in COND_ORDER if c in set(calls.cond)]
    for c in conds:
        if c == "C0":
            continue
        df = calls[calls.cond == c]
        if c == "C0B":
            results.append(describe("node offset C0B-C0, all calls TTFT", paired(df), delta))
            continue
        if c in ("C2", "C3"):
            results.append(describe(f"{c} migration-point TTFT", paired(df[df.migrated_here == True]), delta))
            if len(baseB):
                results.append(describe(f"{c} migration-point TTFT vs C0B (beyond node offset)",
                                        paired(df[df.migrated_here == True], ref=baseB), delta))
            mig = df[df.migrated_here == True].copy()
            mig["ttft_b"] = mig.ttft + mig.barrier_wait.fillna(0)
            j = mig.join(base[["ttft"]], on=["rep", "agent", "call"], rsuffix="_ref")
            results.append(describe(f"{c} migration-point TTFT + barrier wait", (j.ttft_b - j.ttft_ref).to_numpy(), delta))
        else:
            first = df[(df.moved == True)].sort_values("call").groupby(["rep", "agent"]).head(1)
            results.append(describe(f"{c} moved agent first-call TTFT", paired(first), delta))
        results.append(describe(f"{c} all calls on B (moved agents) TTFT", paired(df[df.node == "B"]), delta))
        results.append(describe(f"{c} unmoved agents TTFT", paired(df[df.moved == False]), delta))
    mk = runs.pivot_table(index="rep", columns="cond", values="makespan")
    for c in conds:
        if c != "C0" and c in mk:
            results.append(describe(f"{c} makespan (ms)", (mk[c] - mk["C0"]).to_numpy(), delta))
    res = pd.DataFrame(results)

    # integrity: did B actually hold the cache?
    calls["cache_short"] = calls.cached.notna() & (calls.cached < calls.expected_cached - a.block_size)
    integ = calls.groupby("cond").agg(calls=("ttft", "size"), cache_short=("cache_short", "sum"),
                                      mean_cached_frac=("cached", lambda s: np.nan)).reset_index()
    integ["mean_cached_frac"] = calls.groupby("cond").apply(
        lambda g: (g.cached / g.prompt_len).mean(), include_groups=False).values
    sh = req[req.kind.isin(["shadow", "prewarm"])]
    cost = sh.groupby(["cond", "kind"]).agg(requests=("e2e", "size"), prefill_tokens=("prompt_len", "sum"),
                                            cached_tokens=("cached", "sum"), busy_s=("e2e", "sum")).reset_index()
    barrier = calls[calls.barrier_wait > 0].groupby("cond").barrier_wait.describe()
    traffic = req.groupby(["cond", "node"]).agg(bytes_up=("bytes_up", "sum"), bytes_down=("bytes_down", "sum"),
                                                requests=("bytes_up", "size")).reset_index()
    nrep = req.groupby("cond").rep.nunique()
    traffic["bytes_up_per_run"] = traffic.bytes_up / traffic.cond.map(nrep)
    traffic["bytes_down_per_run"] = traffic.bytes_down / traffic.cond.map(nrep)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(f"equivalence margin delta = {a.delta_ms} ms (TOST alpha 0.05 via 90% bootstrap CI)\n")
    print(res.round(3).to_string(index=False))
    print("\ncache integrity (cache_short = calls with fewer cached tokens than the client-side model predicts):")
    print(integ.round(3).to_string(index=False))
    print("\nwarming cost (off the request path):")
    print(cost.round(3).to_string(index=False))
    if len(barrier):
        print("\nbarrier waits before first call on B (warming not finished in time):")
        print(barrier.round(4).to_string())
    print("\nnetwork traffic per run, harness <-> node:")
    print(traffic[["cond", "node", "requests", "bytes_up_per_run", "bytes_down_per_run"]].round(0).to_string(index=False))

    res.to_csv(rd / "overhead.csv", index=False)
    integ.to_csv(rd / "cache_integrity.csv", index=False)
    cost.to_csv(rd / "warming_cost.csv", index=False)
    traffic.to_csv(rd / "traffic.csv", index=False)
    plot(calls, mk, conds, delta, rd)


def plot(calls, mk, conds, delta, rd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    base = calls[calls.cond == "C0"].set_index(["rep", "agent", "call"]).ttft
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]})

    # 1. paired TTFT difference at the point that matters, per condition
    ax = axes[0]
    labels, data = [], []
    for c in conds:
        if c == "C0":
            continue
        df = calls[calls.cond == c]
        if c in ("C2", "C3"):
            df = df[df.migrated_here == True]
        elif c in ("C1", "C1c"):
            df = df[df.moved == True].sort_values("call").groupby(["rep", "agent"]).head(1)
        d = (df.set_index(["rep", "agent", "call"]).ttft - base).dropna() * 1e3
        labels.append({"C0B": "C0B\nA/A control", "C1": "C1\nsplit, warm", "C1c": "C1c\nsplit, cold",
                       "C2": "C2\nmigrate, warm", "C3": "C3\nmigrate, cold"}.get(c, c))
        data.append(d.to_numpy())
    ax.axhspan(-delta * 1e3, delta * 1e3, color="#efefef", zorder=0, lw=0)
    ax.axhline(0, color=TEXT2, lw=1, zorder=1)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=14, color=SERIES[0], alpha=0.55, lw=0, zorder=2)
        if len(d):
            ax.plot([i - 0.25, i + 0.25], [np.median(d)] * 2, color=TEXT, lw=2, zorder=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("TTFT minus C0, same call (ms)")
    ax.set_title(f"Migration-point TTFT overhead (shaded: ±{delta * 1e3:g} ms margin)", loc="left", color=TEXT)
    if any(len(d) for d in data):
        hi = max(np.nanmax(np.abs(d)) for d in data if len(d))
        if hi > 50 * delta * 1e3:
            ax.set_yscale("symlog", linthresh=max(delta * 1e3, 0.1))

    # 2. makespan
    ax = axes[1]
    cs = [c for c in conds if c in mk]
    for i, c in enumerate(cs):
        v = mk[c].dropna().to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=SERIES[0], alpha=0.55, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=TEXT, lw=2)
    ax.set_xticks(range(len(cs)), cs)
    ax.set_ylabel("session makespan (s)")
    ax.set_title("Session wall time", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(rd / "overhead.png", dpi=150)
    print(f"\nfigure: {rd / 'overhead.png'}")


if __name__ == "__main__":
    main()
