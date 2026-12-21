#!/usr/bin/env python3
"""Plot KV-cache bytes per GPU vs. prompt tokens from kv_sweep.py CSVs.

  python3 plot_kv.py results/*.csv -o kv_scaling.png
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csvs", nargs="+")
ap.add_argument("-o", "--out", default="kv_scaling.png")
a = ap.parse_args()

series = defaultdict(list)
for path in a.csvs:
    with open(path) as f:
        for r in csv.DictReader(f):
            if not (r.get("n_tokens") or "").isdigit() or not (r.get("kv_bytes_per_gpu") or "").isdigit():
                continue  # half-written row from an interrupted run
            key = f'{r["model"]} | TP{r["tp"]} | {r["kv_dtype"]}'
            series[key].append((int(r["n_tokens"]), int(r["kv_bytes_per_gpu"]),
                                int(r["expected_bytes_per_gpu"]) if r["expected_bytes_per_gpu"] else None))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
for key, pts in sorted(series.items()):
    pts.sort()
    n = [p[0] for p in pts]
    gib = [p[1] / 2**30 for p in pts]
    line, = ax1.plot(n, gib, marker="o", ms=3, label=key)
    ax2.plot(n, [p[1] / p[0] / 1024 for p in pts], marker="o", ms=3, color=line.get_color())
    exp = [(p[0], p[2] / 2**30) for p in pts if p[2]]
    if exp:
        ax1.plot(*zip(*exp), ls=":", lw=1, color=line.get_color())

ax1.set(xscale="log", yscale="log", xlabel="prompt tokens (prefill)",
        ylabel="KV cache per GPU (GiB)",
        title="KV cache vs. tokens (solid = vLLM accounting, dotted = config estimate)")
ax2.set(xscale="log", xlabel="prompt tokens (prefill)", ylabel="KiB per token per GPU",
        title="Marginal cost per token")
for ax in (ax1, ax2):
    ax.grid(True, which="both", alpha=0.3)
ax1.legend(fontsize=7)
fig.tight_layout()
fig.savefig(a.out, dpi=150)
print(f"wrote {a.out}")
