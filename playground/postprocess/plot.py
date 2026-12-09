import argparse, os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from tables import gen_pow_tables
from preprocess import *

import math


def plot_avg_pow(avg_pow: pd.DataFrame, calls: dict[str, pd.DataFrame],
                 aggregate=False, shade_fst_prefill=True):
    
    axs_lst = None
    if aggregate:
        fig, axs = plt.subplots(1, 1, figsize=(10, 6))
        axs_lst = np.fill(axs, len(calls))
    elif len(calls.keys()) <= 4:
        rows = math.ceil(len(calls.keys()) / 2)
        fig, axs = plt.subplots(rows, 2, figsize=(10, 6))
        axs_lst = axs.flat
    else:
        rows = math.ceil(len(calls.keys()) / 3)
        fig, axs = plt.subplots(rows, 3, figsize=(10, 6))
        axs_lst = axs.flat
    
    
    runs = avg_pow["run"].unique()
    for c, r, ax in zip(plt.colormaps["tab10"].colors, runs, axs_lst):
        df = avg_pow[avg_pow["run"]==r]
        
        times = np.repeat(df["time"].to_numpy(), [1] + [2] * (len(df) - 1))
        pows = np.repeat(df["avg_power_w"].to_numpy(), [2] * (len(df) - 1) + [1])
    
        ax.plot(times, pows, label=f"{r}", color=c)
        
        if shade_fst_prefill:
            session_starts = calls[r][(calls[r]["turn"]==0)&(calls[r]["call"]==0)]
            for _, start in session_starts.iterrows():
                ax.axvspan(start["start_time"], start["start_time"] + start["ttft_s"],
                            color=c, alpha=0.3)
        
        ax.grid(True)
        ax.legend()
        
    # plt.ylim(0, 400)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--path", "-p", nargs="+", required=True)
    ap.add_argument("--labels", "-l", nargs="+", default=[])
#    ap.add_argument("--plot-types", "-t", nargs="+", required=True,
#                    choices=["timeline"])
    
    args = ap.parse_args()
    
    labels = get_labels(args.labels, args.path)
    events = [pd.read_json(os.path.join(p, "events.jsonl"), lines=True)
              for p in args.path]
    starts = get_measurement_start(events)
    calls = preprocess_calls(starts, args.path, labels)
    power = preprocess_power(starts, calls, args.path, labels)
    
    avg_pow = gen_pow_tables(power, False)
    plot_avg_pow(avg_pow, calls)
