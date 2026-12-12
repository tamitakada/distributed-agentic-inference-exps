import argparse, os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from tables import gen_pow_tables
from preprocess import *

import math
    

def plot_avg_pow(avg_pow: pd.DataFrame, calls: dict[str, pd.DataFrame],
                 aggregate=True, shade_fst_prefill=False):
    
    axs_lst = None
    if aggregate:
        fig, axs = plt.subplots(1, 1, figsize=(10, 6))
        axs_lst = np.repeat(axs, len(calls))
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
        toks = np.repeat(df["max_prefill_tokens"].to_numpy(), [2] * (len(df) - 1) + [1])

        print("MEAN POW: ", df["avg_power_w"].max())
    
        ax.plot(times, pows, label=f"{r}", color=c)
        
        # axr = ax.twinx()
        # axr.plot(times, toks)
        
        if shade_fst_prefill:
            session_starts = calls[r][(calls[r]["turn"]==0)&(calls[r]["call"]==0)]
            for _, start in session_starts.iterrows():
                ax.axvspan(start["prefill_start"], start["start_time"] + start["ttft_s"],
                            color=c, alpha=0.3)
        
        ax.grid(True)
        ax.legend()
        ax.set_ylim(0, 800)
    plt.tight_layout()
    plt.show()
    

def analyze_pow(avg_pow: pd.DataFrame, calls: dict[str, pd.DataFrame],
                sampling_window=30, out=False):
    n_prefills = []
    n_decodes = []
    n_prefill_toks = []
    mean_prefill_toks = []
    max_prefill_toks = []
    
    for i, row in avg_pow.iterrows():
        call_df = calls[row["run"]]
        call_df["prefill_end"] = call_df["start_time"] + call_df["ttft_s"]
        
        window_end = row["time"] + sampling_window
        
        prefill_df = call_df[(call_df["prefill_end"] >= row["time"])&\
                             (call_df["prefill_start"] < window_end)]
        prefill_df["uncached_tokens"] = prefill_df["prompt_tokens"] - \
            prefill_df["cached_tokens"]
        
        n_prefills.append(len(prefill_df))
        n_prefill_toks.append(prefill_df["uncached_tokens"].sum())
        mean_prefill_toks.append(prefill_df["uncached_tokens"].mean())
        max_prefill_toks.append(prefill_df["uncached_tokens"].max())
        
        n_active_decode = ((call_df["prefill_end"] < window_end)&\
                           (call_df["end_time"] >= row["time"])).sum()
        n_decodes.append(n_active_decode)
        
    avg_pow["n_active_prefill"] = n_prefills
    avg_pow["n_active_decodes"] = n_decodes
    avg_pow["agg_n_prefill_tokens"] = n_prefill_toks
    avg_pow["mean_prefill_tokens"] = mean_prefill_toks
    avg_pow["max_prefill_tokens"] = max_prefill_toks
        
        # TODO: n_prefill_in_toks, n_decode_in_toks
    
    if out:
        avg_pow.to_csv("test.csv")
    
    return avg_pow
    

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
    
    avg_pow = analyze_pow(gen_pow_tables(power, False), calls, 60)
    plot_avg_pow(avg_pow, calls)
    # analyze_pow(avg_pow, calls)
