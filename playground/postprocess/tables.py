import argparse, os
import pandas as pd
import numpy as np


def gen_stats_table(data: dict[str, pd.DataFrame],
                    nvml_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]]):

    stats = pd.DataFrame(columns=["policy",
                                  "window_tput_tokps",
                                  "med_ttft_s", "p75_ttft_s", "p90_ttft_s",
                                  "med_tpot_s", "p75_tpot_s", "p90_tpot_s",
                                  "med_e2e_turn_s", "p75_e2e_turn_s",
                                  "p90_e2e_turn_s",
                                  "mean_power_1_w",
                                  "mean_power_2_w"])
    
    for k, df in data.items():
        completed = df[df["status"]=="ok"]
        completed_drop_final = df[~df["turn_id"].isin(
            df[df["status"]=="aborted"]["turn_id"])]
        turn_times = completed_drop_final.groupby("turn_id")["end_time"].max() - \
            completed_drop_final.groupby("turn_id")["start_time"].min()
        
        stats.loc[len(stats)] = {
            "policy": k,
            "window_tput_tokps": df["output_tokens"].sum() / df["end_time"].max(),
            "med_ttft_s": completed["ttft_s"].median(),
            "p75_ttft_s": completed["ttft_s"].quantile(0.75),
            "p90_ttft_s": completed["ttft_s"].quantile(0.9),
            "med_tpot_s": completed["tpot_s"].median(),
            "p75_tpot_s": completed["tpot_s"].quantile(0.75),
            "p90_tpot_s": completed["tpot_s"].quantile(0.9),
            "med_e2e_turn_s": turn_times.median(),
            "p75_e2e_turn_s": turn_times.quantile(0.75),
            "p90_e2e_turn_s": turn_times.quantile(0.9),
            "mean_power_1_w": nvml_data[k][0]["power_w"].iloc[50:].mean(),
            # "mean_power_2_w": nvml_data[k][1]["power_w"].iloc[50:].mean(),
        }
    
    stats.to_csv("stats.csv")
    
    
def gen_pow_tables(dfs: dict[str, dict[str, pd.DataFrame]], out=True):
    pow_avgs = pd.DataFrame(columns=["run", "instance", "time", "avg_power_w"])
    
    for k, d in dfs.items():
        for pid, df in d.items():
            res = (df.groupby((df["time"] // 60) * 60)["power_w"]
                .mean()
                .rename("avg_power_w")
                .reset_index())
            res["run"] = k
            res["instance"] = pid
            pow_avgs = pd.concat([pow_avgs, res], ignore_index=True)
    
    if out:
        pow_avgs.to_csv("pow_avgs.csv")
    
    return pow_avgs


def preprocess_calls(starts: list[float], paths: list[str]):
    dfs = [pd.read_json(os.path.join(p, "calls.jsonl"), lines=True)
           for p in paths]
           
    for i in range(len(dfs)):
        dfs[i] = dfs[i][dfs[i]["start_time"]>=starts[i]]
        dfs[i]["start_time"] = (dfs[i]["start_time"] - starts[i])\
            .dt.total_seconds()
        dfs[i]["end_time"] = dfs[i]["start_time"] + dfs[i]["e2e_s"]
        dfs[i]["turn_id"] = dfs[i]["session_id"] + "," + dfs[i]["turn"].astype(str)
        dfs[i].sort_values("start_time", inplace=True)
    
    return dfs
    



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--path", "-p", nargs="+", required=True)
    ap.add_argument("--labels", "-l", nargs="+", default=[])
    
    args = ap.parse_args()
    
    labels = args.labels + [os.path.basename(os.path.normpath(p))
                            for p in args.path[len(args.labels):]]
    
    
    
    nvml_data = {labels[i]: [pd.read_csv(os.path.join(args.path[i], "gpu_8100.csv")),]
                             #pd.read_csv(os.path.join(args.path[i], "gpu_8101.csv"))]
                 for i in range(len(args.path))}
                 
    events = [pd.read_json(os.path.join(p, "events.jsonl"), lines=True)
              for p in args.path]
    
    
    for l, df in zip(labels, events):
        print(l)
        
        pd.to_datetime(df[df["event"]=="measurement_start"]["time"].iloc[0])
    
    starts = [pd.to_datetime(df[df["event"]=="measurement_start"]["time"].iloc[0], unit="s")
              for df in events]
    
    call_dfs = preprocess_calls(starts, args.path)
    call_data = {labels[i]: call_dfs[i] for i in range(len(call_dfs))}
    
    # gen_stats_table(call_data, nvml_data)
    gen_pow_tables({l: s for l, s in zip(labels, starts)},
                   call_data, nvml_data)
