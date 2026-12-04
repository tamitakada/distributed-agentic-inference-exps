import argparse, os
import pandas as pd
import numpy as np


def gen_stats_table(dfs: list[pd.DataFrame]):
    for df in dfs:
        window_tput = df["output_tokens"].sum() / df["end_time"].max()
        
        

def preprocess_calls(paths: list[str]):
    dfs = [pd.read_json(os.path.join(p, "calls.jsonl"), lines=True)
           for p in paths]
           
    for i in range(len(dfs)):
        dfs[i] = dfs[i][dfs[i]["warmup"]==False]
        dfs[i]["start_time"] -= dfs[i]["start_time"].min()
        dfs[i]["end_time"] = dfs[i]["start_time"] + dfs[i]["e2e_s"]
        dfs[i].sort_values("start_time", in_place=True)
    
    return dfs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--path", "-p", nargs="+", required=True)
    
    args = ap.parse_args()
    
    call_dfs = preprocess_calls(args.path)
    
