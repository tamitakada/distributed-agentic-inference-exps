import os
import pandas as pd

from pathlib import Path


def get_labels(raw: list[str], paths: list[str]):
    return raw + [os.path.basename(os.path.normpath(p)) for p in paths[len(raw):]]


def get_measurement_start(events: list[pd.DataFrame]):
    return [pd.to_datetime(df[df["event"]=="measurement_start"]["time"].iloc[0],
                           unit="s")
            for df in events]
    

def preprocess_calls(starts: list, paths: list[str], labels: list[str]):
    dfs = {}
    for start, label, path in zip(starts, labels, paths):
        trace = None
        for log in Path(path).glob("traces_*.jsonl"):
            df = pd.read_json(log, lines=True)
            trace = df if trace is None else pd.concat([trace, df])

        dfs[label] = pd.read_json(os.path.join(path, "calls.jsonl"), lines=True)
        dfs[label] = dfs[label].merge(trace[["request_id", "queue_s"]], on="request_id", how="left")
        dfs[label] = dfs[label].merge(trace[["request_id", "prefill_start"]], on="request_id", how="left")

        dfs[label]["prefill_start"] = pd.to_datetime(dfs[label]["prefill_start"], unit="s")

        dfs[label] = dfs[label][dfs[label]["start_time"]>=start]
        dfs[label]["start_time"] = (dfs[label]["start_time"] - start).dt.total_seconds()
        dfs[label]["prefill_start"] = (dfs[label]["prefill_start"] - start).dt.total_seconds()
        dfs[label]["end_time"] = dfs[label]["start_time"] + dfs[label]["e2e_s"]
        dfs[label]["turn_id"] = dfs[label]["session_id"] + "," + dfs[label]["turn"].astype(str)
        dfs[label].sort_values("start_time", inplace=True)
    
    return dfs


def preprocess_power(starts: list, calls: dict[str, pd.DataFrame],
                     paths: list[str], labels: list[str]):
    
    dfs = {}
    for start, label, path in zip(starts, labels, paths):
        root = Path(path)
        logs = root.glob("gpu_*.csv")
        
        dfs[label] = {}
        for log in logs:
            inst_pid = str(log).split("_")[1].split(".")[0]
            dfs[label][inst_pid] = pd.read_csv(log)
            
            dfs[label][inst_pid]["time"] = (pd.to_datetime(
                dfs[label][inst_pid]["time"], unit="s") - start).dt.total_seconds()
            
            dfs[label][inst_pid] = dfs[label][inst_pid][\
                (dfs[label][inst_pid]["time"] >= 0) & \
                (dfs[label][inst_pid]["time"] <= calls[label]["end_time"].max())]
            
    return dfs
