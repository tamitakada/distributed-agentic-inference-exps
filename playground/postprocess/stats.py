import argparse, os
import pandas as pd
import numpy as np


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--path", "-p", nargs="+", required=True)
    
    args = ap.parse_args()
    
    df = pd.read_json(os.path.join(args.path[0], "events.jsonl"), lines=True)
    df = df.sort_values("time")
    df["time"] -= df["time"].min()

    get_migration_stats(df)
