import argparse, os
import pandas as pd
import matplotlib.pyplot as plt


def plot_timeline(events: pd.DataFrame):
    events = events.sort_values("time")
    events["time"] -= events["time"].min()
    
    sessions = events["session_id"].unique()
    colors = plt.get_cmap("tab20").colors
    
    for i, sid in enumerate(sessions):
        prev_inst = None
        turns = events[(events["session_id"]==sid)&
                       (events["event"]=="turn_start")]
        for j, turn in turns.iterrows():
            turn_events = events[(events["session_id"]==sid)&
                                 (events["turn"]==turn["turn"])]
            
            mig_end = turn_events[turn_events["event"]=="migration_end"]
            if not mig_end.empty:
                mig_end = mig_end.iloc[0]
            
            turn_end = turn_events[turn_events["event"]=="turn_end"]
            if not turn_end.empty:
                turn_end = turn_end.iloc[0]
            
            
            if prev_inst and turn["instance"] != prev_inst:
                assert((mig_end.empty and turn_end.empty) or
                       (not mig_end.empty))
                
            exec_start = turn["time"]
            if not mig_end.empty:
                exec_start = mig_end["time"]
                plt.barh(i,
                         mig_end["time"] - turn["time"],
                         left=turn["time"],
                         height=0.5,
                         color=colors[i % len(colors)],
                         alpha=0.5)
            
            if not turn_end.empty:
                plt.barh(i,
                         turn_end["time"] - exec_start,
                         left=exec_start,
                         height=0.5,
                         color=colors[i % len(colors)])
                         
            else:
                session_end = turn_events[turn_events["event"]=="session_cut"]
                plt.barh(i,
                         session_end["time"] - exec_start,
                         left=exec_start,
                         height=0.5,
                         color=colors[i % len(colors)])
                         
            prev_inst = turn["instance"]
        
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# 450W
#


"""
At some point 


"""

def plot_power(dfs: list[pd.DataFrame]):
    for (df1, df2) in dfs:
        true_start = df1["time"].min()
        df1["time"] -= true_start
        df2["time"] -= true_start
        plt.plot(df1["time"], df1["power_w"])
        plt.plot(df2["time"], df2["power_w"])
    
        peak_power = max(df1["power_w"].max(), df2["power_w"].max())
        print(peak_power)
        print(df1["power_w"].mean(), df2["power_w"].mean())
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    
    ap.add_argument("--path", "-p", nargs="+", required=True)
#    ap.add_argument("--plot-types", "-t", nargs="+", required=True,
#                    choices=["timeline"])
    
    args = ap.parse_args()
    
#    if "timeline" in args.plot_types:
#        df = pd.read_json(os.path.join(args.path[0], "events.jsonl"), lines=True)
#        plot_timeline(df)
        
    dfs = [(pd.read_csv(os.path.join(p, "gpu_8100.csv")),
            pd.read_csv(os.path.join(p, "gpu_8101.csv"))) for p in args.path]
    
    plot_power(dfs)
