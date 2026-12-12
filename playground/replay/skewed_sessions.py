"""A session list (replay.py --sessions) that gives one GPU only very large sessions and the other only very
small ones under --policy round_robin.

Usage:
    python3 replay/skewed_sessions.py --trace data/traces.jsonl -n 60 --out data/skewed.txt \
        [--gpus 2] [--large-gpus 1] [--size time_mean|peak|call_mean] [--fraction 0.2] [--seed 0] \
        [--max-context N] [--token-scale F] [--max-model-len N] [--warm K]

How. round_robin places the k-th session that starts on GPU k mod --gpus, and with --sessions sessions start
in list order. So position k of the list gets a large session if k mod --gpus < --large-gpus, else a small
one: with 2 GPUs, L S L S ..., GPU 0 gets the large ones. (This holds for round_robin only, and only while no
GPU is skipped: power_drain's round robin skips drained GPUs, which shifts the pattern.)

Size of a session (--size), over its whole recorded life:
  time_mean  (default) the context it holds, averaged over the time it holds it: each call's context (prompt +
             output) weighted by the tool time after it, and the context at the end of a turn by the think
             time before the next one (what the trace says the KV sits in the prefix cache for)
  peak       its largest context
  call_mean  its mean context per LLM call
The large sessions are drawn at random from the eligible sessions in the top --fraction by size, the small ones
from the bottom --fraction; eligible as with sample_sessions.py (--max-context, --token-scale, --max-model-len,
the same as the run's). With --warm K the first K listed sessions start part-way through their lives.

It prints both groups' sizes, numbers of calls and trace durations. Small sessions are often also short ones:
if GPU 1 should stay as busy (just with small contexts), compare the durations.

Run it with replay.py --sessions LIST --policy round_robin (not with --slots or --warm-start; sessions arrive
Poisson at --mean-interarrival, so pick that for the load you want).
"""
import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import warm_turn  # noqa: E402
from sample_sessions import eligible_sessions  # noqa: E402


def session_size(trace, how="time_mean", start_turn=0):
    """The session's size in tokens (see the module docstring)."""
    contexts, weights = [], []
    for k, turn in enumerate(trace["turns"][start_turn:]):
        if k and contexts:   # think time before this turn: the context the last turn ended with
            contexts.append(contexts[-1])
            weights.append(turn.get("think_time", 0.0))
        for call in turn["calls"]:
            contexts.append(call["prompt_tokens"] + call["output_tokens"])
            weights.append(call.get("tool_idle", 0.0))
    calls = [c["prompt_tokens"] + c["output_tokens"] for t in trace["turns"][start_turn:] for c in t["calls"]]
    if not calls:
        return 0.0
    if how == "peak":
        return float(max(calls))
    if how == "call_mean" or sum(weights) <= 0:
        return statistics.mean(calls)
    return sum(c * w for c, w in zip(contexts, weights)) / sum(weights)


def trace_seconds(trace, start_turn=0):
    """The session's think and tool time from its start turn (its life, without LLM time)."""
    turns = trace["turns"][start_turn:]
    return sum(t.get("think_time", 0.0) for t in turns[1:]) + sum(c.get("tool_idle", 0.0) for t in turns for c in t["calls"])


def skewed(traces, n, gpus=2, large_gpus=1, how="time_mean", fraction=0.2, seed=0, max_context=None,
           token_scale=1.0, max_model_len=None, warm=0):
    """[(trace, start turn, "large" | "small")], in list order (see the module docstring)."""
    eligible, limit = eligible_sessions(traces, max_context, token_scale, max_model_len)
    warm_rng = random.Random(f"{seed}-warm")
    want = ["large" if k % gpus < large_gpus else "small" for k in range(n)]
    ranked = sorted(eligible, key=lambda t: session_size(t, how))
    pool = max(1, int(len(ranked) * fraction))
    groups = {"small": ranked[:pool], "large": ranked[-pool:]}
    for name in groups:
        if want.count(name) > len(groups[name]):
            raise SystemExit(f"{want.count(name)} {name} sessions wanted, but the {name}est {fraction:.0%} of the "
                             f"{len(ranked)} eligible sessions is only {len(groups[name])}: raise --fraction or lower -n")
    rng = random.Random(seed)
    drawn = {name: rng.sample(group, want.count(name)) for name, group in groups.items()}
    listed = []
    for k, name in enumerate(want):
        trace = drawn[name].pop()
        start = warm_turn(trace, limit, warm_rng) if k < warm else 0
        listed.append((trace, start, name))
    return listed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True, help="traces.jsonl from traces/prepare_trace.py")
    p.add_argument("-n", type=int, required=True, help="how many sessions to list (enough for the run: about "
                                                       "--duration / --mean-interarrival)")
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", type=int, default=2, help="instances the run round-robins over (default 2)")
    p.add_argument("--large-gpus", type=int, default=1, help="how many of them (the first ones) get the large "
                                                             "sessions (default 1)")
    p.add_argument("--size", choices=["time_mean", "peak", "call_mean"], default="time_mean")
    p.add_argument("--fraction", type=float, default=0.2, help="large: the top fraction by size, small: the bottom "
                                                               "(default 0.2)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-context", type=int)
    p.add_argument("--token-scale", type=float, default=1.0)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--warm", type=int, default=0, metavar="K")
    args = p.parse_args(argv)
    if not (args.n >= 1 and 1 <= args.large_gpus < args.gpus and 0 < args.fraction <= 0.5 and 0 <= args.warm <= args.n):
        p.error("need n >= 1, 1 <= --large-gpus < --gpus, 0 < --fraction <= 0.5 and 0 <= --warm <= n")
    with open(args.trace) as f:
        traces = [json.loads(line) for line in f]
    listed = skewed(traces, args.n, args.gpus, args.large_gpus, args.size, args.fraction, args.seed,
                    args.max_context, args.token_scale, args.max_model_len, args.warm)
    with open(args.out, "w") as f:
        f.write(f"# skewed_sessions.py --trace {args.trace} -n {args.n} --gpus {args.gpus} --large-gpus {args.large_gpus} "
                f"--size {args.size} --fraction {args.fraction:g} --seed {args.seed}"
                + (f" --max-context {args.max_context}" if args.max_context else "")
                + (f" --token-scale {args.token_scale:g}" if args.token_scale != 1 else "")
                + (f" --max-model-len {args.max_model_len}" if args.max_model_len else "")
                + (f" --warm {args.warm}" if args.warm else "") + "\n")
        f.write(f"# with --policy round_robin over {args.gpus} instances, GPUs 0..{args.large_gpus - 1} get the large "
                f"sessions; run with the same --max-context and --token-scale\n")
        for trace, start, _ in listed:
            f.write(f"{trace['session_id']} {start}\n")
    print(f"wrote {len(listed)} sessions to {args.out}")
    for name in ("large", "small"):
        group = [(t, s) for t, s, g in listed if g == name]
        sizes = [session_size(t, args.size, s) for t, s in group]
        calls = [sum(len(turn["calls"]) for turn in t["turns"][s:]) for t, s in group]
        secs = [trace_seconds(t, s) for t, s in group]
        print(f"  {name}: {len(group)} sessions; {args.size} size median {statistics.median(sizes):,.0f} tokens "
              f"(min {min(sizes):,.0f}, max {max(sizes):,.0f}); calls median {statistics.median(calls):.0f}; "
              f"trace time (think + tool) median {statistics.median(secs):,.0f} s")


if __name__ == "__main__":
    main()
