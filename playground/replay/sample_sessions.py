"""Sample a session list for replay.py --sessions: n sessions of the trace, in a random order, each
one able to run as listed.

Usage:
    python3 replay/sample_sessions.py --trace data/traces.jsonl -n 40 --out sessions.txt \
        [--seed 0] [--max-context N] [--token-scale F] [--max-model-len N] [--warm K]

Writes one session per line, "SESSION_ID START_TURN", after a few # lines saying how it was sampled.
Every listed session is in the trace, listed once, and (with --max-context) fits entirely within
--max-context tokens after --token-scale, as replay.py keeps it with the same two options; its start
turn fits in --max-model-len (default --max-context, else no limit: give the model's max_model_len,
or sessions that do not fit from their start turn are left out here instead of refused by replay.py).
With --warm K, the first K sessions start part-way through their lives, at a turn chosen as
replay.py --warm-start does (warm_turn: a moment uniformly over the session's think and tool time);
the others start at their first turn.
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import scale_trace, warm_turn  # noqa: E402  (needs the path above)


def eligible_sessions(traces, max_context=None, token_scale=1.0, max_model_len=None):
    """The sessions that can run as listed (scaled by token_scale), and the start-turn limit (see the module
    docstring)."""
    limit = max_model_len or max_context or math.inf
    eligible = []
    for trace in traces:
        if not trace["turns"]:
            continue
        if max_context and max(turn["max_context"] for turn in trace["turns"]) * token_scale > max_context:
            continue   # (replay.py's --max-context test, word for word)
        scaled = scale_trace(trace, token_scale) if token_scale != 1 else trace
        if scaled["turns"][0]["max_context"] > limit:
            continue   # (not even its first turn fits: it could not start from any turn)
        eligible.append(scaled)
    ids = [t["session_id"] for t in eligible]
    if len(set(ids)) != len(ids):
        raise SystemExit("the trace has duplicate session IDs")
    return eligible, limit


def sample(traces, n, seed=0, max_context=None, token_scale=1.0, max_model_len=None, warm=0):
    """[(session_id, start turn)]: n sessions in a random order (see the module docstring)."""
    eligible, limit = eligible_sessions(traces, max_context, token_scale, max_model_len)
    if n > len(eligible):
        raise SystemExit(f"only {len(eligible)} of the {len(traces)} sessions can run as given; asked for {n}")
    rng = random.Random(seed)
    chosen = rng.sample(eligible, n)
    warm_rng = random.Random(f"{seed}-warm")
    return [(t["session_id"], warm_turn(t, limit, warm_rng) if k < warm else 0) for k, t in enumerate(chosen)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True, help="traces.jsonl from traces/prepare_trace.py")
    p.add_argument("-n", type=int, required=True, help="how many sessions to list")
    p.add_argument("--out", required=True, help="the list to write (for replay.py --sessions)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-context", type=int, help="only sessions that fit entirely within this many tokens "
                                                   "(after --token-scale), as replay.py --max-context")
    p.add_argument("--token-scale", type=float, default=1.0, help="as replay.py --token-scale (default 1)")
    p.add_argument("--max-model-len", type=int, help="the model's max_model_len: start turns must fit in it "
                                                     "(default --max-context, else no limit)")
    p.add_argument("--warm", type=int, default=0, metavar="K",
                   help="the first K sessions start part-way through their lives (default 0)")
    args = p.parse_args(argv)
    if args.n < 1 or args.warm < 0 or args.warm > args.n:
        p.error("need n >= 1 and 0 <= --warm <= n")
    with open(args.trace) as f:
        traces = [json.loads(line) for line in f]
    listed = sample(traces, args.n, args.seed, args.max_context, args.token_scale, args.max_model_len, args.warm)
    with open(args.out, "w") as f:
        f.write(f"# sample_sessions.py --trace {args.trace} -n {args.n} --seed {args.seed}"
                + (f" --max-context {args.max_context}" if args.max_context else "")
                + (f" --token-scale {args.token_scale:g}" if args.token_scale != 1 else "")
                + (f" --max-model-len {args.max_model_len}" if args.max_model_len else "")
                + (f" --warm {args.warm}" if args.warm else "") + "\n")
        f.write("# run with the same --max-context and --token-scale; one session per line: ID and start turn\n")
        for session_id, turn in listed:
            f.write(f"{session_id} {turn}\n")
    print(f"wrote {len(listed)} sessions to {args.out}"
          + (f" ({args.warm} warm, start turns {[t for _, t in listed[:args.warm]]})" if args.warm else ""))


if __name__ == "__main__":
    main()
