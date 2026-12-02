"""Step-2 test: two running vLLM instances sharing one KV pool. Run by tests/test_kv_share.sh.

  check --seeds S ...   For each prompt (one per seed), one instance ("X") computes it from scratch
                        with pool loading disabled, then serves it again from its own GPU cache: the
                        reference. The other instance ("Y"), which has not seen the prompt, must then
                        load it from the pool and reproduce the reference exactly (tokens and
                        log-probabilities). The two instances alternate roles from prompt to prompt.
                        With --tokens-only, only the tokens must match: use this when the pool's KV
                        was computed in a batch with other requests, which rounds slightly differently
                        from the reference computed alone (byte integrity is checked by checksums).
  stress --seeds S ...  Requests on both instances at once, so both store to, load from and race on
                        the pool concurrently. Round 1: group 1 on A while group 2 on B (concurrent
                        stores). Round 2: group 1 on B and group 2 on A (concurrent loads of the other
                        instance's KV) while group 3 goes to both at once (both store the same chunks).
                        Checks that every request succeeds and that both instances loaded from the
                        pool. Whether that data is correct is checked afterwards, by `check` on
                        restarted instances.
"""
import argparse
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from check_kv_pool import compare, complete, describe, make_prompt, probe, read_counters


def pool_chunks(db_path):
    return sqlite3.connect(db_path).execute("SELECT COUNT(*) FROM chunks WHERE ready = 1").fetchone()[0]


def wait_for_pool(db_path, timeout=120):
    """Wait until the pool stops growing (stores finish shortly after the requests)."""
    previous, deadline = -1, time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunks = pool_chunks(db_path)
        if chunks > 0 and chunks == previous:
            return chunks
        previous = chunks
        time.sleep(2)
    return previous


def check(args, urls):
    failures = 0
    for i, seed in enumerate(args.seeds):
        x, y = ("A", "B") if i % 2 == 0 else ("B", "A")
        prompt = make_prompt(seed, args.prompt_tokens)
        cold = probe(urls[x], prompt, no_load=True)
        reference = probe(urls[x], prompt)
        wait_for_pool(args.pool_db)
        shared = probe(urls[y], prompt)
        first, lp = compare(reference, shared)
        loaded = shared["connector_hit_tokens"] > 0
        ok = loaded and first is None and (lp == 0 or args.tokens_only)
        failures += not ok
        print(f"seed {seed}: {x} computes, {y} loads from the pool")
        for name, run in [(f"cold {x}", cold), (f"ref {x}", reference), (f"pool {y}", shared)]:
            print("   " + describe(name, run))
        print(f"   {'OK' if ok else 'FAIL'}: "
              + ("identical tokens" if first is None else f"tokens differ from token {first}")
              + f", largest logprob difference {lp:.2e}" + ("" if loaded else ", nothing loaded from the pool"))
        with open(f"{args.out}/check_seed{seed}.json", "w") as f:
            json.dump({"cold": cold, "reference": reference, "shared": shared}, f)
    return failures


def stress(args, urls):
    groups = [args.seeds[i::3] for i in range(3)]
    prompts = {seed: make_prompt(seed, args.prompt_tokens) for seed in args.seeds}

    def run_concurrently(jobs):   # jobs: (instance, seed); returns the number of failed requests
        with ThreadPoolExecutor(len(jobs)) as pool:
            futures = [pool.submit(complete, urls[inst], prompts[seed]) for inst, seed in jobs]
        failed = [str(f.exception()) for f in futures if f.exception() is not None]
        for message in failed:
            print("   request failed:", message[:200])
        return len(failed)

    failures = 0
    print(f"round 1: seeds {groups[0]} on A, seeds {groups[1]} on B, concurrently")
    failures += run_concurrently([("A", s) for s in groups[0]] + [("B", s) for s in groups[1]])
    print(f"   pool holds {wait_for_pool(args.pool_db)} chunks")

    before = {inst: read_counters(url) for inst, url in urls.items()}
    print(f"round 2: seeds {groups[0]} on B, {groups[1]} on A, {groups[2]} on both, concurrently")
    failures += run_concurrently([("B", s) for s in groups[0]] + [("A", s) for s in groups[1]]
                                 + [(inst, s) for s in groups[2] for inst in "AB"])
    print(f"   pool holds {wait_for_pool(args.pool_db)} chunks")
    for inst, url in urls.items():
        loaded = read_counters(url)["connector_hit_tokens"] - before[inst]["connector_hit_tokens"]
        print(f"   instance {inst} loaded {loaded:.0f} prompt tokens through the connector in round 2")
        failures += loaded == 0
    print("   OK" if failures == 0 else f"   FAIL: {failures} problem(s)")
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "stress"])
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-b", required=True)
    p.add_argument("--pool-db", required=True, help="the pool's index, /dev/shm/<KV_POOL_NAME>.db")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--prompt-tokens", type=int, default=4000)
    p.add_argument("--tokens-only", action="store_true", help="check: only the output tokens must match")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    urls = {"A": args.url_a, "B": args.url_b}
    failures = (check if args.command == "check" else stress)(args, urls)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
