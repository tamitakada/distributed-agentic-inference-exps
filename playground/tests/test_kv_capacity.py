"""The static split of the shared pool between two running vLLM instances. Run by tests/test_kv_capacity.sh.

Instance B is quiet: it computes one prompt (PB), whose KV goes into B's room in the pool. Instance A
is busy: it computes enough distinct prompts to fill its own room several times over. Then:
  instant, on_demand  A's flood stayed in A's room: A evicted only its own chunks, B evicted nothing,
                      and B still holds all of PB. A request for PB on A is served from B's copy
                      (sent B -> A) and reproduces B's output exactly. A's first flood prompt (P0),
                      which A has evicted and B never had, is gone from the pool: a request for it
                      on B recomputes it, with the same output as on A.
  continuous          Every chunk A stores is also pushed to B. That fills B's room, so B evicts its
                      own least-recently-used chunks (as a real replica would), but never holds more
                      than its room; A still evicts only within its own room.
In every mode: no site ever holds more than its room, and the pool's bookkeeping is consistent.
"""
import argparse
import json
import math
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from check_kv_pool import compare, complete, make_prompt, probe

failures = []


def check(condition, message):
    print(f"   {'OK  ' if condition else 'FAIL'} {message}")
    if not condition:
        failures.append(message)


def query(db_path, sql, *params):
    db = sqlite3.connect(db_path, timeout=30)
    try:
        return db.execute(sql, params).fetchall()
    finally:
        db.close()


class Pool:
    def __init__(self, db_path, site_a, site_b):
        self.db, self.a, self.b = db_path, site_a, site_b

    def capacity(self, site):
        return query(self.db, "SELECT capacity FROM sites WHERE site = ?", site)[0][0]

    def held(self, site):
        return {k for (k,) in query(self.db, "SELECT key FROM holdings WHERE site = ?", site)}

    def evictions(self, site):
        return query(self.db, "SELECT COUNT(*) FROM evictions WHERE site = ?", site)[0][0]

    def settle(self, timeout=180):
        """Wait until stores and evictions stop (vLLM offloads shortly after each request)."""
        previous, deadline = None, time.monotonic() + timeout
        while time.monotonic() < deadline:
            now = query(self.db, "SELECT (SELECT COUNT(*) FROM chunks WHERE ready = 1), "
                                 "(SELECT COUNT(*) FROM evictions), (SELECT COUNT(*) FROM holdings)")[0]
            if now == previous:
                return
            previous = now
            time.sleep(3)

    def within_capacity(self):
        for site in (self.a, self.b):
            held, room = len(self.held(site)), self.capacity(site)
            check(held <= room, f"{site} holds {held} chunks, within its room of {room}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["instant", "on_demand", "continuous"])
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-b", required=True)
    p.add_argument("--site-a", required=True)
    p.add_argument("--site-b", required=True)
    p.add_argument("--pool-db", required=True)
    p.add_argument("--prompt-tokens", type=int, default=4000)
    p.add_argument("--fill", type=float, default=3.0, help="A computes this many times its room")
    p.add_argument("--max-prompts", type=int, default=200)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    pool = Pool(args.pool_db, args.site_a, args.site_b)
    room_a, room_b = pool.capacity(args.site_a), pool.capacity(args.site_b)
    print(f"room in the pool: A {room_a} chunks, B {room_b} chunks")

    print("-- quiet B computes PB")
    pb = make_prompt(1000, args.prompt_tokens)
    probe(args.url_b, pb, no_load=True)
    ref_b = probe(args.url_b, pb)                  # from B's GPU cache: the reference
    pool.settle()
    held_b = pool.held(args.site_b)
    per_prompt = len(held_b)
    check(per_prompt > 0, f"B holds PB's {per_prompt} chunks")
    if per_prompt == 0 or pool.evictions(args.site_b) > 0:
        check(False, "B's room holds PB (raise KV_POOL_BYTES so one prompt fits)")
        return finish(args, {})

    flood = math.ceil(args.fill * room_a / per_prompt) + 1
    print(f"-- busy A computes {flood} prompts (~{args.fill:g}x its room of {room_a} chunks)")
    if flood > args.max_prompts:
        check(False, f"that needs {flood} prompts, more than --max-prompts {args.max_prompts}: "
                     f"lower KV_POOL_BYTES for this test (it should hold a few prompts)")
        return finish(args, {})
    p0 = make_prompt(2000, args.prompt_tokens)
    probe(args.url_a, p0, no_load=True)
    ref_p0 = probe(args.url_a, p0)                 # A's reference for P0, its oldest flood prompt
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(lambda s: complete(args.url_a, make_prompt(s, args.prompt_tokens), output_tokens=8),
                         range(2001, 2000 + flood)))
    pool.settle()

    evicted_a, evicted_b = pool.evictions(args.site_a), pool.evictions(args.site_b)
    check(evicted_a > 0 and evicted_a + len(pool.held(args.site_a)) >= 2 * room_a,
          f"A filled its room and evicted its own chunks ({evicted_a} evictions)")
    pool.within_capacity()
    still = len(held_b & pool.held(args.site_b))
    results = {"room_a": room_a, "room_b": room_b, "chunks_per_prompt": per_prompt, "flood_prompts": flood,
               "evictions_a": evicted_a, "evictions_b": evicted_b, "pb_chunks_still_at_b": still}

    if args.mode == "continuous":
        check(evicted_b > 0, f"A's streams filled B's room, so B evicted its own LRU chunks ({evicted_b})")
        return finish(args, results)

    check(evicted_b == 0, "B evicted nothing: A's flood never took B's room")
    check(still == per_prompt, f"B still holds all {per_prompt} chunks of PB")

    print("-- A asks for PB: served from B's copy")
    marker = f"capacity-pb-{int(time.time())}"
    on_a = probe(args.url_a, pb, request_id=marker)
    first, lp = compare(ref_b, on_a)
    sent = query(args.pool_db, "SELECT COUNT(*) FROM transfers WHERE src = ? AND dst = ? AND instr(trigger, ?) > 0",
                 args.site_b, args.site_a, marker)[0][0]
    check(on_a["connector_hit_tokens"] > 0 and sent > 0,
          f"A loaded PB from the pool ({on_a['connector_hit_tokens']:.0f} tokens, {sent} chunks sent B -> A)")
    check(first is None and lp == 0, f"A's output for PB is identical to B's (first difference {first}, "
                                     f"largest log-prob difference {lp:.2e})")

    print("-- B asks for P0: A evicted it and B never had it, so it is recomputed")
    on_b = probe(args.url_b, p0)
    first, _ = compare(ref_p0, on_b)
    check(on_b["connector_hit_tokens"] == 0, "nothing of P0 was loaded from the pool")
    check(first is None, "B's recomputed output for P0 matches A's tokens")
    pool.settle()
    pool.within_capacity()
    results.update(pb_tokens_loaded_by_a=on_a["connector_hit_tokens"], pb_chunks_sent=sent)
    finish(args, results)


def finish(args, results):
    with open(args.out, "w") as f:
        json.dump({**results, "mode": args.mode, "failures": failures}, f, indent=2)
    print(f"[{args.mode}] {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
