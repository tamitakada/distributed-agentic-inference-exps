"""Topology test with two running vLLM instances (A and C, at two locations) and the virtual location B.
Run by tests/test_kv_topology.sh, which launches them with launch_cluster.sh from a topology where
A -> B is continuous and every other link is on demand over the wan.

  - each finished request records its whole context in the pool (`requests`, written by the pool tier from
    vLLM's own chunk keys): at least the prompt's chunks, every one of them stored in the pool
  - A's chunks were streamed to B as A stored them (continuous A -> B), one at a time at the link's timing,
    with no room, disk or bytes used at B (it is not even a registered site)
  - sending C's context to B (kv_pool.send_chunks, as replay.py does when a session leaves for B) sends every
    chunk over C -> B from C, one at a time: the last arrives at the first departure + n x chunk / bandwidth +
    latency; sending A's context finds it all at B already
"""
import argparse
import json
import os
import sys

from check_kv_pool import complete, make_prompt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
from kv_pool import KVPool  # noqa: E402

failures = []


def check(condition, message):
    print(f"   {'OK  ' if condition else 'FAIL'} {message}")
    if not condition:
        failures.append(message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-c", required=True)
    p.add_argument("--site-a", required=True)
    p.add_argument("--site-c", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--bandwidth", type=float, required=True, help="of the wan (C -> B)")
    p.add_argument("--latency", type=float, required=True)
    p.add_argument("--prompt-tokens", type=int, default=8000)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    print("-- one request at each location")
    complete(args.url_a, make_prompt(1, args.prompt_tokens), output_tokens=16, request_id="topo-a")
    complete(args.url_c, make_prompt(2, args.prompt_tokens), output_tokens=16, request_id="topo-c")
    pool = KVPool(args.pool, layout=None)
    db = pool._db()
    chunk_tokens = pool.layout["tokens_per_hash"] * pool.layout["blocks_per_chunk"]
    found = {}
    for name, site in [("topo-a", args.site_a), ("topo-c", args.site_c)]:
        record = pool.request_keys(name)
        check(record is not None and record[0] == site, f"{name}: its context is recorded, at {site}")
        keys = record[1] if record else []
        stored = sum(db.execute("SELECT 1 FROM chunks WHERE key = ?", (k,)).fetchone() is not None for k in keys)
        check(len(keys) >= args.prompt_tokens // chunk_tokens and stored == len(keys),
              f"{name}: {len(keys)} chunk keys (>= {args.prompt_tokens // chunk_tokens} for the prompt), all in the pool")
        found[name] = keys

    print("-- A's chunks streamed to B (continuous A -> B)")
    keys_a = found["topo-a"]
    rows = db.execute("SELECT key, src, departs_at, visible_at FROM transfers WHERE dst = 'B' AND trigger = 'stream' "
                      "ORDER BY departs_at").fetchall()
    streamed = {k for k, _, _, _ in rows}
    check(set(keys_a) <= streamed and {src for _, src, _, _ in rows} == {args.site_a},
          f"every chunk of A's context was streamed to B from {args.site_a} ({len(rows)} transfers)")
    b_link = pool.link(args.site_a, "B")
    per_chunk = pool.slot_bytes / b_link["bandwidth"]
    check(all(abs(v - d - per_chunk - b_link["latency"]) < 1e-4 for _, _, d, v in rows)
          and all(b[2] >= a[2] + per_chunk - 1e-6 for a, b in zip(rows, rows[1:])),
          "at the link's timing, one chunk at a time")
    check(db.execute("SELECT COUNT(*) FROM sites WHERE site = 'B'").fetchone()[0] == 0
          and db.execute("SELECT COUNT(*) FROM disk_ops WHERE site = 'B'").fetchone()[0] == 0
          and db.execute("SELECT COUNT(*) FROM holdings WHERE site = 'B'").fetchone()[0] == 0,
          "B takes no room, no disk and holds nothing in the pool proper (virtual_holdings only)")

    print("-- sending each context to B, as a session leaving for B")
    keys_c = found["topo-c"]
    last, sent, already, missing = pool.send_chunks(keys_c, "B", "leave-c", prefer=args.site_c)
    rows = db.execute("SELECT src, departs_at, visible_at FROM transfers WHERE trigger = 'leave-c' ORDER BY departs_at").fetchall()
    expected = rows[0][1] + len(rows) * pool.slot_bytes / args.bandwidth + args.latency if rows else None
    check(sent == len(keys_c) and already == 0 and missing == 0 and {r[0] for r in rows} == {args.site_c},
          f"C's {len(keys_c)} chunks all sent from {args.site_c}")
    check(rows and abs(last - expected) < 1e-4, f"the last arrives at the first departure + n x chunk / bandwidth + latency "
                                                f"({last - rows[0][1]:.3f} s after the first left)" if rows else "")
    again = pool.send_chunks(keys_a, "B", "leave-a", prefer=args.site_a)
    check(again[1:] == (0, len(keys_a), 0), f"A's context was all at B already: {again[1:]}")

    with open(args.out, "w") as f:
        json.dump({"keys_a": len(keys_a), "keys_c": len(keys_c), "c_transfer_s": None if not rows else last - rows[0][1],
                   "failures": failures}, f, indent=2)
    print("PASS" if not failures else f"FAIL ({len(failures)})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
