"""The unlimited (index-only) pool with two running vLLM instances. Run by tests/test_kv_unlimited.sh.

Instance A computes a prompt; instance B then asks for the same prompt, so its KV must come from the
pool (B's own GPU and CPU tier have never seen it). Checks:
  - B finds the prefix in the pool (connector hit tokens > 0) and decodes the full output, with finite
    log-probabilities (the loaded KV is zeros: the tokens differ from A's, but nothing breaks)
  - the transfers follow the emulated network exactly (chunk bytes / bandwidth + latency, one at a time)
  - on_demand: B's request triggered the transfers and waited for them; continuous: they were streamed
    when A stored the prompt, before B asked
  - the pool kept no bytes (empty data file), every site has unlimited room, and nothing was evicted
"""
import argparse
import json
import math
import os
import sqlite3
import sys
import time

from check_kv_pool import make_prompt, probe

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["on_demand", "continuous"])
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-b", required=True)
    p.add_argument("--site-a", required=True)
    p.add_argument("--site-b", required=True)
    p.add_argument("--pool-db", required=True)
    p.add_argument("--prompt-tokens", type=int, default=20000)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    db = args.pool_db
    layout = json.loads(query(db, "SELECT value FROM meta WHERE name = 'layout'")[0][0])
    network = json.loads(query(db, "SELECT value FROM meta WHERE name = 'network'")[0][0])["default"]   # (no per-link settings here)

    print("-- the pool")
    check(layout.get("stores_data") is False, "the pool is index-only (stores_data false)")
    check(all(cap is None for _, cap in query(db, "SELECT site, capacity FROM sites")),
          f"every site has unlimited room ({query(db, 'SELECT site, capacity FROM sites')})")

    prompt = make_prompt(4242, args.prompt_tokens)
    print("-- A computes the prompt")
    on_a = probe(args.url_a, prompt, no_load=True)
    # wait until A's offload has reached the pool (and, in continuous mode, every chunk has arrived at B)
    deadline = time.time() + 120
    while time.time() < deadline:
        time.sleep(2)
        stored = query(db, "SELECT COUNT(*) FROM chunks WHERE owner = ? AND ready = 1", args.site_a)[0][0]
        if args.mode == "on_demand":
            if stored > 0:
                break
        else:
            sent, last = query(db, "SELECT COUNT(*), MAX(visible_at) FROM transfers WHERE src = ? AND dst = ?",
                               args.site_a, args.site_b)[0]
            if stored > 0 and sent == stored and last < time.time():
                break
    check(stored > 0, f"A's chunks are in the pool index ({stored} chunks)")

    print("-- B asks for the same prompt")
    marker = f"unlimited-{args.mode}-{int(time.time())}"
    on_b = probe(args.url_b, prompt, request_id=marker)
    check(on_b["connector_hit_tokens"] > 0,
          f"B found the prefix in the pool ({on_b['connector_hit_tokens']:.0f} of {len(prompt)} tokens)")
    check(len(on_b["output_token_ids"]) == len(on_a["output_token_ids"]),
          f"B decoded the full output ({len(on_b['output_token_ids'])} tokens)")
    check(all(lp is not None and math.isfinite(lp) for lp in on_b["output_logprobs"]),
          "B's log-probabilities are all finite (zero-filled KV does not produce NaN)")

    print("-- the emulated network")
    rows = query(db, "SELECT trigger, requested_at, departs_at, visible_at, bytes FROM transfers "
                     "WHERE src = ? AND dst = ? ORDER BY departs_at", args.site_a, args.site_b)
    check(len(rows) > 0, f"chunks were sent A -> B ({len(rows)})")
    expected = [d + b / network["bandwidth"] + network["latency"] for _, _, d, _, b in rows]
    check(all(abs(v - e) < 1e-6 for (_, _, _, v, _), e in zip(rows, expected)),
          "each arrival = departure + chunk bytes / bandwidth + latency")
    check(all(rows[i + 1][2] >= rows[i][2] + rows[i][4] / network["bandwidth"] - 1e-6 for i in range(len(rows) - 1)),
          "the link sends one chunk at a time")
    waits = query(db, "SELECT wait_until - first_wait_at, chunks FROM waits WHERE instr(req_id, ?) > 0", marker)
    if args.mode == "on_demand":
        check(all(marker in (t or "") for t, *_ in rows), "B's request triggered every transfer")
        check(len(waits) == 1 and waits[0][1] > 0, f"B waited for the network ({waits})")
    else:
        check(all(t == "stream" for t, *_ in rows), "every transfer was streamed when A stored the chunk")
        check(not waits, f"B did not wait: the chunks had already arrived ({waits})")

    print("-- no bytes, no evictions")
    check(os.path.getsize(db[:-3] + ".data") == 0, "the pool's data file is empty")
    check(query(db, "SELECT COUNT(*) FROM evictions")[0][0] == 0, "nothing was evicted")

    with open(args.out, "w") as f:
        json.dump({"mode": args.mode, "chunks_sent": len(rows), "waits": waits,
                   "hit_tokens_b": on_b["connector_hit_tokens"], "failures": failures}, f, indent=2)
    print(f"[{args.mode}] {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
