"""Emulated disks (KV_DISK=1) with two running vLLM instances. Run by tests/test_kv_disk.sh.

  1. A computes a prompt (P1): every chunk is written to A's disk.
  2. B asks for P1: its chunks come over the network, are written to B's disk once they arrive, and
     are read from there before B uses them; B waits for all of it.
  3. A computes enough other prompts to push P1 out of its GPU cache and its (real) CPU tier, then asks
     for P1 again: it comes back from A's own disk (reads at A, no network).
Every disk operation must follow the disk model exactly (kv_pool.py): one at a time per disk, in the
order booked, done at max(start, chunk there) + chunk bytes / bandwidth + latency.
"""
import argparse
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from check_kv_pool import complete, make_prompt, probe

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


def settle(db, timeout=180):
    """Wait until stores stop (vLLM offloads shortly after each request)."""
    previous, deadline = None, time.monotonic() + timeout
    while time.monotonic() < deadline:
        now = query(db, "SELECT COUNT(*) FROM disk_ops")[0][0]
        if now == previous:
            return
        previous = now
        time.sleep(3)


def kv_cache_tokens_and_bytes(log_path):
    """(tokens, bytes) of the instance's GPU KV cache, from its vLLM log."""
    log = open(log_path).read()
    tokens = int(re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)[-1].replace(",", ""))
    gib = float(re.findall(r"Available KV cache memory: ([\d.]+) GiB", log)[-1])
    return tokens, gib * 2**30


def check_disk_model(db, disk, slot_bytes, sites):
    """Every disk operation follows the model: in booking order, one at a time, done when it should be."""
    for site in sites:
        ops = query(db, "SELECT key, op, booked_at, starts_at, done_at FROM disk_ops WHERE site = ? ORDER BY rowid", site)
        busy = {op: slot_bytes / disk[f"{op}_bandwidth"] for op in ("read", "write")}
        free, wrong = 0.0, []
        for key, op, booked, starts, done in ops:
            if abs(starts - max(booked, free)) > 1e-6 or done < starts + busy[op] + disk["latency"] - 1e-6:
                wrong.append((op, booked, starts, done))
            free = starts + busy[op]
        check(ops and not wrong, f"{site}: its {len(ops)} disk operations follow the disk model"
                                 + (f": {wrong[:2]}" if wrong else ""))
    late = query(db, "SELECT COUNT(*) FROM disk_ops d JOIN transfers t ON t.key = d.key AND t.dst = d.site "
                     "WHERE d.op = 'write' AND d.done_at < t.visible_at + ? - 1e-6",
                 slot_bytes / disk["write_bandwidth"] + disk["latency"])[0][0]
    check(late == 0, "every received chunk is written only after it arrives")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-b", required=True)
    p.add_argument("--site-a", required=True)
    p.add_argument("--site-b", required=True)
    p.add_argument("--pool-db", required=True)
    p.add_argument("--log-a", required=True, help="A's vLLM log (for its GPU KV cache size)")
    p.add_argument("--cpu-bytes", type=float, required=True, help="KV_CPU_BYTES of A")
    p.add_argument("--prompt-tokens", type=int, default=20000)
    p.add_argument("--max-prompts", type=int, default=120)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    db, a, b = args.pool_db, args.site_a, args.site_b
    layout = json.loads(query(db, "SELECT value FROM meta WHERE name = 'layout'")[0][0])
    disk = json.loads(query(db, "SELECT value FROM meta WHERE name = 'network'")[0][0]).get("disk")
    check(disk is not None and layout.get("stores_data") is False, f"the pool emulates disks and is index-only ({disk})")
    if disk is None:
        return finish(args, {})

    print("-- 1. A computes P1")
    p1 = make_prompt(4343, args.prompt_tokens)
    probe(args.url_a, p1, no_load=True)
    settle(db)
    writes_a = query(db, "SELECT COUNT(*) FROM disk_ops WHERE site = ? AND op = 'write'", a)[0][0]
    check(writes_a > 0, f"A wrote P1's chunks to its disk ({writes_a})")

    print("-- 2. B asks for P1: network, B's disk, read")
    started = time.time()
    marker = f"disk-{int(started)}"
    on_b = probe(args.url_b, p1, request_id=marker)
    sent = query(db, "SELECT COUNT(*), MAX(visible_at) FROM transfers WHERE src = ? AND dst = ? AND instr(trigger, ?) > 0",
                 a, b, marker)[0]
    reads_b = query(db, "SELECT COUNT(*), MAX(done_at) FROM disk_ops WHERE site = ? AND op = 'read' AND booked_at >= ?",
                    b, started - 1)[0]
    check(on_b["connector_hit_tokens"] > 0, f"B loaded P1 from the pool ({on_b['connector_hit_tokens']:.0f} tokens)")
    check(sent[0] > 0 and reads_b[0] >= sent[0], f"{sent[0]} chunks sent A -> B, then {reads_b[0]} read from B's disk")
    wait = query(db, "SELECT first_wait_at, wait_until FROM waits WHERE site = ? AND instr(req_id, ?) > 0", b, marker)
    check(len(wait) == 1 and reads_b[1] is not None and wait[0][1] >= reads_b[1] - 1e-6 and wait[0][1] >= sent[1],
          f"B waited until the last read was done ({wait}, last arrival {sent[1]}, last read {reads_b[1]})")

    print("-- 3. A computes other prompts until P1 is out of its GPU cache and CPU tier, then asks again")
    gpu_tokens, gpu_bytes = kv_cache_tokens_and_bytes(args.log_a)
    flood_tokens = 1.5 * (gpu_tokens + args.cpu_bytes * gpu_tokens / gpu_bytes)
    flood = int(flood_tokens / args.prompt_tokens) + 1
    print(f"   {flood} prompts of {args.prompt_tokens} tokens (GPU cache {gpu_tokens} tokens, CPU tier "
          f"{args.cpu_bytes * gpu_tokens / gpu_bytes:.0f} tokens)")
    if flood > args.max_prompts:
        check(False, f"needs {flood} prompts, more than --max-prompts: lower KV_CPU_BYTES for this test")
        return finish(args, {})
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(lambda s: complete(args.url_a, make_prompt(s, args.prompt_tokens), output_tokens=8),
                         range(5000, 5000 + flood)))
    settle(db)
    again = time.time()
    on_a = probe(args.url_a, p1, request_id=f"disk-again-{int(again)}")
    reads_a = query(db, "SELECT COUNT(*) FROM disk_ops WHERE site = ? AND op = 'read' AND booked_at >= ?", a, again - 1)[0][0]
    sent_back = query(db, "SELECT COUNT(*) FROM transfers WHERE dst = ? AND requested_at >= ?", a, again - 1)[0][0]
    check(on_a["connector_hit_tokens"] > 0 and reads_a > 0,
          f"A got P1 back from its own disk ({reads_a} chunks read, {on_a['connector_hit_tokens']:.0f} tokens)")
    check(sent_back == 0, "without the network")

    print("-- the disk model and the pool")
    check_disk_model(db, disk, layout["slot_bytes"], (a, b))
    check(query(db, "SELECT COUNT(*) FROM chunks WHERE slot IS NOT NULL")[0][0] == 0, "no chunk has bytes in the pool")
    finish(args, {"chunks_sent": sent[0], "reads_b": reads_b[0], "flood_prompts": flood, "reads_a_again": reads_a,
                  "wait_b": wait})


def finish(args, results):
    with open(args.out, "w") as f:
        json.dump({**results, "failures": failures}, f, indent=2)
    print(f"[disk] {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
