"""Step-3 test: the emulated network between two running vLLM instances. Run by tests/test_kv_network.sh.

Instance A ("X") computes every prompt; instance B ("Y") then needs that prompt's KV, which has to
cross the emulated A -> B link. Every case also checks that B's output matches A's GPU-cache
reference exactly, so the emulation never changes results, only timing.

on_demand cases
  pull        B's request triggers the transfer of the prompt's chunks. Checks: the transfers were
              triggered by this request and sent back to back (pipelined); each takes chunk bytes /
              bandwidth plus latency; B's recorded wait equals n_chunks * chunk / bandwidth + latency;
              B's request really waited that long.
  queueing    Two requests on B pull two prompts at once over the same link. Checks: the link sends
              one chunk at a time, and the later request waits for (nearly) both prompts' chunks.
              If both then run at the same time, vLLM batches them, which rounds slightly differently
              from the reference computed alone: only the tokens must match here (the bytes from the
              pool are checked by checksums).
  opt_out     A request with max_load_tokens = 0 (recompute instead): nothing is sent or waited for.
continuous cases
  arrived     B's request comes after the stream finished: no waiting, no new transfers.
  in_flight   B's request comes while the stream is still running: B waits until the last chunk it
              needs is usable, and not longer. A also streams chunks holding its generated tokens, which
              B's request (the prompt alone) does not need.
A chunk is usable at B at max(network arrival, written to the pool): streams start when A hands a
chunk over, and the copy into the pool overlaps the emulated transfer. The continuous cases also
report how much of that copy time the network hid.
  both        Streams only go from a chunk's owner to the other site, never to the owner.
"""
import argparse
import json
import sqlite3
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from check_kv_pool import compare, make_prompt, probe
from test_kv_share import wait_for_pool

failures = []


def check(condition, message):
    print(f"   {'OK  ' if condition else 'FAIL'} {message}")
    if not condition:
        failures.append(message)


def db_rows(db_path, query, *params):
    return sqlite3.connect(db_path).execute(query, params).fetchall()


def wait_record(db_path, marker, timeout=15):
    """The pool's waits row for the request whose id contains marker (written when it finishes)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = db_rows(db_path, "SELECT first_wait_at, wait_until, chunks FROM waits WHERE req_id LIKE ?",
                       f"%{marker}%")
        if rows:
            return rows[0]
        time.sleep(0.2)
    return None


def pulls(db_path, marker):
    return db_rows(db_path, "SELECT bytes, requested_at, departs_at, visible_at FROM transfers "
                            "WHERE trigger LIKE ? ORDER BY departs_at", f"%{marker}%")


class Run:
    def __init__(self, args):
        self.args = args
        self.urls = {"A": args.url_a, "B": args.url_b}
        self.chunk_bytes = None

    def reference(self, seed):
        """A computes the prompt from scratch, then serves it from its GPU cache (the reference)."""
        prompt = make_prompt(seed, self.args.prompt_tokens)
        probe(self.urls["A"], prompt, no_load=True)
        return prompt, probe(self.urls["A"], prompt)

    def on_b(self, prompt, no_load=False):
        marker = uuid.uuid4().hex[:12]
        return marker, probe(self.urls["B"], prompt, no_load=no_load, request_id=marker)

    def expected_chunk_time(self):
        return self.chunk_bytes / self.args.bandwidth

    def matches(self, reference, result, what, tokens_only=False):
        first, lp = compare(reference, result)
        if tokens_only:
            check(first is None, f"{what}: output tokens identical to the reference "
                  f"(largest logprob difference {lp:.1e}, for information)")
        else:
            check(first is None and lp == 0, f"{what}: output identical to the reference "
                  f"(first differing token {first}, largest logprob difference {lp:.1e})")

    def prompt_chunks(self):
        """How many chunks B loads for one prompt: the full chunks, leaving at least one token to compute."""
        layout = json.loads(db_rows(self.args.pool_db, "SELECT value FROM meta WHERE name = 'layout'")[0][0])
        tokens_per_chunk = layout["tokens_per_hash"] * layout["blocks_per_chunk"]
        return (self.args.prompt_tokens - 1) // tokens_per_chunk

    # ---- on_demand ----

    def pull(self, seed):
        print(f"[pull] seed {seed}")
        prompt, ref = self.reference(seed)
        wait_for_pool(self.args.pool_db)
        marker, result = self.on_b(prompt)
        self.matches(ref, result, "B")
        rows = pulls(self.args.pool_db, marker)
        check(len(rows) > 0, f"B's request triggered {len(rows)} chunk transfers")
        written = db_rows(self.args.pool_db, "SELECT COUNT(*) FROM transfers WHERE trigger LIKE ? "
                                             "AND (ready_at IS NULL OR ready_at > requested_at)", f"%{marker}%")[0][0]
        check(written == 0, "every pulled chunk was already written when the pull started")
        if not rows:
            return {}
        self.chunk_bytes = rows[0][0]
        per_chunk = self.expected_chunk_time()
        check(all(abs(vis - dep - per_chunk - self.args.latency) < 1e-6 for _, _, dep, vis in rows),
              f"each chunk takes {per_chunk:.4f}s to send + {self.args.latency}s latency")
        gaps = [b[2] - a[2] for a, b in zip(rows, rows[1:])]
        check(all(abs(g - per_chunk) < 1e-6 for g in gaps), "chunks were sent back to back (pipelined)")
        record = wait_record(self.args.pool_db, marker)
        check(record is not None, "B recorded a wait for the request")
        if record is None:
            return {}
        first_wait, wait_until, chunks = record
        wait = wait_until - first_wait
        expected = len(rows) * per_chunk + self.args.latency
        check(abs(wait - expected) < 0.01, f"recorded wait {wait:.3f}s = {len(rows)} chunks x {per_chunk:.4f}s "
              f"+ latency = {expected:.3f}s")
        check(result["latency_s"] >= wait - 0.05, f"B's request took {result['latency_s']:.2f}s, "
              f"at least the {wait:.2f}s wait")
        overhead = result["latency_s"] - wait
        check(overhead <= ref["latency_s"] + self.args.slack,
              f"beyond the wait, B took {overhead:.2f}s (A's GPU-cache reference: {ref['latency_s']:.2f}s, "
              f"allowed slack {self.args.slack}s)")
        return {"chunks": len(rows), "chunk_bytes": self.chunk_bytes, "wait_s": wait, "expected_wait_s": expected,
                "latency_s": result["latency_s"], "reference_latency_s": ref["latency_s"]}

    def queueing(self, seeds):
        print(f"[queueing] seeds {seeds}")
        refs = [self.reference(seed) for seed in seeds]
        wait_for_pool(self.args.pool_db)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda pr: self.on_b(pr[0]), refs))
        for (_, ref), (_, result) in zip(refs, results):
            self.matches(ref, result, "B", tokens_only=True)
        rows = sorted(r for marker, _ in results for r in pulls(self.args.pool_db, marker))
        rows.sort(key=lambda r: r[2])
        per_chunk = self.expected_chunk_time()
        overlaps = [b[2] - a[2] for a, b in zip(rows, rows[1:]) if b[2] - a[2] < per_chunk - 1e-6]
        check(not overlaps, f"the link sent the {len(rows)} chunks of both requests one at a time")
        waits = [wait_record(self.args.pool_db, marker) for marker, _ in results]
        if None in waits:
            check(False, "both requests recorded a wait")
            return
        later = max(until - first for first, until, _ in waits)
        check(later >= 0.9 * len(rows) * per_chunk,
              f"the later request waited {later:.3f}s, for (nearly) all {len(rows)} chunks "
              f"({len(rows) * per_chunk:.3f}s of sending)")

    def opt_out(self, seed):
        print(f"[opt_out] seed {seed}")
        prompt, ref = self.reference(seed)
        wait_for_pool(self.args.pool_db)
        marker, result = self.on_b(prompt, no_load=True)
        check(result["connector_hit_tokens"] == 0, "nothing was loaded from the pool")
        check(pulls(self.args.pool_db, marker) == [], "nothing was sent")
        check(wait_record(self.args.pool_db, marker, timeout=3) is None, "nothing was waited for")

    # ---- continuous ----

    def streams_since(self, rowid):
        """(rowid, bytes, src, dst, usable_at, visible_at, ready_at) of streams started after rowid;
        usable_at = max(network arrival, written), or the arrival while not yet written."""
        return db_rows(self.args.pool_db, "SELECT rowid, bytes, src, dst, MAX(visible_at, COALESCE(ready_at, 0)), "
                                          "visible_at, ready_at FROM transfers "
                                          "WHERE trigger = 'stream' AND rowid > ? ORDER BY rowid", rowid)

    def wait_for_streams(self, rowid, settle=0.5, timeout=60, written=True):
        """Wait until the streams started after rowid stop growing (and, if written, every streamed
        chunk has been written to the pool)."""
        previous, stable_since, deadline = -1, time.monotonic(), time.monotonic() + timeout
        while time.monotonic() < deadline:
            rows = self.streams_since(rowid)
            if len(rows) != previous:
                previous, stable_since = len(rows), time.monotonic()
            elif rows and time.monotonic() - stable_since >= settle and (
                    not written or all(r[6] is not None for r in rows)):
                return rows
            time.sleep(0.05)
        return self.streams_since(rowid)

    def report_overlap(self, rows):
        """How much of the copy into the pool the emulated transfer hid."""
        rows = [r for r in rows if r[6] is not None]
        if not rows:
            return
        unhidden = [max(0.0, ready - visible) for *_, visible, ready in rows]
        check(True, f"copy into the pool hidden by the network for {sum(u == 0 for u in unhidden)} of "
                    f"{len(rows)} streamed chunks; largest delay beyond the arrival {max(unhidden):.3f}s (info)")

    def last_rowid(self):
        return db_rows(self.args.pool_db, "SELECT COALESCE(MAX(rowid), 0) FROM transfers")[0][0]

    def arrived(self, seed):
        print(f"[arrived] seed {seed}")
        start = self.last_rowid()
        prompt, ref = self.reference(seed)
        streams = self.wait_for_streams(start)
        to_b = [r for r in streams if r[3] == self.args.site_b]
        check(len(to_b) > 0, f"A's chunks were streamed to B ({len(to_b)} chunks)")
        check(all(r[6] is not None for r in to_b), "every streamed chunk was written to the pool")
        self.report_overlap(to_b)
        if to_b:
            time.sleep(max(0.0, max(r[4] for r in to_b) - time.time()) + 0.2)
        before = self.last_rowid()
        marker, result = self.on_b(prompt)
        self.matches(ref, result, "B")
        check(result["connector_hit_tokens"] > 0, "B loaded the prompt from the pool")
        check(wait_record(self.args.pool_db, marker, timeout=3) is None, "B did not wait")
        check(not [r for r in db_rows(self.args.pool_db, "SELECT dst FROM transfers WHERE rowid > ?", before)
                   if r[0] == self.args.site_b], "no further chunks were sent to B")
        check(result["latency_s"] <= ref["latency_s"] + self.args.slack,
              f"B took {result['latency_s']:.2f}s (A's reference {ref['latency_s']:.2f}s, slack {self.args.slack}s)")

    def in_flight(self, seed):
        print(f"[in_flight] seed {seed}")
        start = self.last_rowid()
        prompt = make_prompt(seed, self.args.prompt_tokens)
        probe(self.urls["A"], prompt, no_load=True)
        streams = self.wait_for_streams(start, settle=0.3, written=False)
        # provisional usable times: a chunk not yet written is still pending
        arrivals = sorted(r[4] if r[6] is not None else float("inf") for r in streams if r[3] == self.args.site_b)
        needed = self.prompt_chunks()
        sent = time.time()
        if len(arrivals) < needed or arrivals[needed - 1] <= sent:
            print("   SKIP the stream ended before B's request could be sent; use a lower bandwidth")
            return
        marker, result = self.on_b(prompt)
        ref = probe(self.urls["A"], prompt)   # A's GPU cache still holds the prompt
        self.matches(ref, result, "B")
        record = wait_record(self.args.pool_db, marker)
        check(record is not None, "B waited for chunks still on their way")
        streams = self.wait_for_streams(start, settle=0.3)      # now written: final usable times
        arrivals = sorted(r[4] for r in streams if r[3] == self.args.site_b)
        self.report_overlap([r for r in streams if r[3] == self.args.site_b])
        if record:
            first_wait, wait_until, chunks = record
            check(any(abs(wait_until - a) < 1e-6 for a in arrivals)
                  and arrivals[needed - 1] - 1e-6 <= wait_until <= arrivals[-1] + 1e-6,
                  f"B waited until a chunk it needed was usable ({wait_until - sent:.3f}s after sending the request): "
                  f"not before {needed} of the {len(arrivals)} streamed chunks were there "
                  f"({arrivals[needed - 1] - sent:.3f}s), not after the last ({arrivals[-1] - sent:.3f}s)")
            check(result["latency_s"] >= wait_until - sent - 0.05,
                  f"B's request took {result['latency_s']:.2f}s, at least its {wait_until - sent:.2f}s wait")

    def both(self):
        print("[both] stream directions")
        rows = db_rows(self.args.pool_db, "SELECT DISTINCT src, dst FROM transfers WHERE trigger = 'stream'")
        check(all(src != dst for src, dst in rows) and rows, f"streams only go between different sites: {rows}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["on_demand", "continuous"])
    p.add_argument("--url-a", required=True)
    p.add_argument("--url-b", required=True)
    p.add_argument("--site-b", required=True, help="B's site name in the pool")
    p.add_argument("--pool-db", required=True)
    p.add_argument("--bandwidth", type=float, required=True, help="link bandwidth in bytes/s, as configured")
    p.add_argument("--latency", type=float, required=True, help="link latency in s, as configured")
    p.add_argument("--prompt-tokens", type=int, default=4000)
    p.add_argument("--slack", type=float, default=2.0, help="allowed extra seconds beyond the reference")
    p.add_argument("--out", required=True, help="JSON file for the measured numbers")
    args = p.parse_args()

    run, summary = Run(args), {}
    if args.mode == "on_demand":
        summary["pull"] = run.pull(seed=100)
        run.queueing(seeds=[101, 102])
        run.opt_out(seed=103)
    else:
        run.arrived(seed=200)
        run.in_flight(seed=201)
        run.both()
    with open(args.out, "w") as f:
        json.dump({"mode": args.mode, "bandwidth": args.bandwidth, "latency": args.latency,
                   "failures": failures, **summary}, f, indent=2)
    print(f"{args.mode}: {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
