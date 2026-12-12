"""Unit tests for kv_pool.py and shared_pool_tier.py. No GPU needed; run inside the container:

    apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py -v

Time-dependent behavior (link transfers) uses a fake clock, so the expected times are exact.
  ChunkTests        storing, writing, pinning, eviction within one site, pool files, checksums
  CapacityTests     the static split between sites: each site's own room, LRU and pins; copies count at
                    every holder; a slot is freed by the last holder; growing the pool as sites join
  UnlimitedTests    an index-only pool: unlimited room, no evictions, no bytes, same network timing
  DiskTests         emulated disks: write on store and on arrival, reads, one queue per disk
  ScaleTests        operations stay fast in a large pool (they run on vLLM's scheduler thread)
  NetworkTests      link timing and queueing, the three modes, who sends a chunk
  LinkTests         per-link modes, links without emulated delay (physical), virtual sites, requests' chunks
  StressTests       random operations on several sites (and several processes), checking after every
                    step that the bookkeeping is consistent and every chunk still has its own bytes
  TierTests         the vLLM tier (lookups, RETRY/HIT/MISS, loads, waits) on top of the pool
"""
import glob
import json
import multiprocessing
import os
import random
import sqlite3
import sys
import types
import unittest
import uuid

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
from kv_pool import SCHEMA, KVPool, checksum, network_config  # noqa: E402  (needs the path above)

SLOT = 1000   # bytes per chunk in these tests


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def fill_of(key):
    """The byte value a test writes into a chunk: derived from its key, so any mix-up shows."""
    return checksum(key) % 251


class PoolTestCase(unittest.TestCase):
    def setUp(self):
        self.name = f"kvtest_{uuid.uuid4().hex[:8]}"
        self.handles = []

    def tearDown(self):
        for pool in self.handles:
            pool.close()
        self.handles = []
        for path in glob.glob(f"/dev/shm/{self.name}.*"):
            try:
                os.remove(path)
            except FileNotFoundError:   # SQLite removes its -wal/-shm files when the last connection closes
                pass

    def pool(self, sites=None, network=None, clock=None, layout=None):
        """A handle on the test pool; sites: {site: capacity in chunks} to register (default A and B, 10 each)."""
        pool = KVPool(self.name, layout or {"slot_bytes": SLOT, "model": "m"}, network)
        self.handles.append(pool)
        pool.clock = clock or FakeClock()
        for site, chunks in (sites if sites is not None else {"A": 10, "B": 10}).items():
            pool.register_site(site, chunks * SLOT)
        return pool

    def store(self, pool, keys, owner):
        """Store chunks at `owner` and write them; returns {key: slot} of those actually stored."""
        slots = pool.reserve(keys, owner)
        for key, slot in slots.items():
            pool.slot(slot)[:] = fill_of(key)
        pool.mark_ready(slots)
        return slots

    def transfers(self, pool):
        return pool._db().execute("SELECT key, src, dst, trigger, requested_at, departs_at, visible_at "
                                  "FROM transfers ORDER BY rowid").fetchall()

    def held(self, pool, site):
        return {k for (k,) in pool._db().execute("SELECT key FROM holdings WHERE site = ?", (site,))}

    def free_slots(self, pool):
        return pool._db().execute("SELECT COUNT(*) FROM free_slots").fetchone()[0]

    def assertConsistent(self, pool):
        self.assertEqual(pool.check(), [])


def _hold_new_pool_database(name, ready, release):
    """Like a process that is still creating the pool: the database is new and locked for writing."""
    db = sqlite3.connect(f"/dev/shm/{name}.db", timeout=30, isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE placeholder (x)")
    ready.set()
    release.wait(10)
    db.execute("ROLLBACK")


def usable(pool, key, site):
    """(owner, when `site` can use the chunk) if written; None if missing or not yet written.
    The time is None if `site` does not hold it and it was not sent there."""
    found = pool.availability(key, site)
    if found is None or not found[1]:
        return None
    owner, _, arrives_at, ready_at, _ = found
    return owner, None if arrives_at is None else max(arrives_at, ready_at)


def _concurrent_writer(name, index):   # module level, so multiprocessing can run it
    pool = KVPool(name, {"slot_bytes": 64})
    site = f"P{index}"
    pool.register_site(site, 64 * 300)
    keys = [f"{index}-{j}".encode() for j in range(200)]
    for key in keys:
        slot = pool.reserve([key], site)
        if slot:
            pool.slot(slot[key])[:] = index
            pool.mark_ready([key])
    count = sum(usable(pool, k, site) is not None for k in keys)
    pool.close()
    return count


def _stress_worker(name, index, sites, steps, seed):
    """One site in its own process: stores its chunks and pulls other sites' chunks, verifying the bytes
    of every chunk it reads. Returns the number of reads and the list of problems found."""
    pool = KVPool(name, {"slot_bytes": 256}, network_config("on_demand", 1e9, 0.0))
    site = sites[index]
    rng = random.Random(seed)
    problems, reads = [], 0
    for step in range(steps):
        if rng.random() < 0.5:
            key = f"{site}-{step}".encode()
            slots = pool.reserve([key], site)
            for k, slot in slots.items():
                pool.slot(slot)[:] = fill_of(k)
            pool.mark_ready(slots)
        else:
            other = rng.choice([s for s in sites if s != site])
            recent = pool._db().execute("SELECT key FROM chunks WHERE owner = ? ORDER BY reserved_at DESC "
                                        "LIMIT 10", (other,)).fetchall()   # one of its recent chunks
            if not recent:
                continue
            key = rng.choice(recent)[0]
            pool.request_transfer(key, site, "r")
            pinned = pool.pin([key], site)
            for k, slot in pinned.items():
                reads += 1
                if not (pool.slot(slot) == fill_of(k)).all():
                    problems.append(f"{site} read wrong bytes for {k!r}")
            pool.unpin(list(pinned), site)
    pool.close()
    return reads, problems


class ChunkTests(PoolTestCase):
    def test_chunk_visible_only_once_written_and_shared_between_handles(self):
        a = self.pool()
        b = self.pool(sites={})   # a second handle, e.g. in another process
        self.assertEqual(b.stats()["num_slots"], 20)
        slots = a.reserve([b"k"], "A")
        self.assertIsNone(usable(b, b"k", "A"))                 # reserved, not written yet...
        self.assertEqual(b.availability(b"k", "A")[:2], ("A", False))   # ...but known to be on its way
        a.slot(slots[b"k"])[:] = 7
        a.mark_ready(slots)
        self.assertEqual(usable(b, b"k", "A"), ("A", 0.0))
        self.assertTrue((b.slot(slots[b"k"]) == 7).all())

    def test_reserve_skips_keys_already_present(self):
        a = self.pool()
        self.store(a, [b"k"], "A")
        self.assertEqual(a.reserve([b"k"], "A"), {})
        self.assertEqual(a.reserve([b"x", b"x"], "A").keys(), {b"x"})   # duplicates within one call

    def test_eviction_is_lru_and_skips_pinned_and_unwritten_chunks(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 3}, clock=clock)
        for i, key in enumerate([b"old", b"mid", b"new"]):
            clock.t = i
            self.store(a, [key], "A")
        a.pin([b"old"], "A")                             # being read: must not be evicted
        clock.t = 10
        got = a.reserve([b"n1", b"n2", b"n3"], "A")     # only 2 evictable chunks: mid, new
        self.assertEqual(set(got), {b"n1", b"n2"})
        self.assertIsNotNone(usable(a, b"old", "A"))
        self.assertIsNone(usable(a, b"mid", "A"))
        self.assertEqual(a.reserve([b"n3"], "A"), {})   # old pinned, n1/n2 unwritten: nothing evictable
        a.unpin([b"old"], "A")
        self.assertEqual(len(a.reserve([b"n3"], "A")), 1)   # now 'old' is the LRU victim
        self.assertIsNone(usable(a, b"old", "A"))
        self.assertConsistent(a)

    def test_reading_a_chunk_makes_it_recently_used(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 2}, clock=clock)
        self.store(a, [b"first"], "A")
        clock.t = 1
        self.store(a, [b"second"], "A")
        clock.t = 2
        a.unpin(a.pin([b"first"], "A"), "A")             # read again: now the most recent
        clock.t = 3
        self.store(a, [b"third"], "A")
        self.assertEqual(self.held(a, "A"), {b"first", b"third"})

    def test_release_frees_the_slot(self):
        a = self.pool(sites={"A": 1})
        a.reserve([b"k"], "A")
        self.assertEqual(a.reserve([b"x"], "A"), {})
        a.release([b"k"])
        self.assertEqual(len(a.reserve([b"x"], "A")), 1)
        self.assertConsistent(a)

    def test_pin_returns_only_held_ready_chunks(self):
        a = self.pool()
        self.store(a, [b"k"], "A")
        a.reserve([b"unwritten"], "A")
        self.assertEqual(set(a.pin([b"k", b"missing", b"unwritten"], "A")), {b"k"})
        self.assertEqual(a.pin([b"k"], "B"), {})         # B does not hold it

    def test_unpin_never_goes_negative(self):
        a = self.pool()
        self.store(a, [b"k"], "A")
        a.unpin([b"k"], "A")
        self.assertEqual(a._db().execute("SELECT pins FROM holdings").fetchone()[0], 0)
        self.assertConsistent(a)

    def test_freed_slots_are_reused(self):
        a = self.pool(sites={"A": 2})
        first = self.store(a, [b"k"], "A")[b"k"]
        a.release([b"k"])
        self.assertEqual(self.store(a, [b"x"], "A")[b"x"], first)

    def test_different_layout_is_rejected(self):
        self.pool()
        with self.assertRaisesRegex(ValueError, "chunk layout"):
            self.pool(layout={"slot_bytes": SLOT, "model": "other"}, sites={})

    def test_pool_from_older_code_is_rejected(self):
        self.pool()
        db = sqlite3.connect(f"/dev/shm/{self.name}.db")
        layout = json.loads(db.execute("SELECT value FROM meta WHERE name = 'layout'").fetchone()[0])
        db.execute("UPDATE meta SET value = ? WHERE name = 'layout'", (json.dumps({**layout, "pool_format": 5}),))
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "pool_format"):
            self.pool(sites={})

    def test_site_too_large_for_shm_is_rejected_and_changes_nothing(self):
        a = self.pool(sites={"A": 2})
        with self.assertRaisesRegex(ValueError, "does not fit"):
            a.register_site("huge", 1 << 60)
        self.assertEqual(a.stats()["num_slots"], 2)       # rolled back
        self.assertNotIn("huge", a.stats()["sites"])
        self.assertConsistent(a)

    def test_site_smaller_than_one_chunk_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "smaller than one chunk"):
            self.pool(sites={}).register_site("A", SLOT - 1)

    def test_opening_a_missing_pool_without_layout_fails(self):
        with self.assertRaisesRegex(ValueError, "no KV pool"):
            KVPool(self.name, layout=None)

    def test_checksums_detect_corruption(self):
        a = self.pool()
        slots = a.reserve([b"k1", b"k2"], "A")
        for slot in slots.values():
            a.slot(slot)[:] = 3
        a.mark_ready(slots, {k: checksum(a.slot(s)) for k, s in slots.items()})
        self.assertEqual(a.verify(), (2, []))
        a.slot(slots[b"k2"])[5] ^= 0xFF
        self.assertEqual(a.verify(), (2, [b"k2"]))

    def test_opening_a_pool_while_another_process_creates_it(self):
        ready, release = multiprocessing.Event(), multiprocessing.Event()
        holder = multiprocessing.Process(target=_hold_new_pool_database, args=(self.name, ready, release))
        holder.start()
        self.assertTrue(ready.wait(10))
        multiprocessing.Process(target=lambda: (__import__("time").sleep(0.5), release.set())).start()
        pool = self.pool()   # must wait for the other process instead of failing with "database is locked"
        holder.join()
        self.assertEqual(pool.stats()["num_slots"], 20)

    def test_concurrent_processes(self):
        with multiprocessing.Pool(4) as workers:
            counts = workers.starmap(_concurrent_writer, [(self.name, i) for i in range(4)])
        self.assertEqual(counts, [200] * 4)
        pool = KVPool(self.name, None)
        self.handles.append(pool)
        self.assertEqual(pool.stats()["ready_chunks"], 800)
        self.assertEqual(pool.stats()["num_slots"], 1200)   # 4 sites x 300
        self.assertConsistent(pool)
        rows = pool._db().execute("SELECT key, slot FROM chunks").fetchall()
        self.assertTrue(all((pool.slot(slot) == int(key.split(b"-")[0])).all() for key, slot in rows))

    def test_verify_cli_reports_sites_and_problems(self):
        import subprocess
        a = self.pool(sites={"A": 3, "B": 2})
        self.store(a, [b"k"], "A")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare", "kv_pool.py")
        out = subprocess.run([sys.executable, script, "verify", self.name], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("site A: holds 1 of 3 chunks", out.stdout)
        a._db().execute("DELETE FROM holdings")            # break the bookkeeping: chunk held by nobody
        out = subprocess.run([sys.executable, script, "verify", self.name], capture_output=True, text=True)
        self.assertEqual(out.returncode, 1)
        self.assertIn("INCONSISTENT", out.stdout)


class CapacityTests(PoolTestCase):
    """The pool is split statically between sites, as if each had its own host memory."""

    def test_busy_site_cannot_take_a_quiet_sites_room(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 4, "B": 4}, clock=clock)
        self.store(a, [b"b1", b"b2"], "B")                                   # quiet B: 2 old chunks
        for i in range(50):                                                  # busy A: far more than its room
            clock.t = 10 + i
            self.store(a, [f"a{i}".encode()], "A")
        self.assertEqual(self.held(a, "A"), {b"a46", b"a47", b"a48", b"a49"})   # A keeps only its 4 newest
        self.assertEqual(self.held(a, "B"), {b"b1", b"b2"})                  # B's chunks untouched
        self.assertEqual([usable(a, k, "B") for k in [b"b1", b"b2"]], [("B", 0.0)] * 2)
        self.assertEqual({s for (s,) in a._db().execute("SELECT DISTINCT site FROM evictions")}, {"A"})
        self.assertEqual(a.stats()["sites"], {"A": {"capacity_chunks": 4, "held_chunks": 4},
                                              "B": {"capacity_chunks": 4, "held_chunks": 2}})
        self.assertEqual(self.free_slots(a), 2)                              # B's unused room stays free
        self.assertConsistent(a)

    def test_each_site_has_its_own_lru(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 2, "B": 2}, clock=clock)
        self.store(a, [b"a_old"], "A")                    # t=0: oldest chunk in the whole pool
        clock.t = 1
        self.store(a, [b"b_old"], "B")
        clock.t = 2
        self.store(a, [b"b_new"], "B")
        clock.t = 3
        self.store(a, [b"b_newest"], "B")                 # B full: evicts B's LRU (b_old), not A's older a_old
        self.assertEqual(self.held(a, "A"), {b"a_old"})
        self.assertEqual(self.held(a, "B"), {b"b_new", b"b_newest"})

    def test_different_capacities_per_site(self):
        a = self.pool(sites={"A": 2, "B": 5})
        for i in range(10):
            self.store(a, [f"a{i}".encode()], "A")
            self.store(a, [f"b{i}".encode()], "B")
        self.assertEqual((len(self.held(a, "A")), len(self.held(a, "B"))), (2, 5))
        self.assertEqual(os.path.getsize(a.data_path), 7 * SLOT)            # the file holds the sum
        self.assertConsistent(a)

    def test_receiving_takes_room_at_the_receiver_and_evicts_there(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 5, "B": 2}, network=network_config("on_demand", SLOT, 0.0), clock=clock)
        self.store(a, [b"b1"], "B")
        clock.t = 1
        self.store(a, [b"b2"], "B")                                          # B is full
        self.store(a, [b"a1"], "A")
        clock.t = 2
        self.assertEqual(a.request_transfer(b"a1", "B", "r"), 3.0)           # 1 s on the link
        self.assertEqual(self.held(a, "B"), {b"b2", b"a1"})                  # B made room by evicting b1
        self.assertEqual(self.held(a, "A"), {b"a1"})                         # A unaffected
        self.assertEqual(a.stats()["sites"]["B"]["held_chunks"], 2)
        self.assertConsistent(a)

    def test_a_copy_counts_at_every_holder_but_uses_one_slot(self):
        a = self.pool(sites={"A": 3, "B": 3}, network=network_config("on_demand", SLOT, 0.0))
        self.store(a, [b"k"], "A")
        a.request_transfer(b"k", "B", "r")
        self.assertEqual({s: v["held_chunks"] for s, v in a.stats()["sites"].items()}, {"A": 1, "B": 1})
        self.assertEqual(self.free_slots(a), 5)                              # 6 slots, 1 used
        self.assertConsistent(a)

    def test_the_slot_is_freed_only_by_the_last_holder(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 1, "B": 1}, network=network_config("on_demand", SLOT, 0.0), clock=clock)
        slot = self.store(a, [b"k"], "A")[b"k"]
        a.request_transfer(b"k", "B", "r")                                   # arrives at t=1
        clock.t = 5
        self.store(a, [b"a2"], "A")                                          # A evicts its copy of k...
        self.assertEqual(self.held(a, "A"), {b"a2"})
        self.assertEqual(usable(a, b"k", "B"), ("A", 1.0))                   # ...B still has its copy
        self.assertTrue((a.slot(slot) == fill_of(b"k")).all())               # bytes intact
        self.assertEqual(self.free_slots(a), 0)
        clock.t = 6
        self.store(a, [b"b2"], "B")                                          # B evicts k: last holder
        self.assertIsNone(a.availability(b"k", "A"))
        self.assertEqual(self.free_slots(a), 0)                              # its slot went to b2
        self.assertConsistent(a)

    def test_a_site_reads_without_being_evicted_while_another_site_drops_its_copy(self):
        a = self.pool(sites={"A": 1, "B": 1}, network=network_config("instant"))
        slot = self.store(a, [b"k"], "A")[b"k"]
        a.request_transfer(b"k", "B", "r")
        self.assertEqual(a.pin([b"k"], "B"), {b"k": slot})                   # B is reading k
        self.store(a, [b"other"], "A")                                       # A drops its copy (A's pin is 0)
        self.assertEqual(self.held(a, "A"), {b"other"})
        self.assertEqual(a.reserve([b"b_new"], "B"), {})                     # B can't evict what it reads
        self.assertTrue((a.slot(slot) == fill_of(b"k")).all())
        a.unpin([b"k"], "B")
        self.assertEqual(len(a.reserve([b"b_new"], "B")), 1)
        self.assertConsistent(a)

    def test_receiver_with_no_evictable_room_cannot_receive(self):
        a = self.pool(sites={"A": 2, "B": 1}, network=network_config("on_demand", SLOT, 0.0))
        a.reserve([b"b_unwritten"], "B")                                     # B's only room: being written
        self.store(a, [b"k"], "A")
        self.assertIsNone(a.request_transfer(b"k", "B", "r"))
        self.assertEqual(self.transfers(a), [])
        self.assertEqual(usable(a, b"k", "B"), ("A", None))
        self.assertConsistent(a)

    def test_site_that_computes_a_chunk_needs_room_for_it(self):
        a = self.pool(sites={"A": 2, "B": 1})
        self.store(a, [b"k"], "A")
        b_slots = a.reserve([b"b_unwritten"], "B")                           # B full, nothing evictable
        self.assertEqual(a.reserve([b"k"], "B"), {})                         # B computed k but can't keep it
        self.assertEqual(self.held(a, "B"), {b"b_unwritten"})
        a.mark_ready(b_slots)
        a.reserve([b"k"], "B")                                               # now it evicts b_unwritten
        self.assertEqual(self.held(a, "B"), {b"k"})
        self.assertConsistent(a)

    def test_release_removes_the_chunk_from_every_site(self):
        a = self.pool(sites={"A": 2, "B": 2, "C": 2}, network=network_config("continuous", SLOT, 0.0))
        a.reserve([b"k"], "A")                                               # streams to B and C at once
        self.assertEqual(len(a._db().execute("SELECT * FROM holdings").fetchall()), 3)
        a.release([b"k"])
        self.assertEqual(a._db().execute("SELECT COUNT(*) FROM holdings").fetchone()[0], 0)
        self.assertEqual(self.free_slots(a), 6)
        self.assertConsistent(a)

    def test_a_copy_still_being_written_by_its_owner_can_be_evicted_at_the_receiver(self):
        a = self.pool(sites={"A": 5, "B": 1}, network=network_config("continuous", SLOT, 0.0))
        slots = a.reserve([b"k1", b"k2"], "A")                                # both pushed to B, unwritten
        self.assertEqual(self.held(a, "B"), {b"k2"})                         # k2's copy displaced k1's
        self.assertEqual(self.held(a, "A"), {b"k1", b"k2"})                  # A keeps writing both
        self.assertEqual(a.reserve([b"k3"], "A").keys(), {b"k3"})
        a.mark_ready(slots)
        self.assertConsistent(a)

    def test_continuous_stream_evicts_at_the_receiver_like_replication_would(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 10, "B": 2}, network=network_config("continuous", 1e9, 0.0), clock=clock)
        self.store(a, [b"b_own"], "B")
        for i in range(3):
            clock.t = 1 + i
            self.store(a, [f"a{i}".encode()], "A")                           # each is pushed to B
        self.assertEqual(self.held(a, "B"), {b"a1", b"a2"})                  # B's room holds the newest 2
        self.assertConsistent(a)

    def test_continuous_stream_is_dropped_when_the_receiver_is_full(self):
        a = self.pool(sites={"A": 2, "B": 1}, network=network_config("continuous", SLOT, 0.0))
        self.store(a, [b"b_read"], "B")
        a.pin([b"b_read"], "B")
        self.store(a, [b"k"], "A")
        self.assertEqual([r for r in self.transfers(a) if r[0] == b"k"], [])   # (b_read itself went to A)
        self.assertEqual(usable(a, b"k", "B"), ("A", None))
        self.assertConsistent(a)

    def test_registering_again(self):
        a = self.pool(sites={"A": 3})
        self.assertEqual(a.register_site("A", 3 * SLOT), 3)                 # same size: fine (e.g. a restart)
        self.assertEqual(a.stats()["num_slots"], 3)
        with self.assertRaisesRegex(ValueError, "already in the pool"):
            a.register_site("A", 4 * SLOT)

    def test_unregistered_sites_are_rejected(self):
        a = self.pool(sites={"A": 3}, network=network_config("on_demand", SLOT, 0.0))
        self.store(a, [b"k"], "A")
        with self.assertRaisesRegex(ValueError, "has not joined"):
            a.reserve([b"x"], "nobody")
        with self.assertRaisesRegex(ValueError, "has not joined"):
            a.request_transfer(b"k", "nobody", "r")

    def test_pool_grows_when_a_site_joins_through_another_handle(self):
        early = self.pool(sites={"A": 2})                                    # maps 2 slots
        self.store(early, [b"a1", b"a2"], "A")                               # uses them both
        late = self.pool(sites={"B": 3})                                     # another process adds 3 more
        slots = self.store(late, [b"b1", b"b2", b"b3"], "B")
        self.assertEqual(sorted(slots.values()), [2, 3, 4])
        for key, slot in slots.items():                                      # early remaps on first access
            self.assertTrue((early.slot(slot) == fill_of(key)).all())
        self.store(early, [b"a3"], "A")
        self.assertConsistent(early)

    def test_check_finds_broken_bookkeeping(self):
        a = self.pool(sites={"A": 1})
        self.store(a, [b"k"], "A")
        db = a._db()
        db.execute("INSERT INTO holdings VALUES (?, 'A', 5, 4, 0, 0)", (b"ghost",))   # loadable before it got there
        problems = a.check()
        self.assertTrue(any("holds 2 chunks but has room for 1" in p for p in problems), problems)
        self.assertTrue(any("missing chunk" in p for p in problems), problems)
        self.assertTrue(any("before it got there" in p for p in problems), problems)
        db.execute("DELETE FROM holdings")
        self.assertTrue(any("held by no site" in p for p in a.check()))
        db.execute("DELETE FROM free_slots")
        db.execute("DELETE FROM chunks")
        self.assertTrue(any("free slots" in p for p in a.check()))


class ScaleTests(PoolTestCase):
    """Pool operations run on vLLM's scheduler thread, so their cost must not grow with the pool's size
    (a 7 s stall per 900-chunk load was seen with ~14k chunks per site)."""

    def test_operations_stay_fast_in_a_large_pool(self):
        import time
        a = self.pool(sites={"A": 20_000, "B": 20_000}, network=network_config("on_demand", 1e12, 0.0))
        for site in "AB":
            for start in range(0, 20_000, 2_000):
                slots = a.reserve([f"{site}{i}".encode() for i in range(start, start + 2_000)], site)
                a.mark_ready(slots)
        keys = [f"new{i}".encode() for i in range(900)]
        timings = {}
        t = time.perf_counter(); a.mark_ready(a.reserve(keys, "A")); timings["store 900 (evicting)"] = time.perf_counter() - t
        t = time.perf_counter()
        for k in keys:
            a.request_transfer(k, "B", "r")
        timings["pull 900"] = time.perf_counter() - t
        t = time.perf_counter(); a.unpin(a.pin(keys, "B"), "B"); timings["pin + unpin 900"] = time.perf_counter() - t
        slow = {k: round(v, 2) for k, v in timings.items() if v > 1.0}
        self.assertEqual(slow, {}, f"operations on a 40k-chunk pool took over 1 s: {timings}")
        self.assertConsistent(a)


class SchemaTests(unittest.TestCase):
    def test_no_semicolon_inside_schema_comments(self):
        # the schema is split on ";" to run it in one transaction, so a ";" in a comment breaks it
        for line in SCHEMA.splitlines():
            self.assertNotIn(";", line.partition("--")[2], line)


class UnlimitedTests(PoolTestCase):
    """An index-only pool: unlimited room, nothing evicted, no bytes kept; the rest works as usual."""

    def unlimited(self, sites=("A", "B"), network=None, clock=None):
        pool = KVPool(self.name, {"slot_bytes": SLOT, "model": "m", "stores_data": False}, network)
        self.handles.append(pool)
        pool.clock = clock or FakeClock()
        for site in sites:
            self.assertIsNone(pool.register_site(site, None))
        return pool

    def test_chunks_have_no_slot_and_nothing_is_evicted(self):
        a = self.unlimited(network=network_config("continuous", 1e12, 0.0))
        for start in range(0, 6_000, 1_000):                         # far beyond any limited pool here
            for site in "AB":
                keys = [f"{site}{i}".encode() for i in range(start, start + 1_000)]
                slots = a.reserve(keys, site)
                self.assertEqual(set(slots.values()), {None})
                a.mark_ready(slots)
        sites = a.stats()["sites"]
        self.assertEqual({s: (v["held_chunks"], v["capacity_chunks"]) for s, v in sites.items()},
                         {"A": (12_000, None), "B": (12_000, None)})   # own chunks + the other's replicas
        self.assertEqual(a._db().execute("SELECT COUNT(*) FROM evictions").fetchone()[0], 0)
        self.assertEqual(os.path.getsize(a.data_path), 0)
        self.assertConsistent(a)

    def test_pin_and_release_work_without_slots(self):
        a = self.unlimited()
        a.mark_ready(a.reserve([b"k"], "A"))
        self.assertEqual(a.pin([b"k"], "A"), {b"k": None})
        a.unpin([b"k"], "A")
        a.reserve([b"x"], "A")
        a.release([b"x"])
        self.assertIsNone(a.availability(b"x", "A"))
        self.assertConsistent(a)

    def test_network_timing_is_the_same_as_with_a_real_pool(self):
        def run(pool):
            pool.mark_ready(pool.reserve([b"k1", b"k2", b"k3"], "A"))
            return [pool.request_transfer(k, "B", "r") for k in [b"k1", b"k2", b"k3"]]
        net = network_config("on_demand", 1000, 0.5)
        index_only = run(self.unlimited(network=net))
        self.tearDown(); self.setUp()
        self.assertEqual(index_only, run(self.pool(sites={"A": 10, "B": 10}, network=net)))
        self.assertEqual(index_only, [1.5, 2.5, 3.5])

    def test_kinds_of_pool_cannot_be_mixed(self):
        self.unlimited(sites=["A"])
        with self.assertRaisesRegex(ValueError, "chunk layout"):
            self.pool(sites={})                                      # a data pool on the same name
        self.tearDown(); self.setUp()
        with self.assertRaisesRegex(ValueError, "unlimited"):
            self.pool(sites={}).register_site("A", None)             # unlimited room on a data pool

    def test_an_index_only_pool_can_have_limited_room(self):
        a = self.unlimited(sites=["A"])
        self.assertEqual(a.register_site("B", 3 * SLOT), 3)            # e.g. an emulated disk of that size
        for i in range(5):
            a.mark_ready(a.reserve([f"k{i}".encode()], "B"))
        self.assertEqual(self.held(a, "B"), {b"k2", b"k3", b"k4"})    # LRU, as in a pool with bytes
        self.assertEqual(a._db().execute("SELECT COUNT(*) FROM evictions").fetchone()[0], 2)
        self.assertEqual(os.path.getsize(a.data_path), 0)            # still no bytes, no slots
        self.assertConsistent(a)

    def test_verify_cli_reports_unlimited_sites(self):
        import subprocess
        a = self.unlimited()
        a.mark_ready(a.reserve([b"k"], "A"))
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare", "kv_pool.py")
        out = subprocess.run([sys.executable, script, "verify", self.name], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("site A: holds 1 of unlimited chunks", out.stdout)


DISK = {"read_bandwidth": SLOT, "write_bandwidth": SLOT / 2, "latency": 0.25}   # read 1 s, write 2 s per chunk


class DiskTests(PoolTestCase):
    """Each site's emulated disk: one operation at a time, in booking order (see kv_pool.py)."""

    def disk_pool(self, mode="on_demand", disk=DISK):
        pool = KVPool(self.name, {"slot_bytes": SLOT, "model": "m", "stores_data": False},
                      network_config(mode, SLOT, 0.5, disk=disk))      # network: 1 s per chunk + 0.5 s
        self.handles.append(pool)
        pool.clock = FakeClock()
        for site in "AB":
            pool.register_site(site, 10 * SLOT)
        return pool

    def ops(self, pool, site):
        return pool._db().execute("SELECT key, op, booked_at, starts_at, done_at FROM disk_ops WHERE site = ? "
                                  "ORDER BY rowid", (site,)).fetchall()

    def test_a_stored_chunk_is_usable_once_written_and_writes_queue(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k1", b"k2"], "A"))
        self.assertEqual([usable(a, k, "A")[1] for k in [b"k1", b"k2"]], [2.25, 4.25])   # 2 s each, + 0.25
        self.assertEqual(self.ops(a, "A"), [(b"k1", "write", 0, 0, 2.25), (b"k2", "write", 0, 2, 4.25)])

    def test_reads_queue_behind_writes_on_the_same_disk(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k1", b"k2"], "A"))                    # the disk is busy until 4
        self.assertEqual(a.read(b"k1", "A", after=2.25), 5.25)          # starts at 4, 1 s, + 0.25
        self.assertEqual(a.read(b"k1", "A", after=2.25), 6.25)          # each read is a new read
        self.assertEqual(a.read(b"k2", "B", after=0), 1.25)             # another site's disk is free

    def test_a_received_chunk_is_sent_from_memory_and_written_after_it_arrives(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k"], "A"))                            # on A's disk at 2.25
        self.assertEqual(a.request_transfer(b"k", "B", "r"), 3.75)      # arrives 1.5, written by 3.75
        self.assertEqual([row[5:7] for row in self.transfers(a)], [(0, 1.5)])   # departs at once: A sends from memory
        self.assertEqual(self.ops(a, "B"), [(b"k", "write", 0, 0, 3.75)])
        self.assertEqual(usable(a, b"k", "B")[1], 3.75)
        self.assertEqual(a.read(b"k", "B", after=3.75), 5.0)
        self.assertConsistent(a)

    def test_a_write_waiting_for_the_network_does_not_hold_up_later_operations(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k"], "A"))
        a.request_transfer(b"k", "B", "r")                              # B's disk: 2 s for k, from 0
        a.mark_ready(a.reserve([b"own"], "B"))                          # starts at 2, not after k arrives
        self.assertEqual(self.ops(a, "B")[1], (b"own", "write", 0, 2, 4.25))

    def test_continuous_streams_from_the_handover_not_from_the_disk_write(self):
        a = self.disk_pool(mode="continuous")
        a.mark_ready(a.reserve([b"k1", b"k2"], "A"))
        self.assertEqual([row[5:7] for row in self.transfers(a)], [(0, 1.5), (1, 2.5)])
        # written at B after arrival: k1 from 1.5; k2 has B's disk from 2 (after k1's 2 s) but arrives at 2.5
        self.assertEqual([usable(a, k, "B")[1] for k in [b"k1", b"k2"]], [3.75, 4.75])

    def test_computing_a_chunk_on_its_way_takes_whichever_comes_first(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k"], "A"))
        a.request_transfer(b"k", "B", "r")                              # usable at B at 3.75
        a.clock.t = 0.1
        a.reserve([b"k"], "B")                                          # B computes it: its own write is done at 4.25
        self.assertEqual(usable(a, b"k", "B")[1], 3.75)
        self.assertEqual(a._db().execute("SELECT arrived_at FROM holdings WHERE site = 'B'").fetchone()[0], 0.1)
        self.assertConsistent(a)

    def test_a_site_that_already_has_a_chunk_on_disk_writes_nothing_more(self):
        a = self.disk_pool()
        a.mark_ready(a.reserve([b"k"], "A"))
        a.clock.t = 10
        a.reserve([b"k"], "A")                                          # computed again
        self.assertEqual(len(self.ops(a, "A")), 1)
        self.assertEqual(usable(a, b"k", "A")[1], 2.25)

    def test_an_evicted_chunk_is_gone_from_the_disk(self):
        pool = KVPool(self.name, {"slot_bytes": SLOT, "model": "m", "stores_data": False},
                      network_config("instant", disk=DISK))
        self.handles.append(pool)
        pool.clock = FakeClock()
        pool.register_site("A", 2 * SLOT)                               # a 2-chunk disk
        for k in [b"k1", b"k2", b"k3"]:
            pool.mark_ready(pool.reserve([k], "A"))
        self.assertEqual(self.held(pool, "A"), {b"k2", b"k3"})
        self.assertIsNone(pool.availability(b"k1", "A"))                # a miss: recomputed
        self.assertConsistent(pool)

    def test_without_disks_nothing_is_written_or_read(self):
        a = self.pool(network=network_config("on_demand", SLOT, 0.5))
        self.store(a, [b"k"], "A")
        self.assertEqual(a.read(b"k", "A", after=7), 7)
        self.assertEqual(a.request_transfer(b"k", "B", "r"), 1.5)
        self.assertEqual(self.ops(a, "A") + self.ops(a, "B"), [])

    def test_disk_settings_are_checked_and_must_match(self):
        for bad in [{"read_bandwidth": 0, "write_bandwidth": 1}, {"read_bandwidth": 1, "write_bandwidth": 1, "latency": -1}]:
            with self.assertRaisesRegex(ValueError, "disk"):
                network_config("instant", disk=bad)
        self.disk_pool()
        with self.assertRaisesRegex(ValueError, "network settings"):
            KVPool(self.name, {"slot_bytes": SLOT, "model": "m", "stores_data": False},
                   network_config("on_demand", SLOT, 0.5, disk={**DISK, "read_bandwidth": 2 * SLOT}))


class NetworkTests(PoolTestCase):
    def net(self, mode="on_demand", bandwidth=1000.0, latency=0.5, links=None):
        return network_config(mode, bandwidth, latency, links)

    def test_config_validation(self):
        for bad in [dict(mode="carrier_pigeon"), dict(mode="continuous"), dict(mode="on_demand", bandwidth=0),
                    dict(mode="on_demand", bandwidth=1, latency=-1),
                    dict(mode="on_demand", bandwidth=1, links={"A-B": {}}),
                    dict(mode="on_demand", bandwidth=1, links={"A->B": {"bandwidth": -5}})]:
            with self.assertRaises(ValueError, msg=bad):
                network_config(**bad)
        self.assertEqual(network_config("instant", bandwidth=5)["default"],   # instant: no delay, settings ignored
                         {"mode": "on_demand", "bandwidth": None, "latency": 0.0})
        with self.assertRaisesRegex(ValueError, "physical"):
            network_config("on_demand", 1, links={"A->B": {"type": "physical", "bandwidth": 5}})
        net = network_config("continuous", 100, 0.5, links={"A->B": {"bandwidth": 7}, "B->A": {"type": "physical"},
                                                            "A->C": {"mode": "on_demand", "type": "nvlink"}})
        self.assertEqual(net["links"]["A->B"], {"mode": "continuous", "bandwidth": 7.0, "latency": 0.5})  # inherits
        self.assertEqual(net["links"]["B->A"], {"mode": "continuous", "bandwidth": None, "latency": 0.0,
                                                "type": "physical"})
        self.assertEqual(net["links"]["A->C"], {"mode": "on_demand", "bandwidth": 100.0, "latency": 0.5,
                                                "type": "nvlink"})

    def test_different_network_settings_are_rejected(self):
        self.pool(network=self.net(bandwidth=1000))
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.pool(network=self.net(bandwidth=2000), sites={})
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.pool(network=self.net(mode="continuous"), sites={})

    def test_transfer_timing_and_queueing(self):
        clock = FakeClock(0.0)
        a = self.pool(network=self.net(bandwidth=1000, latency=0.5), clock=clock)   # 1 s per chunk
        self.store(a, [b"k1", b"k2", b"k3", b"k4", b"k5"], "A")
        self.assertEqual([a.request_transfer(k, "B", "r1") for k in [b"k1", b"k2", b"k3"]], [1.5, 2.5, 3.5])
        clock.t = 1.0                                                   # link busy until t=3
        self.assertEqual(a.request_transfer(b"k4", "B", "r2"), 4.5)    # departs at 3, sent at 4, +0.5
        clock.t = 10.0                                                  # link idle again
        self.assertEqual(a.request_transfer(b"k5", "B", "r3"), 11.5)
        self.assertEqual([row[5] for row in self.transfers(a)], [0.0, 1.0, 2.0, 3.0, 10.0])   # departures

    def test_directions_are_independent(self):
        a = self.pool(network=self.net(bandwidth=1000, latency=0))
        self.store(a, [b"a1", b"a2"], "A")
        self.store(a, [b"b1"], "B")
        a.request_transfer(b"a1", "B", "r")
        a.request_transfer(b"a2", "B", "r")                            # A->B busy until t=2
        self.assertEqual(a.request_transfer(b"b1", "A", "r"), 1.0)     # B->A not delayed

    def test_per_link_settings(self):
        a = self.pool(network=self.net(bandwidth=1000, latency=0.5, links={"A->B": {"bandwidth": 100, "latency": 2}}))
        self.store(a, [b"a"], "A")
        self.store(a, [b"b"], "B")
        self.assertEqual(a.request_transfer(b"a", "B", "r"), 12.0)     # 1000 B / 100 B/s + 2
        self.assertEqual(a.request_transfer(b"b", "A", "r"), 1.5)      # default link

    def test_transfer_is_not_repeated(self):
        clock = FakeClock()
        a = self.pool(network=self.net(), clock=clock)
        self.store(a, [b"k"], "A")
        first = a.request_transfer(b"k", "B", "r1")
        clock.t = 0.2
        self.assertEqual(a.request_transfer(b"k", "B", "r2"), first)
        self.assertEqual(len(self.transfers(a)), 1)

    def test_transfer_of_missing_chunk(self):
        a = self.pool(network=self.net())
        self.assertIsNone(a.request_transfer(b"missing", "B", "r"))
        self.assertEqual(self.transfers(a), [])

    def test_transfer_to_a_site_that_holds_it_is_a_no_op(self):
        a = self.pool(network=self.net())
        self.store(a, [b"k"], "A")
        self.assertEqual(a.request_transfer(b"k", "A", "r"), 0.0)
        self.assertEqual(self.transfers(a), [])

    def ready_at_column(self, pool):
        return [r[0] for r in pool._db().execute("SELECT ready_at FROM transfers ORDER BY rowid")]

    def test_pull_of_a_chunk_still_being_written_overlaps_the_write(self):
        clock = FakeClock(0.0)
        a = self.pool(network=self.net(bandwidth=1000, latency=0.5), clock=clock)   # 1.5 s per chunk
        a.reserve([b"fast", b"slow"], "A")
        self.assertEqual(a.request_transfer(b"fast", "B", "r"), 1.5)   # sent while still being written
        self.assertEqual(a.request_transfer(b"slow", "B", "r"), 2.5)
        self.assertIsNone(usable(a, b"fast", "B"))                     # not written yet: not usable
        clock.t = 1.0
        a.mark_ready([b"fast"])                                        # written before it arrives: hidden
        clock.t = 4.0
        a.mark_ready([b"slow"])                                        # written after it arrives: not hidden
        self.assertEqual(usable(a, b"fast", "B"), ("A", 1.5))
        self.assertEqual(usable(a, b"slow", "B"), ("A", 4.0))
        self.assertEqual(self.ready_at_column(a), [1.0, 4.0])          # recorded, to see what was not hidden

    def test_continuous_streams_from_the_handover_not_from_the_write(self):
        clock = FakeClock(10.0)
        a = self.pool(network=self.net(mode="continuous", bandwidth=1000, latency=0), clock=clock)
        slots = a.reserve([b"k1", b"k2"], "A")                         # handed over at t=10: streams start
        rows = self.transfers(a)
        self.assertEqual([(r[4], r[5], r[6]) for r in rows], [(10.0, 10.0, 11.0), (10.0, 11.0, 12.0)])
        clock.t = 10.5
        a.mark_ready(slots)                                            # write took 0.5 s: fully hidden
        self.assertEqual([usable(a, k, "B") for k in [b"k1", b"k2"]], [("A", 11.0), ("A", 12.0)])
        self.assertEqual(self.ready_at_column(a), [10.5, 10.5])

    def test_transfer_of_a_written_chunk_records_when_it_was_written(self):
        clock = FakeClock(3.0)
        a = self.pool(network=self.net(), clock=clock)
        self.store(a, [b"k"], "A")
        clock.t = 7.0
        a.request_transfer(b"k", "B", "r")
        self.assertEqual(self.ready_at_column(a), [3.0])

    def test_released_store_removes_the_chunk_and_its_transfers_targets(self):
        a = self.pool(network=self.net(mode="continuous"))
        a.reserve([b"k"], "A")
        a.release([b"k"])
        self.assertIsNone(a.availability(b"k", "B"))

    def test_availability_by_mode(self):
        for mode in ["instant", "continuous", "on_demand"]:
            with self.subTest(mode=mode):
                self.setUp()
                clock = FakeClock(2.0)
                a = self.pool(sites={"A": 5}, network=network_config(mode, 1000, 0.5), clock=clock)
                self.store(a, [b"k"], "A")
                self.assertEqual(usable(a, b"k", "A"), ("A", 2.0))   # the owner has it from its store
                a.register_site("B", 5 * SLOT)                        # B: joined later, nothing sent
                self.assertEqual(usable(a, b"k", "B"), ("A", None))
                clock.t = 3.0
                expected = {"instant": 3.0, "continuous": 4.5, "on_demand": 4.5}[mode]
                self.assertEqual(a.request_transfer(b"k", "B", "r"), expected)   # instant: still a copy, no delay
                self.assertEqual(usable(a, b"k", "B"), ("A", expected))
                self.assertIn(b"k", self.held(a, "B"))
                self.tearDown()

    def test_continuous_streams_to_every_other_registered_site(self):
        a = self.pool(sites={"A": 5, "B": 5, "C": 5}, network=self.net(mode="continuous", bandwidth=1000, latency=0))
        self.store(a, [b"k1", b"k2"], "A")
        rows = [(k, src, dst, trig, vis) for k, src, dst, trig, _, _, vis in self.transfers(a)]
        self.assertEqual(sorted(rows), sorted([(b"k1", "A", "B", "stream", 1.0), (b"k2", "A", "B", "stream", 2.0),
                                               (b"k1", "A", "C", "stream", 1.0), (b"k2", "A", "C", "stream", 2.0)]))
        a.register_site("D", 5 * SLOT)                            # joins later: earlier chunks are not sent
        self.assertEqual(usable(a, b"k1", "D"), ("A", None))

    def test_site_that_computed_a_chunk_itself_has_it(self):
        clock = FakeClock()
        a = self.pool(network=self.net(mode="continuous", bandwidth=10, latency=0), clock=clock)   # 100 s/chunk
        self.store(a, [b"k"], "A")                                  # streamed to B, arrives at t=100
        clock.t = 5
        self.assertEqual(a.reserve([b"k"], "B"), {})               # B computed it too: nothing to store...
        self.assertEqual(usable(a, b"k", "B"), ("A", 5.0))         # ...but B has it from now on

    def test_computing_a_chunk_another_site_is_still_writing(self):
        clock = FakeClock()
        a = self.pool(network=self.net(mode="continuous", bandwidth=10, latency=0), clock=clock)
        slots = a.reserve([b"k"], "A")                             # A starts writing (stream: arrives at B at 100)
        clock.t = 1
        a.reserve([b"k"], "B")                                     # B computed it meanwhile
        self.assertIsNone(usable(a, b"k", "B"))                    # not usable until written
        clock.t = 2
        a.mark_ready(slots)                                        # the stream must not delay B's own copy
        self.assertEqual(usable(a, b"k", "B"), ("A", 2.0))         # max(B's own copy at 1, written at 2)

    def test_owner_that_evicted_a_chunk_gets_it_back_from_a_holder(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 1, "B": 2}, network=self.net(bandwidth=1000, latency=0), clock=clock)
        self.store(a, [b"k"], "A")
        a.request_transfer(b"k", "B", "r")                         # B has it at t=1
        clock.t = 2
        self.store(a, [b"other"], "A")                             # A evicts k
        self.assertEqual(usable(a, b"k", "A"), ("A", None))        # still in the pool, but not at A
        clock.t = 3
        self.assertEqual(a.request_transfer(b"k", "A", "r2"), 4.0)
        self.assertEqual(self.transfers(a)[-1][1:3], ("B", "A"))   # sent back by B
        self.assertConsistent(a)

    def test_a_relaying_site_sends_only_after_it_has_the_chunk(self):
        clock = FakeClock()
        a = self.pool(sites={"A": 1, "B": 2, "C": 2}, network=self.net(bandwidth=1000, latency=0.5), clock=clock)
        self.store(a, [b"k"], "A")
        a.request_transfer(b"k", "B", "r")                         # arrives at B at 1.5
        self.store(a, [b"other"], "A")                             # A drops k: only B (in flight) has it
        clock.t = 0.2
        self.assertEqual(a.request_transfer(b"k", "C", "r"), 3.0)  # B->C departs at 1.5, +1 s, +0.5
        self.assertEqual(self.transfers(a)[-1][1:3], ("B", "C"))

    def test_waits_are_recorded(self):
        a = self.pool()
        a.record_wait("B", "req-1", 1.0, 3.5, 4)
        row = a._db().execute("SELECT site, req_id, first_wait_at, wait_until, chunks FROM waits").fetchone()
        self.assertEqual(row, ("B", "req-1", 1.0, 3.5, 4))


class StressTests(PoolTestCase):
    def check_contents(self, pool):
        """Every written chunk still has its own bytes (a slot handed out twice would show here)."""
        rows = pool._db().execute("SELECT key, slot FROM chunks WHERE ready = 1").fetchall()
        bad = [key for key, slot in rows if not (pool.slot(slot) == fill_of(key)).all()]
        self.assertEqual(bad, [])
        slots = [slot for _, slot in pool._db().execute("SELECT key, slot FROM chunks").fetchall()]
        self.assertEqual(len(slots), len(set(slots)))

    def test_random_operations_keep_the_bookkeeping_consistent(self):
        for mode in ["instant", "continuous", "on_demand"]:
            for seed in range(3):
                with self.subTest(mode=mode, seed=seed):
                    self.setUp()
                    self.random_run(mode, seed)
                    self.tearDown()

    def random_run(self, mode, seed, steps=600):
        rng = random.Random(seed)
        clock = FakeClock()
        capacities = {"A": rng.randint(1, 6), "B": rng.randint(1, 6), "C": rng.randint(1, 6)}
        pool = self.pool(sites=capacities, network=network_config(mode, SLOT * 4, 0.1), clock=clock)
        sites, keys = list(capacities), [f"k{i}".encode() for i in range(25)]
        unwritten, pins = set(), []          # reserved but not written; (key, site) currently pinned
        for _ in range(steps):
            clock.t += rng.random()
            site, key, op = rng.choice(sites), rng.choice(keys), rng.random()
            if op < 0.35:
                for k, slot in pool.reserve([key, rng.choice(keys)], site).items():
                    if rng.random() < 0.8:
                        pool.slot(slot)[:] = fill_of(k)
                        pool.mark_ready([k])
                    else:
                        unwritten.add(k)
            elif op < 0.45 and unwritten:
                k = unwritten.pop()
                if rng.random() < 0.7:
                    slot = pool._db().execute("SELECT slot FROM chunks WHERE key = ?", (k,)).fetchone()[0]
                    pool.slot(slot)[:] = fill_of(k)
                    pool.mark_ready([k])
                else:
                    pool.release([k])
            elif op < 0.7:
                pool.request_transfer(key, site, "r")
            elif op < 0.85:
                pins += [(k, site) for k in pool.pin([key], site)]
            elif pins:
                k, s = pins.pop(rng.randrange(len(pins)))
                pool.unpin([k], s)
            problems = pool.check()
            self.assertEqual(problems, [], f"after {op=:.2f} at {site}")
            for s, stat in pool.stats()["sites"].items():
                self.assertLessEqual(stat["held_chunks"], capacities[s])
            for k, s in pins:                                   # what a site reads is never taken away
                self.assertIn(k, self.held(pool, s))
        self.check_contents(pool)
        self.assertGreater(pool._db().execute("SELECT COUNT(*) FROM evictions").fetchone()[0], 0)

    def test_several_processes_storing_and_pulling_each_others_chunks(self):
        sites = ["S0", "S1", "S2"]
        pool = KVPool(self.name, {"slot_bytes": 256}, network_config("on_demand", 1e9, 0.0))
        self.handles.append(pool)
        for site, chunks in zip(sites, [8, 15, 30]):
            pool.register_site(site, chunks * 256)
        with multiprocessing.Pool(3) as workers:
            results = workers.starmap(_stress_worker, [(self.name, i, sites, 300, i) for i in range(3)])
        self.assertEqual([p for _, problems in results for p in problems], [])
        self.assertGreater(sum(reads for reads, _ in results), 50)          # sites really read each other's chunks
        self.assertEqual(pool.check(), [])
        for site, stat in pool.stats()["sites"].items():
            self.assertLessEqual(stat["held_chunks"], stat["capacity_chunks"])
        self.check_contents(pool)


class LinkTests(PoolTestCase):
    """Per-link modes, links without emulated delay, virtual sites, requests' chunks."""

    def test_each_link_has_its_own_mode_and_timing(self):
        clock = FakeClock()
        net = network_config("on_demand", SLOT, 0.5, links={"A->B": {"mode": "continuous", "bandwidth": SLOT / 2},
                                                             "A->C": {"type": "physical"}})
        pool = self.pool(sites={"A": 5, "B": 5, "C": 5, "D": 5}, network=net, clock=clock)
        self.store(pool, [b"k"], "A")                                     # streamed only over the continuous link
        self.assertEqual(self.transfers(pool), [(b"k", "A", "B", "stream", 0.0, 0.0, 2.5)])   # 2 s + 0.5 s
        clock.t = 1.0
        self.assertEqual(pool.request_transfer(b"k", "B", "req", on_demand_only=True), 2.5)   # on its way already
        self.assertEqual(pool.request_transfer(b"k", "C", "req", on_demand_only=True), 1.0)  # physical: at once
        self.assertEqual(pool.request_transfer(b"k", "D", "req", on_demand_only=True), 2.5)  # default: 1 s + 0.5 s
        self.assertEqual(pool.link("A", "D"), {"mode": "on_demand", "bandwidth": SLOT, "latency": 0.5})

    def test_a_lookup_over_a_continuous_link_never_requests_a_send(self):
        net = network_config("continuous", SLOT, 0.0)
        pool = self.pool(sites={"A": 5}, network=net)
        self.store(pool, [b"k"], "A")
        pool.register_site("B", 5 * SLOT)                                 # joined later: never streamed
        self.assertIsNone(pool.request_transfer(b"k", "B", "req", on_demand_only=True))
        self.assertEqual(self.held(pool, "B"), set())
        self.assertEqual(pool.request_transfer(b"k", "B", "push"), 1.0)   # (an explicit push still works)

    def test_virtual_sites_receive_like_any_site_but_take_no_room(self):
        clock = FakeClock()
        net = network_config("on_demand", SLOT, 0.5, virtual=["V"])
        pool = self.pool(sites={"A": 2}, network=net, clock=clock)
        keys = [b"k1", b"k2", b"k3"]
        self.store(pool, keys[:2], "A")
        self.store(pool, keys[2:], "A")                                   # evicts k1 at A (room for 2)
        last, sent, already, missing = pool.send_chunks(keys, "V", "session-7", prefer="A")
        self.assertEqual((last, sent, already, missing), (2.5, 2, 0, 1))  # k1 is gone; k2, k3: one link, queued
        self.assertEqual(pool.send_chunks(keys[1:], "V", "again"), (2.5, 0, 2, 0))   # nothing sent twice
        self.assertEqual(pool.stats()["sites"].keys(), {"A"})             # V is no registered site
        self.assertEqual(pool.check(), [])
        rows = pool._db().execute("SELECT key, site, arrived_at FROM virtual_holdings ORDER BY arrived_at").fetchall()
        self.assertEqual(rows, [(b"k2", "V", 1.5), (b"k3", "V", 2.5)])
        self.assertEqual(pool._db().execute("SELECT COUNT(*) FROM disk_ops").fetchone()[0], 0)
        with self.assertRaisesRegex(ValueError, "virtual"):
            pool.register_site("V", SLOT)

    def test_continuous_links_stream_to_virtual_sites_and_nothing_comes_back(self):
        clock = FakeClock()
        net = network_config("continuous", SLOT, 0.0, virtual=["V"], disk={"read_bandwidth": SLOT,
                                                                            "write_bandwidth": SLOT, "latency": 0})
        pool = self.pool(sites={"A": 1, "B": 5}, network=net, clock=clock, layout={"slot_bytes": SLOT,
                                                                                   "stores_data": False})
        pool.mark_ready(pool.reserve([b"k1"], "A"))                       # streamed to B and V (index-only: no bytes)
        self.assertEqual({(d, v) for _, _, d, _, _, _, v in self.transfers(pool)}, {("B", 1.0), ("V", 1.0)})
        clock.t = 5.0
        pool.mark_ready(pool.reserve([b"k2"], "A"))                       # A evicts k1; V keeps it
        self.assertEqual(pool.send_chunks([b"k1", b"k2"], "V", "leave", prefer="A"), (6.0, 0, 2, 0))
        pool._db().execute("DELETE FROM holdings WHERE site = 'B'")      # only V has k1 now (as if B evicted it)
        self.assertIsNone(pool.request_transfer(b"k1", "A", "req"))     # a virtual site never sends
        self.assertEqual(pool._db().execute("SELECT COUNT(*) FROM disk_ops WHERE site = 'V'").fetchone()[0], 0)

    def test_send_prefers_the_given_source(self):
        clock = FakeClock()
        net = network_config("on_demand", SLOT, 0.0, links={"B->V": {"bandwidth": SLOT * 10}}, virtual=["V"])
        pool = self.pool(sites={"A": 5, "B": 5}, network=net, clock=clock)
        self.store(pool, [b"k"], "A")
        pool.request_transfer(b"k", "B", "req")                           # B has it at 1.0
        clock.t = 2.0
        self.assertEqual(pool.send_chunks([b"k"], "V", "leave", prefer="B")[0], 2.1)   # from B, its fast link
        self.assertEqual(self.transfers(pool)[-1][1], "B")

    def test_requests_record_their_keys_in_order(self):
        pool = self.pool(sites={"A": 5}, network=network_config("on_demand", SLOT, 0.0, virtual=["V"]))
        pool.record_request("A", "cmpl-s1-t0-main-c0-abc-0-1234", [b"\x01", b"\x02"])
        pool.clock.t = 1.0
        pool.record_request("A", "cmpl-s1-t0-main-c0-abc-0-9999", [b"\x01", b"\x02", b"\x03"])  # same id, later
        self.assertEqual(pool.request_keys("s1-t0-main-c0-abc"), ("A", [b"\x01", b"\x02", b"\x03"]))
        self.assertIsNone(pool.request_keys("nope"))


def fake_spec(engine_id="engine"):
    ns = types.SimpleNamespace
    return ns(config=ns(engine_id=engine_id, canonical_layout=False, kv_cache_layout="LBHNC",
                        model=ns(name="test-model", dtype="bfloat16"),
                        cache=ns(tokens_per_hash=16, blocks_per_chunk=1), parallel=ns(world_size=1)))


class TierTests(PoolTestCase):
    def setUp(self):
        super().setUp()
        from shared_pool_tier import SharedPoolTier
        from vllm.v1.kv_offload.base import LookupResult, ReqContext
        from vllm.v1.kv_offload.tiering.base import TransferJob
        self.Tier, self.R, self.ReqContext, self.Job = SharedPoolTier, LookupResult, ReqContext, TransferJob
        self.clock = FakeClock(100.0)
        self.tiers = []

    def tearDown(self):
        for tier in self.tiers:
            tier.shutdown()
        super().tearDown()

    def tier(self, site, mode="on_demand", bandwidth=SLOT, latency=0.5, chunks=8, pool_chunks=20, pool_bytes=None,
             **kwargs):   # kwargs: e.g. disk=DISK
        """A tier for `site` whose CPU tier holds `chunks` random chunks and whose room in the pool is
        `pool_chunks` (1 s per chunk on the link), or pool_bytes ("unlimited": an index-only pool)."""
        primary = np.random.default_rng(len(self.tiers)).integers(-128, 127, (chunks, SLOT), dtype=np.int8)
        tier = self.Tier(fake_spec(site), memoryview(primary), "SharedPoolTier",
                         pool_bytes=pool_bytes or pool_chunks * SLOT,
                         pool_name=self.name, site=site, transfer_mode=mode, link_bandwidth=bandwidth,
                         link_latency=latency, **kwargs)
        tier.pool.clock = self.clock
        tier.cpu = primary
        self.tiers.append(tier)
        return tier

    def store(self, tier, keys, chunk_ids):
        tier.submit_store(self.Job(job_id=1, keys=keys, chunk_ids=np.array(chunk_ids), is_promotion=False,
                                   req_context=self.ReqContext(req_id="store")))
        tier.drain_jobs()
        return tier.get_finished_jobs()

    def load(self, tier, keys, chunk_ids):
        tier.submit_load(self.Job(job_id=2, keys=keys, chunk_ids=np.array(chunk_ids), is_promotion=True,
                                  req_context=self.ReqContext(req_id="load")))
        tier.drain_jobs()
        return tier.get_finished_jobs()

    def lookup(self, tier, key, req="req"):
        return tier.lookup(key, self.ReqContext(req_id=req))

    def test_link_modes_per_direction_through_the_tier(self):
        network = {"mode": "on_demand", "bandwidth": SLOT, "latency": 0.0,
                   "links": {"A->B": {"type": "physical"}, "A->C": {"mode": "continuous"}}}
        a, b, c = (self.tier(s, network=network) for s in "ABC")
        self.store(a, [b"k"], [0])
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)        # physical: no emulated delay
        self.clock.t += 0.5
        self.assertEqual(self.lookup(c, b"k"), self.R.RETRY)      # streamed: arrives at +1 s
        self.clock.t += 0.6
        self.assertEqual(self.lookup(c, b"k"), self.R.HIT)

    def test_finished_requests_record_their_context_only_with_virtual_sites(self):
        plain = self.tier("A")
        ctx = self.ReqContext(req_id="cmpl-x-0-ab")
        ctx.set_offload_key_position(b"k2", 32)
        ctx.set_offload_key_position(b"k1", 16)
        plain.on_request_finished(ctx)
        self.assertEqual(plain.pool._db().execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
        self.tearDown()
        self.setUp()
        tier = self.tier("A", network={"mode": "on_demand", "bandwidth": SLOT, "virtual": ["V"]})
        tier.on_request_finished(ctx)
        self.assertEqual(tier.pool.request_keys("cmpl-x"), ("A", [b"k1", b"k2"]))   # in token order

    def test_pool_bytes_is_required(self):
        with self.assertRaisesRegex(ValueError, "pool_bytes"):
            self.Tier(fake_spec("A"), memoryview(np.zeros((1, SLOT), np.int8)), "SharedPoolTier",
                      pool_name=self.name, site="A")

    def test_each_tier_gets_its_own_room(self):
        a, b = self.tier("A", pool_chunks=3), self.tier("B", pool_chunks=5)
        self.assertEqual({s: v["capacity_chunks"] for s, v in a.pool.stats()["sites"].items()}, {"A": 3, "B": 5})

    def test_instant_mode_shares_at_once_as_a_copy(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [3])
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        self.load(b, [b"k"], [5])
        self.assertTrue((b.cpu[5] == a.cpu[3]).all())
        self.assertEqual(b.pool.stats()["sites"]["B"]["held_chunks"], 1)   # the copy takes room at B

    def test_owner_hits_at_once_in_every_mode(self):
        for mode in ["instant", "continuous", "on_demand"]:
            with self.subTest(mode=mode):
                self.setUp()
                a = self.tier("A", mode=mode)
                self.store(a, [b"k"], [0])
                self.assertEqual(self.lookup(a, b"k"), self.R.HIT)
                self.tearDown()

    def test_unknown_chunk_is_a_miss(self):
        self.assertEqual(self.lookup(self.tier("A"), b"nope"), self.R.MISS)

    def test_continuous_retry_until_arrival_then_exact_bytes(self):
        a = self.tier("A", mode="continuous", verify_checksums=True)
        b = self.tier("B", mode="continuous", verify_checksums=True)
        self.store(a, [b"k1", b"k2"], [1, 2])                      # streamed: arrive at 101.5, 102.5
        self.clock.t = 101.0
        self.assertEqual([self.lookup(b, k) for k in [b"k1", b"k2"]], [self.R.RETRY, self.R.RETRY])
        self.clock.t = 101.6
        self.assertEqual([self.lookup(b, k) for k in [b"k1", b"k2"]], [self.R.HIT, self.R.RETRY])
        self.clock.t = 102.5
        self.assertEqual(self.lookup(b, b"k2"), self.R.HIT)
        result = self.load(b, [b"k1", b"k2"], [6, 7])
        self.assertTrue(result[0].success)
        self.assertTrue((b.cpu[6] == a.cpu[1]).all() and (b.cpu[7] == a.cpu[2]).all())

    def test_continuous_does_not_send_to_sites_that_joined_later(self):
        a = self.tier("A", mode="continuous")
        self.store(a, [b"k"], [0])
        late = self.tier("C", mode="continuous")
        self.assertEqual(self.lookup(late, b"k"), self.R.MISS)
        self.assertEqual(self.transfers(a.pool), [])

    def test_continuous_chunk_evicted_at_the_receiver_is_a_miss_there(self):
        a = self.tier("A", mode="continuous", chunks=10, pool_chunks=20)
        b = self.tier("B", mode="continuous", pool_chunks=2)
        self.store(a, [f"k{i}".encode() for i in range(3)], [0, 1, 2])  # B's room holds the last 2
        self.clock.t = 200.0
        self.assertEqual([self.lookup(b, f"k{i}".encode()) for i in range(3)], [self.R.MISS, self.R.HIT, self.R.HIT])
        self.assertEqual(self.lookup(a, b"k0"), self.R.HIT)              # A still has it

    def test_on_demand_sends_nothing_until_a_lookup(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k"], [0])
        self.assertEqual(self.transfers(a.pool), [])
        self.assertEqual(self.lookup(b, b"k", req="r1"), self.R.RETRY)
        (key, src, dst, trigger, requested, departs, visible), = self.transfers(a.pool)
        self.assertEqual((key, src, dst, trigger, visible), (b"k", "A", "B", "r1", 101.5))

    def test_on_demand_pulls_a_whole_prefix_back_to_back(self):
        a, b = self.tier("A"), self.tier("B")
        keys = [b"p0", b"p1", b"p2"]
        self.store(a, keys, [0, 1, 2])
        self.assertEqual([self.lookup(b, k) for k in keys], [self.R.RETRY] * 3)   # one pass, as vLLM does
        self.assertEqual([row[6] for row in self.transfers(a.pool)], [101.5, 102.5, 103.5])

    def test_retries_do_not_resend_and_a_second_request_reuses_the_transfer(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k"], [0])
        for t in [100.0, 100.5, 101.0]:
            self.clock.t = t
            self.assertEqual(self.lookup(b, b"k", req="r1"), self.R.RETRY)
        self.assertEqual(self.lookup(b, b"k", req="r2"), self.R.RETRY)
        self.assertEqual(len(self.transfers(a.pool)), 1)
        self.clock.t = 101.5
        self.assertEqual(self.lookup(b, b"k", req="r2"), self.R.HIT)

    def test_wait_is_recorded_when_the_request_finishes(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k1", b"k2"], [0, 1])
        self.clock.t = 100.2
        self.lookup(b, b"k1", req="waiter")
        self.lookup(b, b"k2", req="waiter")
        self.clock.t = 103.0
        self.lookup(b, b"k1", req="waiter")
        self.lookup(b, b"k2", req="waiter")
        b.on_request_finished(self.ReqContext(req_id="waiter"))
        self.store(b, [b"own"], [2])
        self.lookup(b, b"own", req="no-wait")
        b.on_request_finished(self.ReqContext(req_id="no-wait"))
        rows = a.pool._db().execute("SELECT site, req_id, first_wait_at, wait_until, chunks FROM waits").fetchall()
        self.assertEqual(rows, [("B", "waiter", 100.2, 102.7, 2)])   # 2 chunks from t=100.2: 101.2+1, +0.5

    def test_chunk_evicted_by_the_sender_while_on_its_way_still_arrives(self):
        a = self.tier("A", chunks=30, pool_chunks=5)
        b = self.tier("B")
        self.store(a, [b"k"], [0])
        self.assertEqual(self.lookup(b, b"k"), self.R.RETRY)        # B's copy is on its way
        self.store(a, [f"filler{i}".encode() for i in range(10)], list(range(1, 11)))   # A evicts k
        self.clock.t = 200.0
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        self.assertTrue(self.load(b, [b"k"], [3])[0].success)
        self.assertTrue((b.cpu[3] == a.cpu[0]).all())
        self.assertEqual(a.pool.check(), [])

    def test_every_load_is_timed(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k1", b"k2"], [0, 1])                       # store jobs are not loads: not recorded
        self.assertEqual([self.lookup(b, k) for k in [b"k1", b"k2"]], [self.R.RETRY] * 2)
        self.clock.t = 103.0                                         # both arrived (101.5, 102.5)
        self.assertEqual([self.lookup(b, k) for k in [b"k1", b"k2"]], [self.R.HIT] * 2)
        self.load(b, [b"k1", b"k2"], [4, 5])                         # (self.load collects the finished job)
        rows = a.pool._db().execute("SELECT site, req_id, job_id, chunks, loaded, submitted_at, copy_started_at, "
                                    "copied_at, reported_at FROM loads").fetchall()
        self.assertEqual(rows, [("B", "load", 2, 2, 2, 103.0, 103.0, 103.0, 103.0)])

    def test_load_timing_steps_follow_each_other(self):
        a = self.tier("A", mode="instant")
        self.store(a, [b"k"], [0])
        ticks = iter(range(200, 300))                               # every clock reading is one second later
        a.pool.clock = lambda: float(next(ticks))
        a.submit_load(self.Job(job_id=7, keys=[b"k"], chunk_ids=np.array([3]), is_promotion=True,
                               req_context=self.ReqContext(req_id="r")))
        a.drain_jobs()
        self.assertTrue(a.get_finished_jobs()[0].success)
        row = a.pool._db().execute("SELECT submitted_at, copy_started_at, copied_at, reported_at FROM loads").fetchone()
        self.assertTrue(row[0] < row[1] < row[2] < row[3], row)   # submitted, copy started/ended, reported

    def test_a_load_with_nothing_to_copy_is_recorded(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [0])
        self.assertFalse(self.load(b, [b"k"], [1])[0].success)       # B never received it: nothing pinned
        row = a.pool._db().execute("SELECT site, chunks, loaded, copy_started_at, copied_at, reported_at "
                                   "FROM loads").fetchone()
        self.assertEqual(row, ("B", 1, 0, None, None, 100.0))

    def test_no_room_to_receive_is_a_miss(self):
        a, b = self.tier("A"), self.tier("B", pool_chunks=1)
        b.pool.reserve([b"b_unwritten"], "B")                       # B's only room is being written
        self.store(a, [b"k"], [0])
        self.assertEqual(self.lookup(b, b"k"), self.R.MISS)         # vLLM recomputes instead
        self.assertEqual(self.transfers(a.pool), [])

    def test_busy_site_does_not_evict_the_quiet_sites_chunks(self):
        a = self.tier("A", chunks=30, pool_chunks=4)
        b = self.tier("B", pool_chunks=4)
        self.store(b, [b"b0", b"b1"], [0, 1])
        for i in range(25):
            self.store(a, [f"a{i}".encode()], [i])
        self.assertEqual([self.lookup(b, k) for k in [b"b0", b"b1"]], [self.R.HIT, self.R.HIT])
        self.assertTrue(self.load(b, [b"b0", b"b1"], [5, 6])[0].success)
        self.assertTrue((b.cpu[5] == b.cpu[0]).all() and (b.cpu[6] == b.cpu[1]).all())

    def test_chunk_computed_by_both_sites_needs_no_transfer(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k"], [0])
        self.store(b, [b"k"], [0])            # B offloads the same chunk: already in the pool
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        self.assertEqual(self.transfers(a.pool), [])

    def test_partial_and_failed_loads(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [0])
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        result, = self.load(b, [b"k", b"missing"], [1, 2])
        self.assertEqual((result.success, result.successful_keys), (False, [b"k"]))
        result, = self.load(b, [b"missing"], [1])
        self.assertFalse(result.success)

    def test_load_of_a_chunk_this_site_does_not_hold_fails(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [0])
        result, = self.load(b, [b"k"], [1])    # no lookup at B first: B never received it
        self.assertFalse(result.success)

    def test_checksum_mismatch_is_not_loaded(self):
        a = self.tier("A", mode="instant", verify_checksums=True)
        b = self.tier("B", mode="instant", verify_checksums=True)
        self.store(a, [b"good", b"bad"], [0, 1])
        slot = a.pool.pin([b"bad"], "A")[b"bad"]
        a.pool.unpin([b"bad"], "A")
        a.pool.slot(slot)[0] ^= 0xFF
        self.assertEqual([self.lookup(b, k) for k in [b"good", b"bad"]], [self.R.HIT] * 2)
        with self.assertLogs("vllm.shared_pool_tier", level="ERROR"):
            result, = self.load(b, [b"good", b"bad"], [4, 5])
        self.assertEqual(result.successful_keys, [b"good"])
        self.assertTrue((b.cpu[4] == a.cpu[0]).all())

    def test_a_store_in_progress_is_waited_for_in_every_mode(self):
        for mode in ["instant", "continuous", "on_demand"]:
            with self.subTest(mode=mode):
                self.setUp()
                a, b = self.tier("A", mode=mode), self.tier("B", mode=mode)
                slots = a.pool.reserve([b"k"], "A")                     # A started storing: not written yet
                self.assertEqual(self.lookup(b, b"k"), self.R.RETRY)    # B waits instead of recomputing
                self.assertEqual(self.lookup(a, b"k"), self.R.RETRY)    # so does A itself
                self.clock.t = 100.2
                a.pool.mark_ready(slots)
                self.clock.t = 102.0                                    # past any network arrival (101.5)
                self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
                self.tearDown()

    def test_on_demand_pull_starts_while_the_chunk_is_still_being_written(self):
        a, b = self.tier("A"), self.tier("B")
        slots = a.pool.reserve([b"k"], "A")
        self.assertEqual(self.lookup(b, b"k", req="r1"), self.R.RETRY)
        (_, _, _, trigger, requested, departs, visible), = self.transfers(a.pool)
        self.assertEqual((trigger, requested, visible), ("r1", 100.0, 101.5))   # network clock started at the lookup
        self.clock.t = 101.0
        a.pool.mark_ready(slots)                                        # write done before the arrival: hidden
        self.assertEqual(self.lookup(b, b"k", req="r1"), self.R.RETRY)
        self.clock.t = 101.5
        self.assertEqual(self.lookup(b, b"k", req="r1"), self.R.HIT)

    def test_write_slower_than_the_network_delays_use_until_written(self):
        a, b = self.tier("A", mode="continuous"), self.tier("B", mode="continuous")
        slots = a.pool.reserve([b"k"], "A")                             # stream arrives at 101.5
        self.clock.t = 101.6
        self.assertEqual(self.lookup(b, b"k", req="w"), self.R.RETRY)   # arrived, but not written yet
        self.clock.t = 103.0
        a.pool.mark_ready(slots)
        self.assertEqual(self.lookup(b, b"k", req="w"), self.R.HIT)
        b.on_request_finished(self.ReqContext(req_id="w"))
        (first, until, chunks), = a.pool._db().execute("SELECT first_wait_at, wait_until, chunks FROM waits").fetchall()
        self.assertEqual((first, until, chunks), (101.6, 103.0, 1))     # the wait includes the write

    def test_a_store_that_never_completes_times_out(self):
        a, b = self.tier("A", store_timeout=5), self.tier("B", store_timeout=5)
        a.pool.reserve([b"k"], "A")
        self.assertEqual(self.lookup(b, b"k"), self.R.RETRY)
        self.clock.t = 106.0
        self.assertEqual(self.lookup(b, b"k"), self.R.MISS)

    def test_a_store_that_fails_becomes_a_miss(self):
        a, b = self.tier("A"), self.tier("B")
        a.pool.reserve([b"k"], "A")
        self.assertEqual(self.lookup(b, b"k"), self.R.RETRY)
        a.pool.release([b"k"])
        self.clock.t = 110.0
        self.assertEqual(self.lookup(b, b"k"), self.R.MISS)

    def test_wait_covers_a_mix_of_written_and_unwritten_chunks(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k1"], [0])                                     # written; pull arrives at 101.5
        slots = a.pool.reserve([b"k2"], "A")                            # being written; pull arrives at 102.5
        self.assertEqual([self.lookup(b, k, req="m") for k in [b"k1", b"k2"]], [self.R.RETRY] * 2)
        self.clock.t = 104.0
        a.pool.mark_ready(slots)
        self.assertEqual([self.lookup(b, k, req="m") for k in [b"k1", b"k2"]], [self.R.HIT] * 2)
        b.on_request_finished(self.ReqContext(req_id="m"))
        until, chunks = a.pool._db().execute("SELECT wait_until, chunks FROM waits").fetchone()
        self.assertEqual((until, chunks), (104.0, 2))                   # k2 was written at 104, after arriving

    # ---- unlimited, index-only pool ----

    def test_unlimited_pool_loads_zeros_with_the_same_timing(self):
        a = self.tier("A", pool_bytes="unlimited")
        b = self.tier("B", pool_bytes="unlimited")
        self.store(a, [b"k1", b"k2"], [1, 2])                      # nothing copied: index only
        self.assertEqual([self.lookup(b, k, req="m") for k in [b"k1", b"k2"]], [self.R.RETRY] * 2)
        self.assertEqual([r[6] for r in self.transfers(a.pool)], [101.5, 102.5])   # as with a real pool
        self.clock.t = 102.5
        self.assertEqual([self.lookup(b, k, req="m") for k in [b"k1", b"k2"]], [self.R.HIT] * 2)
        self.assertTrue((b.cpu[3:5] != 0).any())                     # (random before the load)
        self.assertTrue(self.load(b, [b"k1", b"k2"], [3, 4])[0].success)
        self.assertTrue((b.cpu[3:5] == 0).all())                     # the loaded chunks are zeros
        self.assertEqual(os.path.getsize(a.pool.data_path), 0)
        self.assertEqual(a.pool.check(), [])

    def test_unlimited_pool_never_evicts(self):
        a = self.tier("A", mode="continuous", chunks=40, pool_bytes="unlimited")
        b = self.tier("B", mode="continuous", pool_bytes="unlimited")
        for start in range(0, 40, 10):                               # every chunk is also replicated to B
            self.store(a, [f"k{i}".encode() for i in range(start, start + 10)], list(range(start, start + 10)))
        self.assertEqual({s: v["held_chunks"] for s, v in a.pool.stats()["sites"].items()}, {"A": 40, "B": 40})
        self.assertEqual(a.pool._db().execute("SELECT COUNT(*) FROM evictions").fetchone()[0], 0)
        self.clock.t = 200.0
        self.assertEqual(self.lookup(b, b"k0"), self.R.HIT)          # the oldest replica is still there

    def test_unlimited_pool_has_no_checksums(self):
        with self.assertRaisesRegex(ValueError, "verify_checksums"):
            self.tier("A", pool_bytes="unlimited", verify_checksums=True)

    def test_unlimited_and_limited_instances_cannot_share_a_pool(self):
        self.tier("A", pool_bytes="unlimited")
        with self.assertRaisesRegex(ValueError, "chunk layout"):
            self.tier("B")                                           # a limited instance on an index-only pool

    # ---- emulated disks ----

    def disk_reads(self, tier):
        return tier.pool._db().execute("SELECT key, site, booked_at, done_at FROM disk_ops WHERE op = 'read' "
                                       "ORDER BY rowid").fetchall()

    def test_own_chunk_is_a_hit_only_once_read_from_disk(self):
        a = self.tier("A", disk=DISK)
        self.store(a, [b"k"], [1])                                      # written at 100 + 2 + 0.25
        self.assertEqual(self.lookup(a, b"k"), self.R.RETRY)           # books a read: 102.25 + 1 + 0.25
        self.clock.t = 103.25
        self.assertEqual(self.lookup(a, b"k"), self.R.RETRY)           # still reading: no new read
        self.clock.t = 103.5
        self.assertEqual(self.lookup(a, b"k"), self.R.HIT)
        self.assertEqual(self.disk_reads(a), [(b"k", "A", 100.0, 103.5)])
        self.assertTrue(self.load(a, [b"k"], [5])[0].success)
        self.assertTrue((a.cpu[5] == 0).all())                         # index-only: zeros

    def test_each_later_lookup_reads_again(self):
        a = self.tier("A", disk=DISK)
        self.store(a, [b"k"], [1])
        self.clock.t = 110.0                                            # written long ago
        self.assertEqual(self.lookup(a, b"k"), self.R.RETRY)           # (vLLM's CPU tier missed: a real read)
        self.clock.t = 111.25
        self.assertEqual(self.lookup(a, b"k"), self.R.HIT)
        self.clock.t = 120.0
        self.assertEqual(self.lookup(a, b"k"), self.R.RETRY)
        self.assertEqual([r[3] for r in self.disk_reads(a)], [111.25, 121.25])

    def test_requests_share_a_read_in_progress(self):
        a = self.tier("A", disk=DISK)
        self.store(a, [b"k"], [1])
        self.clock.t = 110.0
        self.assertEqual([self.lookup(a, b"k", req=r) for r in ["r1", "r2"]], [self.R.RETRY] * 2)
        self.assertEqual(len(self.disk_reads(a)), 1)

    def test_a_finished_request_drops_its_pending_read(self):
        a = self.tier("A", disk=DISK)
        self.store(a, [b"k"], [1])
        self.clock.t = 110.0
        self.lookup(a, b"k", req="aborted")
        a.on_request_finished(self.ReqContext(req_id="aborted"))
        self.clock.t = 130.0                                            # much later: the old read does not count
        self.assertEqual(self.lookup(a, b"k", req="next"), self.R.RETRY)
        self.assertEqual([r[3] for r in self.disk_reads(a)], [111.25, 131.25])

    def test_remote_chunk_goes_network_then_disk_then_read(self):
        a, b = self.tier("A", disk=DISK), self.tier("B", disk=DISK)
        self.store(a, [b"k"], [1])
        self.assertEqual(self.lookup(b, b"k", req="m"), self.R.RETRY)  # arrives 101.5, written 103.75, read 105
        self.clock.t = 104.9
        self.assertEqual(self.lookup(b, b"k", req="m"), self.R.RETRY)
        self.clock.t = 105.0
        self.assertEqual(self.lookup(b, b"k", req="m"), self.R.HIT)
        b.on_request_finished(self.ReqContext(req_id="m"))
        self.assertEqual(a.pool._db().execute("SELECT wait_until FROM waits").fetchone()[0], 105.0)
        self.assertEqual(self.disk_reads(b), [(b"k", "B", 100.0, 105.0)])

    def test_disk_tier_is_index_only_with_the_disk_as_its_room(self):
        a = self.tier("A", disk=DISK, pool_chunks=3, chunks=5)
        self.store(a, [b"k0", b"k1", b"k2"], [0, 1, 2])
        self.store(a, [b"k3", b"k4"], [3, 4])                           # evicts k0 and k1
        self.assertEqual(a.pool.stats()["sites"]["A"], {"capacity_chunks": 3, "held_chunks": 3})
        self.assertEqual(os.path.getsize(a.pool.data_path), 0)
        self.assertEqual(self.lookup(a, b"k0"), self.R.MISS)           # evicted from the disk: recomputed
        with self.assertRaisesRegex(ValueError, "verify_checksums"):
            self.tier("B", disk=DISK, verify_checksums=True)

    def test_instances_with_and_without_a_disk_cannot_share_a_pool(self):
        self.tier("A", disk=DISK)
        with self.assertRaisesRegex(ValueError, "chunk layout|network settings"):
            self.tier("B")

    def test_instances_with_different_network_settings_are_rejected(self):
        self.tier("A", bandwidth=SLOT)
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.tier("B", bandwidth=2 * SLOT)


if __name__ == "__main__":
    unittest.main()
