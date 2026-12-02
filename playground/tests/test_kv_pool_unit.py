"""Unit tests for kv_pool.py and shared_pool_tier.py. No GPU needed; run inside the container:

    apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py -v

Time-dependent behavior (link transfers) uses a fake clock, so the expected times are exact.
"""
import glob
import sys
import json
import multiprocessing
import os
import sqlite3
import types
import unittest
import uuid

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
from kv_pool import KVPool, network_config  # noqa: E402  (needs the path above)

SLOT = 1000   # bytes per chunk in these tests


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class PoolTestCase(unittest.TestCase):
    def setUp(self):
        self.name = f"kvtest_{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        for path in glob.glob(f"/dev/shm/{self.name}.*"):
            try:
                os.remove(path)
            except FileNotFoundError:   # SQLite removes its -wal/-shm files when the last connection closes
                pass

    def pool(self, layout=None, pool_bytes=10 * SLOT, network=None, clock=None):
        pool = KVPool(self.name, layout or {"slot_bytes": SLOT, "model": "m"}, pool_bytes, network)
        if clock is not None:
            pool.clock = clock
        return pool

    def store(self, pool, keys, owner, fill=1):
        slots = pool.reserve(keys, owner)
        for key, slot in slots.items():
            pool.slots[slot] = fill
        pool.mark_ready(slots)
        return slots

    def transfers(self, pool):
        return pool._db().execute("SELECT key, src, dst, trigger, requested_at, departs_at, visible_at "
                                  "FROM transfers ORDER BY rowid").fetchall()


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
    The time is None if the chunk was not sent to `site`."""
    found = pool.availability(key, site)
    if found is None or not found[1]:
        return None
    owner, _, arrives_at, ready_at, _ = found
    return owner, None if arrives_at is None else max(arrives_at, ready_at if arrives_at else 0.0)


def _concurrent_writer(name, index):   # module level, so multiprocessing can run it
    pool = KVPool(name, {"slot_bytes": 64}, pool_bytes=64 * 1000)
    keys = [f"{index}-{j}".encode() for j in range(200)]
    for key in keys:
        slot = pool.reserve([key], f"P{index}")
        if slot:
            pool.slots[slot[key]] = index
            pool.mark_ready([key])
    return sum(usable(pool, k, f"P{index}") is not None for k in keys)


class ChunkTests(PoolTestCase):
    def test_chunk_visible_only_once_written_and_shared_between_handles(self):
        a, b = self.pool(), self.pool(pool_bytes=1)   # second handle takes the size from the pool
        self.assertEqual(b.num_slots, 10)
        slots = a.reserve([b"k"], "A")
        self.assertIsNone(usable(b, b"k", "A"))                 # reserved, not written yet...
        self.assertEqual(b.availability(b"k", "A")[:2], ("A", False))   # ...but known to be on its way
        a.slots[slots[b"k"]] = 7
        a.mark_ready(slots)
        self.assertEqual(usable(b, b"k", "A"), ("A", 0.0))
        self.assertTrue((b.slots[slots[b"k"]] == 7).all())

    def test_reserve_skips_keys_already_present(self):
        a = self.pool()
        self.store(a, [b"k"], "A")
        self.assertEqual(a.reserve([b"k"], "A"), {})
        self.assertEqual(a.reserve([b"x", b"x"], "A").keys(), {b"x"})   # duplicates within one call

    def test_eviction_is_lru_and_skips_pinned_and_unwritten_chunks(self):
        clock = FakeClock()
        a = self.pool(pool_bytes=3 * SLOT, clock=clock)
        for i, key in enumerate([b"old", b"mid", b"new"]):
            clock.t = i
            self.store(a, [key], "A")
        a.pin([b"old"])                                 # being read: must not be evicted
        clock.t = 10
        got = a.reserve([b"n1", b"n2", b"n3"], "A")     # only 2 evictable chunks: mid, new
        self.assertEqual(set(got), {b"n1", b"n2"})
        self.assertIsNotNone(usable(a, b"old", "A"))
        self.assertIsNone(usable(a, b"mid", "A"))
        self.assertEqual(a.reserve([b"n3"], "A"), {})   # old pinned, n1/n2 unwritten: nothing evictable
        a.unpin([b"old"])
        self.assertEqual(len(a.reserve([b"n3"], "A")), 1)   # now 'old' is the LRU victim
        self.assertIsNone(usable(a, b"old", "A"))

    def test_release_frees_the_slot(self):
        a = self.pool(pool_bytes=1 * SLOT)
        a.reserve([b"k"], "A")
        self.assertEqual(a.reserve([b"x"], "A"), {})
        a.release([b"k"])
        self.assertEqual(len(a.reserve([b"x"], "A")), 1)

    def test_pin_returns_only_present_ready_chunks(self):
        a = self.pool()
        self.store(a, [b"k"], "A")
        a.reserve([b"unwritten"], "A")
        self.assertEqual(set(a.pin([b"k", b"missing", b"unwritten"])), {b"k"})

    def test_different_layout_is_rejected(self):
        self.pool()
        with self.assertRaisesRegex(ValueError, "chunk layout"):
            self.pool(layout={"slot_bytes": SLOT, "model": "other"})

    def test_pool_from_older_code_is_rejected(self):
        self.pool()
        db = sqlite3.connect(f"/dev/shm/{self.name}.db")
        layout = json.loads(db.execute("SELECT value FROM meta WHERE name = 'layout'").fetchone()[0])
        db.execute("UPDATE meta SET value = ? WHERE name = 'layout'", (json.dumps({**layout, "pool_format": 2}),))
        db.commit()
        with self.assertRaisesRegex(ValueError, "pool_format"):
            self.pool()

    def test_pool_too_large_for_shm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not fit"):
            self.pool(pool_bytes=1 << 60)

    def test_pool_smaller_than_one_chunk_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "smaller than one chunk"):
            self.pool(pool_bytes=SLOT - 1)

    def test_opening_a_missing_pool_without_layout_fails(self):
        with self.assertRaisesRegex(ValueError, "no KV pool"):
            KVPool(self.name, layout=None, pool_bytes=None)

    def test_checksums_detect_corruption(self):
        a = self.pool()
        slots = a.reserve([b"k1", b"k2"], "A")
        for slot in slots.values():
            a.slots[slot] = 3
        from kv_pool import checksum
        a.mark_ready(slots, {k: checksum(a.slots[s]) for k, s in slots.items()})
        self.assertEqual(a.verify(), (2, []))
        a.slots[slots[b"k2"]][5] ^= 0xFF
        self.assertEqual(a.verify(), (2, [b"k2"]))

    def test_opening_a_pool_while_another_process_creates_it(self):
        ready, release = multiprocessing.Event(), multiprocessing.Event()
        holder = multiprocessing.Process(target=_hold_new_pool_database, args=(self.name, ready, release))
        holder.start()
        self.assertTrue(ready.wait(10))
        multiprocessing.Process(target=lambda: (__import__("time").sleep(0.5), release.set())).start()
        pool = self.pool()   # must wait for the other process instead of failing with "database is locked"
        holder.join()
        self.assertEqual(pool.stats()["num_slots"], 10)

    def test_concurrent_processes(self):
        with multiprocessing.Pool(4) as workers:
            counts = workers.starmap(_concurrent_writer, [(self.name, i) for i in range(4)])
        self.assertEqual(counts, [200] * 4)
        self.assertEqual(KVPool(self.name, None, None).stats()["ready_chunks"], 800)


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
        self.assertEqual(network_config("instant", bandwidth=5), {"mode": "instant"})   # unused settings ignored

    def test_different_network_settings_are_rejected(self):
        self.pool(network=self.net(bandwidth=1000))
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.pool(network=self.net(bandwidth=2000))
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.pool(network=self.net(mode="continuous"))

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
        clock = FakeClock()
        a = self.pool(network=self.net(bandwidth=1000, latency=0), clock=clock)
        self.store(a, [b"a1", b"a2"], "A")
        self.store(a, [b"b1"], "B")
        a.request_transfer(b"a1", "B", "r")
        a.request_transfer(b"a2", "B", "r")                            # A->B busy until t=2
        self.assertEqual(a.request_transfer(b"b1", "A", "r"), 1.0)     # B->A not delayed

    def test_per_link_settings(self):
        clock = FakeClock()
        a = self.pool(network=self.net(bandwidth=1000, latency=0.5,
                                       links={"A->B": {"bandwidth": 100, "latency": 2}}), clock=clock)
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

    def ready_at_column(self, pool):
        return [r[0] for r in pool._db().execute("SELECT ready_at FROM transfers ORDER BY rowid")]

    def test_pull_of_a_chunk_still_being_written_overlaps_the_write(self):
        clock = FakeClock(0.0)
        a = self.pool(network=self.net(bandwidth=1000, latency=0.5), clock=clock)   # 1.5 s per chunk
        slots = a.reserve([b"fast", b"slow"], "A")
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
        a.register_site("A")
        a.register_site("B")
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
        a.register_site("A")
        a.register_site("B")
        a.reserve([b"k"], "A")
        a.release([b"k"])
        self.assertIsNone(a.availability(b"k", "B"))

    def test_availability_by_mode(self):
        for mode in ["instant", "continuous", "on_demand"]:
            with self.subTest(mode=mode):
                self.setUp()
                a = self.pool(network=network_config(mode, 1000, 0.5))
                self.store(a, [b"k"], "A")
                self.assertEqual(usable(a, b"k", "A"), ("A", 0.0))   # the owner always has it
                expected = 0.0 if mode == "instant" else None         # B: not registered, nothing sent
                self.assertEqual(usable(a, b"k", "B"), ("A", expected))
                self.tearDown()

    def test_continuous_streams_to_every_other_registered_site(self):
        clock = FakeClock()
        a = self.pool(network=self.net(mode="continuous", bandwidth=1000, latency=0), clock=clock)
        for site in ["A", "B", "C"]:
            a.register_site(site)
        self.store(a, [b"k1", b"k2"], "A")
        rows = [(k, src, dst, trig, vis) for k, src, dst, trig, _, _, vis in self.transfers(a)]
        self.assertEqual(sorted(rows), sorted([(b"k1", "A", "B", "stream", 1.0), (b"k2", "A", "B", "stream", 2.0),
                                               (b"k1", "A", "C", "stream", 1.0), (b"k2", "A", "C", "stream", 2.0)]))
        a.register_site("D")                                      # joins later: earlier chunks are not sent
        self.assertEqual(usable(a, b"k1", "D"), ("A", None))

    def test_site_that_computed_a_chunk_itself_has_it(self):
        clock = FakeClock()
        a = self.pool(network=self.net(mode="continuous", bandwidth=10, latency=0), clock=clock)   # 100 s/chunk
        a.register_site("A")
        a.register_site("B")
        self.store(a, [b"k"], "A")                                  # streamed to B, arrives at t=100
        clock.t = 5
        self.assertEqual(a.reserve([b"k"], "B"), {})               # B computed it too: nothing to store...
        self.assertEqual(usable(a, b"k", "B"), ("A", 5.0))         # ...but B has it from now on

    def test_computing_a_chunk_another_site_is_still_writing(self):
        clock = FakeClock()
        a = self.pool(network=self.net(mode="continuous", bandwidth=10, latency=0), clock=clock)
        a.register_site("A")
        a.register_site("B")
        slots = a.reserve([b"k"], "A")                             # A starts writing (stream: arrives at B at 100)
        clock.t = 1
        a.reserve([b"k"], "B")                                     # B computed it meanwhile
        self.assertIsNone(usable(a, b"k", "B"))                    # not usable until written
        clock.t = 2
        a.mark_ready(slots)                                        # the stream must not delay B's own copy
        self.assertEqual(usable(a, b"k", "B"), ("A", 2.0))         # max(B's own copy at 1, written at 2)

    def test_eviction_forgets_arrivals(self):
        clock = FakeClock()
        a = self.pool(pool_bytes=1 * SLOT, network=self.net(), clock=clock)
        self.store(a, [b"k"], "A")
        a.request_transfer(b"k", "B", "r")
        self.store(a, [b"other"], "A")                             # evicts k
        self.store(a, [b"k"], "B")                                 # stored again, now by B
        self.assertEqual(usable(a, b"k", "A"), ("B", None))        # A must receive it anew
        self.assertEqual(usable(a, b"k", "B"), ("B", 0.0))

    def test_waits_are_recorded(self):
        a = self.pool()
        a.record_wait("B", "req-1", 1.0, 3.5, 4)
        row = a._db().execute("SELECT site, req_id, first_wait_at, wait_until, chunks FROM waits").fetchone()
        self.assertEqual(row, ("B", "req-1", 1.0, 3.5, 4))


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

    def tier(self, site, mode="on_demand", bandwidth=SLOT, latency=0.5, chunks=8, **kwargs):
        """A tier for `site` whose CPU tier holds `chunks` random chunks (1 s per chunk on the link)."""
        primary = np.random.default_rng(len(self.tiers)).integers(-128, 127, (chunks, SLOT), dtype=np.int8)
        tier = self.Tier(fake_spec(site), memoryview(primary), "SharedPoolTier", pool_bytes=20 * SLOT,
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

    def test_instant_mode_shares_at_once(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [3])
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        self.load(b, [b"k"], [5])
        self.assertTrue((b.cpu[5] == a.cpu[3]).all())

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

    def test_chunk_evicted_while_on_its_way_becomes_a_miss(self):
        a = self.tier("A", chunks=30)
        b = self.tier("B")
        self.store(a, [b"k"], [0])
        self.assertEqual(self.lookup(b, b"k"), self.R.RETRY)
        self.store(a, [f"filler{i}".encode() for i in range(20)], list(range(1, 21)))   # pool holds 20: k evicted
        self.clock.t = 200.0
        self.assertEqual(self.lookup(b, b"k"), self.R.MISS)

    def test_chunk_computed_by_both_sites_needs_no_transfer(self):
        a, b = self.tier("A"), self.tier("B")
        self.store(a, [b"k"], [0])
        self.store(b, [b"k"], [0])            # B offloads the same chunk: already in the pool
        self.assertEqual(self.lookup(b, b"k"), self.R.HIT)
        self.assertEqual(self.transfers(a.pool), [])

    def test_partial_and_failed_loads(self):
        a, b = self.tier("A", mode="instant"), self.tier("B", mode="instant")
        self.store(a, [b"k"], [0])
        result, = self.load(b, [b"k", b"missing"], [1, 2])
        self.assertEqual((result.success, result.successful_keys), (False, [b"k"]))
        result, = self.load(b, [b"missing"], [1])
        self.assertFalse(result.success)

    def test_checksum_mismatch_is_not_loaded(self):
        a = self.tier("A", mode="instant", verify_checksums=True)
        b = self.tier("B", mode="instant", verify_checksums=True)
        self.store(a, [b"good", b"bad"], [0, 1])
        slot = a.pool.pin([b"bad"])[b"bad"]
        a.pool.unpin([b"bad"])
        a.pool.slots[slot][0] ^= 0xFF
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

    def test_instances_with_different_network_settings_are_rejected(self):
        self.tier("A", bandwidth=SLOT)
        with self.assertRaisesRegex(ValueError, "network settings"):
            self.tier("B", bandwidth=2 * SLOT)


if __name__ == "__main__":
    unittest.main()
