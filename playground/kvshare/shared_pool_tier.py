"""vLLM secondary tier that keeps KV chunks in a KVPool shared by several vLLM instances ("sites"),
with an emulated network between them (see kv_pool.py).

Plugs into vLLM's OffloadingConnector (TieringOffloadingSpec), which already moves KV between GPU and
its own per-instance CPU tier ("primary"). This tier copies chunks between that primary CPU tier and
the shared pool:
    store: GPU -> primary CPU (vLLM) -> shared pool (here)
    load:  shared pool (here) -> primary CPU (vLLM) -> GPU
Copies run on a small thread pool, so the scheduler never waits for them.

This site has its own room in the pool (pool_bytes), as if it were its own host memory: it holds the
chunks it stores and receives, evicts only its own (least recently used first), and other sites
cannot take its room (see kv_pool.py).

Lookups follow the emulated network. A chunk this site holds is usable once written. A chunk held
only by other sites must first be received here (which takes room here) and is usable once it has
arrived AND has been written to the pool (the copy overlaps the emulated transfer, see kv_pool.py).
Until then the lookup answers RETRY: vLLM holds the request (and keeps serving others) and asks
again on its next step. This includes chunks whose store is still in progress (reserved, not yet
written), in every mode, so a request waits for them instead of recomputing; after store_timeout
seconds a store still not written counts as missing. If the link the chunk would come over is
on_demand, the first lookup of a chunk this site does not hold sends it here (over the link, even if
it is still being written; at once over a link without emulated delay). Over a continuous link,
chunks are only received as they are stored, so a chunk this site does not hold (it had no room for
it, or evicted it) is a miss. If this site has no room to receive a chunk (everything it holds is
being read or written), it is a miss too.
With emulated disks (see kv_pool.py), a usable chunk must also be read from this site's disk before
it is a HIT: the first lookup books the read and answers RETRY until it is done. Each lookup that finds
the chunk usable books a new read (vLLM only asks this tier after its own CPU tier missed, so each one
is a real read from disk). Requests looking up a chunk while its read is in progress share that read.
Each request's waiting time is recorded in the pool's `waits` table when the request finishes, and the
timing of every load (handed over, copied, reported done to vLLM) in its `loads` table. When the
network has virtual sites, each finished request's context (its chunk keys) goes to `requests`.

Config (one entry of "secondary_tiers" in kv_connector_extra_config):
    {"type": "SharedPoolTier", "module_path": "shared_pool_tier",
     "pool_name": "kvpool", "pool_bytes": <bytes>, "site": "<instance name>", "copy_threads": 4,
     "verify_checksums": false,
     "transfer_mode": "instant" | "continuous" | "on_demand",
     "link_bandwidth": <bytes/s>, "link_latency": <s>, "links": {"siteA->siteB": {...}, ...},
     "disk": null | {"read_bandwidth": <bytes/s>, "write_bandwidth": <bytes/s>, "latency": <s>},
     "store_timeout": 30}
or, instead of transfer_mode, link_bandwidth, link_latency, links and disk, "network": the arguments
of kv_pool.network_config (per-link settings and virtual sites; replay/topology.py makes them).
pool_bytes is this site's room in the pool (required); sites may have different sizes, and the pool
holds their sum. The pool is index-only (no KV bytes kept) when pool_bytes is "unlimited" (unlimited
room, nothing evicted) or when "disk" is set (pool_bytes is then the size of this site's emulated disk;
a disk-sized pool would not fit in host memory). Stores then copy nothing, and loads fill the chunks
with zeros: the KV values are fake, but which chunks hit, when they arrive and every transfer are as
with a pool that keeps them (meant for replays, which never read the values; no checksums). Every
instance sharing a pool must make the same choice. site defaults to vLLM's engine id.
All instances sharing a pool must use the same network settings.
verify_checksums records a CRC32 of every stored chunk and checks it on every load; a chunk that
fails is logged as an error and not loaded (vLLM recomputes it). Costs CPU time; meant for testing.
"""
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import ClassVar

import numpy as np

from kv_pool import KVPool, checksum, network_config
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LookupResult, Medium, RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager

logger = init_logger("vllm.shared_pool_tier")   # under "vllm", so it appears in vLLM's log


def chunk_layout(offloading_spec, slot_bytes):
    """Everything that must match for two instances to read each other's chunks."""
    from vllm.v1.core.kv_cache_utils import get_none_hash_seed   # seed of vLLM's block hashes

    cfg = offloading_spec.config
    return {"slot_bytes": slot_bytes,
            "model": cfg.model.name,
            "kv_dtype": cfg.model.dtype,
            "kv_cache_layout": "canonical" if cfg.canonical_layout else cfg.kv_cache_layout,
            "tokens_per_hash": cfg.cache.tokens_per_hash,
            "blocks_per_chunk": cfg.cache.blocks_per_chunk,
            "world_size": cfg.parallel.world_size,
            "hash_seed": get_none_hash_seed()}


class SharedPoolTier(SecondaryTierManager):
    medium: ClassVar[Medium] = Medium.CPU

    def __init__(self, offloading_spec, primary_kv_view, tier_type, pool_bytes=None, pool_name="kvpool",
                 site=None, copy_threads=4, verify_checksums=False, transfer_mode="instant",
                 link_bandwidth=None, link_latency=0.0, links=None, disk=None, store_timeout=30.0,
                 network=None, backpressure_detector=None):
        super().__init__(offloading_spec=offloading_spec, primary_kv_view=primary_kv_view,
                         tier_type=tier_type, backpressure_detector=backpressure_detector)
        # primary CPU tier as (num_chunks, chunk_bytes) bytes; chunk i is row i
        self.primary = np.asarray(primary_kv_view).view(np.uint8)
        self.site = site or offloading_spec.config.engine_id
        network = network_config(**network) if network else \
            network_config(transfer_mode, link_bandwidth, link_latency, links, disk)
        disk = network.get("disk")
        if pool_bytes is None:
            raise ValueError("SharedPoolTier needs pool_bytes: this site's room in the shared pool")
        unlimited = pool_bytes == "unlimited"
        index_only = unlimited or disk is not None
        if index_only and verify_checksums:
            raise ValueError("an index-only pool (unlimited or with a disk) keeps no bytes to checksum; "
                             "turn off verify_checksums")
        layout = {**chunk_layout(offloading_spec, self.block_size_bytes), "stores_data": not index_only}
        self.pool = KVPool(pool_name, layout, network)
        self.pool.register_site(self.site, None if unlimited else pool_bytes)
        self.verify_checksums = bool(verify_checksums)
        self.store_timeout = float(store_timeout)
        self.copier = ThreadPoolExecutor(int(copy_threads), thread_name_prefix="kvpool-copy")
        self.in_flight = set()                # futures of submitted copies
        self.in_flight_lock = threading.Lock()
        self.finished = queue.SimpleQueue()   # JobResults, filled by copy threads
        self.loads = {}                       # job_id -> timing of a load in progress (the pool's `loads` table)
        self.arriving = {}                    # key -> usable_at, for chunks on their way here or being read
        self.waits = {}                       # req_id -> [first_wait_at, wait_until, keys waited for]
        logger.info("Shared KV pool %r: %s, site %r, network %s, checksum verification %s", pool_name,
                    self.pool.stats(), self.site, network, "on" if self.verify_checksums else "off")

    # ---- lookups and transfers (called by vLLM's scheduler; must not block) ----

    def lookup(self, key, req_context):
        now = self.pool.clock()
        usable_at = self.arriving.pop(key, None)   # known from an earlier lookup: on its way or being read
        if usable_at is None:   # ask the pool
            found = self.pool.availability(key, self.site)
            if found is None:
                return LookupResult.MISS
            owner, ready, arrives_at, ready_at, reserved_at = found
            if not ready and now - reserved_at > self.store_timeout:
                return LookupResult.MISS   # a store that never completed
            if arrives_at is None:   # held only by other sites and not sent here
                arrives_at = self.pool.request_transfer(key, self.site, trigger=req_context.req_id,
                                                        on_demand_only=True)
                if arrives_at is None:   # gone meanwhile, no room here, or a continuous link (not streamed)
                    return LookupResult.MISS
            if not ready:   # still being written: wait for the store (and the network)
                self._waiting(req_context.req_id, key, now, max(arrives_at, now))
                return LookupResult.RETRY
            usable_at = self.pool.read(key, self.site, after=max(arrives_at, ready_at))   # (no disk: no read)
        wait = self.waits.get(req_context.req_id)
        if wait is not None and key in wait[2]:
            wait[1] = max(wait[1], usable_at)   # the time this key really became usable
        if usable_at <= now:
            return LookupResult.HIT
        self.arriving[key] = usable_at
        self._waiting(req_context.req_id, key, now, usable_at)
        return LookupResult.RETRY

    def _waiting(self, req_id, key, now, until):
        first, previous, keys = self.waits.setdefault(req_id, [now, until, set()])
        self.waits[req_id][1] = max(previous, until)
        keys.add(key)

    def on_request_finished(self, req_context):
        if self.pool.virtual:   # (so a session's KV can be sent to a virtual site: kv_pool.send_chunks)
            positions = getattr(req_context, "_offload_key_positions", {})   # vLLM: every key of the request
            self.pool.record_request(self.site, req_context.req_id, sorted(positions, key=positions.get))
        waited = self.waits.pop(req_context.req_id, None)
        if waited is not None:
            first, until, keys = waited
            self.pool.record_wait(self.site, req_context.req_id, first, until, len(keys))
            for key in keys:   # (e.g. aborted while waiting: a later lookup asks the pool again)
                self.arriving.pop(key, None)

    def submit_store(self, job_metadata):
        keys = list(job_metadata.keys)
        chunk_of = dict(zip(keys, job_metadata.chunk_ids.tolist()))
        slot_of = self.pool.reserve(keys, owner=self.site)   # skips chunks already in the pool
        self._submit(self._store, job_metadata.job_id, slot_of, chunk_of)

    def submit_load(self, job_metadata):
        keys = list(job_metadata.keys)
        self.loads[job_metadata.job_id] = timing = {
            "req_id": job_metadata.req_context.req_id, "chunks": len(keys), "loaded": 0,
            "submitted_at": self.pool.clock(), "copy_started_at": None, "copied_at": None}
        chunk_of = dict(zip(keys, job_metadata.chunk_ids.tolist()))
        slot_of = self.pool.pin(keys, self.site)
        if not slot_of:   # evicted since the lookup
            self.finished.put(JobResult(job_id=job_metadata.job_id, success=False))
            return
        self._submit(self._load, job_metadata.job_id, slot_of, chunk_of, len(keys), timing)

    def get_finished_jobs(self):
        results, loads, now = [], [], self.pool.clock()
        while not self.finished.empty():
            result = self.finished.get()
            results.append(result)
            t = self.loads.pop(result.job_id, None)
            if t is not None:
                loads.append((self.site, t["req_id"], result.job_id, t["chunks"], t["loaded"], t["submitted_at"],
                              t["copy_started_at"], t["copied_at"], now))
        if loads:
            self.pool.record_loads(loads)
        return results

    def has_pending_work(self):
        return bool(self.in_flight)

    def on_new_request(self, req_context):
        return RequestOffloadingContext()

    def drain_jobs(self):
        with self.in_flight_lock:
            pending = list(self.in_flight)
        wait(pending)

    def shutdown(self):
        self.copier.shutdown(wait=True)
        self.pool.close()

    # ---- copies (run on the copy threads) ----

    def _submit(self, fn, *args):
        future = self.copier.submit(fn, *args)
        with self.in_flight_lock:
            self.in_flight.add(future)
        future.add_done_callback(self._done)

    def _done(self, future):
        with self.in_flight_lock:
            self.in_flight.discard(future)

    def _store(self, job_id, slot_of, chunk_of):
        start = time.monotonic()
        try:
            checksums = {}
            for key, slot in slot_of.items():
                if slot is None:   # index-only pool: nothing to copy
                    continue
                source = self.primary[chunk_of[key]]
                self.pool.slot(slot)[:] = source
                if self.verify_checksums:
                    checksums[key] = checksum(source)
            self.pool.mark_ready(slot_of, checksums)   # in continuous mode, also starts the streams
            self.finished.put(JobResult(job_id=job_id, success=True, transfer_time=time.monotonic() - start,
                                        transfer_bytes=len(slot_of) * self.block_size_bytes))
        except Exception:
            self.pool.release(slot_of)
            self.finished.put(JobResult(job_id=job_id, success=False))
            raise

    def _load(self, job_id, slot_of, chunk_of, num_requested, timing):
        start = time.monotonic()
        timing["copy_started_at"] = self.pool.clock()
        try:
            expected = self.pool.recorded_checksums(slot_of) if self.verify_checksums else {}
            loaded = []
            for key, slot in slot_of.items():
                if expected.get(key) is not None and checksum(self.pool.slot(slot)) != expected[key]:
                    logger.error("KV pool checksum mismatch for chunk %s in slot %d; not loading it",
                                 key.hex(), slot)
                    continue
                self.primary[chunk_of[key]] = 0 if slot is None else self.pool.slot(slot)   # index-only: zeros
                loaded.append(key)
            complete = len(loaded) == num_requested
            timing.update(loaded=len(loaded), copied_at=self.pool.clock())
            self.finished.put(JobResult(job_id=job_id, success=complete,
                                        successful_keys=None if complete else loaded,
                                        transfer_time=time.monotonic() - start,
                                        transfer_bytes=len(loaded) * self.block_size_bytes))
        except Exception:
            self.finished.put(JobResult(job_id=job_id, success=False))
            raise
        finally:
            self.pool.unpin(slot_of, self.site)
