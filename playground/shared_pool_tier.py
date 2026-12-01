"""vLLM secondary tier that keeps KV chunks in a KVPool shared by several vLLM instances.

Plugs into vLLM's OffloadingConnector (TieringOffloadingSpec), which already moves KV between GPU and
its own per-instance CPU tier ("primary"). This tier only copies chunks between that primary CPU
tier and the shared pool:
    store: GPU -> primary CPU (vLLM) -> shared pool (here)
    load:  shared pool (here) -> primary CPU (vLLM) -> GPU
Copies run on a small thread pool, so the scheduler never waits for them.

Config (one entry of "secondary_tiers" in kv_connector_extra_config):
    {"type": "SharedPoolTier", "module_path": "shared_pool_tier",
     "pool_name": "kvpool", "pool_bytes": <bytes>, "site": "<instance name>", "copy_threads": 4,
     "verify_checksums": false}
pool_bytes is only used by the instance that creates the pool; site defaults to vLLM's engine id.
verify_checksums records a CRC32 of every stored chunk and checks it on every load; a chunk that
fails is logged as an error and not loaded (vLLM recomputes it). Costs CPU time; meant for testing.
"""
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import ClassVar

import numpy as np

from kv_pool import KVPool, checksum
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
                 site=None, copy_threads=4, verify_checksums=False, backpressure_detector=None):
        super().__init__(offloading_spec=offloading_spec, primary_kv_view=primary_kv_view,
                         tier_type=tier_type, backpressure_detector=backpressure_detector)
        # primary CPU tier as (num_chunks, chunk_bytes) bytes; chunk i is row i
        self.primary = np.asarray(primary_kv_view).view(np.uint8)
        self.site = site or offloading_spec.config.engine_id
        self.pool = KVPool(pool_name, chunk_layout(offloading_spec, self.block_size_bytes), pool_bytes)
        self.verify_checksums = bool(verify_checksums)
        logger.info("Shared KV pool %r: %s, site %r, checksum verification %s", pool_name, self.pool.stats(),
                    self.site, "on" if self.verify_checksums else "off")
        self.copier = ThreadPoolExecutor(int(copy_threads), thread_name_prefix="kvpool-copy")
        self.in_flight = set()             # futures of submitted copies
        self.in_flight_lock = threading.Lock()
        self.finished = queue.SimpleQueue()   # JobResults, filled by copy threads

    # ---- lookups and transfers (called by vLLM's scheduler; must not block) ----

    def lookup(self, key, req_context):
        return LookupResult.HIT if self.pool.is_ready(key) else LookupResult.MISS

    def submit_store(self, job_metadata):
        keys = list(job_metadata.keys)
        chunk_of = dict(zip(keys, job_metadata.chunk_ids.tolist()))
        slot_of = self.pool.reserve(keys, owner=self.site)   # skips chunks already in the pool
        self._submit(self._store, job_metadata.job_id, slot_of, chunk_of)

    def submit_load(self, job_metadata):
        keys = list(job_metadata.keys)
        chunk_of = dict(zip(keys, job_metadata.chunk_ids.tolist()))
        slot_of = self.pool.pin(keys)
        if not slot_of:   # evicted since the lookup
            self.finished.put(JobResult(job_id=job_metadata.job_id, success=False))
            return
        self._submit(self._load, job_metadata.job_id, slot_of, chunk_of, len(keys))

    def get_finished_jobs(self):
        results = []
        while not self.finished.empty():
            results.append(self.finished.get())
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
                source = self.primary[chunk_of[key]]
                self.pool.slots[slot] = source
                if self.verify_checksums:
                    checksums[key] = checksum(source)
            self.pool.mark_ready(slot_of, checksums)
            self.finished.put(JobResult(job_id=job_id, success=True, transfer_time=time.monotonic() - start,
                                        transfer_bytes=len(slot_of) * self.block_size_bytes))
        except Exception:
            self.pool.release(slot_of)
            self.finished.put(JobResult(job_id=job_id, success=False))
            raise

    def _load(self, job_id, slot_of, chunk_of, num_requested):
        start = time.monotonic()
        try:
            expected = self.pool.recorded_checksums(slot_of) if self.verify_checksums else {}
            loaded = []
            for key, slot in slot_of.items():
                if expected.get(key) is not None and checksum(self.pool.slots[slot]) != expected[key]:
                    logger.error("KV pool checksum mismatch for chunk %s in slot %d; not loading it",
                                 key.hex(), slot)
                    continue
                self.primary[chunk_of[key]] = self.pool.slots[slot]
                loaded.append(key)
            complete = len(loaded) == num_requested
            self.finished.put(JobResult(job_id=job_id, success=complete,
                                        successful_keys=None if complete else loaded,
                                        transfer_time=time.monotonic() - start,
                                        transfer_bytes=len(loaded) * self.block_size_bytes))
        except Exception:
            self.finished.put(JobResult(job_id=job_id, success=False))
            raise
        finally:
            self.pool.unpin(slot_of)
