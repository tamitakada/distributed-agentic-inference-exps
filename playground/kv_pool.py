"""A KV chunk pool in shared host memory that several processes (vLLM instances) can use at once.

Two files per pool, both in /dev/shm:
  <name>.data  fixed-size slots, one KV chunk each, memory-mapped by every process
  <name>.db    SQLite index: which chunk key is in which slot, plus a list of free slots

The first process to open a pool creates it with the given size and records the layout of a
chunk (model, dtype, chunk bytes, ...). Later processes must have the same layout, or they fail
with an error instead of reading chunks they would misinterpret.

A chunk becomes visible to lookups only after its bytes are fully written (`ready`), and a slot
that is being read (`pins` > 0) is never evicted. Eviction is least-recently-used.

Optionally, writers record a CRC32 checksum of each chunk, so readers (and `verify`) can check that
the bytes read back are the bytes that were written.

Check a pool from the command line (best while no instance is using it):
    python3 kv_pool.py verify <name>
"""
import json
import mmap
import os
import sqlite3
import sys
import threading
import time
import zlib
from contextlib import contextmanager

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS free_slots (slot INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS chunks (
    key       BLOB PRIMARY KEY,
    slot      INTEGER NOT NULL UNIQUE,
    owner     TEXT NOT NULL,              -- instance that stored the chunk
    ready     INTEGER NOT NULL DEFAULT 0, -- 1 once the slot holds the complete chunk
    pins      INTEGER NOT NULL DEFAULT 0, -- reads in progress: the slot must not be reused
    checksum  INTEGER,                    -- CRC32 of the chunk, if the writer recorded one
    stored_at REAL,
    last_used REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_use ON chunks (ready, pins, last_used);
"""
POOL_FORMAT = 2   # bump when SCHEMA changes, so an old pool is rejected instead of misread


def checksum(data):
    return zlib.crc32(data)


class KVPool:
    def __init__(self, name, layout, pool_bytes, directory="/dev/shm"):
        """layout: dict describing one chunk; must include "slot_bytes". pool_bytes is only used
        by the process that creates the pool. layout=None opens an existing pool whatever its layout."""
        if layout is not None:
            layout = {**layout, "pool_format": POOL_FORMAT}
        self.db_path = os.path.join(directory, f"{name}.db")
        self.data_path = os.path.join(directory, f"{name}.data")
        self._local = threading.local()   # one SQLite connection per thread

        with self._transaction() as db:   # serialized across processes, so only one creates the pool
            for statement in SCHEMA.split(";"):   # (executescript would end the transaction)
                if statement.strip():
                    db.execute(statement)
            row = db.execute("SELECT value FROM meta WHERE name = 'layout'").fetchone()
            if row is None and layout is None:
                raise ValueError(f"no KV pool named {name!r} in {directory}")
            if layout is None:
                layout = json.loads(row[0])
            elif row is None:
                num_slots = int(pool_bytes) // layout["slot_bytes"]
                if num_slots < 1:
                    raise ValueError(f"pool_bytes={pool_bytes} is smaller than one chunk ({layout['slot_bytes']} B)")
                self._create_data_file(num_slots * layout["slot_bytes"])
                db.execute("INSERT INTO meta VALUES ('layout', ?)", (json.dumps(layout, sort_keys=True),))
                db.execute("INSERT INTO meta VALUES ('num_slots', ?)", (str(num_slots),))
                db.executemany("INSERT INTO free_slots VALUES (?)", ((s,) for s in range(num_slots)))
            else:
                existing = json.loads(row[0])
                if existing != layout:
                    diff = {k: (existing.get(k), layout.get(k)) for k in existing.keys() | layout.keys()
                            if existing.get(k) != layout.get(k)}
                    raise ValueError(f"KV pool {name!r} has a different chunk layout (pool, this instance): {diff}. "
                                     f"Use another pool name or delete {self.db_path} and {self.data_path}.")
            self.num_slots = int(db.execute("SELECT value FROM meta WHERE name = 'num_slots'").fetchone()[0])

        self.slot_bytes = layout["slot_bytes"]
        fd = os.open(self.data_path, os.O_RDWR)
        try:
            self._mmap = mmap.mmap(fd, self.num_slots * self.slot_bytes)
        finally:
            os.close(fd)
        self.slots = np.frombuffer(self._mmap, dtype=np.uint8).reshape(self.num_slots, self.slot_bytes)

    # ---- index operations (each one transaction; safe across threads and processes) ----

    def is_ready(self, key):
        row = self._db().execute("SELECT ready FROM chunks WHERE key = ?", (key,)).fetchone()
        return row is not None and row[0] == 1

    def reserve(self, keys, owner):
        """Allocate slots for the keys not yet in the pool, evicting least-recently-used chunks if
        needed. Returns {key: slot} for the keys reserved; their data must be written, then
        mark_ready() or release() called."""
        now = time.time()
        reserved = {}
        with self._transaction() as db:
            new = [k for k in dict.fromkeys(keys)
                   if db.execute("SELECT 1 FROM chunks WHERE key = ?", (k,)).fetchone() is None]
            slots = [s for (s,) in db.execute("SELECT slot FROM free_slots LIMIT ?", (len(new),))]
            db.executemany("DELETE FROM free_slots WHERE slot = ?", ((s,) for s in slots))
            if len(slots) < len(new):
                victims = db.execute("SELECT key, slot FROM chunks WHERE ready = 1 AND pins = 0 "
                                     "ORDER BY last_used LIMIT ?", (len(new) - len(slots),)).fetchall()
                db.executemany("DELETE FROM chunks WHERE key = ?", ((k,) for k, _ in victims))
                slots += [s for _, s in victims]
            for key, slot in zip(new, slots):   # keys beyond the available slots are not stored
                db.execute("INSERT INTO chunks (key, slot, owner, last_used) VALUES (?, ?, ?, ?)",
                           (key, slot, owner, now))
                reserved[key] = slot
        return reserved

    def mark_ready(self, keys, checksums=None):
        """checksums: optional {key: checksum(chunk bytes)}, recorded for later verification."""
        now = time.time()
        checksums = checksums or {}
        with self._transaction() as db:
            db.executemany("UPDATE chunks SET ready = 1, checksum = ?, stored_at = ?, last_used = ? WHERE key = ?",
                           ((checksums.get(k), now, now, k) for k in keys))

    def release(self, keys):
        """Undo reserve() for chunks whose data could not be written."""
        with self._transaction() as db:
            for key in keys:
                row = db.execute("DELETE FROM chunks WHERE key = ? RETURNING slot", (key,)).fetchone()
                if row is not None:
                    db.execute("INSERT INTO free_slots VALUES (?)", row)

    def pin(self, keys):
        """Protect ready chunks from eviction while they are read. Returns {key: slot} for the keys
        that are in the pool; call unpin() with the same keys afterwards."""
        now = time.time()
        pinned = {}
        with self._transaction() as db:
            for key in keys:
                row = db.execute("UPDATE chunks SET pins = pins + 1, last_used = ? "
                                 "WHERE key = ? AND ready = 1 RETURNING slot", (now, key)).fetchone()
                if row is not None:
                    pinned[key] = row[0]
        return pinned

    def unpin(self, keys):
        with self._transaction() as db:
            db.executemany("UPDATE chunks SET pins = pins - 1 WHERE key = ?", ((k,) for k in keys))

    def recorded_checksums(self, keys):
        rows = self._db().execute(f"SELECT key, checksum FROM chunks WHERE key IN ({','.join('?' * len(keys))})",
                                  list(keys)).fetchall()
        return dict(rows)

    def verify(self):
        """Recompute the checksum of every ready chunk that has one. Returns (checked, list of bad keys)."""
        rows = self._db().execute("SELECT key, slot, checksum FROM chunks "
                                  "WHERE ready = 1 AND checksum IS NOT NULL").fetchall()
        bad = [key for key, slot, crc in rows if checksum(self.slots[slot]) != crc]
        return len(rows), bad

    def stats(self):
        db = self._db()
        ready = db.execute("SELECT COUNT(*) FROM chunks WHERE ready = 1").fetchone()[0]
        return {"num_slots": self.num_slots, "ready_chunks": ready, "slot_bytes": self.slot_bytes}

    # ---- helpers ----

    def _db(self):
        if not hasattr(self._local, "db"):
            db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = OFF")   # the pool lives in RAM anyway
            self._local.db = db
        return self._local.db

    @contextmanager
    def _transaction(self):
        db = self._db()
        db.execute("BEGIN IMMEDIATE")   # takes the write lock up front, so transactions never interleave
        try:
            yield db
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def _create_data_file(self, size):
        # tmpfs files are sparse: an oversized pool would fail later, when a write finds no memory
        free = os.statvfs(os.path.dirname(self.data_path))
        if free.f_bavail * free.f_frsize < size:
            raise ValueError(f"pool of {size / 2**30:.1f} GiB does not fit in {os.path.dirname(self.data_path)} "
                             f"({free.f_bavail * free.f_frsize / 2**30:.1f} GiB free); lower pool_bytes or "
                             f"request more memory for the job")
        fd = os.open(self.data_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, size)   # tmpfs allocates the memory as slots are written
        finally:
            os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "verify":
        sys.exit(__doc__)
    pool = KVPool(sys.argv[2], layout=None, pool_bytes=None)
    checked, bad = pool.verify()
    print(f"pool {sys.argv[2]!r}: {pool.stats()['ready_chunks']} chunks, {checked} with checksums, "
          f"{len(bad)} corrupted")
    sys.exit(1 if bad else 0)
