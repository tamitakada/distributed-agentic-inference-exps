"""A KV chunk pool in shared host memory that several processes (vLLM instances) can use at once,
with an emulated network between the instances ("sites").

Two files per pool, both in /dev/shm:
  <name>.data  fixed-size slots, one KV chunk each, memory-mapped by every process
  <name>.db    SQLite index: chunks, free slots, sites, links, scheduled transfers

The first process to open a pool creates it with the given size and records the layout of a chunk
(model, dtype, chunk bytes, ...) and the network settings. Later processes must use the same layout
and network settings, or they fail with an error.

Chunks. A chunk is reserved when its owner starts storing it (`reserved_at`: the moment vLLM hands
it over) and becomes `ready` once its bytes are fully written (`stored_at`). Only ready chunks can be
loaded, and a slot that is being read (`pins` > 0) is never evicted. Eviction is least-recently-used.
Optionally, writers record a CRC32 checksum of each chunk, so readers (and `verify`) can check the bytes.

Network. Every chunk has one copy, but it belongs to the site that stored it (`owner`). Another
site may use it only once it has "arrived" there over an emulated link (src -> dst) with a bandwidth
and latency. A link sends one chunk at a time, so transfers queue: a chunk departs when the link is
free, takes chunk bytes / bandwidth to send, and arrives `latency` seconds later. Modes:
  instant     no emulation: every site can use every ready chunk at once
  continuous  every chunk is sent to every other registered site as soon as its owner starts storing it
  on_demand   a chunk is sent to a site only when that site looks it up (a request there needs it)
A site that computes a chunk itself also has it, even if another site stored it first.

Copying a chunk into the pool is an artifact of the emulation (a real site would send it straight
from its host memory), so it overlaps the emulated transfer instead of preceding it: transfers can
start as soon as the chunk is handed over, even before it is written, and a chunk is usable at a
site at max(network arrival, written). `transfers.ready_at` records when it was written, so
(ready_at - visible_at) > 0 shows copy time the emulated network could not hide.

Check a pool from the command line (best while no instance is using it):
    python3 kvshare/kv_pool.py verify <name>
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
    owner     TEXT NOT NULL,              -- site that stored the chunk
    ready     INTEGER NOT NULL DEFAULT 0, -- 1 once the slot holds the complete chunk
    pins      INTEGER NOT NULL DEFAULT 0, -- reads in progress: the slot must not be reused
    checksum  INTEGER,                    -- CRC32 of the chunk, if the writer recorded one
    reserved_at REAL NOT NULL,            -- when the owner started storing it (vLLM handed it over)
    stored_at REAL,                       -- when it became ready
    last_used REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_use ON chunks (ready, pins, last_used);
CREATE TABLE IF NOT EXISTS sites (site TEXT PRIMARY KEY, joined_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS links (src TEXT, dst TEXT, free_at REAL NOT NULL, PRIMARY KEY (src, dst));
CREATE TABLE IF NOT EXISTS arrivals (    -- when a chunk arrives over the network at a site other than its owner
    key BLOB, site TEXT, visible_at REAL NOT NULL, PRIMARY KEY (key, site));
CREATE TABLE IF NOT EXISTS transfers (   -- log of every emulated transfer
    key BLOB, src TEXT, dst TEXT, bytes INTEGER, trigger TEXT,
    requested_at REAL, departs_at REAL, visible_at REAL,
    ready_at REAL);                      -- when the chunk was written to the pool (NULL: not yet)
CREATE TABLE IF NOT EXISTS waits (       -- per request: how long it waited for chunks (network or store)
    site TEXT, req_id TEXT, first_wait_at REAL, wait_until REAL, chunks INTEGER,
    PRIMARY KEY (site, req_id));
"""
POOL_FORMAT = 4   # bump when SCHEMA changes, so an old pool is rejected instead of misread
MODES = ("instant", "continuous", "on_demand")


def checksum(data):
    return zlib.crc32(data)


def network_config(mode="instant", bandwidth=None, latency=0.0, links=None):
    """Validated network settings. bandwidth in bytes/s, latency in seconds; links overrides them
    per direction: {"siteA->siteB": {"bandwidth": ..., "latency": ...}}."""
    if mode not in MODES:
        raise ValueError(f"unknown transfer mode {mode!r}; choose one of {MODES}")
    if mode == "instant":
        return {"mode": mode}
    config = {"mode": mode, "bandwidth": float(bandwidth) if bandwidth is not None else None,
              "latency": float(latency), "links": {}}
    for name, params in (links or {}).items():
        if "->" not in name:
            raise ValueError(f"link {name!r} must be written as 'src->dst'")
        config["links"][name] = {"bandwidth": float(params.get("bandwidth", config["bandwidth"] or 0)),
                                 "latency": float(params.get("latency", config["latency"]))}
    for name, params in [("default", config)] + list(config["links"].items()):
        if params["bandwidth"] is None or not params["bandwidth"] > 0:
            raise ValueError(f"{mode} mode needs a positive bandwidth (bytes/s) for {name}")
        if params["latency"] < 0:
            raise ValueError(f"latency must be >= 0 for {name}")
    return config


class KVPool:
    def __init__(self, name, layout, pool_bytes, network=None, directory="/dev/shm", clock=time.time):
        """layout: dict describing one chunk; must include "slot_bytes". pool_bytes is only used
        by the process that creates the pool. network: result of network_config() (default instant).
        layout=None opens an existing pool whatever its layout and network."""
        self.db_path = os.path.join(directory, f"{name}.db")
        self.data_path = os.path.join(directory, f"{name}.data")
        self.clock = clock                 # replaceable in tests
        self._local = threading.local()    # one SQLite connection per thread
        if layout is not None:
            layout = {**layout, "pool_format": POOL_FORMAT}
            network = network or network_config()

        with self._transaction() as db:   # serialized across processes, so only one creates the pool
            for statement in SCHEMA.split(";"):   # (executescript would end the transaction)
                if statement.strip():
                    db.execute(statement)
            stored = dict(db.execute("SELECT name, value FROM meta").fetchall())
            if not stored and layout is None:
                raise ValueError(f"no KV pool named {name!r} in {directory}")
            if layout is None:
                layout, network = json.loads(stored["layout"]), json.loads(stored["network"])
            elif not stored:
                num_slots = int(pool_bytes) // layout["slot_bytes"]
                if num_slots < 1:
                    raise ValueError(f"pool_bytes={pool_bytes} is smaller than one chunk ({layout['slot_bytes']} B)")
                self._create_data_file(num_slots * layout["slot_bytes"])
                db.executemany("INSERT INTO meta VALUES (?, ?)",
                               [("layout", json.dumps(layout, sort_keys=True)),
                                ("network", json.dumps(network, sort_keys=True)), ("num_slots", str(num_slots))])
                db.executemany("INSERT INTO free_slots VALUES (?)", ((s,) for s in range(num_slots)))
            else:
                for what, mine in [("chunk layout", layout), ("network settings", network)]:
                    theirs = json.loads(stored["layout" if what == "chunk layout" else "network"])
                    if theirs != mine:
                        diff = {k: (theirs.get(k), mine.get(k)) for k in theirs.keys() | mine.keys()
                                if theirs.get(k) != mine.get(k)}
                        raise ValueError(f"KV pool {name!r} has different {what} (pool, this instance): {diff}. "
                                         f"Use another pool name or delete {self.db_path} and {self.data_path}.")
            self.num_slots = int(db.execute("SELECT value FROM meta WHERE name = 'num_slots'").fetchone()[0])

        self.layout, self.network = layout, network
        self.slot_bytes = layout["slot_bytes"]
        fd = os.open(self.data_path, os.O_RDWR)
        try:
            self._mmap = mmap.mmap(fd, self.num_slots * self.slot_bytes)
        finally:
            os.close(fd)
        self.slots = np.frombuffer(self._mmap, dtype=np.uint8).reshape(self.num_slots, self.slot_bytes)

    # ---- chunks (each operation is one transaction; safe across threads and processes) ----

    def reserve(self, keys, owner):
        """Allocate slots for the keys not yet in the pool, evicting least-recently-used chunks if
        needed. Returns {key: slot} for the keys reserved; their data must be written, then
        mark_ready() or release() called. Keys already stored by another site now count as
        present at `owner` too, since it has just computed them itself. In continuous mode, the
        reserved chunks start streaming to every other registered site now."""
        now = self.clock()
        reserved = {}
        with self._transaction() as db:
            new = []
            for key in dict.fromkeys(keys):
                row = db.execute("SELECT owner FROM chunks WHERE key = ?", (key,)).fetchone()
                if row is None:
                    new.append(key)
                elif row[0] != owner:
                    self._arrive(db, key, owner, now)
            slots = [s for (s,) in db.execute("SELECT slot FROM free_slots LIMIT ?", (len(new),))]
            db.executemany("DELETE FROM free_slots WHERE slot = ?", ((s,) for s in slots))
            if len(slots) < len(new):
                victims = db.execute("SELECT key, slot FROM chunks WHERE ready = 1 AND pins = 0 "
                                     "ORDER BY last_used LIMIT ?", (len(new) - len(slots),)).fetchall()
                for key, _ in victims:
                    self._forget(db, key)
                slots += [s for _, s in victims]
            sites = [site for (site,) in db.execute("SELECT site FROM sites WHERE site != ?", (owner,))]
            for key, slot in zip(new, slots):   # keys beyond the available slots are not stored
                db.execute("INSERT INTO chunks (key, slot, owner, reserved_at, last_used) VALUES (?, ?, ?, ?, ?)",
                           (key, slot, owner, now, now))
                reserved[key] = slot
                if self.network["mode"] == "continuous":
                    for site in sites:
                        self._send(db, key, owner, site, "stream", now)
        return reserved

    def mark_ready(self, keys, checksums=None):
        """checksums: optional {key: checksum(chunk bytes)}, recorded for later verification."""
        now = self.clock()
        checksums = checksums or {}
        with self._transaction() as db:
            db.executemany("UPDATE chunks SET ready = 1, checksum = ?, stored_at = ?, last_used = ? WHERE key = ?",
                           ((checksums.get(k), now, now, k) for k in keys))
            db.executemany("UPDATE transfers SET ready_at = ? WHERE key = ? AND ready_at IS NULL",
                           ((now, k) for k in keys))

    def release(self, keys):
        """Undo reserve() for chunks whose data could not be written."""
        with self._transaction() as db:
            for key in keys:
                slot = self._forget(db, key)
                if slot is not None:
                    db.execute("INSERT INTO free_slots VALUES (?)", (slot,))

    def pin(self, keys):
        """Protect ready chunks from eviction while they are read. Returns {key: slot} for the keys
        that are in the pool; call unpin() with the same keys afterwards."""
        now = self.clock()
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
        ready = self._db().execute("SELECT COUNT(*) FROM chunks WHERE ready = 1").fetchone()[0]
        return {"num_slots": self.num_slots, "ready_chunks": ready, "slot_bytes": self.slot_bytes}

    # ---- network ----

    def register_site(self, site):
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO sites VALUES (?, ?)", (site, self.clock()))

    def availability(self, key, site):
        """What `site` knows about a chunk, or None if it is not in the pool. Returns
        (owner, ready, arrives_at, ready_at, reserved_at):
          ready       whether the chunk is completely written (only then can it be loaded)
          arrives_at  when it arrives at `site` over the network: 0 for the owner and in instant mode,
                      None if it has not been sent to `site`
          ready_at    when it was written (None if not yet)
        The chunk is usable at `site` once ready, at max(arrives_at, ready_at)."""
        row = self._db().execute(
            "SELECT owner, ready, (SELECT visible_at FROM arrivals WHERE key = ? AND site = ?), stored_at, reserved_at "
            "FROM chunks WHERE key = ?", (key, site, key)).fetchone()
        if row is None:
            return None
        owner, ready, arrives_at, ready_at, reserved_at = row
        if owner == site or self.network["mode"] == "instant":
            arrives_at = 0.0
        return owner, bool(ready), arrives_at, ready_at, reserved_at

    def request_transfer(self, key, dst, trigger):
        """Send a chunk to `dst` now unless it is already there or on its way. Works for chunks still
        being written: the emulated transfer overlaps the write. Returns when it arrives over the
        network (visible_at), or None if the chunk is not in the pool."""
        now = self.clock()
        with self._transaction() as db:
            row = db.execute("SELECT owner FROM chunks WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            return self._send(db, key, row[0], dst, trigger, now)

    def link_params(self, src, dst):
        params = self.network["links"].get(f"{src}->{dst}", self.network)
        return params["bandwidth"], params["latency"]

    def record_wait(self, site, req_id, first_wait_at, wait_until, chunks):
        with self._transaction() as db:
            db.execute("INSERT OR REPLACE INTO waits VALUES (?, ?, ?, ?, ?)",
                       (site, req_id, first_wait_at, wait_until, chunks))

    # ---- helpers ----

    def _send(self, db, key, src, dst, trigger, now):
        """Queue one chunk on the src -> dst link, unless dst already has it or it is on its way;
        returns when it becomes usable at dst."""
        existing = db.execute("SELECT visible_at FROM arrivals WHERE key = ? AND site = ?", (key, dst)).fetchone()
        if existing:
            return existing[0]
        bandwidth, latency = self.link_params(src, dst)
        row = db.execute("SELECT free_at FROM links WHERE src = ? AND dst = ?", (src, dst)).fetchone()
        departs = max(now, row[0] if row else now)
        sent = departs + self.slot_bytes / bandwidth
        visible = sent + latency
        ready_at = db.execute("SELECT stored_at FROM chunks WHERE key = ? AND ready = 1", (key,)).fetchone()
        db.execute("INSERT OR REPLACE INTO links VALUES (?, ?, ?)", (src, dst, sent))
        db.execute("INSERT OR REPLACE INTO arrivals VALUES (?, ?, ?)", (key, dst, visible))
        db.execute("INSERT INTO transfers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (key, src, dst, self.slot_bytes, trigger, now, departs, visible, ready_at[0] if ready_at else None))
        return visible

    def _arrive(self, db, key, site, when):
        """`site` has the chunk from `when` on (or earlier, if it was already on its way)."""
        db.execute("INSERT INTO arrivals VALUES (?, ?, ?) ON CONFLICT (key, site) "
                   "DO UPDATE SET visible_at = MIN(visible_at, excluded.visible_at)", (key, site, when))

    def _forget(self, db, key):
        """Remove a chunk and its arrivals; returns its slot (or None)."""
        db.execute("DELETE FROM arrivals WHERE key = ?", (key,))
        row = db.execute("DELETE FROM chunks WHERE key = ? RETURNING slot", (key,)).fetchone()
        return row[0] if row else None

    def _db(self):
        if not hasattr(self._local, "db"):
            db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
            db.execute("PRAGMA synchronous = OFF")   # the pool lives in RAM anyway
            self._use_wal(db)
            self._local.db = db
        return self._local.db

    @staticmethod
    def _use_wal(db, timeout=30):
        """Switch the database to WAL mode (lets readers and one writer work at once). Unlike other
        statements, the switch fails at once instead of waiting while another process writes, e.g. one
        still creating the pool (a new database only becomes WAL when that first write commits), so retry."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                db.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as error:
                if "locked" not in str(error) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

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
