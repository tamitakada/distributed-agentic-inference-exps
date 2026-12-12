"""A KV chunk pool in shared host memory that several processes (vLLM instances) can use at once,
with an emulated network between the instances ("sites").

Two files per pool, both in /dev/shm:
  <name>.data  fixed-size slots, one KV chunk each, memory-mapped by every process
  <name>.db    SQLite index: chunks, which site holds which chunk, sites, links, scheduled transfers

The first process to open a pool creates it and records the layout of a chunk (model, dtype, chunk
bytes, ...) and the network settings. Later processes must use the same layout and network settings,
or they fail with an error.

Sites and capacity. Each site joins with its own capacity (register_site), as if it had its own
host memory of that size; the data file grows to the sum of all capacities. A site "holds" the
chunks it stored, computed itself or received; holdings count against that site's capacity only,
and each site evicts its own least-recently-used holdings when it needs room. So a busy site can
never use more than its own capacity, nor evict another site's chunks. A chunk held by several
sites is kept once in the data file (the copies would be identical) but counts at every site
holding it; its slot is freed when the last site drops it. Since every slot in use is held by at
least one site, the slots never run out before a site's capacity does.

Index-only pools. A pool created with "stores_data": False in its layout keeps no chunk bytes at all,
only this index: chunks get no slot and the data file stays empty. Sites join with a capacity as usual
(evicting their least-recently-used holdings when full) or with unlimited room (register_site(site,
None): nothing is ever evicted). Everything else (holdings, the emulated network and disks, waits,
loads) works as usual, so lookups, hits, transfers and their timing are the same as with a pool that
keeps the bytes; what a load returns is up to the reader (the vLLM tier fills it with zeros). Meant for
replays whose KV values do not matter (random tokens, fixed output lengths), with more room than host
memory: an emulated disk, or unlimited.

Disks (optional, in the network settings: network_config(..., disk={...})). Each site keeps its holdings
on its own emulated disk, which does one operation at a time: a chunk is written there when the site
stores it (its owner, as vLLM hands it over) or receives it (once it has arrived over the network), and
read from there each time the site loads it (read() books the read). An operation takes chunk bytes /
bandwidth (read or write), plus `latency` before its result is there. Operations take the disk in the
order they are booked: one starts when the disk has finished the ones booked before it, and a write of
a chunk still on the network (or a read of one still being written) is done no earlier than that chunk is
there plus its own duration, without holding up the operations booked after it. A holding's `visible_at`
is then when the chunk is on the site's disk; sending it to another site does not wait for that (it is
sent from where the site got it: its memory, or as it arrives). Every operation is logged in `disk_ops`.

Chunks. A chunk is reserved when a site starts storing it (`reserved_at`: the moment vLLM hands it
over) and becomes `ready` once its bytes are fully written (`stored_at`). Only ready chunks can be
loaded. A site cannot evict a holding it is reading (`pins` > 0) or a chunk it is still writing.
Optionally, writers record a CRC32 checksum of each chunk, so readers (and `verify`) can check the bytes.

Network. A site may use a chunk it does not hold only after receiving it over an emulated link
(src -> dst) with a bandwidth and latency; receiving needs room at dst, which may evict there. A link
sends one chunk at a time, so transfers queue: a chunk departs when the link is free, takes chunk
bytes / bandwidth to send, and arrives `latency` seconds later. Every direction of every pair of sites
has its own link settings (network_config: a default, and per-direction overrides), with its own mode:
  continuous  every chunk is sent over the link as soon as its owner starts storing it
  on_demand   a chunk is sent only when the receiving site looks it up (a request there needs it)
A link without a bandwidth (type "physical", or the legacy mode "instant") adds no emulated delay:
a chunk sent over it is there at once, so only the real copies count (into the pool, and out of it
into the receiver's CPU tier and GPU): the real path between two processes on this node, through host
memory. A site that computes a chunk itself also holds it, even if another site stored it first (with
a disk: once it has written it, unless it arrives there sooner).

Virtual sites (network_config(..., virtual=[...])): sites with no GPU and no vLLM instance, that can
only receive. Chunks are sent to them exactly as to any site (the same links, queues and modes: over a
continuous link they are streamed there as they are stored), but they have no room limit, no disk and
keep no bytes (virtual_holdings: only when each chunk arrived), and no site ever receives a chunk from
one. send_chunks() sends a given list of chunks (a session's KV, see `requests`) to one of them.
Requests' chunks: when the network has virtual sites, every finished request records the keys of its
whole context, in order (`requests`, written by the vLLM tier), so a session's KV can be found later.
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
    slot      INTEGER UNIQUE,             -- NULL in an index-only pool
    owner     TEXT NOT NULL,              -- site that stored the chunk first
    ready     INTEGER NOT NULL DEFAULT 0, -- 1 once the slot holds the complete chunk
    checksum  INTEGER,                    -- CRC32 of the chunk, if the writer recorded one
    reserved_at REAL NOT NULL,            -- when the owner started storing it (vLLM handed it over)
    stored_at REAL                        -- when it became ready
);
CREATE TABLE IF NOT EXISTS sites (site TEXT PRIMARY KEY, joined_at REAL NOT NULL,
                                  capacity INTEGER,                   -- in chunks (NULL: unlimited)
                                  held INTEGER NOT NULL DEFAULT 0);   -- chunks it holds (= its rows in holdings)
CREATE TABLE IF NOT EXISTS holdings (    -- which site holds which chunk (counts against that site's capacity)
    key BLOB, site TEXT,
    arrived_at REAL NOT NULL,             -- when the site got it: stored/computed it, or its network arrival
    visible_at REAL NOT NULL,             -- when the site can load it: arrived_at, or with a disk once written there
    last_used REAL NOT NULL,              -- for this site's LRU eviction
    pins INTEGER NOT NULL DEFAULT 0,      -- reads in progress at this site: not evictable
    PRIMARY KEY (key, site));
CREATE INDEX IF NOT EXISTS holdings_by_use ON holdings (site, pins, last_used);
CREATE TABLE IF NOT EXISTS virtual_holdings (   -- chunks sent to a virtual site (no room, no bytes)
    key BLOB, site TEXT, arrived_at REAL NOT NULL, PRIMARY KEY (key, site));
CREATE TABLE IF NOT EXISTS requests (    -- per finished request (only with virtual sites): its context's chunks
    site TEXT, req_id TEXT, finished_at REAL,
    keys TEXT);                          -- JSON list of the keys (hex), in token order
CREATE TABLE IF NOT EXISTS links (src TEXT, dst TEXT, free_at REAL NOT NULL, PRIMARY KEY (src, dst));
CREATE TABLE IF NOT EXISTS disks (site TEXT PRIMARY KEY, free_at REAL NOT NULL);   -- (emulated disks only)
CREATE TABLE IF NOT EXISTS disk_ops (    -- log of every emulated disk operation
    key BLOB, site TEXT, op TEXT,        -- op: write or read
    booked_at REAL, starts_at REAL,      -- when it was booked / when the disk starts on it
    done_at REAL);                       -- when the chunk is written / read
CREATE TABLE IF NOT EXISTS transfers (   -- log of every emulated transfer
    key BLOB, src TEXT, dst TEXT, bytes INTEGER, trigger TEXT,
    requested_at REAL, departs_at REAL,
    visible_at REAL,                     -- arrival at dst (with a disk, it is then written there: disk_ops)
    ready_at REAL);                      -- when the chunk was written to the pool (NULL: not yet)
CREATE TABLE IF NOT EXISTS evictions (   -- log of every eviction: which site dropped which chunk, when
    key BLOB, site TEXT, at REAL);
CREATE TABLE IF NOT EXISTS waits (       -- per request: how long it waited for chunks (network or store)
    site TEXT, req_id TEXT, first_wait_at REAL, wait_until REAL, chunks INTEGER,
    PRIMARY KEY (site, req_id));
CREATE TABLE IF NOT EXISTS loads (       -- per load from the pool (vLLM may split a request's into several)
    site TEXT, req_id TEXT, job_id INTEGER,
    chunks INTEGER,                      -- chunks vLLM asked for
    loaded INTEGER,                      -- chunks copied (fewer: evicted since the lookup, or checksum mismatch)
    submitted_at REAL,                   -- vLLM handed the load to the pool tier
    copy_started_at REAL, copied_at REAL, -- the copy pool -> CPU tier ran (NULL: nothing to copy)
    reported_at REAL);                   -- the tier told vLLM it was done (vLLM then copies CPU -> GPU)
"""
POOL_FORMAT = 10  # bump when SCHEMA changes, so an old pool is rejected instead of misread
MODES = ("instant", "continuous", "on_demand")


def checksum(data):
    return zlib.crc32(data)


def network_config(mode="instant", bandwidth=None, latency=0.0, links=None, disk=None, virtual=()):
    """Validated network settings. The default link: mode, bandwidth (bytes/s) and latency (s); links
    overrides them per direction, {"siteA->siteB": {"mode": ..., "bandwidth": ..., "latency": ..., "type": ...}}
    (unset fields: the default's). A link of type "physical", or of mode "instant", has no emulated delay
    (no bandwidth or latency; "instant" is "on_demand" without delay); any other link needs a positive
    bandwidth ("type" is then only a label, e.g. "nvlink"). disk: every site's emulated disk,
    {"read_bandwidth": bytes/s, "write_bandwidth": bytes/s, "latency": s per operation}, or None (no disk).
    virtual: names of virtual sites (see the module docstring)."""
    default = link_settings("default", {"mode": mode, "bandwidth": bandwidth, "latency": latency})
    config = {"default": default, "links": {}, "virtual": sorted(virtual)}
    for name, params in (links or {}).items():
        if "->" not in name:
            raise ValueError(f"link {name!r} must be written as 'src->dst'")
        delay = {} if params.get("type") == "physical" or params.get("mode") == "instant" else \
            {"bandwidth": default["bandwidth"], "latency": default["latency"]}
        inherited = {"mode": default["mode"], **delay}
        config["links"][name] = link_settings(name, {**inherited, **params})
    if disk is not None:
        config["disk"] = disk_settings(**disk)
    return config


def link_settings(name, params):
    """One direction of a link: {"mode": "continuous" | "on_demand", "bandwidth": bytes/s or None (no
    emulated delay), "latency": s} (and "type", if given)."""
    mode, kind = params.get("mode") or "on_demand", params.get("type")
    if mode not in MODES:
        raise ValueError(f"unknown transfer mode {mode!r} for {name}; choose one of {MODES}")
    if mode == "instant" or kind == "physical":
        if kind == "physical" and (params.get("bandwidth") is not None or params.get("latency")):
            raise ValueError(f"{name}: a physical link has no emulated bandwidth or latency (it uses the real path)")
        settings = {"mode": "on_demand" if mode == "instant" else mode, "bandwidth": None, "latency": 0.0}
    else:
        bandwidth, latency = params.get("bandwidth"), float(params.get("latency") or 0.0)
        if bandwidth is None or not float(bandwidth) > 0:
            raise ValueError(f"{mode} mode needs a positive bandwidth (bytes/s) for {name} (or type physical)")
        if latency < 0:
            raise ValueError(f"latency must be >= 0 for {name}")
        settings = {"mode": mode, "bandwidth": float(bandwidth), "latency": latency}
    return {**settings, **({"type": kind} if kind else {})}


def disk_settings(read_bandwidth, write_bandwidth, latency=0.0):
    disk = {"read_bandwidth": float(read_bandwidth), "write_bandwidth": float(write_bandwidth),
            "latency": float(latency)}
    if not (disk["read_bandwidth"] > 0 and disk["write_bandwidth"] > 0 and disk["latency"] >= 0):
        raise ValueError(f"a disk needs positive read and write bandwidths (bytes/s) and a latency >= 0: {disk}")
    return disk


class KVPool:
    def __init__(self, name, layout, network=None, directory="/dev/shm", clock=time.time):
        """layout: dict describing one chunk; must include "slot_bytes". network: result of
        network_config() (default instant). layout=None opens an existing pool whatever its layout
        and network. The pool has no room until sites join with register_site()."""
        self.db_path = os.path.join(directory, f"{name}.db")
        self.data_path = os.path.join(directory, f"{name}.data")
        self.clock = clock                 # replaceable in tests
        self._local = threading.local()    # one SQLite connection per thread
        self._connections = []             # all of them, for close()
        self._map_lock = threading.Lock()
        if layout is not None:
            layout = {**layout, "pool_format": POOL_FORMAT}
            network = network or network_config()

        try:
            self._open(name, directory, layout, network)
        except BaseException:
            self.close()
            raise

    def _open(self, name, directory, layout, network):
        """Create the pool, or check that the existing one matches layout and network."""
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
                os.close(os.open(self.data_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600))   # empty
                db.executemany("INSERT INTO meta VALUES (?, ?)",
                               [("layout", json.dumps(layout, sort_keys=True)),
                                ("network", json.dumps(network, sort_keys=True)), ("num_slots", "0")])
            else:
                for what, mine in [("chunk layout", layout), ("network settings", network)]:
                    theirs = json.loads(stored["layout" if what == "chunk layout" else "network"])
                    if theirs != mine:
                        diff = {k: (theirs.get(k), mine.get(k)) for k in theirs.keys() | mine.keys()
                                if theirs.get(k) != mine.get(k)}
                        raise ValueError(f"KV pool {name!r} has different {what} (pool, this instance): {diff}. "
                                         f"Use another pool name or delete {self.db_path} and {self.data_path}.")

        self.layout, self.network = layout, network
        self.slot_bytes = layout["slot_bytes"]
        self.stores_data = layout.get("stores_data", True)   # False: an index-only pool
        self.disk = network.get("disk")                       # None: no emulated disks
        self.virtual = set(network.get("virtual", ()))        # virtual sites (receive only)
        self._map()

    # ---- sites ----

    def register_site(self, site, capacity_bytes):
        """Join the pool with room for capacity_bytes of chunks at this site (its own host memory or
        disk), or unlimited room (capacity_bytes None; only in an index-only pool). Registering an
        existing site again is fine with the same capacity. Returns the capacity in chunks (None: unlimited)."""
        if site in self.virtual:
            raise ValueError(f"{site!r} is a virtual site in this pool's network: it cannot join with an instance")
        if capacity_bytes is None and self.stores_data:
            raise ValueError("unlimited room needs an index-only pool (KV_POOL_BYTES=unlimited on every instance)")
        capacity = None if capacity_bytes is None else int(capacity_bytes) // self.slot_bytes
        with self._transaction() as db:
            row = db.execute("SELECT capacity FROM sites WHERE site = ?", (site,)).fetchone()
            if row is not None:
                if row[0] != capacity:
                    raise ValueError(f"site {site!r} is already in the pool with {row[0]} chunks of room, not "
                                     f"{capacity}; use the same size, another site name, or a new pool")
                return capacity
            if capacity is None:
                db.execute("INSERT INTO sites (site, joined_at) VALUES (?, ?)", (site, self.clock()))
                return None
            if capacity < 1:
                raise ValueError(f"capacity of {capacity_bytes} B for site {site!r} is smaller than one chunk "
                                 f"({self.slot_bytes} B)")
            if not self.stores_data:   # no slots to set aside
                db.execute("INSERT INTO sites (site, joined_at, capacity) VALUES (?, ?, ?)",
                           (site, self.clock(), capacity))
                return capacity
            first = int(db.execute("SELECT value FROM meta WHERE name = 'num_slots'").fetchone()[0])
            self._grow_data_file((first + capacity) * self.slot_bytes)   # first: fails if it does not fit
            db.execute("INSERT INTO sites (site, joined_at, capacity) VALUES (?, ?, ?)", (site, self.clock(), capacity))
            db.executemany("INSERT INTO free_slots VALUES (?)", ((s,) for s in range(first, first + capacity)))
            db.execute("UPDATE meta SET value = ? WHERE name = 'num_slots'", (str(first + capacity),))
        self._map()
        return capacity

    def slot(self, index):
        """The bytes of one slot (a writable numpy view)."""
        if index >= len(self._slots):   # another process added sites since this one mapped the file
            self._map()
        return self._slots[index]

    # ---- chunks (each operation is one transaction; safe across threads and processes) ----

    def reserve(self, keys, owner):
        """Start storing chunks at site `owner`: allocates slots for the keys not yet in the pool (slot
        None in an index-only pool),
        evicting the owner's least-recently-used holdings if it is out of room. Returns {key: slot}
        for the keys reserved; their data must be written, then mark_ready() or release() called.
        Keys already in the pool are not stored again, but `owner` now holds them too (it has just
        computed them itself) if it has room. The reserved chunks start streaming now to every other
        site (registered or virtual) whose link from `owner` is continuous."""
        now = self.clock()
        reserved = {}
        with self._transaction() as db:
            self._capacity(db, owner)   # must be registered
            sites = [site for (site,) in db.execute("SELECT site FROM sites WHERE site != ?", (owner,))]
            sites = [site for site in sites + sorted(self.virtual) if self.link(owner, site)["mode"] == "continuous"]
            for key in dict.fromkeys(keys):
                if db.execute("SELECT 1 FROM chunks WHERE key = ?", (key,)).fetchone():
                    self._hold(db, key, owner, now)
                    continue
                if not self._make_room(db, owner, now):
                    continue   # owner's room is full of chunks it cannot evict: not stored
                slot = None   # (an index-only pool stores no bytes)
                if self.stores_data:
                    row = db.execute("DELETE FROM free_slots WHERE slot = (SELECT MIN(slot) FROM free_slots) "
                                     "RETURNING slot").fetchone()
                    if row is None:   # impossible while every used slot is held by a site within its capacity
                        raise RuntimeError("KV pool has no free slot although the site has room; see check()")
                    slot = row[0]
                db.execute("INSERT INTO chunks (key, slot, owner, reserved_at) VALUES (?, ?, ?, ?)",
                           (key, slot, owner, now))
                self._add_holding(db, key, owner, now, self._disk_op(db, key, owner, "write", now, now), now)
                reserved[key] = slot
                for site in sites:
                    self._send(db, key, site, "stream", now)
        return reserved

    def mark_ready(self, keys, checksums=None):
        """checksums: optional {key: checksum(chunk bytes)}, recorded for later verification."""
        now = self.clock()
        checksums = checksums or {}
        with self._transaction() as db:
            db.executemany("UPDATE chunks SET ready = 1, checksum = ?, stored_at = ? WHERE key = ?",
                           ((checksums.get(k), now, k) for k in keys))
            db.executemany("UPDATE holdings SET last_used = ? WHERE key = ? AND site = "
                           "(SELECT owner FROM chunks WHERE key = ?)", ((now, k, k) for k in keys))
            db.executemany("UPDATE transfers SET ready_at = ? WHERE key = ? AND ready_at IS NULL",
                           ((now, k) for k in keys))

    def release(self, keys):
        """Undo reserve() for chunks whose data could not be written: removed from every site."""
        with self._transaction() as db:
            for key in keys:
                for (site,) in db.execute("SELECT site FROM holdings WHERE key = ?", (key,)).fetchall():
                    self._drop(db, key, site)

    def pin(self, keys, site):
        """Protect ready chunks that `site` holds from eviction at `site` while it reads them.
        Returns {key: slot} for those keys; call unpin() with the same keys and site afterwards."""
        now = self.clock()
        pinned = {}
        with self._transaction() as db:
            for key in keys:   # (one primary-key lookup each: this runs on vLLM's scheduler thread)
                ready = db.execute("SELECT slot FROM chunks WHERE key = ? AND ready = 1", (key,)).fetchone()
                if ready is not None and db.execute("UPDATE holdings SET pins = pins + 1, last_used = ? "
                                                    "WHERE key = ? AND site = ? RETURNING key",
                                                    (now, key, site)).fetchone() is not None:
                    pinned[key] = ready[0]
        return pinned

    def unpin(self, keys, site):
        with self._transaction() as db:
            db.executemany("UPDATE holdings SET pins = pins - 1 WHERE key = ? AND site = ? AND pins > 0",
                           ((k, site) for k in keys))

    def recorded_checksums(self, keys):
        rows = self._db().execute(f"SELECT key, checksum FROM chunks WHERE key IN ({','.join('?' * len(keys))})",
                                  list(keys)).fetchall()
        return dict(rows)

    def verify(self):
        """Recompute the checksum of every ready chunk that has one. Returns (checked, list of bad keys)."""
        rows = self._db().execute("SELECT key, slot, checksum FROM chunks "
                                  "WHERE ready = 1 AND checksum IS NOT NULL").fetchall()
        bad = [key for key, slot, crc in rows if checksum(self.slot(slot)) != crc]
        return len(rows), bad

    def stats(self):
        db = self._db()
        sites = {site: {"capacity_chunks": capacity, "held_chunks": held}
                 for site, capacity, held in db.execute(
                     "SELECT site, capacity, (SELECT COUNT(*) FROM holdings h WHERE h.site = s.site) FROM sites s")}
        return {"num_slots": int(db.execute("SELECT value FROM meta WHERE name = 'num_slots'").fetchone()[0]),
                "ready_chunks": db.execute("SELECT COUNT(*) FROM chunks WHERE ready = 1").fetchone()[0],
                "slot_bytes": self.slot_bytes, "sites": sites}

    def check(self):
        """Consistency of the index; returns a list of problems (empty if all is well)."""
        db = self._db()
        q = lambda sql: db.execute(sql).fetchall()   # noqa: E731
        num_slots = int(q("SELECT value FROM meta WHERE name = 'num_slots'")[0][0])
        problems = [f"site {s} holds {n} chunks but has room for {c}" for s, n, c in q(
            "SELECT s.site, COUNT(h.key), s.capacity FROM sites s JOIN holdings h ON h.site = s.site "
            "GROUP BY s.site HAVING COUNT(h.key) > s.capacity")]
        problems += [f"chunk {k!r} is held by no site" for (k,) in q(
            "SELECT key FROM chunks WHERE key NOT IN (SELECT key FROM holdings)")]
        problems += [f"holding of missing chunk {k!r} at {s}" for k, s in q(
            "SELECT key, site FROM holdings WHERE key NOT IN (SELECT key FROM chunks)")]
        problems += [f"holding at unregistered site {s}" for (s,) in q(
            "SELECT DISTINCT site FROM holdings WHERE site NOT IN (SELECT site FROM sites)")]
        problems += [f"negative pins on {k!r} at {s}" for k, s in q("SELECT key, site FROM holdings WHERE pins < 0")]
        problems += [f"{k!r} loadable at {s} before it got there" for k, s in q(
            "SELECT key, site FROM holdings WHERE visible_at < arrived_at")]
        problems += [f"site {s} counts {held} holdings but has {n}" for s, held, n in q(
            "SELECT s.site, s.held, (SELECT COUNT(*) FROM holdings h WHERE h.site = s.site) FROM sites s "
            "WHERE s.held != (SELECT COUNT(*) FROM holdings h WHERE h.site = s.site)")]
        if not self.stores_data:
            if q("SELECT 1 FROM chunks WHERE slot IS NOT NULL"):
                problems.append("index-only pool with a slot")
            return problems
        used = [s for (s,) in q("SELECT slot FROM chunks")] + [s for (s,) in q("SELECT slot FROM free_slots")]
        if sorted(used) != list(range(num_slots)):
            problems.append(f"slots in use + free slots != the {num_slots} slots of the pool")
        if num_slots != q("SELECT COALESCE(SUM(capacity), 0) FROM sites")[0][0]:
            problems.append("number of slots != sum of the sites' capacities")
        if os.path.getsize(self.data_path) < num_slots * self.slot_bytes:
            problems.append("data file smaller than the pool")
        return problems

    # ---- network ----

    def availability(self, key, site):
        """What `site` knows about a chunk, or None if it is not in the pool. Returns
        (owner, ready, arrives_at, ready_at, reserved_at):
          ready       whether the chunk is completely written (only then can it be loaded)
          arrives_at  when `site` has it (stored or computed it, or its arrival over the network);
                      None if `site` does not hold it and it has not been sent there
          ready_at    when it was written (None if not yet)
        The chunk is usable at `site` once ready, at max(arrives_at, ready_at)."""
        row = self._db().execute(
            "SELECT owner, ready, (SELECT visible_at FROM holdings WHERE key = ? AND site = ?), stored_at, reserved_at "
            "FROM chunks WHERE key = ?", (key, site, key)).fetchone()
        if row is None:
            return None
        owner, ready, arrives_at, ready_at, reserved_at = row
        return owner, bool(ready), arrives_at, ready_at, reserved_at

    def request_transfer(self, key, dst, trigger, on_demand_only=False):
        """Send a chunk to `dst` now unless it is already there or on its way. Works for chunks still
        being written: the emulated transfer overlaps the write. Returns when it arrives over the
        network (visible_at), or None if the chunk is not in the pool, dst has no room for it, or (with
        on_demand_only: a lookup) the link it would come over is continuous: it would have been streamed."""
        now = self.clock()
        with self._transaction() as db:
            self._capacity(db, dst)   # must be registered
            source = self._source(db, key)
            if source is None:
                return None
            if on_demand_only and self.link(source[0], dst)["mode"] == "continuous":
                there = db.execute("SELECT visible_at FROM holdings WHERE key = ? AND site = ?", (key, dst)).fetchone()
                return there[0] if there else None
            return self._send(db, key, dst, trigger, now)

    def send_chunks(self, keys, dst, trigger, prefer=None):
        """Send these chunks to `dst` (meant for virtual sites: a session leaving for one), in order,
        from `prefer` where it holds them. Chunks already there or on their way are not sent again.
        Returns (when the last one arrives (None if none is there or on its way), chunks sent now,
        chunks already there or on their way, chunks not in the pool)."""
        now = self.clock()
        last, sent, already, missing = None, 0, 0, 0
        with self._transaction() as db:
            for key in keys:
                table = "virtual_holdings" if dst in self.virtual else "holdings"
                there = db.execute(f"SELECT arrived_at FROM {table} WHERE key = ? AND site = ?", (key, dst)).fetchone()
                arrives = there[0] if there else self._send(db, key, dst, trigger, now, prefer)
                if arrives is None:
                    missing += 1
                    continue
                already, sent = already + bool(there), sent + (not there)
                last = arrives if last is None else max(last, arrives)
        return last, sent, already, missing

    def record_request(self, site, req_id, keys):
        """A finished request's context: its chunk keys, in token order (see `requests`)."""
        with self._transaction() as db:
            db.execute("INSERT INTO requests VALUES (?, ?, ?, ?)",
                       (site, req_id, self.clock(), json.dumps([k.hex() for k in keys])))

    def request_keys(self, req_id_part):
        """The keys of the latest finished request whose vLLM id contains req_id_part (vLLM wraps the
        X-Request-Id), and the site it ran at: (site, [keys]), or None."""
        row = self._db().execute("SELECT site, keys FROM requests WHERE instr(req_id, ?) > 0 "
                                 "ORDER BY finished_at DESC LIMIT 1", (req_id_part,)).fetchone()
        return None if row is None else (row[0], [bytes.fromhex(k) for k in json.loads(row[1])])

    def read(self, key, site, after):
        """Book reading a chunk from `site`'s disk, once it is usable there (`after`: on the disk and
        written to the pool). Returns when it has been read; without disks, `after`."""
        if self.disk is None:
            return after
        now = self.clock()
        with self._transaction() as db:
            return self._disk_op(db, key, site, "read", after, now)

    def link(self, src, dst):
        """The settings of the link src -> dst (see link_settings)."""
        return self.network["links"].get(f"{src}->{dst}", self.network["default"])

    def record_loads(self, rows):
        """rows: (site, req_id, job_id, chunks, loaded, submitted_at, copy_started_at, copied_at, reported_at)"""
        with self._transaction() as db:
            db.executemany("INSERT INTO loads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def record_wait(self, site, req_id, first_wait_at, wait_until, chunks):
        with self._transaction() as db:
            db.execute("INSERT OR REPLACE INTO waits VALUES (?, ?, ?, ?, ?)",
                       (site, req_id, first_wait_at, wait_until, chunks))

    # ---- helpers ----

    def _source(self, db, key, prefer=None):
        """(site, arrived_at) a chunk is sent from: `prefer` if it holds it, else its owner if it still
        does, else the site that has had it longest; None if no site holds it."""
        return db.execute("SELECT h.site, h.arrived_at FROM holdings h JOIN chunks c ON c.key = h.key WHERE h.key = ? "
                          "ORDER BY h.site = ? DESC, h.site = c.owner DESC, h.arrived_at LIMIT 1",
                          (key, prefer)).fetchone()

    def _send(self, db, key, dst, trigger, now, prefer=None):
        """Queue one chunk on a link to dst, unless dst already holds it (or it is on its way there);
        returns when it becomes usable at dst (arrived, and with a disk written there), or None if no
        site holds it or dst has no room. Sent from _source(prefer). A virtual dst takes no room and
        has no disk."""
        virtual = dst in self.virtual
        existing = db.execute(f"SELECT {'arrived_at FROM virtual_holdings' if virtual else 'visible_at FROM holdings'} "
                              "WHERE key = ? AND site = ?", (key, dst)).fetchone()
        if existing:
            return existing[0]
        source = self._source(db, key, prefer)
        if source is None or not (virtual or self._make_room(db, dst, now)):
            return None
        src, src_arrived = source
        link = self.link(src, dst)
        departs = max(now, src_arrived)   # (a relaying site must have it first)
        if link["bandwidth"] is None:     # no emulated delay: the real copies are all there is
            arrives = departs
        else:
            row = db.execute("SELECT free_at FROM links WHERE src = ? AND dst = ?", (src, dst)).fetchone()
            departs = max(departs, row[0] if row else now)
            sent = departs + self.slot_bytes / link["bandwidth"]
            arrives = sent + link["latency"]
            db.execute("INSERT OR REPLACE INTO links VALUES (?, ?, ?)", (src, dst, sent))
        ready_at = db.execute("SELECT stored_at FROM chunks WHERE key = ? AND ready = 1", (key,)).fetchone()
        if virtual:
            visible = arrives
            db.execute("INSERT INTO virtual_holdings VALUES (?, ?, ?)", (key, dst, arrives))
        else:
            visible = self._disk_op(db, key, dst, "write", arrives, now)
            self._add_holding(db, key, dst, arrives, visible, now)
        db.execute("INSERT INTO transfers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (key, src, dst, self.slot_bytes, trigger, now, departs, arrives, ready_at[0] if ready_at else None))
        return visible

    def _hold(self, db, key, site, now):
        """`site` has the chunk now (it computed it itself): usable once written to its disk (at once
        without disks), or sooner if it was already there or on its way. Returns False if the site has
        no room for it."""
        row = db.execute("SELECT visible_at FROM holdings WHERE key = ? AND site = ?", (key, site)).fetchone()
        if row is not None and row[0] <= now:   # already usable here
            db.execute("UPDATE holdings SET arrived_at = MIN(arrived_at, ?), last_used = ? WHERE key = ? AND site = ?",
                       (now, now, key, site))
            return True
        if row is None and not self._make_room(db, site, now):
            return False
        written = self._disk_op(db, key, site, "write", now, now)
        if row is None:
            self._add_holding(db, key, site, now, written, now)
        else:   # on its way: whichever comes first
            db.execute("UPDATE holdings SET arrived_at = MIN(arrived_at, ?), visible_at = MIN(visible_at, ?), "
                       "last_used = ? WHERE key = ? AND site = ?", (now, written, now, key, site))
        return True

    def _disk_op(self, db, key, site, op, there_at, now):
        """Book a write or read of a chunk on `site`'s disk; the chunk is there (arrived, or written) at
        `there_at`. Returns when the operation is done; without disks, `there_at`. The disk starts on it
        once it has finished what was booked before; it is busy for chunk bytes / bandwidth, and the
        operation is done that long after it starts or after the chunk is there, whichever is later,
        plus the disk's latency."""
        if self.disk is None:
            return there_at
        busy = self.slot_bytes / self.disk[f"{op}_bandwidth"]
        row = db.execute("SELECT free_at FROM disks WHERE site = ?", (site,)).fetchone()
        starts = max(now, row[0] if row else now)
        done = max(starts, there_at) + busy + self.disk["latency"]
        db.execute("INSERT OR REPLACE INTO disks VALUES (?, ?)", (site, starts + busy))
        db.execute("INSERT INTO disk_ops VALUES (?, ?, ?, ?, ?, ?)", (key, site, op, now, starts, done))
        return done

    def _capacity(self, db, site):
        row = db.execute("SELECT capacity FROM sites WHERE site = ?", (site,)).fetchone()
        if row is None:
            raise ValueError(f"site {site!r} has not joined the pool (register_site)")
        return row[0]

    def _make_room(self, db, site, now):
        """Ensure `site` can hold one more chunk, evicting its least-recently-used holding that it is
        not reading and not still writing itself (a copy it is receiving can go). Returns False if
        there is no such holding."""
        held, capacity = db.execute("SELECT held, capacity FROM sites WHERE site = ?", (site,)).fetchone()
        if capacity is None or held < capacity:   # (a running count: counting the holdings would get slow as the pool grows)
            return True
        victim = db.execute("SELECT h.key FROM holdings h JOIN chunks c ON c.key = h.key "
                            "WHERE h.site = ? AND h.pins = 0 AND (c.ready = 1 OR c.owner != h.site) "
                            "ORDER BY h.last_used LIMIT 1",
                            (site,)).fetchone()
        if victim is None:
            return False
        self._drop(db, victim[0], site)
        db.execute("INSERT INTO evictions VALUES (?, ?, ?)", (victim[0], site, now))
        return True

    def _add_holding(self, db, key, site, arrived_at, visible_at, now):
        db.execute("INSERT INTO holdings (key, site, arrived_at, visible_at, last_used) VALUES (?, ?, ?, ?, ?)",
                   (key, site, arrived_at, visible_at, now))
        db.execute("UPDATE sites SET held = held + 1 WHERE site = ?", (site,))

    def _drop(self, db, key, site):
        """`site` no longer holds the chunk; the slot is freed once no site holds it."""
        if db.execute("DELETE FROM holdings WHERE key = ? AND site = ? RETURNING key", (key, site)).fetchone():
            db.execute("UPDATE sites SET held = held - 1 WHERE site = ?", (site,))
        if not db.execute("SELECT 1 FROM holdings WHERE key = ?", (key,)).fetchone():
            slot = db.execute("DELETE FROM chunks WHERE key = ? RETURNING slot", (key,)).fetchone()
            if slot is not None and slot[0] is not None:
                db.execute("INSERT INTO free_slots VALUES (?)", slot)

    def close(self):
        """Close the database connections of every thread (when no thread uses the pool anymore)."""
        for db in self._connections:
            db.close()
        self._connections = []
        self._local = threading.local()

    def _db(self):
        if not hasattr(self._local, "db"):
            db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None,
                                 check_same_thread=False)   # used by one thread; close() may run in another
            db.execute("PRAGMA synchronous = OFF")   # the pool lives in RAM anyway
            self._use_wal(db)
            self._local.db = db
            self._connections.append(db)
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

    def _grow_data_file(self, size):
        # tmpfs files are sparse: memory is taken as slots are written, so a pool that does not fit
        # would only fail later, when a write finds no memory. Check the part not yet backed by memory.
        directory = os.path.dirname(self.data_path)
        stat, free = os.stat(self.data_path), os.statvfs(directory)
        missing = size - stat.st_blocks * 512
        if free.f_bavail * free.f_frsize < missing:
            raise ValueError(f"pool of {size / 2**30:.1f} GiB does not fit in {directory} "
                             f"({free.f_bavail * free.f_frsize / 2**30:.1f} GiB free). This pool keeps the KV bytes "
                             f"in memory because it has no emulated disk; with one (KV_DISK=1, or \"disk\" in the "
                             f"topology file with launch_cluster.sh) or with KV_POOL_BYTES=unlimited it keeps none. "
                             f"Otherwise lower the sites' capacities (KV_POOL_BYTES) or request more memory for the job")
        fd = os.open(self.data_path, os.O_RDWR)
        try:
            os.ftruncate(fd, size)
        finally:
            os.close(fd)

    def _map(self):
        """Memory-map the whole data file (again, if it grew). Views handed out earlier stay valid."""
        with self._map_lock:
            fd = os.open(self.data_path, os.O_RDWR)
            try:
                num_slots = os.fstat(fd).st_size // self.slot_bytes
                if num_slots == 0:
                    self._slots = np.empty((0, self.slot_bytes), dtype=np.uint8)
                elif not hasattr(self, "_slots") or num_slots > len(self._slots):
                    mapped = mmap.mmap(fd, num_slots * self.slot_bytes)
                    self._slots = np.frombuffer(mapped, dtype=np.uint8).reshape(num_slots, self.slot_bytes)
            finally:
                os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "verify":
        sys.exit(__doc__)
    pool = KVPool(sys.argv[2], layout=None)
    checked, bad = pool.verify()
    problems = pool.check()
    stats = pool.stats()
    print(f"pool {sys.argv[2]!r}: {stats['ready_chunks']} chunks, {checked} with checksums, {len(bad)} corrupted")
    for site, s in stats["sites"].items():
        room = "unlimited" if s["capacity_chunks"] is None else s["capacity_chunks"]
        print(f"  site {site}: holds {s['held_chunks']} of {room} chunks")
    for problem in problems:
        print(f"  INCONSISTENT: {problem}")
    sys.exit(1 if bad or problems else 0)
