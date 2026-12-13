"""Routing policies: which worker (GPU instance) each session, turn and call runs on.

A policy is a subclass of Router, registered with @register, with a `name` (its --policy value). Every
.py file in this folder is imported at start-up, so a new policy is one new file here:

    from policies import Router, register

    @register
    class Emptiest(Router):
        name = "emptiest"                                # --policy emptiest

        def route_session(self, session, state):         # required: a new session's first turn
            return min(state.workers, key=lambda w: len(w.sessions)).index

        def route_turn(self, session, turn, state):      # optional: each later turn (--migrate turn or call)
            return session.worker                        # (this is the default: stay)

        def route_call(self, session, call, state):      # optional: each later call of a turn (--migrate call)
            return session.worker                        # (the default)

        @classmethod
        def add_arguments(cls, parser):                  # optional: the policy's own command-line options
            parser.add_argument("--emptiest-x", type=float, default=1.0)

Decisions. route_session returns a worker index (new sessions only go to GPUs). route_turn and route_call
return a worker index, or the name of a virtual location (a location without GPUs): the session's KV is
then sent there and the session ends for good (see "Virtual locations" in replay.py). By default a policy
only places sessions: route_turn is called only with --migrate turn or call, and route_call only with
--migrate call; a policy that overrides neither never migrates (--migrate is refused for it).
A policy can also tell any session to leave for a virtual location at any decision, with
state.leave(session, location) (needs --migrate): its KV starts copying there at once, in the background
(the context of its last finished call), while it finishes its call or tool time; it leaves at its next
routing point (with --migrate call: its next call; with --migrate turn: its next turn; at once if it is
between turns), sending only the chunks not there yet. Answering a virtual location from route_turn or
route_call instead leaves at that point, with no copying ahead.
self.args has every command-line argument (the policy's own too) and self.rng a random stream of the
policy's own (seeded by --seed).

What a decision sees (`state`, a Cluster; read it, don't change it):
  state.now                time of the decision (Unix s); state.start: the run's start
  state.workers            [Worker], by index
  state.locations          {name: Location}, virtual ones included
  state.sessions           {index: Session}, every live session (one being placed too: on no worker yet)
  state.window_s           --power-window (s)
  state.virtual            names of the virtual locations
  state.leave(session, location)   tell a session to leave (above)
Worker: index, url, port, location, site, gpu (with --topology), sessions ({index: Session} assigned here,
  between turns too), active_sessions (in a turn), calls_in_flight, waiting_calls (sent, no token yet),
  active_context_tokens, power_w (mean power of its card over each of the last 3 complete windows of
  --power-window s since the run's start, oldest first; None without samples), metrics (its latest
  GPU/vLLM sample: power_w, kv_cache_usage_pct, requests_running, requests_waiting, ... from
  gpu_<PORT>.csv; {} without one). A MIG slice reports its whole card's power.
Location: name, virtual, workers ([Worker]), power_w (its cards' summed mean power over the same 3
  windows, a card shared by MIG slices counted once), cap_w (its power cap now, or None).
Session: index, session_id, started_at, worker (index; None before placement), location, assigned_at
  (when it came to its current worker), assignments ([(time, worker)]), turn and turn_arrived_at (its
  current or last turn), call (index within the turn, None between turns), status, context_tokens (its
  context: the last prompt plus the tokens generated so far), turns_done, calls_done, leaving (the virtual
  location it was told to leave for, or None), active (status != "think").
  status: "think" (between turns: waiting for its user), "llm_waiting" (a call sent, no token yet: queued,
  loading KV or in prefill), "llm_decoding" (tokens arriving), "tool" (between calls: on a tool).
Turn: session (index), index, context_tokens (its first call's prompt), arrived_at.
Call: session, turn, index (within the turn), prompt_tokens, arrived_at.
At a route_turn decision the session is between turns ("think"); at route_call it is between calls ("tool").
"""
import bisect
import csv
import importlib
import math
import os
import pkgutil
import random
import statistics
import time
from dataclasses import dataclass, field

POLICIES = {}   # name -> Router subclass


class Router:
    """Base class of every policy: see the module docstring."""
    name = None   # the --policy value

    def __init__(self, args):
        self.args = args
        self.rng = random.Random(f"{getattr(args, 'seed', 0)}-policy-{self.name}")

    def route_session(self, session, state):
        """A new session: the worker index for its first turn. Every policy implements this."""
        raise NotImplementedError

    def route_turn(self, session, turn, state):
        """A later turn of the session: a worker index or a virtual location's name. Default: stay."""
        return session.worker

    def route_call(self, session, call, state):
        """A later call within a turn: a worker index or a virtual location's name. Default: stay."""
        return session.worker

    @classmethod
    def add_arguments(cls, parser):
        """Add the policy's own command-line options (shown under its name in --help)."""

    @classmethod
    def migrates(cls):
        """Whether the policy can move sessions (it overrides route_turn or route_call)."""
        return cls.route_turn is not Router.route_turn or cls.route_call is not Router.route_call


def register(cls):
    """Class decorator: make a policy available as --policy <cls.name>."""
    if not (isinstance(cls, type) and issubclass(cls, Router)):
        raise TypeError(f"{cls!r}: a policy must be a subclass of Router")
    if not isinstance(cls.name, str) or not cls.name or not cls.name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"{cls.__name__}: set `name` to the --policy value (letters, digits, '_' or '-')")
    if cls.route_session is Router.route_session:
        raise TypeError(f"policy {cls.name}: route_session must be implemented")
    if cls.name in POLICIES and POLICIES[cls.name] is not cls:
        raise ValueError(f"two policies are named {cls.name!r}: {POLICIES[cls.name].__module__} and {cls.__module__}")
    POLICIES[cls.name] = cls
    return cls


def load():
    """Import every module in this folder (each registers its policies); returns POLICIES."""
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
    return POLICIES


# ---- what a decision sees ----

@dataclass(eq=False)
class Session:
    index: int
    session_id: str
    started_at: float
    worker: int = None
    location: str = None
    assigned_at: float = None
    assignments: list = field(default_factory=list)
    turn: int = None
    turn_arrived_at: float = None
    call: int = None
    status: str = "think"
    context_tokens: int = 0
    turns_done: int = 0
    calls_done: int = 0
    leaving: str = None

    @property
    def active(self):
        return self.status != "think"


@dataclass(frozen=True)
class Turn:
    session: int
    index: int
    context_tokens: int
    arrived_at: float


@dataclass(frozen=True)
class Call:
    session: int
    turn: int
    index: int
    prompt_tokens: int
    arrived_at: float


class Worker:
    def __init__(self, cluster, index, url, location, site=None, gpu=None):
        self.cluster, self.index, self.url, self.location, self.site, self.gpu = cluster, index, url, location, site, gpu
        self.port = int(url.rsplit(":", 1)[1])
        self.sessions = {}

    def _active(self):
        return [s for s in self.sessions.values() if s.active]

    @property
    def active_sessions(self):
        return len(self._active())

    @property
    def calls_in_flight(self):
        return sum(s.status.startswith("llm") for s in self.sessions.values())

    @property
    def waiting_calls(self):
        return sum(s.status == "llm_waiting" for s in self.sessions.values())

    @property
    def active_context_tokens(self):
        return sum(s.context_tokens for s in self._active())

    @property
    def power_w(self):
        return self.cluster.power.windows([[self.port]], self.cluster.now)

    @property
    def metrics(self):
        return self.cluster.power.latest(self.port)

    def __repr__(self):
        return f"Worker({self.index}, {self.location}, {len(self.sessions)} sessions)"


class Location:
    def __init__(self, cluster, name, workers, cap_schedule=None):
        self.cluster, self.name, self.workers = cluster, name, workers
        self.virtual = not workers
        self.cap_schedule = cap_schedule or []   # [(start_s since the run's start, cap_w)]

    @property
    def power_w(self):
        if self.virtual:
            return [None] * 3
        cards = {}
        for w in self.workers:
            cards.setdefault(self.cluster.card_of.get(w.port, w.port), []).append(w.port)
        return self.cluster.power.windows(list(cards.values()), self.cluster.now)

    @property
    def cap_w(self):
        times = [t for t, _ in self.cap_schedule]
        i = bisect.bisect_right(times, self.cluster.now - self.cluster.start) - 1
        return self.cap_schedule[i][1] if i >= 0 else None

    def __repr__(self):
        return f"Location({self.name}, {'virtual' if self.virtual else len(self.workers)})"


class Cluster:
    """The state policies see, kept up to date by replay.py as the run goes (see the module docstring)."""

    def __init__(self, instances, virtual=(), start=None, window_s=60.0, out_dir=None, caps=None, card_of=None):
        """instances: [{"url", "location", "site", "gpu"}] (replay.py's config); caps: {location: [(t, W)]};
        card_of: {port: card} (cap_compliance.cards_of)."""
        self.start = time.time() if start is None else start
        self.window_s, self.card_of = window_s, card_of or {}
        self.workers = [Worker(self, i, x["url"], x["location"], x.get("site"), x.get("gpu"))
                        for i, x in enumerate(instances)]
        names = list(dict.fromkeys([w.location for w in self.workers] + list(virtual)))
        self.locations = {n: Location(self, n, [w for w in self.workers if w.location == n], (caps or {}).get(n))
                          for n in names}
        self.virtual = [n for n, loc in self.locations.items() if loc.virtual]
        self.sessions = {}
        self.on_leave = None   # set by replay.py: on_leave(session index, location)
        self.power = PowerReader(out_dir, [w.port for w in self.workers], self.start, window_s)

    @property
    def now(self):
        return time.time()

    def leave(self, session, location):
        """Tell `session` to leave for the virtual location `location` (see the module docstring)."""
        if location not in self.virtual:
            raise ValueError(f"{location!r} is not a virtual location: {self.virtual}")
        if self.on_leave is None:
            raise RuntimeError("sessions can only be told to leave during a replay")
        self.on_leave(session.index, location)

    # -- bookkeeping, called by replay.py --
    def add_session(self, index, session_id):
        session = self.sessions[index] = Session(index, session_id, self.now)
        return session

    def assign(self, session, worker):
        if session.worker is not None:
            self.workers[session.worker].sessions.pop(session.index, None)
        session.worker, session.location, session.assigned_at = worker, self.workers[worker].location, self.now
        session.assignments.append((session.assigned_at, worker))
        self.workers[worker].sessions[session.index] = session

    def turn_arrived(self, session, turn, context_tokens):
        session.turn, session.turn_arrived_at, session.call = turn, self.now, None
        return Turn(session.index, turn, context_tokens, session.turn_arrived_at)

    def call_arrived(self, session, call, prompt_tokens):
        return Call(session.index, session.turn, call, prompt_tokens, self.now)

    def call_sent(self, session, call, prompt_tokens):
        session.call, session.status, session.context_tokens = call, "llm_waiting", prompt_tokens

    def tokens_received(self, session, n):
        session.status = "llm_decoding"
        session.context_tokens += n

    def call_done(self, session):
        session.status = "tool"
        session.calls_done += 1

    def turn_ended(self, session):
        session.status, session.call = "think", None
        session.turns_done += 1

    def remove(self, session):
        if session.worker is not None:
            self.workers[session.worker].sessions.pop(session.index, None)
        self.sessions.pop(session.index, None)


class PowerReader:
    """Reads the samplers' gpu_<PORT>.csv files as they grow (missing files: no samples)."""

    def __init__(self, out_dir, ports, start, window_s):
        self.paths = {p: os.path.join(out_dir, f"gpu_{p}.csv") if out_dir else None for p in ports}
        self.start, self.window_s = start, window_s
        self.offset = dict.fromkeys(ports, 0)
        self.header = dict.fromkeys(ports)
        self.samples = {p: [] for p in ports}   # (time, W), recent ones only
        self.last = {p: {} for p in ports}

    def refresh(self, port):
        """Read the lines added since the last call. In bytes: gpu_sampler.py's csv.writer ends lines with
        \r\n, and text mode would drop the \r and lose track of the file position. A line still being
        written waits for the next call; a line with the wrong number of fields is skipped."""
        path = self.paths[port]
        if not path or not os.path.exists(path):
            return
        with open(path, "rb") as f:
            f.seek(self.offset[port])
            data = f.read()
        end = data.rfind(b"\n") + 1          # (complete lines only)
        self.offset[port] += end
        rows = list(csv.reader(line.decode(errors="replace").rstrip("\r") for line in data[:end].split(b"\n")[:-1]))
        if self.header[port] is None and rows:
            self.header[port] = rows.pop(0)
        for row in rows:
            if len(row) != len(self.header[port]):
                continue
            parsed = {k: _number(v) for k, v in zip(self.header[port], row)}
            self.last[port] = parsed
            if parsed.get("time") is not None and parsed.get("power_w") is not None:
                self.samples[port].append((parsed["time"], parsed["power_w"]))
        oldest = time.time() - 4 * self.window_s   # (only the last windows are ever asked for)
        self.samples[port] = [s for s in self.samples[port] if s[0] >= oldest]

    def latest(self, port):
        self.refresh(port)
        return self.last[port]

    def windows(self, cards, now, count=3):
        """Mean power summed over `cards` (each a list of ports whose samples measure the same card) for each
        of the last `count` complete windows before `now`, oldest first; None where a card has no samples."""
        for ports in cards:
            for port in ports:
                self.refresh(port)
        current = math.floor((now - self.start) / self.window_s)   # (the window still running: not complete)
        result = []
        for k in range(current - count, current):
            t0, t1 = self.start + k * self.window_s, self.start + (k + 1) * self.window_s
            means = []
            for ports in cards:
                inside = [w for p in ports for t, w in self.samples[p] if t0 <= t < t1]
                means.append(statistics.mean(inside) if inside and k >= 0 else None)
            result.append(None if None in means else sum(means))
        return result


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def policy_arguments(parser):
    """Add every registered policy's own options to parser, one group per policy."""
    for name, cls in sorted(POLICIES.items()):
        group = parser.add_argument_group(f"--policy {name}")
        cls.add_arguments(group)


__all__ = ["Router", "register", "load", "POLICIES", "Cluster", "Session", "Turn", "Call", "Worker", "Location",
           "policy_arguments"]
