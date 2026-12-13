"""Trace-driven replay of SWE-chat sessions against one or more vLLM instances.

Usage:
    python3 replay/replay.py (--topology FILE | --url http://127.0.0.1:8100 [--url ...]) \
        --trace data/traces.jsonl --out-dir results/run1 --mean-interarrival 60 --duration 3600 \
        [--slots N [--warm-start]] [--sessions FILE] [--policy round_robin|least_loaded [--migrate turn|call]]
        [--on-move wait|recompute] [--power-caps FILE] [--system-prompt FILE]

Sessions start as a Poisson process, each session of the trace at most once, in a shuffled order.
With --slots N, only the first N sessions start that way, one per slot; after that, each new session
takes the place of an earlier one (see start_times): a slot frees up when its session would have ended
if every LLM call took no time (its think and tool times from the trace). So the arrivals depend only
on the trace and the seed, the same for every policy, and about N sessions are live. A session slowed
down by its LLM calls runs past its slot's end, so the live count rises above N: by a steady amount
while the instances keep up, and without bound when they are overloaded (session_start records it).
With --warm-start, the first N sessions start part-way through their lives instead of at their first
turn (see warm_turn), as in a system that has been running for long: from the start, the sessions are
of all ages, so the load is roughly flat instead of growing for hours as every session ages from its
first turn. Each one prefills its context once (nothing of it is cached yet) in its first call: the
run writes a measurement_start event once every one of them has finished its first call (or ended);
measure from there. Their first calls are marked warmup: true in calls.jsonl, so they can be left out
wherever they happen; their later calls hit the cache like any running session's and count as usual.
With --sessions FILE, the sessions come from the list instead of the shuffled trace: exactly the listed
sessions, in the listed order, each from the turn listed for it (default its first; see
read_session_list; replay/sample_sessions.py samples such a list). Everything else is as without it:
they arrive as the Poisson process of --mean-interarrival, or by --slots (with --warm-start), and no
other session starts, even if the list runs out before --duration. Sessions with a start turn above 0
are warm-started as with --warm-start (their first call marked warmup, measurement_start once all of
them have finished it); with --warm-start, which chooses the first N sessions' start turns itself, the
list must leave every start turn at 0. The list is refused unless every session can run as given (see
sessions_from_list).
With one instance, only --policy round_robin.
The run ends at --duration, or earlier if every session has started and finished; if the trace runs out
before --duration, no more sessions start and this is reported (events.jsonl and the end-of-run summary).
Each session replays its turns:
  user prompt -> the original number of LLM calls, each with the recorded prompt/output length
  -> after each call: idle for the recorded tool time (spawning a subagent is a tool call like any
     other: idle until its result came back; the subagent's own LLM calls are not replayed)
  -> wait the recorded user think time -> next prompt.
Prompts are synthetic token IDs. Each agent keeps its own growing token sequence, so prefix-cache
reuse in vLLM matches what a real harness would send. The IDs differ from run to run (--token-salt), so
runs back to back on the same server share nothing in its caches but the --system-prompt prefix. With --system-prompt, every agent's sequence
starts with that text's tokens (prompt lengths stay as recorded), so sessions share that prefix.
--token-scale f multiplies every prompt, cached-prefix and output length by f (default 1 = as recorded),
e.g. to fit long sessions into a small GPU; timing and session structure are unchanged.
--max-context N samples only sessions that fit entirely within N tokens, so none get clipped.

Instances and locations. With --topology FILE (replay/topology.py; launch_cluster.sh starts its instances),
the instances are the topology's GPUs, in file order, grouped by location; with --url, each instance is its
own location, named after its port. A location without GPUs (--topology only) is virtual: a policy can
move sessions there (never place them), and the client then sends them no more requests (below).

Routing. A policy (--policy; one file each in replay/policies/, see policies/__init__.py for writing
one) decides: route_session places each new session (its first turn) on an instance; by default that is
all, every session stays where it was placed. With --migrate turn, the policy's route_turn picks the
instance again at the start of every later turn, for the whole turn; with --migrate call, its route_call
also does before every later call within a turn (the session may move between any two calls). A policy
that overrides neither never migrates (--migrate is refused). A policy moves a session to a virtual
location with state.leave (or by naming it from route_turn / route_call): see "Virtual locations" below.
Every decision sees the whole cluster as it is then: each instance's sessions and their status (between
turns, waiting for or receiving a call's tokens, on a tool), when each was assigned and its turn arrived,
calls in flight, the latest vLLM metrics, and each instance's and location's mean power over the last 3
--power-window windows (from the samplers' gpu_<PORT>.csv), with each location's cap.
Built-in policies:
  round_robin   new sessions: round robin over the instances. Never migrates.
  least_loaded  new sessions, and with --migrate every routing point: the instance with the fewest active
                sessions (in a turn: an LLM call, waiting for one, or on a tool call; not while waiting
                for the user's next turn). Ties: stay put; for a new session, the lowest index. The
                session itself is not counted.
A turn's "context" is the prompt length of its first LLM call: the session's state (KV) the turn
starts from.
A turn on another instance than the session's previous turn "moves" the session. Its KV is then
loaded from the shared pool (--on-move wait; this may wait for the emulated network) or recomputed
(--on-move recompute) by the turn's first call; the turn's later calls find it on their instance.

Virtual locations (with --topology and a shared pool). When a policy tells a session to leave for a
virtual location (state.leave), the context of its last finished call starts copying there at once, in
the background (pre-copy), while it finishes what it is doing. It leaves at its next routing point (with
--migrate call its next call, with --migrate turn its next turn; at once if it is between turns): then
the rest of its KV (the context of its last finished call, as the pool recorded it) is sent there through
the shared pool, exactly as to a real location over the topology's link (chunks already there, pre-copied
or streamed over a continuous link, are not sent again), and the client sends it no more requests: its
later calls count as running at the virtual location.
A virtual_move event records when the last chunk arrives (kv_arrived_at).

Power caps (--power-caps FILE or --power-cap-random): a cap per location (not per instance) over time,
logged as power_cap events (location, cap_w) and in config.json; no policy acts on them. Compliance is
the aggregate mean power of all the location's GPUs over a window: replay/cap_compliance.py.

Outputs in --out-dir:
  config.json    run arguments, model, max_model_len, ...
  calls.jsonl    one line per LLM call: instance, warmup (true for the first call of a warm-started
                 session, --warm-start or a --sessions start turn), moved (true on a call that runs on another instance than the session's
                 call before it: the first call of a moved turn; with --migrate call also any later
                 call that moved),
                 partial (true for a call that did not finish, e.g. aborted at the end of
                 the run: its output_tokens are the tokens it generated until then, counted as they
                 streamed in; null if none came), request_id (vLLM's X-Request-Id, to join with the pool's transfers/waits),
                 latency breakdown, token counts, prefix-cache hits
  events.jsonl   per session: session_start (instance, peak_context_tokens, live_sessions: sessions
                 running, this one included; with --slots also slot and scheduled_at, seconds after
                 the run's start; with --warm-start also first_turn) / turn_start (instance,
                 context_tokens; moved_from on a move). Both also record what the router saw just
                 before placing the turn, per instance: calls_in_flight, active_sessions and
                 active_context_tokens (the sum of the contexts of its active sessions) /
                 migration_end (see below) / turn_end (instance, llm_calls, duration_s) / session_end /
                 session_clipped / session_cut (session_end and session_cut of a session told to leave
                 that could not yet: told_to_leave, told_at, chunks_precopied) / virtual_move (from_instance, from_location, to_location,
                 told_at: when it was told to leave;
                 precopy_at / chunks_precopied / precopy_arrived_at: the background copy started then
                 (the context of its last finished call); request_id: its last call, chunks of its KV:
                 sent now, already there or on their way (pre-copied ones included), missing from the
                 pool; sent_at: when the rest was sent (after `time` by the wait for vLLM to record its
                 last call, at most 2 s); kv_arrived_at: when the last chunk is at the virtual location;
                 transfer_s: from sent_at to then, total_s: from told_at to then; negative if all was
                 there already);
                 per run: measurement_start (--warm-start) /
                 power_cap (location, cap_w: when each location's cap step begins) / sessions_exhausted /
                 run_end
migration_end, one per move (per moved call: turn and call say which): `time` is when the session's KV
became usable at the new instance.
  kv "loaded" (--on-move wait with a shared pool): the end of the moved call's wait for the pool/network
      (the pool's `waits` record for that call, read from --kv-pool-db), or the call's send time if it
      did not have to wait. kv_wait_s / chunks_waited: how long and for how many chunks it waited.
  kv "recomputed" (--on-move recompute, or no pool): the moved call's first token, i.e. prefill done.
  time is null if the moved call failed.
"""
import argparse
import asyncio
import heapq
import json
import math
import os
import random
import shutil
import sqlite3
import sys
import time
import urllib.parse
import uuid

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
import topology  # noqa: E402
import policies  # noqa: E402
from cap_compliance import cards_of  # noqa: E402

VOCAB = (1000, 100_000)   # random prompt tokens come from this ID range (stays clear of special tokens)


def scale_trace(trace, factor):
    """Multiply all token counts of a session by factor. Rounding down keeps each agent's context
    growing monotonically (floor(a + b) >= floor(a) + floor(b)), so prefix reuse is preserved."""
    def scale_calls(calls):
        return [{**c,
                 "prompt_tokens": max(1, math.floor(c["prompt_tokens"] * factor)),
                 "cache_read": math.floor(c["cache_read"] * factor),
                 "output_tokens": max(1, math.floor(c["output_tokens"] * factor))}
                for c in calls]

    def max_context(calls):
        return max(c["prompt_tokens"] + c["output_tokens"] for c in calls)

    turns = []
    for t in trace["turns"]:
        calls = scale_calls(t["calls"])
        turns.append({**t, "calls": calls, "max_context": max_context(calls)})
    return {**trace, "turns": turns}


class JsonlLog:
    def __init__(self, path):
        self.file = open(path, "w")

    def write(self, **record):
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()


class Context:
    """The token sequence a session's agent has built up so far."""

    def __init__(self, rng, shared_prefix):
        self.rng = rng
        self.shared = shared_prefix   # e.g. the system prompt: the same tokens in every agent
        self.tokens = list(shared_prefix)

    def random_tokens(self, n):
        return [self.rng.randrange(*VOCAB) for _ in range(n)]

    def next_prompt(self, length, cache_read):
        if length >= len(self.tokens):       # usual case: the context grew, reuse all of it
            keep = len(self.tokens)
        else:                                 # context shrank (e.g. compaction): reuse what the original did
            keep = min(cache_read, length)
        keep = max(keep, min(len(self.shared), length))   # the shared prefix always stays
        self.tokens = self.tokens[:keep] + self.random_tokens(length - keep)
        return self.tokens

    def append_output(self, token_ids, expected):
        missing = max(0, expected - len(token_ids))   # pad if the server returned no token ids
        self.tokens = self.tokens + token_ids + self.random_tokens(missing)


def peak_context(trace):
    """The largest context any call of the session reaches (from the trace)."""
    return max((turn["max_context"] for turn in trace["turns"]), default=0)


def idle_time(trace, max_model_len, first_turn=0):
    """How long a session would last if every LLM call took no time: its think and tool times from
    `first_turn` on (that turn starts at once: no think time), up to the turn where it gets clipped (a
    call longer than max_model_len), as the replay does."""
    total = 0.0
    for k, turn in enumerate(trace["turns"][first_turn:], first_turn):
        if k > first_turn:
            total += turn["think_time"]
        if turn["max_context"] > max_model_len:
            break
        total += sum(call["tool_idle"] for call in turn["calls"])
    return total


def warm_turn(trace, max_model_len, rng):
    """The turn a session starts at with --warm-start: the one going on at a moment chosen uniformly
    over the session's life (its think and tool time, the turns before any clipped one), so a session
    is caught in a long turn more often than in a short one, as in a system that has been running for
    long. A moment in a turn's think time or tool time starts the session at that turn."""
    spans = []   # (turn, its think + tool time)
    for k, turn in enumerate(trace["turns"]):
        if turn["max_context"] > max_model_len:
            break
        spans.append((k, turn["think_time"] + sum(call["tool_idle"] for call in turn["calls"])))
    total = sum(length for _, length in spans)
    if total <= 0:
        return 0
    moment = rng.uniform(0, total)
    for k, length in spans:
        if moment < length:
            return k
        moment -= length
    return spans[-1][0]


def start_times(order, mean_interarrival, rng, slots=None, max_model_len=math.inf, first_turns=None):
    """When each session of `order` starts (seconds after the run's start), and the slot it takes.
    Without slots: a Poisson process (slot None). With slots: the first `slots` sessions start as a
    Poisson process, one per slot; each later session takes the slot that frees up first, when it frees
    up (at the earliest when the first `slots` have started). A slot frees up at its session's start
    plus idle_time (from the session's first turn: first_turns[i], default 0), so the schedule depends
    only on the trace and the seed, never on how fast the instances serve the calls."""
    times, t, free = [], 0.0, []   # free: heap of (time the slot frees up, slot)
    for i, trace in enumerate(order):
        if slots is None or i < slots:
            if i > 0:
                t += rng.expovariate(1 / mean_interarrival)
            start, slot = t, (i if slots else None)
        else:   # (a slot that frees up before the Poisson start is over waits for its end)
            free_at, slot = heapq.heappop(free)
            start = max(free_at, t)
        if slots:
            first = first_turns[i] if first_turns else 0
            heapq.heappush(free, (start + idle_time(trace, max_model_len, first), slot))
        times.append((start, slot))
    return times


def read_session_list(path):
    """--sessions FILE: [(session_id, start turn)], in arrival order. One session per line: its ID and
    optionally the turn it starts at (default 0: its first turn), separated by whitespace. Blank lines
    and lines starting with # are ignored."""
    listed = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) > 2 or (len(fields) == 2 and not fields[1].isdigit()):
                raise SystemExit(f"{path}:{number}: expected a session ID and optionally a start turn, got {line.strip()!r}")
            listed.append((fields[0], int(fields[1]) if len(fields) == 2 else 0))
    if not listed:
        raise SystemExit(f"{path} lists no sessions")
    return listed


def sessions_from_list(listed, all_traces, traces, max_model_len, token_scale=1.0):
    """The listed sessions (scaled by token_scale), in order, and their start turns. Refuses (SystemExit,
    naming every problem) unless each one can run as given: its ID is in the trace (all_traces), listed
    once, not left out by --max-context (traces: the sessions kept), its start turn is one of its turns,
    and that turn's calls fit in max_model_len."""
    by_id, kept = {t["session_id"]: t for t in all_traces}, {t["session_id"] for t in traces}
    problems, seen, order, first_turns = [], set(), [], []
    for session_id, turn in listed:
        if session_id not in by_id:
            problems.append(f"{session_id}: not in the trace")
        elif session_id in seen:
            problems.append(f"{session_id}: listed more than once")
        elif session_id not in kept:
            problems.append(f"{session_id}: left out by --max-context")
        elif turn >= len(by_id[session_id]["turns"]):
            problems.append(f"{session_id}: start turn {turn}, but it has {len(by_id[session_id]['turns'])} turns")
        else:
            trace = scale_trace(by_id[session_id], token_scale) if token_scale != 1 else by_id[session_id]
            if trace["turns"][turn]["max_context"] > max_model_len:
                problems.append(f"{session_id}: its start turn {turn} needs {trace['turns'][turn]['max_context']} "
                                f"tokens, more than max_model_len {max_model_len}")
            order.append(trace)
            first_turns.append(turn)
        seen.add(session_id)
    if problems:
        raise SystemExit(f"--sessions: {len(problems)} of the {len(listed)} listed sessions cannot run as given:\n  "
                         + "\n  ".join(problems))
    return order, first_turns


def turn_context(turn):
    """The context a turn starts from: the prompt length of its first LLM call (0 if it makes none)."""
    return turn["calls"][0]["prompt_tokens"] if turn["calls"] else 0


def timing_metrics(t_send, token_times, usage, received):
    """Client-side latency breakdown. ttft = queueing + prefill; decode = first -> last token.
    received: output tokens received so far; the output count when vLLM sent none (the call did not
    finish: aborted or failed)."""
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    if output is None and token_times:
        output = received
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    m = {"prompt_tokens": prompt, "output_tokens": output, "cached_tokens": cached,
         "cache_hit_rate": cached / prompt if prompt and cached is not None else None,
         "e2e_s": time.monotonic() - t_send,
         "ttft_s": None, "decode_s": None, "tpot_s": None, "max_itl_s": None}
    if token_times:
        m["ttft_s"] = token_times[0] - t_send
        m["decode_s"] = token_times[-1] - token_times[0]
        n = output or len(token_times)
        m["tpot_s"] = m["decode_s"] / (n - 1) if n > 1 else None
        m["max_itl_s"] = max((b - a for a, b in zip(token_times, token_times[1:])), default=None)
    return m


class SessionLeft(Exception):
    """A session left for a virtual location (its policy sent it there): it sends no more requests."""


class Replayer:
    def __init__(self, http, urls, model, max_model_len, cache_reported, policy, cluster, migrate, on_move,
                 shared_prefix, out_dir, kv_pool_db):
        self.http, self.urls, self.model, self.max_model_len = http, urls, model, max_model_len
        self.policy, self.cluster, self.migrate = policy, cluster, migrate   # (see policies/__init__.py)
        self.locations = [w.location for w in cluster.workers]   # per instance
        self.cache_reported = cache_reported   # does this vLLM report cached tokens when streaming?
        self.on_move, self.shared_prefix = on_move, shared_prefix
        self.calls = JsonlLog(f"{out_dir}/calls.jsonl")
        self.events = JsonlLog(f"{out_dir}/events.jsonl")
        self.kv_pool_db = kv_pool_db       # the shared pool's index (None: no pool)
        self.background = set()            # migration_end lookups still running
        self.last_request = {}             # session -> request_id of its last finished call
        self.leaving = {}                  # session -> the virtual location it was told to leave for
        self.told = {}                     # session -> asyncio.Event, set when it is told to leave
        self.leave_info = {}               # session -> who told it (by), when (told_at), its pre-copy task
        cluster.on_leave = self.tell_leave
        self.pool = None                   # the shared pool (opened at the first virtual move)
        self.live = self.max_live = 0      # sessions running now / at most
        self.warming = set()               # --warm-start: sessions whose first call has not finished yet

    def router_load(self):
        """What the policy saw when it placed a turn (recorded with the decision), per instance."""
        workers = self.cluster.workers
        return {"calls_in_flight": [w.calls_in_flight for w in workers],
                "active_context_tokens": [w.active_context_tokens for w in workers],
                "active_sessions": [w.active_sessions for w in workers]}

    def checked(self, decision, target, virtual_ok=True):
        """A policy's answer: a worker index, or (virtual_ok) a virtual location's name."""
        if isinstance(target, str) and virtual_ok and target in self.cluster.virtual:
            if self.kv_pool_db is None:
                raise SystemExit(f"policy {self.policy.name} sent a session to the virtual location {target}, "
                                 f"but there is no shared pool at the --kv-pool-db path to send its KV through")
            return target
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(self.cluster.workers):
            allowed = f"0..{len(self.cluster.workers) - 1}" + \
                (f" or a virtual location {self.cluster.virtual}" if virtual_ok and self.cluster.virtual else "")
            raise SystemExit(f"policy {self.policy.name}: {decision} returned {target!r}; expected a worker index {allowed}")
        return target

    async def route(self, session, decision, info, tags):
        """A routing point: the instance for the session's next turn (decision "route_turn") or call
        ("route_call"), asking the policy if --migrate allows it. If the policy names a virtual location,
        the session leaves for it (SessionLeft)."""
        s = self.cluster.sessions[session]
        if self.migrate is None or (decision == "route_call" and self.migrate == "turn"):
            return s.worker
        target = self.checked(decision, getattr(self.policy, decision)(s, info, self.cluster))
        if isinstance(target, str):
            self.tell_leave(session, target)
            await self.leave_if_told(session, s.worker, tags, "turn" if decision == "route_turn" else "call")
        if target != s.worker:
            self.cluster.assign(s, target)
        return target

    def first_call_over(self, index):
        """A warm-start session finished its first call (or ended): once all have, measuring starts."""
        if index in self.warming:
            self.warming.discard(index)
            if not self.warming:
                self.events.write(event="measurement_start", time=time.time())

    async def session(self, index, trace, rng, slot=None, scheduled_at=None, first_turn=0):
        tags = {"session": index, "session_id": trace["session_id"]}
        warm = index in self.warming
        self.live += 1
        self.max_live = max(self.max_live, self.live)
        seen = self.router_load()
        state = self.cluster.add_session(index, trace["session_id"])
        instance = self.checked("route_session", self.policy.route_session(state, self.cluster), virtual_ok=False)
        self.cluster.assign(state, instance)
        self.events.write(event="session_start", time=time.time(), turns_total=len(trace["turns"]),
                          peak_context_tokens=peak_context(trace), instance=instance, live_sessions=self.live, **seen,
                          **({"slot": slot, "scheduled_at": round(scheduled_at, 3)} if slot is not None else {}),
                          **({"first_turn": first_turn} if warm else {}), **tags)
        context, turn = Context(rng, self.shared_prefix), 0
        try:
            for turn, t in enumerate(trace["turns"]):
                if turn < first_turn:   # (--warm-start: the session's life before the run)
                    continue
                if turn > first_turn:   # (a session's first turn starts at once)
                    await self.wait(index, t["think_time"], "turn")
                    await self.leave_if_told(index, instance, {**tags, "turn": turn}, "turn")
                if t["max_context"] > self.max_model_len:
                    self.events.write(event="session_clipped", time=time.time(), turn=turn,
                                      needed_context=t["max_context"], max_model_len=self.max_model_len, **tags)
                    return
                previous = instance
                info = self.cluster.turn_arrived(state, turn, turn_context(t))
                if turn > first_turn:
                    seen = self.router_load()
                    if t["calls"]:   # (a turn without LLM calls has nothing to place)
                        instance = await self.route(index, "route_turn", info, {**tags, "turn": turn})
                moved_from = previous if instance != previous else None
                started = time.time()
                self.events.write(event="turn_start", time=started, turn=turn, instance=instance,
                                  context_tokens=turn_context(t), **seen,
                                  **({"moved_from": moved_from} if moved_from is not None else {}), **tags)
                llm_calls, instance = await self.agent(t["calls"], context, rng, instance, moved_from,
                                                       {**tags, "turn": turn, "agent": "main",
                                                        "warmup": warm and turn == first_turn})
                self.cluster.turn_ended(state)
                self.events.write(event="turn_end", time=time.time(), turn=turn, instance=instance,
                                  llm_calls=llm_calls, duration_s=time.time() - started, **tags)
            self.events.write(event="session_end", time=time.time(), **tags, **self.unfinished_leave(index))
        except SessionLeft:   # (virtual_move written)
            pass
        except asyncio.CancelledError:   # replay time limit reached
            self.events.write(event="session_cut", time=time.time(), turn=turn, **tags, **self.unfinished_leave(index))
            raise
        finally:
            self.first_call_over(index)
            self.live -= 1
            self.cluster.remove(state)
            self.told.pop(index, None)
            pending = self.leave_info.pop(index, {}).get("precopy")
            if pending and not pending.done():
                pending.cancel()

    async def agent(self, calls, context, rng, instance, moved_from, tags):
        """Replay one agent loop on `instance`: LLM call, then its tool time (idle), repeat.
        moved_from: the instance the session just moved from (its KV is there) or None. Each later call
        is a routing point too (see route). Returns the number of LLM calls made and the instance of the
        last one."""
        state = self.cluster.sessions[tags["session"]]
        for i, call in enumerate(calls):
            if i > 0:
                await self.leave_if_told(tags["session"], instance, {**tags, "call": i}, "call")
                previous = instance
                info = self.cluster.call_arrived(state, i, call["prompt_tokens"])
                instance = await self.route(tags["session"], "route_call", info, {**tags, "call": i})
                moved_from = previous if instance != previous else None
            moved = moved_from is not None
            warmup = tags["warmup"] and i == 0   # (a warm session's first call: its whole context, uncached)
            record = await self.llm_call(call, context, instance, moved, {**tags, "call": i, "warmup": warmup})
            self.first_call_over(tags["session"])
            if record["status"] == "ok":
                self.last_request[tags["session"]] = record["request_id"]
            if moved:   # find out in the background when the KV was ready here; don't delay the session
                task = asyncio.create_task(self.migration_end(record, moved_from, tags))
                self.background.add(task)
                task.add_done_callback(self.background.discard)
            await self.wait(tags["session"], call["tool_idle"], "call")
        return len(calls), instance

    async def migration_end(self, record, moved_from, tags):
        """Write the migration_end event of a move, given the record of the moved call."""
        loaded = self.on_move == "wait" and self.kv_pool_db is not None
        event = {"event": "migration_end", "time": None, "turn": tags["turn"], "call": record["call"],
                 "from_instance": moved_from,
                 "to_instance": record["instance"], "kv": "loaded" if loaded else "recomputed",
                 "request_id": record["request_id"], "kv_wait_s": None, "chunks_waited": None,
                 "session": tags["session"], "session_id": tags["session_id"]}
        if record["status"] == "ok" and not loaded:
            if record["ttft_s"] is not None:
                event["time"] = record["start_time"] + record["ttft_s"]
        elif record["status"] == "ok":
            wait = None
            for _ in range(20):   # vLLM records the wait when the request finishes: allow it up to 2 s
                wait = await asyncio.to_thread(read_wait, self.kv_pool_db, record["request_id"])
                if wait:
                    break
                await asyncio.sleep(0.1)
            if wait:
                first, until, chunks = wait
                event.update(time=until, kv_wait_s=until - first, chunks_waited=chunks)
            else:   # did not wait: the KV was ready (or not needed) when the call was sent
                event.update(time=record["start_time"], kv_wait_s=0.0, chunks_waited=0)
        self.events.write(**event)

    def tell_leave(self, session, location):
        """Tell a session to leave for a virtual location (a policy's state.leave or route_* answer). Its KV
        starts copying there now, in the background (pre-copy: the context of its last finished call), while
        it finishes its call or tool time; it leaves at its next routing point (may_leave), sending only what
        is not there yet. A session that is idle leaves at once."""
        if session in self.leaving:
            return
        if self.kv_pool_db is None:
            raise SystemExit(f"sessions can only leave for {location} through a shared pool, but there is none at "
                             f"the --kv-pool-db path")
        if self.migrate is None:
            raise SystemExit(f"policy {self.policy.name} moved a session without --migrate (placement only)")
        self.leaving[session] = self.cluster.sessions[session].leaving = location
        task = asyncio.create_task(self.send_context(session, location))
        self.leave_info[session] = {"told_at": time.time(), "precopy": task}
        self.told.setdefault(session, asyncio.Event()).set()   # (wakes it if it is idle and may leave)

    def unfinished_leave(self, session):
        """For a session that was told to leave but ended (or was cut) before it could: where to, when told,
        and how many chunks its background copy sent there (None if it was still running)."""
        info = self.leave_info.get(session)
        if info is None:
            return {}
        pre = info["precopy"].result() if info["precopy"].done() and not info["precopy"].cancelled() else None
        return {"told_to_leave": self.leaving[session], "told_at": info["told_at"],
                "chunks_precopied": pre[3] if pre else (0 if info["precopy"].done() else None)}

    def may_leave(self, session, at):
        """Whether a session told to leave does so at this routing point ("turn" or "call"): at any point
        with --migrate call, at turn starts only with --migrate turn."""
        return at == "turn" or self.migrate == "call"

    async def wait(self, session, seconds, at):
        """Idle (think or tool time) for `seconds`, or until the session is told to leave, if it may leave at
        the routing point that follows (`at`)."""
        end = time.monotonic() + seconds
        try:
            await asyncio.wait_for(self.told.setdefault(session, asyncio.Event()).wait(), seconds)
        except TimeoutError:
            return
        if not self.may_leave(session, at):
            await asyncio.sleep(max(0.0, end - time.monotonic()))

    async def send_context(self, session, to):
        """Send the context of the session's last finished call to `to` (chunks already there or on their
        way are not sent again). Returns (when sending started, keys, chunks sent, already there, missing,
        when the last arrives), or None if it has no finished call (or vLLM has not recorded it within 2 s)."""
        request_id = self.last_request.get(session)
        if request_id is None:
            return None
        for _ in range(20):   # vLLM records a request's chunks once it has finished: allow it up to 2 s
            found = await asyncio.to_thread(self.open_pool().request_keys, request_id)
            if found:
                break
            await asyncio.sleep(0.1)
        else:
            return None
        site, keys = found
        started = time.time()
        last, sent, already, missing = await asyncio.to_thread(self.pool.send_chunks, keys, to, f"leave-s{session}", site)
        return started, request_id, keys, sent, already, missing, last

    async def leave_if_told(self, session, instance, tags, at):
        """At a routing point (`at`: "turn" or "call"): if the session was told to leave and may leave here,
        send what of its KV is not at the virtual location yet, write virtual_move, and end it (SessionLeft)."""
        to = self.leaving.get(session)
        if to is None or not self.may_leave(session, at):
            return
        info = self.leave_info.pop(session)
        pre = await info["precopy"]   # (the background copy: usually long done)
        now = time.time()
        event = {"event": "virtual_move", "time": now, "told_at": info["told_at"],
                 "from_instance": instance, "from_location": self.locations[instance], "to_location": to,
                 "request_id": self.last_request.get(session), "precopy_at": None, "chunks_precopied": 0,
                 "precopy_arrived_at": None, "chunks": None, "chunks_sent": None, "chunks_already_there": None,
                 "chunks_missing": None, "sent_at": None, "kv_arrived_at": None, "transfer_s": None, "total_s": None}
        if pre:
            event.update(precopy_at=pre[0], chunks_precopied=pre[3], precopy_arrived_at=pre[6])
        final = await self.send_context(session, to)
        if final:
            sent_at, request_id, keys, sent, already, missing, last = final
            event.update(request_id=request_id, chunks=len(keys), chunks_sent=sent, chunks_already_there=already,
                         chunks_missing=missing, sent_at=sent_at, kv_arrived_at=last,
                         transfer_s=None if last is None else last - sent_at,
                         total_s=None if last is None else last - info["told_at"])
        self.events.write(**event, **{k: v for k, v in tags.items() if k not in ("agent", "warmup")})
        raise SessionLeft

    def open_pool(self):
        if self.pool is None:
            from kv_pool import KVPool
            directory, name = os.path.split(self.kv_pool_db)
            self.pool = KVPool(name.removesuffix(".db"), layout=None, directory=directory)
        return self.pool

    async def llm_call(self, call, context, instance, moved, tags):
        n_out = call["output_tokens"]
        prompt = context.next_prompt(call["prompt_tokens"], call["cache_read"])
        request_id = f"s{tags['session']}-t{tags['turn']}-{tags['agent'].replace('/', '.')}-c{tags['call']}-" \
                     f"{uuid.uuid4().hex[:6]}"
        body = {"model": self.model, "prompt": prompt, "temperature": 0.0,
                "max_tokens": n_out, "min_tokens": n_out, "ignore_eos": True,   # exactly n_out tokens
                "stream": True, "stream_options": {"include_usage": True},
                "return_token_ids": True}
        if moved and self.on_move == "recompute":
            body["kv_transfer_params"] = {"max_load_tokens": 0}   # don't load the moved KV: compute it
        record = {**tags, "instance": instance, "moved": moved, "request_id": request_id,
                  "start_time": time.time(), "prompt_tokens_target": len(prompt),
                  "output_tokens_target": n_out, "status": "ok"}
        t_send, token_times, output_ids, usage = time.monotonic(), [], [], {}
        state = self.cluster.sessions[tags["session"]]
        self.cluster.call_sent(state, tags["call"], len(prompt))
        try:
            async with self.http.post(f"{self.urls[instance]}/v1/completions", json=body,
                                      headers={"X-Request-Id": request_id}) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
                async for line in resp.content:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        if choice.get("text") or choice.get("token_ids"):
                            token_times.append(time.monotonic())
                            output_ids += choice.get("token_ids") or []
                            self.cluster.tokens_received(state, len(choice.get("token_ids") or [0]))
        except asyncio.CancelledError:
            record["status"] = "aborted"
            raise
        except Exception as e:
            record["status"] = "error"
            record["error"] = str(e)[:500]
        finally:
            self.cluster.call_done(state)
            record.update(timing_metrics(t_send, token_times, usage,   # (chunks, if the server sent no token ids)
                                         len(output_ids) or len(token_times)))
            record["partial"] = record["status"] != "ok"   # output_tokens: what it generated before it stopped
            if self.cache_reported and usage and record["cached_tokens"] is None:   # vLLM omits zero hits
                record["cached_tokens"], record["cache_hit_rate"] = 0, 0.0
            self.calls.write(**record)
        context.append_output(output_ids[:n_out], n_out)
        return record


# ---- power caps ----

def power_cap_schedule(locations, duration, seed, steps_file=None, base=250.0, flex=(0.0, 200.0),
                       step_seconds=(600.0, 900.0)):
    """Each location's power cap over the run: {location: [(start_s, cap_w), ...]} (start_s from the run's
    start). From steps_file (JSON: {location: [[duration_s, cap_w], ...]}, the last cap holding after them;
    locations left out have no cap), or random: for every location, steps whose duration is drawn uniformly
    from step_seconds, each with a cap of base + a headroom drawn uniformly from flex (a baseline that is
    always available plus flexible load that a curtailment can take away), from a random stream of its
    own per location (the same caps for every policy)."""
    if steps_file:
        with open(steps_file) as f:
            given = json.load(f)
        if not isinstance(given, dict) or not all(given.values()):
            raise SystemExit(f"{steps_file}: needs {{location: non-empty list of [duration_s, cap_w] steps}}")
        unknown = sorted(set(given) - set(locations))
        if unknown:
            raise SystemExit(f"{steps_file} has caps for {unknown}, which are not locations with GPUs here "
                             f"(those are {locations}; a virtual location draws no power): remove them, or check "
                             f"the topology")
        schedules = {}
        for location, steps in given.items():
            t, schedules[location] = 0.0, []
            for seconds, cap in steps:
                if seconds <= 0:
                    raise SystemExit(f"{steps_file}: step durations must be positive")
                schedules[location].append((t, float(cap)))
                t += float(seconds)
        return schedules
    schedules = {}
    for location in locations:
        rng, t, schedules[location] = random.Random(f"{seed}-power-cap-{location}"), 0.0, []
        while t < duration:
            schedules[location].append((round(t, 3), round(base + rng.uniform(*flex), 1)))
            t += rng.uniform(*step_seconds)
    return schedules


async def log_power_caps(events, schedules, start, duration):
    """Write a power_cap event (location, cap_w) when each step of each location's cap begins."""
    steps = sorted((t, location, cap) for location, schedule in schedules.items() for t, cap in schedule if t < duration)
    for t, location, cap in steps:
        await asyncio.sleep(max(0.0, start + t - time.time()))
        events.write(event="power_cap", time=time.time(), location=location, cap_w=cap)


def read_wait(db_path, request_id):
    """The pool's wait record for a request: (first_wait_at, wait_until, chunks), or None if it did not
    wait. vLLM adds a prefix/suffix to the X-Request-Id, hence the substring match."""
    try:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        try:
            return db.execute("SELECT first_wait_at, wait_until, chunks FROM waits WHERE instr(req_id, ?) > 0",
                              (request_id,)).fetchone()
        finally:
            db.close()
    except sqlite3.OperationalError:   # pool not created yet / no waits table
        return None


async def cached_tokens_reported(http, url, model):
    """Send the same short prompt twice, streamed like the replay's calls. Returns True if vLLM reports
    the prefix-cache hit of the second request in its streamed usage (some versions leave it out)."""
    body = {"model": model, "prompt": list(range(VOCAB[0], VOCAB[0] + 256)), "max_tokens": 1,
            "stream": True, "stream_options": {"include_usage": True}}
    for _ in range(2):
        usage = {}
        async with http.post(f"{url}/v1/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                if line.startswith(b"data: {"):
                    usage = json.loads(line[6:]).get("usage") or usage
    return bool((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


async def tokenize(http, url, model, text):
    async with http.post(f"{url}/tokenize", json={"model": model, "prompt": text,
                                                  "add_special_tokens": False}) as resp:
        resp.raise_for_status()
        return (await resp.json())["tokens"]


async def main(args):
    with open(args.trace) as f:
        traces = [json.loads(line) for line in f]
    all_traces = traces
    listed = read_session_list(args.sessions) if args.sessions else None
    if listed and args.warm_start and any(turn for _, turn in listed):
        raise SystemExit(f"{args.sessions} sets start turns, but --warm-start chooses them for the first "
                         f"{args.slots} sessions: give a list whose start turns are all 0 (sample_sessions.py "
                         f"without --warm), or leave out --warm-start")
    if any("subagents" in c for t in traces[:100] for turn in t["turns"] for c in turn["calls"]):
        raise SystemExit(f"{args.trace} was built by an older traces/prepare_trace.py, whose tool times leave out "
                         f"subagents (they used to be replayed); rebuild it with the current prepare_trace.py")
    if args.max_context:   # keep only sessions whose every call fits (after --token-scale)
        traces = [t for t in traces
                  if max(turn["max_context"] for turn in t["turns"]) * args.token_scale <= args.max_context]
        print(f"{len(traces)} sessions fit entirely within {args.max_context} tokens")
    if not traces:
        raise SystemExit("no sessions to replay: raise --max-context or lower --token-scale")
    os.makedirs(args.out_dir, exist_ok=True)

    connector = aiohttp.TCPConnector(limit=0)   # no client-side connection cap (it would add queueing)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=None),
                                     read_bufsize=2**24) as http:   # first streamed chunk can carry all prompt ids
        served = []
        for url in args.url:
            async with http.get(f"{url}/v1/models") as resp:
                served.append((await resp.json())["data"][0])
        if len({s["id"] for s in served}) > 1:
            raise SystemExit(f"the instances serve different models: {[s['id'] for s in served]}")
        model = served[0]["id"]
        max_model_len = min(s["max_model_len"] for s in served)
        cache_reported = await cached_tokens_reported(http, args.url[0], model)
        if not cache_reported:
            print("WARNING: this vLLM does not report cached tokens in streamed responses, so cached_tokens in "
                  "calls.jsonl will be empty. Use the prefix-cache counters in gpu_<PORT>.csv for the hit rate over time.")
        shared_prefix = []
        if args.system_prompt:
            with open(args.system_prompt) as f:
                shared_prefix = await tokenize(http, args.url[0], model, f.read())
            print(f"shared system prompt: {len(shared_prefix)} tokens")

        instances = topology.instances(args.topo) if args.topo else \
            [{"location": str(urllib.parse.urlparse(u).port), "url": u} for u in args.url]
        locations = [i["location"] for i in instances]
        caps = None
        if args.power_caps or args.power_cap_random:
            caps = power_cap_schedule(sorted(set(locations)), args.duration, args.seed, args.power_caps,
                                      args.power_cap_base, tuple(args.power_cap_flex), tuple(args.power_cap_step_seconds))

        if args.token_salt is None:   # a new one per run: no two runs send the same tokens (see --token-salt)
            args.token_salt = uuid.uuid4().hex[:12]
        start = time.time()
        with open(f"{args.out_dir}/config.json", "w") as f:
            json.dump({**{k: v for k, v in vars(args).items() if k != "topo"}, "model": model, "instances": instances,
                       "topology_config": args.topo, "power_cap_schedules": caps,
                       "max_model_len": max_model_len, "cached_tokens_reported": cache_reported,
                       "system_prompt_tokens": len(shared_prefix), "sessions_available": len(traces),
                       "start_time": start}, f, indent=2)

        cluster = policies.Cluster(instances, topology.virtual_locations(args.topo) if args.topo else [], start,
                                   args.power_window, args.out_dir, caps, cards_of(args.out_dir, instances))
        policy = policies.POLICIES[args.policy](args)
        kv_pool_db = args.kv_pool_db if os.path.exists(args.kv_pool_db) else None
        if len(args.url) > 1 and kv_pool_db is None and args.migrate:
            print(f"no shared KV pool at {args.kv_pool_db}: moved sessions will recompute their KV")
        replayer = Replayer(http, args.url, model, max_model_len, cache_reported, policy, cluster, args.migrate,
                            args.on_move, shared_prefix, args.out_dir, kv_pool_db)
        rng = random.Random(args.seed)
        if listed:   # --sessions: exactly these, in this order, from their start turns; never any other
            #          (arrivals as without it: Poisson, or --slots below)
            order, first_turns = sessions_from_list(listed, all_traces, traces, max_model_len, args.token_scale)
            kept = os.path.join(args.out_dir, "sessions.txt")   # (what was run, with the results)
            if os.path.abspath(args.sessions) != os.path.abspath(kept):
                shutil.copy(args.sessions, kept)
            replayer.warming = {i for i, turn in enumerate(first_turns) if turn > 0}
            print(f"--sessions: {len(order)} sessions in the listed order, {len(replayer.warming)} of them "
                  f"starting part-way through (measuring starts once all of those have finished a call)")
        else:
            order = list(traces)
            rng.shuffle(order)          # each session at most once
            if args.token_scale != 1:
                order = [scale_trace(trace, args.token_scale) for trace in order]
            first_turns = [0] * len(order)
        if args.warm_start:   # its own random stream: the same starting turns whatever else changes
            warm_rng = random.Random(f"{args.seed}-warm")
            for i in range(min(args.slots, len(order))):
                first_turns[i] = warm_turn(order[i], max_model_len, warm_rng)
            replayer.warming = set(range(min(args.slots, len(order))))
            print(f"warm start: the first {len(replayer.warming)} sessions start at turns {first_turns[:args.slots]}")
        schedule = start_times(order, args.mean_interarrival, rng, args.slots, max_model_len, first_turns)
        background = []   # (cancelled when the run ends)
        if caps is not None:
            background.append(asyncio.create_task(log_power_caps(replayer.events, caps, start, args.duration)))
        tasks, exhausted = [], False
        try:
            async with asyncio.timeout(args.duration):
                for i, (trace, (at, slot)) in enumerate(zip(order, schedule)):
                    await asyncio.sleep(max(0.0, start + at - time.time()))
                    session_rng = random.Random(f"{args.seed}-{args.token_salt}-{i}")   # (its token IDs)
                    tasks.append(asyncio.create_task(replayer.session(i, trace, session_rng, slot, at, first_turns[i])))
                exhausted = True
                replayer.events.write(event="sessions_exhausted", time=time.time(), sessions_started=len(tasks))
                print(f"ran out of sessions: all {len(order)} sessions of the trace have started "
                      f"({time.time() - start:.0f}s into the run); waiting for them to finish")
                await asyncio.gather(*tasks, return_exceptions=True)
            reason = "all_sessions_finished"
        except TimeoutError:
            reason = "duration"
        for t in tasks + background:
            t.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        results = await asyncio.gather(*tasks, return_exceptions=True)   # let cancelled sessions log themselves
        errors = [r for r in results if isinstance(r, Exception) and not isinstance(r, asyncio.CancelledError)]
        cut = sum(isinstance(r, asyncio.CancelledError) for r in results)
        await asyncio.gather(*replayer.background)   # remaining migration_end lookups (at most ~2 s)
        replayer.events.write(event="run_end", time=time.time(), reason=reason, sessions_started=len(tasks),
                              sessions_available=len(order), sessions_exhausted=exhausted, sessions_cut=cut,
                              sessions_failed=len(errors))
        for error in errors:
            print(f"session failed: {type(error).__name__}: {error}")
        print(f"run ended after {time.time() - start:.0f}s: "
              + ("every session finished before the time limit" if reason == "all_sessions_finished"
                 else f"time limit of {args.duration:.0f}s reached; {cut} sessions still running were cut"))
        print(f"started {len(tasks)} of {len(order)} sessions ({len(errors)} failed)"
              + ("; the trace ran out of sessions before the time limit" if exhausted else ""))
        print(f"at most {replayer.max_live} sessions were live at once"
              + (f" ({args.slots} slots)" if args.slots else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", help="topology file (replay/topology.py): the instances are its GPUs, grouped by "
                                      "location; not with --url")
    p.add_argument("--url", action="append", default=[],
                   help="vLLM base URL, e.g. http://127.0.0.1:8100; repeat for several instances (each its own location)")
    p.add_argument("--trace", required=True, help="traces.jsonl from traces/prepare_trace.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mean-interarrival", type=float, required=True,
                   help="mean seconds between session starts (Poisson process; with --slots, only for the first N)")
    p.add_argument("--sessions", metavar="FILE",
                   help="run exactly these sessions, in this order (one per line: session ID and optionally the turn "
                        "it starts at; see read_session_list and replay/sample_sessions.py), instead of the shuffled "
                        "trace; they arrive as usual (Poisson, or --slots); no other session is started. With "
                        "--warm-start, every start turn in the list must be 0")
    p.add_argument("--warm-start", action="store_true",
                   help="with --slots: the first N sessions start part-way through their lives (see warm_turn); "
                        "measure from the measurement_start event")
    p.add_argument("--slots", type=int, default=None,
                   help="start N sessions as a Poisson process, then a new session each time one of them would "
                        "have ended if its LLM calls took no time (see start_times)")
    p.add_argument("--duration", type=float, required=True,
                   help="replay time limit in seconds (the run ends earlier if every session has finished)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--token-salt",
                   help="mixed into every session's random token IDs (default: a new random value each run, saved in "
                        "config.json), so runs on a server still holding an earlier run's KV never hit it, even for "
                        "the same sessions. Arrivals, start turns and token counts depend only on --seed and the "
                        "sessions; give a run's token_salt to send exactly its tokens again")
    p.add_argument("--token-scale", type=float, default=1.0,
                   help="multiply all prompt/output token counts by this factor (e.g. 0.3 for small GPUs)")
    p.add_argument("--max-context", type=int, default=None,
                   help="only sample sessions whose largest call (prompt + output, after --token-scale) "
                        "fits in this many tokens, e.g. the server's max model len")
    p.add_argument("--system-prompt", help="text file whose tokens start every agent's context "
                                           "(e.g. from traces/fetch_openhands_prompt.py)")
    p.add_argument("--policy", choices=sorted(policies.load()), default="round_robin",
                   help="the routing policy (replay/policies/; default round_robin)")
    p.add_argument("--migrate", choices=["turn", "call"],
                   help="let the policy move sessions: ask its route_turn at the start of every turn, or also its "
                        "route_call between calls within a turn (default: never, placement only)")
    p.add_argument("--power-window", type=float, default=60.0, metavar="S",
                   help="window of the power means policies see: the last 3 complete windows (default 60)")
    g = p.add_argument_group("power caps, per location (logged; see replay/cap_compliance.py)")
    g.add_argument("--power-caps", help="JSON file: {location: [[duration_s, cap_w], ...]} (the last cap holds after "
                                        "them; without --topology, a location is an instance's port)")
    g.add_argument("--power-cap-random", action="store_true",
                   help="random caps instead: per location, steps of --power-cap-step-seconds, each with a cap of "
                        "--power-cap-base + a headroom drawn from --power-cap-flex (seeded by --seed)")
    g.add_argument("--power-cap-base", type=float, default=250.0, help="W always available (default 250)")
    g.add_argument("--power-cap-flex", type=float, nargs=2, default=[0.0, 200.0], metavar=("MIN", "MAX"),
                   help="flexible headroom above the base, W (default 0 200)")
    g.add_argument("--power-cap-step-seconds", type=float, nargs=2, default=[600.0, 900.0], metavar=("MIN", "MAX"),
                   help="duration of each cap step, s (default 600 900)")
    p.add_argument("--on-move", choices=["wait", "recompute"], default="wait",
                   help="when a session moves: load its KV from the shared pool, or recompute it")
    p.add_argument("--kv-pool-db", default=f"/dev/shm/{os.environ.get('KV_POOL_NAME', 'kvpool')}.db",
                   help="the shared KV pool's index, read for migration_end times "
                        "(default: /dev/shm/$KV_POOL_NAME.db, KV_POOL_NAME defaults to kvpool)")
    policies.policy_arguments(p)   # (each policy's own options)
    args = p.parse_args()
    if args.slots is not None and args.slots < 1:
        p.error("--slots must be at least 1")
    if args.warm_start and args.slots is None:
        p.error("--warm-start needs --slots (it warm-starts the first N sessions)")
    if bool(args.topology) == bool(args.url):
        p.error("give --topology FILE or --url (once or more), not both")
    args.topo = topology.load(args.topology) if args.topology else None
    if args.topo:
        args.url = [g["url"] for g in topology.instances(args.topo)]
    if args.power_caps and args.power_cap_random:
        p.error("give --power-caps or --power-cap-random, not both")
    if args.migrate and not policies.POLICIES[args.policy].migrates():
        movers = sorted(n for n, c in policies.POLICIES.items() if c.migrates())
        p.error(f"{args.policy} never migrates (it overrides neither route_turn nor route_call): --migrate needs "
                f"one of {movers}")
    if len(args.url) == 1 and args.policy != "round_robin" and not (args.topo and topology.virtual_locations(args.topo)):
        p.error(f"one instance: only --policy round_robin (with nowhere else to go, {args.policy} could "
                f"only make the same choice)")
    asyncio.run(main(args))
