"""Trace-driven replay of SWE-chat sessions against one or more vLLM instances.

Usage:
    python3 replay/replay.py --url http://127.0.0.1:8100 [--url http://127.0.0.1:8101 ...] \
        --trace data/traces.jsonl --out-dir results/run1 --mean-interarrival 60 --duration 3600 \
        [--slots N [--warm-start] | --sessions FILE] [--policy sticky|least_loaded|least_context|threshold|
        adversarial|tput_opt|power_cap] [--on-move wait|recompute] [--system-prompt FILE]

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
With --sessions FILE, exactly the listed sessions run, in the listed order, each from the turn listed
for it (default its first; see read_session_list; replay/sample_sessions.py samples such a list), still
arriving as the Poisson process of --mean-interarrival. No other session starts, even if the list runs
out before --duration. Sessions with a start turn above 0 are warm-started as with --warm-start (their
first call marked warmup, measurement_start once all of them have finished it); the list is
refused unless every session can run as given (see sessions_from_list). Not with --slots or --warm-start.
With one instance (--url once), only --policy sticky.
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

Routing (with several --url) happens at turn boundaries: the policy picks the instance for a session's
first turn, and again at the start of every later turn, for the whole turn (all its LLM calls). With
--placement-only, the policy only picks the first turn's instance, and every later turn stays there
(no moves): the same placement rule, without migration. With --route-every call, the policy also picks
the instance for every later call within a turn (the session may move between any two calls), from the
same measures; the session is taken out of them while it decides, as between turns.
A turn's "context" is the prompt length of its first LLM call: the session's state (KV) the turn
starts from.
  sticky        first turn: round robin over the instances; then stay on the session's instance
  least_loaded  every turn (the first too): the instance with the fewest active sessions (in a turn:
                an LLM call or a tool call; not waiting for the user's next turn). Ties: stay put;
                for a first turn, the lowest index
  power_cap     new sessions: the instance with the most power headroom under its cap (round robin
                during the warm-up); each session stays on its instance (turns and calls) until
                PowerMonitor moves it off an instance whose power is over its cap (with
                --placement-only: never). See PowerMonitor; needs --power-caps or --power-cap-random
                and --power-profile
  least_context every turn (the first too): the instance with the least active context: the sum of
                the contexts of its active sessions (ties: stay put; for a first turn, the lowest index).
                Like least_loaded, but it knows how big each session is, not only how many there are
  threshold     first turn: as least_loaded; then stay, unless another instance has at least
                --move-threshold fewer calls in progress
  adversarial   (exactly 2 instances) a session whose peak context (the largest context any of its
                calls reaches, known from the trace) is at least --state-threshold tokens runs on the
                first --url, a smaller one on the second, for its whole life (never moves): large-state
                sessions pile up on one instance, small ones on the other. Default threshold: the
                median peak context over the sessions that can be sampled (after --token-scale and
                --max-context), so about half the sessions count as large.
  tput_opt      every turn (the first too): for each instance, estimate every instance's decode
                throughput if the turn ran there (its sessions in a turn, plus the turn as a new
                sequence with its context; see decode_throughput) and pick the plan with the highest
                total; plans within 1% of the best are tied, and then the one whose instances'
                throughputs are most even wins, then the one whose instance has the least context
                waiting (sequences that do not fit in its KV cache), then staying put. Every session in
                a turn counts as a sequence, also while it waits on tool calls; sessions between turns
                (think time) do not. Its context: prompt plus tokens generated so far while a call runs,
                its latest context (last prompt + output) while it waits on tools. Move cost is not
                considered. Needs --decode-profile (from replay/profile_decode.py, run offline against
                an instance like the real ones).
A turn on another instance than the session's previous turn "moves" the session. Its KV is then
loaded from the shared pool (--on-move wait; this may wait for the emulated network) or recomputed
(--on-move recompute) by the turn's first call; the turn's later calls find it on their instance.

Outputs in --out-dir:
  config.json    run arguments, model, max_model_len, ...
  calls.jsonl    one line per LLM call: instance, warmup (true for the first call of a warm-started
                 session, --warm-start or a --sessions start turn), moved (true on a call that runs on another instance than the session's
                 call before it: the first call of a moved turn; with --route-every call also any later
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
                 active_context_tokens (the sum of the contexts of its active sessions, see
                 Router.turn_started); tput_opt: tput_plans, the estimated tok/s of
                 every instance under each plan, plan i = the turn runs on instance i, and
                 tput_waiting_tokens, the context waiting at instance i under plan i) /
                 migration_end (see below) / turn_end (instance, llm_calls, duration_s) / session_end /
                 session_clipped / session_cut; per run: measurement_start (--warm-start) /
                 power_cap (instance, cap_w: when each instance's cap step begins; with power caps) /
                 power_place, power_offload (power_cap: see PowerMonitor) / sessions_exhausted / run_end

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
import bisect
import collections
import csv
import heapq
import json
import math
import os
import random
import shutil
import sqlite3
import statistics
import time
import urllib.parse
import uuid

import aiohttp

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


TIE = 0.01   # tput_opt: plans whose total throughput is within 1% of the best count as tied


class Router:
    """Chooses the instance (index into the --url list) for each session turn."""

    def __init__(self, num_instances, policy, move_threshold=2, state_threshold=0, profiles=None,
                 placement_only=False):
        self.policy, self.move_threshold, self.state_threshold = policy, move_threshold, state_threshold
        self.placement_only = placement_only                # the policy places new sessions; they never move
        self.profiles = profiles                            # tput_opt: decode profile per instance
        self.assigned = [set() for _ in range(num_instances)]   # active sessions, per instance they are on
        self.active = [{} for _ in range(num_instances)]    # active sessions (see turn_started): session ->
                                                            #   context tokens, oldest turn first
        self.calls = [0] * num_instances                    # LLM calls in progress (threshold)
        self.started = 0                                    # sessions started so far (for round robin)
        self.last_plans = None                              # tput_opt: estimated tok/s of each plan
        self.last_waiting = None                            # tput_opt: waiting context of each plan's target
        self.pinned = {}                                    # power_cap: session -> the instance it runs on
        self.prefills = collections.defaultdict(collections.deque)   # session -> (time, uncached tokens) per call
        self.turn_ended_at = {}                             # session -> (time, context) of its last turn's end
        self.placer = None                                  # power_cap: PowerMonitor.place (None: round robin)

    @property
    def in_flight(self):
        return self.calls

    @property
    def active_sessions(self):
        """Per instance, how many sessions are active there (in a turn: see turn_started)."""
        return [len(sessions) for sessions in self.active]

    @property
    def active_context(self):
        """Per instance, the sum of the contexts (tokens) of its active sessions."""
        return [sum(sessions.values()) for sessions in self.active]

    @staticmethod
    def least(counts, home=None):
        """The instance with the smallest count; ties: `home`, then the lowest index."""
        return min(range(len(counts)), key=lambda i: (counts[i], i != home, i))

    # ---- sessions ----

    def start_session(self, session, peak_context, context):
        """Instance for a new session's first turn. peak_context: the session's largest context;
        context: its first turn's context (both in tokens)."""
        placed = self.placer(session, context) if self.policy == "power_cap" and self.placer else None
        if placed is not None:
            instance = placed
        elif self.policy in ("sticky", "power_cap"):
            instance = self.started % len(self.assigned)
        elif self.policy == "adversarial":
            instance = 0 if peak_context >= self.state_threshold else 1   # large: first --url, small: second
        elif self.policy == "tput_opt":
            instance = self.best_throughput(None, context)
        elif self.policy == "least_context":
            instance = self.least(self.active_context)
        else:   # least_loaded, threshold
            instance = self.least(self.active_sessions)
        self.started += 1
        self.assigned[instance].add(session)
        self.pinned[session] = instance
        return instance

    def next_turn(self, session, home, context):
        """Instance for a session's next turn. home: where its previous turn ran (where its KV is);
        context: the turn's context in tokens."""
        instance = self.target(session, home, context)
        self.assigned[home].discard(session)
        self.assigned[instance].add(session)
        return instance

    def next_call(self, session, home, context):
        """--route-every call: the instance for a call within a turn (not its first). home: where the
        session's call before ran; context: the call's prompt length. The session is active on `home`:
        it is taken out while the policy decides (as between turns), then put back where the call goes
        (in its place if it stays)."""
        entries = self.active[home]
        order, state = list(entries), entries.pop(session, context)
        instance = self.target(session, home, context)
        if instance == home:
            self.active[home] = {s: (state if s == session else entries[s]) for s in order}
        else:
            self.active[instance][session] = state
            self.assigned[home].discard(session)
            self.assigned[instance].add(session)
        return instance

    def end_session(self, session, instance):
        self.assigned[instance].discard(session)
        self.active[instance].pop(session, None)   # (if it ended mid-turn: cut or failed)
        for state in (self.pinned, self.prefills, self.turn_ended_at):
            state.pop(session, None)

    def target(self, session, home, context):
        """power_cap: where the session is pinned (it moves only when PowerMonitor moves it); other
        policies: their choice."""
        if self.policy == "power_cap":
            return self.pinned.get(session, home)
        return self.choose(home, context)

    def pin(self, session, instance):
        """power_cap: the session's later calls (and turns) go to `instance`."""
        for sessions in self.assigned:
            sessions.discard(session)
        self.assigned[instance].add(session)
        self.pinned[session] = instance

    def choose(self, home, context):
        if self.policy in ("sticky", "adversarial", "power_cap") or self.placement_only:
            return home
        if self.policy == "tput_opt":
            return self.best_throughput(home, context)
        if self.policy == "least_context":
            return self.least(self.active_context, home)
        if self.policy == "least_loaded":
            return self.least(self.active_sessions, home)
        best = self.least(self.in_flight, home)   # threshold
        return best if self.in_flight[home] - self.in_flight[best] >= self.move_threshold else home

    # ---- turns and calls in progress ----
    # A session is active on an instance from the moment one of its turns is routed there until that
    # turn's last call and tool time are done: while its calls run, wait in vLLM's queue, wait for KV
    # to arrive, or wait on tools (it keeps its latest context, last prompt + output, as it will decode
    # again soon). Between turns (user think time) it is not active.

    def turn_started(self, session, instance, context):
        self.active[instance][session] = context

    def turn_ended(self, session, instance, now=None):
        context = self.active[instance].pop(session, None)
        if context is not None:
            self.turn_ended_at[session] = (time.time() if now is None else now, context)

    def call_started(self, instance, session, prompt_tokens):
        self.calls[instance] += 1
        self.active[instance][session] = prompt_tokens   # (keeps the session's place: oldest turn first)

    def call_progress(self, instance, session, new_tokens):
        self.active[instance][session] += new_tokens

    def call_finished(self, instance, session):
        self.calls[instance] -= 1   # the session stays in the estimate until its turn ends

    def prefill_done(self, session, uncached_tokens, now=None):
        """power_cap: a call of the session prefilled this many uncached prompt tokens (kept 10 minutes)."""
        now = time.time() if now is None else now
        history = self.prefills[session]
        history.append((now, uncached_tokens))
        while history and now - history[0][0] > 600:
            history.popleft()

    # ---- tput_opt ----

    def best_throughput(self, home, context):
        """The instance whose plan "the new turn runs here" gives the highest total estimated decode
        throughput (every session in a turn counts as one sequence with its latest context); plans within TIE of the best are tied, then the one whose instances' throughputs
        are most even wins, then the one whose target has the least context waiting (calls in progress
        that do not fit in its KV cache, the new turn included), then staying on `home`, then the
        lowest index. (The backlog tie-break matters once caches are full: then no plan gains anything,
        and without it every new session would go to the same instance.)"""
        plans, waiting = [], []
        for target in range(len(self.active)):
            plans.append([decode_throughput(self.profiles[i],
                                            list(self.active[i].values()) + ([context] if i == target else []))
                          for i in range(len(self.active))])
            waiting.append(waiting_context(self.profiles[target], list(self.active[target].values()) + [context]))
        totals = [sum(plan) for plan in plans]
        tied = [i for i, total in enumerate(totals) if total >= max(totals) * (1 - TIE)]
        self.last_plans, self.last_waiting = plans, waiting
        return min(tied, key=lambda i: (max(plans[i]) - min(plans[i]), waiting[i], i != home, i))


def running(profile, contexts):
    """The sequences (contexts in tokens, oldest first) that fit in the KV cache, first come, first
    served: the rest wait. Returns (how many run, their context tokens)."""
    batch = context_sum = 0
    for c in contexts:
        if context_sum + c > profile["c_max"]:
            break
        batch, context_sum = batch + 1, context_sum + c
    return batch, context_sum


def waiting_context(profile, contexts):
    """Context tokens of the sequences that wait because they do not fit in the KV cache."""
    return sum(contexts) - running(profile, contexts)[1]


def decode_throughput(profile, contexts):
    """Estimated decode tokens/s of one instance whose sessions in a turn have these contexts (in
    tokens, oldest first). Each step makes one token per sequence and takes
    T(C) = t_min + (t_max - t_min) * C / c_max for C context tokens in the batch (from
    replay/profile_decode.py). Sequences that do not fit in c_max wait (first come, first served)."""
    batch, context_sum = running(profile, contexts)
    if batch == 0:
        return 0.0
    step = profile["t_min_s"] + (profile["t_max_s"] - profile["t_min_s"]) * context_sum / profile["c_max"]
    return batch / step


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


class Replayer:
    def __init__(self, http, urls, model, max_model_len, cache_reported, router, on_move, shared_prefix,
                 out_dir, kv_pool_db):
        self.http, self.urls, self.model, self.max_model_len = http, urls, model, max_model_len
        self.cache_reported = cache_reported   # does this vLLM report cached tokens when streaming?
        self.router, self.on_move, self.shared_prefix = router, on_move, shared_prefix
        self.calls = JsonlLog(f"{out_dir}/calls.jsonl")
        self.events = JsonlLog(f"{out_dir}/events.jsonl")
        self.kv_pool_db = kv_pool_db       # the shared pool's index (None: no pool)
        self.route_every = "turn"          # or "call": route every call within a turn too
        self.background = set()            # migration_end lookups still running
        self.live = self.max_live = 0      # sessions running now / at most
        self.warming = set()               # --warm-start: sessions whose first call has not finished yet

    def router_load(self):
        """What the router saw when it placed a turn (recorded with the decision), per instance."""
        return {"calls_in_flight": list(self.router.in_flight), "active_context_tokens": self.router.active_context,
                "active_sessions": self.router.active_sessions}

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
        # where the session's turns run (and its KV is)
        first = turn_context(trace["turns"][first_turn]) if trace["turns"] else 0
        seen = self.router_load()
        instance = self.router.start_session(index, peak_context(trace), first)
        plans, waiting = self.router.last_plans, self.router.last_waiting   # tput_opt: the decision's estimates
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
                    await asyncio.sleep(t["think_time"])
                if t["max_context"] > self.max_model_len:
                    self.events.write(event="session_clipped", time=time.time(), turn=turn,
                                      needed_context=t["max_context"], max_model_len=self.max_model_len, **tags)
                    return
                previous = instance
                if turn > first_turn:
                    plans, seen = None, self.router_load()
                    if t["calls"]:   # (a turn without LLM calls has nothing to place)
                        instance = self.router.next_turn(index, previous, turn_context(t))
                        plans, waiting = self.router.last_plans, self.router.last_waiting
                moved_from = previous if instance != previous else None
                if t["calls"]:
                    self.router.turn_started(index, instance, turn_context(t))
                started = time.time()
                self.events.write(event="turn_start", time=started, turn=turn, instance=instance,
                                  context_tokens=turn_context(t), **seen,
                                  **({"tput_plans": [[round(x, 3) for x in plan] for plan in plans],
                                      "tput_waiting_tokens": waiting}
                                     if self.router.policy == "tput_opt" and plans else {}),
                                  **({"moved_from": moved_from} if moved_from is not None else {}), **tags)
                llm_calls, instance = await self.agent(t["calls"], context, rng, instance, moved_from,
                                                       {**tags, "turn": turn, "agent": "main",
                                                        "warmup": warm and turn == first_turn})
                self.router.turn_ended(index, instance)
                self.events.write(event="turn_end", time=time.time(), turn=turn, instance=instance,
                                  llm_calls=llm_calls, duration_s=time.time() - started, **tags)
            self.events.write(event="session_end", time=time.time(), **tags)
        except asyncio.CancelledError:   # replay time limit reached
            self.events.write(event="session_cut", time=time.time(), turn=turn, **tags)
            raise
        finally:
            self.first_call_over(index)
            self.live -= 1
            self.router.end_session(index, instance)

    async def agent(self, calls, context, rng, instance, moved_from, tags):
        """Replay one agent loop on `instance`: LLM call, then its tool time (idle), repeat.
        moved_from: the instance the session just moved from (its KV is there) or None. With
        --route-every call, each later call is routed too. Returns the number of LLM calls made and
        the instance of the last one."""
        for i, call in enumerate(calls):
            if i > 0:
                moved_from = None
                if self.route_every == "call" or self.router.policy == "power_cap":
                    previous = instance
                    instance = self.router.next_call(tags["session"], previous, call["prompt_tokens"])
                    moved_from = previous if instance != previous else None
            moved = moved_from is not None
            warmup = tags["warmup"] and i == 0   # (a warm session's first call: its whole context, uncached)
            record = await self.llm_call(call, context, instance, moved, {**tags, "call": i, "warmup": warmup})
            self.first_call_over(tags["session"])
            if moved:   # find out in the background when the KV was ready here; don't delay the session
                task = asyncio.create_task(self.migration_end(record, moved_from, tags))
                self.background.add(task)
                task.add_done_callback(self.background.discard)
            await asyncio.sleep(call["tool_idle"])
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
        self.router.call_started(instance, tags["session"], len(prompt))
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
                            self.router.call_progress(instance, tags["session"], len(choice.get("token_ids") or [0]))
        except asyncio.CancelledError:
            record["status"] = "aborted"
            raise
        except Exception as e:
            record["status"] = "error"
            record["error"] = str(e)[:500]
        finally:
            self.router.call_finished(instance, tags["session"])
            record.update(timing_metrics(t_send, token_times, usage,   # (chunks, if the server sent no token ids)
                                         len(output_ids) or len(token_times)))
            record["partial"] = record["status"] != "ok"   # output_tokens: what it generated before it stopped
            if self.cache_reported and usage and record["cached_tokens"] is None:   # vLLM omits zero hits
                record["cached_tokens"], record["cache_hit_rate"] = 0, 0.0
            if record["prompt_tokens"]:   # (power_cap: the session's prefill rate)
                self.router.prefill_done(tags["session"], record["prompt_tokens"] - (record["cached_tokens"] or 0))
            self.calls.write(**record)
        context.append_output(output_ids[:n_out], n_out)
        return record


# ---- power caps (--power-caps / --power-cap-random) and --policy power_cap ----

def power_cap_schedule(num_instances, duration, seed, steps_file=None, base=250.0, flex=(0.0, 200.0),
                       step_seconds=(600.0, 900.0)):
    """Each instance's power cap over the run: a list of (start_s, cap_w) steps (start_s from the run's
    start). From steps_file (JSON: one list per --url, in order, of [duration_s, cap_w] steps; the last
    cap holds after them), or random: steps whose duration is drawn uniformly from step_seconds, each
    with a cap of base + a headroom drawn uniformly from flex (a baseline that is always available plus
    flexible load that a curtailment can take away), from a random stream of its own per instance
    (the same caps for every policy). The caps only inform the power_cap policy and the logs."""
    if steps_file:
        with open(steps_file) as f:
            given = json.load(f)
        if len(given) != num_instances or not all(given):
            raise SystemExit(f"{steps_file}: needs one non-empty list of [duration_s, cap_w] steps per --url "
                             f"({num_instances})")
        schedules = []
        for steps in given:
            t, schedule = 0.0, []
            for seconds, cap in steps:
                if seconds <= 0:
                    raise SystemExit(f"{steps_file}: step durations must be positive")
                schedule.append((t, float(cap)))
                t += float(seconds)
            schedules.append(schedule)
        return schedules
    schedules = []
    for instance in range(num_instances):
        rng = random.Random(f"{seed}-power-cap-{instance}")
        t, schedule = 0.0, []
        while t < duration:
            schedule.append((round(t, 3), round(base + rng.uniform(*flex), 1)))
            t += rng.uniform(*step_seconds)
        schedules.append(schedule)
    return schedules


def cap_at(schedule, t):
    """The cap in force `t` seconds into the run."""
    cap = schedule[0][1]
    for start, value in schedule:
        if start > t:
            break
        cap = value
    return cap


def recent_means(path, since):
    """Mean of each column of a gpu_sampler.py CSV over its samples taken at or after `since`
    ({column: mean}, None for a column without values); None if there are no samples."""
    try:
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r.get("power_w") and float(r["time"]) >= since]
    except FileNotFoundError:
        return None
    if not rows:
        return None
    means = {}
    for column in rows[0]:
        values = [float(r[column]) for r in rows if r.get(column)]
        means[column] = statistics.mean(values) if values else None
    return means


def recent_power(path, since):
    """Mean power (W) of a gpu_sampler.py CSV's samples taken at or after `since`; None if there are none."""
    means = recent_means(path, since)
    return means["power_w"] if means else None


def interpolate(points, x):
    """y at x on the line through the (x, y) points, held beyond the first and last."""
    points = sorted(points)
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def prefill_joules(profile, tokens):
    """Joules per uncached prompt token, above decoding, for a prompt of `tokens` uncached tokens: the
    power profile's measurements, interpolated linearly (and held beyond its shortest and longest)."""
    return interpolate([(p["prompt_tokens"], p["joules_per_token"]) for p in profile["prefill"]], tokens)


def power_model(profile):
    """What power_cap uses from a power profile (replay/profile_power.py). Its model of an instance's
    power: idle_w with nothing running; otherwise floor_w (decoding, whatever the batch: on the cards
    profiled so far, decode power barely depends on it) plus its prefill power, up to peak_w (prefill is
    compute bound: more prefill at once takes longer, it does not draw more).
      floor_w  the median decode P50 (the profile's decode_floor_w without decode measurements)
      prefill  joules per uncached prompt token above floor_w, per prompt length: from each measurement's
               energy, (energy_j - floor_w x seconds) / tokens (its joules_per_token if it has no energy)
      peak_w   the highest mean power while prefilling (None: no limit)
      idle_w, c_max (KV cache size in tokens) as in the profile (None if missing)"""
    decode = [p["p50_w"] for p in profile.get("decode", [])]
    floor = statistics.median(decode) if decode else profile.get("decode_floor_w")
    prefill = []
    for p in profile["prefill"]:
        joules = p["joules_per_token"]
        if floor is not None and "energy_j" in p:
            joules = (p["energy_j"] - floor * p["seconds"]) / p["tokens"]
        prefill.append({"prompt_tokens": p["prompt_tokens"], "joules_per_token": max(0.0, joules)})
    peaks = [p["mean_w"] for p in profile["prefill"] if "mean_w" in p]
    return {"idle_w": profile.get("idle_w"), "floor_w": floor, "peak_w": max(peaks) if peaks else None,
            "prefill": prefill, "c_max": profile.get("c_max")}


class PowerMonitor:
    """--policy power_cap: places new sessions and (unless --placement-only) moves sessions off instances
    over their power caps. Every session runs on the instance it is pinned to, turns and calls alike,
    until it is moved. Power model: see power_model. Estimates:
      - a session's prefill power: its uncached prompt tokens per second over the last RATE_WINDOW
        seconds x the profile's joules per uncached token (at its mean uncached tokens per call);
      - an instance's power: its mean power over the last `window` seconds (from its gpu_sampler CSV),
        plus the first prefill of each session placed there that has not finished a call yet (its
        first turn's context, all uncached, over RATE_WINDOW); at least floor_w if no session is in a
        turn there (it will start decoding).
      - an instance's room, in tokens: none if requests wait there (one or more on average over the
        window) or its KV cache use is at least `target_max_kv` percent; otherwise up to that percent
        of its KV cache (the profile's c_max; unlimited without it).

    Placement (once `ready()`; before that, and without power readings, round robin): a new session
    goes to the instance with room for its first turn's context and the most headroom (cap minus
    estimated power with this session's first prefill added); if none has room, the one with the most
    headroom. Each placement writes a power_place event.

    Moves (not with --placement-only; nothing before `ready()`). Every `interval` seconds, for each
    instance (unless it moved sessions less than `cooldown` seconds ago) whose mean power over the last
    `window` seconds is above its cap:
      - targets: the other instances under their caps with room (none: nothing moves);
      - candidates: its sessions in a turn and those whose last turn ended at most `delta` seconds ago,
        except sessions moved less than `cooldown` seconds ago;
      - prefill plan: candidates whose prefill power is at least `min_move_w`, in the order of `rank`:
        "prefill" (most prefill power first), "context" (smallest context first) or "binned" (contexts
        binned at `bins` tokens: smallest bin first, then most prefill power first), until their prefill
        power covers the excess (counted up to peak_w - floor_w: no more prefill can be taken away than
        the instance can draw), or `max_moves` sessions (None: no limit);
      - if that is not enough and the cap is below floor_w (nothing can run there), emptying plan: every
        candidate, provided every session in a turn there is one; it brings the instance to idle_w,
        which meets any cap above that;
      - each moved session goes to the next target, round robin, with room left for its context (its
        context then counts against that room); a prefill plan skips a session that fits nowhere, an
        emptying plan needs them all to fit;
      - if the plan covers the excess, its sessions move; if not, nothing moves.
    Every check of an instance over its cap writes a power_offload event: its power, cap, excess,
    targets and their room, the plan (kind, sessions with their target and prefill power, the estimate),
    and the outcome: "moved", "no_target" or "not_enough". A moved session's next call goes to its new
    instance (a move, with migration_end, as for any policy)."""
    RATE_WINDOW = 60.0

    def __init__(self, router, schedules, start, power_csvs, profiles, events, rank="binned",
                 bins=(32_000, 64_000, 128_000), delta=60.0, cooldown=60.0, window=30.0, interval=5.0,
                 min_move_w=0.5, max_moves=None, target_max_kv=90.0, ready=lambda: True):
        self.router, self.schedules, self.start, self.power_csvs = router, schedules, start, power_csvs
        self.models, self.events = [power_model(p) for p in profiles], events
        self.rank, self.bins = rank, sorted(bins)
        self.delta, self.cooldown, self.window, self.interval = delta, cooldown, window, interval
        self.min_move_w, self.max_moves, self.target_max_kv, self.ready = min_move_w, max_moves, target_max_kv, ready
        self.quiet_until = [0.0] * len(power_csvs)   # per instance: not checked again before
        self.moved_at = {}                           # session -> when it was last moved
        self.placed = {}                             # session -> (time, context of its first turn)
        self.turn = 0                                # round robin over target instances
        router.placer = self.place

    # ---- estimates ----

    def readings(self, now):
        """Per instance: its CSV means over the window (None without samples), and its cap now."""
        return ([recent_means(path, now - self.window) for path in self.power_csvs],
                [cap_at(schedule, now - self.start) for schedule in self.schedules])

    def prefill_watts(self, instance, tokens):
        """Power of prefilling these uncached token counts (one per call) over RATE_WINDOW seconds."""
        if not tokens or sum(tokens) <= 0:
            return 0.0
        return sum(tokens) / self.RATE_WINDOW * prefill_joules(self.models[instance], statistics.mean(tokens))

    def session_watts(self, instance, session, now):
        return self.prefill_watts(instance, [n for t, n in self.router.prefills.get(session, ())
                                             if now - t <= self.RATE_WINDOW])

    def running(self, instance):
        """Its sessions in a turn."""
        return [s for s in self.router.active[instance] if self.router.pinned.get(s) == instance]

    def estimate(self, instance, means, now):
        """Estimated power of the instance (W): see the class docstring."""
        model = self.models[instance]
        power = means["power_w"]
        for session, (placed_at, context) in self.placed.items():
            if self.router.pinned.get(session) == instance and now - placed_at <= self.RATE_WINDOW \
                    and not self.router.prefills.get(session):
                power += self.prefill_watts(instance, [context])
        if not self.running(instance) and model["floor_w"] is not None:
            power = max(power, model["floor_w"])   # (it will start decoding)
        return power

    def room(self, target, means):
        """Tokens the target can still take (0: none): see the class docstring."""
        kv, waiting = means.get("kv_cache_usage_pct"), means.get("requests_waiting")
        if waiting is not None and waiting >= 1 or kv is not None and kv >= self.target_max_kv:
            return 0.0
        c_max = self.models[target]["c_max"]
        return math.inf if kv is None or not c_max else (self.target_max_kv - kv) / 100 * c_max

    # ---- placement ----

    def place(self, session, context, now=None):
        """Instance for a new session, or None for round robin (before ready(), or a missing reading)."""
        now = time.time() if now is None else now
        means, caps = self.readings(now)
        if not self.ready() or any(m is None for m in means):
            return None
        options = []
        for i, m in enumerate(means):
            power = self.estimate(i, m, now) + self.prefill_watts(i, [context])
            options.append({"instance": i, "estimate_w": round(power, 1), "cap_w": caps[i],
                            "headroom_w": round(caps[i] - power, 1), "fits": self.room(i, m) >= context})
        best = max(options, key=lambda o: (o["fits"], o["headroom_w"], -o["instance"]))["instance"]
        self.placed = {s: p for s, p in self.placed.items() if now - p[0] <= self.RATE_WINDOW}
        self.placed[session] = (now, context)
        self.events.write(event="power_place", time=now, session=session, context_tokens=context,
                          instance=best, options=options)
        return best

    # ---- moves ----

    def candidates(self, instance, now):
        """{session: context tokens} of the instance's active sessions and recently ended turns."""
        here = {s: c for s, c in self.router.active[instance].items() if self.router.pinned.get(s) == instance}
        for session, (ended, context) in self.router.turn_ended_at.items():
            if session not in here and now - ended <= self.delta and self.router.pinned.get(session) == instance \
                    and not any(session in a for a in self.router.active):
                here[session] = context
        return here

    def order(self, sessions, watts):
        if self.rank == "prefill":
            key = lambda s: (-watts[s], s)
        elif self.rank == "context":
            key = lambda s: (sessions[s], s)
        else:
            key = lambda s: (bisect.bisect_right(self.bins, sessions[s]), -watts[s], s)
        return sorted(sessions, key=key)

    def fit(self, context, room, turn):
        """The next target, round robin from `turn`, with room for `context` tokens: (target, next turn),
        or None."""
        targets = list(room)
        for k in range(len(targets)):
            to = targets[(turn + k) % len(targets)]
            if room[to] >= context:
                return to, turn + k + 1
        return None

    def plan(self, instance, sessions, power, cap, room, now):
        """(kind, moves, estimated W saved, round robin turn after it); see the class docstring."""
        model = self.models[instance]
        watts = {s: self.session_watts(instance, s, now) for s in sessions}
        most = math.inf if model["peak_w"] is None or model["floor_w"] is None else model["peak_w"] - model["floor_w"]
        excess, left, turn, moves, saved = power - cap, dict(room), self.turn, [], 0.0
        for session in self.order(sessions, watts):
            if saved >= excess or (self.max_moves is not None and len(moves) >= self.max_moves):
                break
            fit = self.fit(sessions[session], left, turn) if watts[session] >= self.min_move_w else None
            if fit is None:
                continue
            (to, turn), left[fit[0]] = fit, left[fit[0]] - sessions[session]
            moves.append({"session": session, "to": to, "context_tokens": sessions[session],
                          "prefill_w": round(watts[session], 1)})
            saved = min(most, saved + watts[session])
        if saved >= excess or model["floor_w"] is None or model["idle_w"] is None or cap >= model["floor_w"]:
            return "prefill", moves, saved, turn
        everyone = self.order(sessions, watts)       # emptying plan
        if not set(self.running(instance)) <= set(sessions) or \
                (self.max_moves is not None and len(everyone) > self.max_moves):
            return "prefill", moves, saved, turn
        left, turn, empty = dict(room), self.turn, []
        for session in everyone:
            fit = self.fit(sessions[session], left, turn)
            if fit is None:
                return "prefill", moves, saved, self.turn
            (to, turn), left[fit[0]] = fit, left[fit[0]] - sessions[session]
            empty.append({"session": session, "to": to, "context_tokens": sessions[session],
                          "prefill_w": round(watts[session], 1)})
        return "empty", empty, power - model["idle_w"], turn

    def check(self, now):
        if not self.ready():
            return
        means, caps = self.readings(now)
        for instance in range(len(means)):
            if now < self.quiet_until[instance] or means[instance] is None or means[instance]["power_w"] <= caps[instance]:
                continue
            power = means[instance]["power_w"]
            room = {j: self.room(j, means[j]) for j in range(len(means)) if j != instance and means[j] is not None
                    and means[j]["power_w"] < caps[j]}
            room = {j: r for j, r in room.items() if r > 0}
            kind, plan, saved, turn = "prefill", [], 0.0, self.turn
            if room:
                sessions = self.candidates(instance, now)
                sessions = {s: c for s, c in sessions.items() if now - self.moved_at.get(s, -math.inf) >= self.cooldown}
                kind, plan, saved, turn = self.plan(instance, sessions, power, caps[instance], room, now)
            outcome = "no_target" if not room else "moved" if plan and saved >= power - caps[instance] else "not_enough"
            if outcome == "moved":
                for move in plan:
                    self.router.pin(move["session"], move["to"])
                    self.moved_at[move["session"]] = now
                self.quiet_until[instance] = now + self.cooldown
                self.turn = turn
            self.events.write(event="power_offload", time=now, instance=instance, power_w=round(power, 1),
                              cap_w=caps[instance], excess_w=round(power - caps[instance], 1), targets=list(room),
                              target_room_tokens={j: (None if r == math.inf else round(r)) for j, r in room.items()},
                              outcome=outcome, plan_kind=kind, plan=plan, planned_w=round(saved, 1),
                              moves=plan if outcome == "moved" else [])

    async def run(self):
        while True:
            await asyncio.sleep(self.interval)
            self.check(time.time())


async def log_power_caps(events, schedules, start, duration):
    """Write a power_cap event (instance, cap_w) when each step of each instance's cap begins."""
    steps = sorted((t, i, cap) for i, schedule in enumerate(schedules) for t, cap in schedule if t < duration)
    for t, instance, cap in steps:
        await asyncio.sleep(max(0.0, start + t - time.time()))
        events.write(event="power_cap", time=time.time(), instance=instance, cap_w=cap)


def load_power_profile(path):
    with open(path) as f:
        profile = json.load(f)
    if not profile.get("prefill"):
        raise SystemExit(f"{path} has no prefill measurements (make it with replay/profile_power.py)")
    return profile


def load_profile(path, model):
    with open(path) as f:
        profile = json.load(f)
    missing = {"c_max", "t_min_s", "t_max_s"} - profile.keys()
    if missing:
        raise SystemExit(f"{path} is not a decode profile (missing {sorted(missing)}); make one with replay/profile_decode.py")
    if profile.get("model") != model:
        print(f"WARNING: {path} was profiled with model {profile.get('model')!r}, the instances serve {model!r}")
    return profile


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

        peaks = [peak_context(t) * args.token_scale for t in traces]   # of the sessions that can be sampled
        if args.state_threshold is None:
            args.state_threshold = int(statistics.median(peaks))
        if args.policy == "adversarial":
            large = sum(p >= args.state_threshold for p in peaks)
            print(f"adversarial: sessions peaking at {args.state_threshold} tokens or more ({large} of {len(peaks)} "
                  f"in the trace) run on {args.url[0]}, the others on {args.url[1]}")

        profiles = None
        if args.policy == "tput_opt":
            profiles = [load_profile(path, model) for path in args.decode_profile]
            profiles = profiles * len(args.url) if len(profiles) == 1 else profiles
            for url, prof in zip(args.url, profiles):
                print(f"tput_opt: {url}: step {prof['t_min_s'] * 1000:.1f} ms + "
                      f"{(prof['t_max_s'] - prof['t_min_s']) * 1000:.1f} ms x context / {prof['c_max']} tokens")

        caps = None
        if args.power_caps or args.power_cap_random:
            caps = power_cap_schedule(len(args.url), args.duration, args.seed, args.power_caps, args.power_cap_base,
                                      tuple(args.power_cap_flex), tuple(args.power_cap_step_seconds))
        power_profiles = None
        if args.policy == "power_cap":
            power_profiles = [load_power_profile(path) for path in args.power_profile]
            power_profiles = power_profiles * len(args.url) if len(power_profiles) == 1 else power_profiles
        power_csvs = args.power_csv or [os.path.join(args.out_dir, f"gpu_{urllib.parse.urlparse(u).port}.csv")
                                        for u in args.url]

        if args.token_salt is None:   # a new one per run: no two runs send the same tokens (see --token-salt)
            args.token_salt = uuid.uuid4().hex[:12]
        start = time.time()
        with open(f"{args.out_dir}/config.json", "w") as f:
            json.dump({**vars(args), "model": model, "decode_profiles": profiles, "power_cap_schedules": caps,
                       "power_profiles": power_profiles, "power_csvs": power_csvs, "max_model_len": max_model_len,
                       "cached_tokens_reported": cache_reported, "system_prompt_tokens": len(shared_prefix),
                       "sessions_available": len(traces), "start_time": start}, f, indent=2)

        router = Router(len(args.url), args.policy, args.move_threshold, args.state_threshold, profiles,
                        args.placement_only)
        kv_pool_db = args.kv_pool_db if os.path.exists(args.kv_pool_db) else None
        if len(args.url) > 1 and kv_pool_db is None:
            print(f"no shared KV pool at {args.kv_pool_db}: moved sessions will recompute their KV")
        replayer = Replayer(http, args.url, model, max_model_len, cache_reported, router, args.on_move,
                            shared_prefix, args.out_dir, kv_pool_db)
        replayer.route_every = args.route_every
        rng = random.Random(args.seed)
        if listed:   # --sessions: exactly these, in this order, from their start turns; never any other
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
        if args.policy == "power_cap":
            monitor = PowerMonitor(router, caps, start, power_csvs, power_profiles, replayer.events,
                                   args.power_rank, args.power_bins, args.power_delta, args.power_cooldown,
                                   args.power_window, args.power_check_interval, args.power_min_move_w,
                                   args.power_max_moves, args.power_target_max_kv,
                                   ready=lambda: not replayer.warming)
            if not args.placement_only:   # (placement only: it places new sessions, and never moves one)
                background.append(asyncio.create_task(monitor.run()))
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
    p.add_argument("--url", required=True, action="append",
                   help="vLLM base URL, e.g. http://127.0.0.1:8100; repeat for several instances")
    p.add_argument("--trace", required=True, help="traces.jsonl from traces/prepare_trace.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mean-interarrival", type=float, required=True,
                   help="mean seconds between session starts (Poisson process; with --slots, only for the first N)")
    p.add_argument("--sessions", metavar="FILE",
                   help="run exactly these sessions, in this order (one per line: session ID and optionally the turn "
                        "it starts at; see read_session_list and replay/sample_sessions.py), arriving as the Poisson "
                        "process of --mean-interarrival; no other session is started. Not with --slots or --warm-start")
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
    p.add_argument("--policy", choices=["sticky", "least_loaded", "least_context", "threshold", "adversarial", "tput_opt",
                                        "power_cap"],
                   default="sticky")
    p.add_argument("--route-every", choices=["turn", "call"], default="turn",
                   help="routing points: the start of every turn (default), or every LLM call (a session may "
                        "move between any two calls of a turn)")
    p.add_argument("--placement-only", action="store_true",
                   help="the policy only places each session's first turn; its later turns stay on that instance "
                        "(no moves). For least_loaded, least_context, threshold, tput_opt and power_cap (which then only "
                        "places new sessions by power headroom)")
    p.add_argument("--move-threshold", type=int, default=2,
                   help="threshold policy: move when another instance has this many fewer calls in progress")
    p.add_argument("--state-threshold", type=int, default=None,
                   help="adversarial policy: sessions whose peak context is at least this many tokens (after "
                        "--token-scale) run on the first --url, the others on the second (default: the median "
                        "peak context of the sessions that can be sampled)")
    p.add_argument("--decode-profile", action="append", default=[],
                   help="tput_opt policy: decode profile (JSON from replay/profile_decode.py); give it once for "
                        "all instances, or once per --url, in the same order")
    g = p.add_argument_group("power caps (logged with any policy; --policy power_cap acts on them)")
    g.add_argument("--power-caps", help="JSON file: one list per --url of [duration_s, cap_w] steps (the last cap "
                                        "holds after them)")
    g.add_argument("--power-cap-random", action="store_true",
                   help="random caps instead: per instance, steps of --power-cap-step-seconds, each with a cap of "
                        "--power-cap-base + a headroom drawn from --power-cap-flex (seeded by --seed)")
    g.add_argument("--power-cap-base", type=float, default=250.0, help="W always available (default 250)")
    g.add_argument("--power-cap-flex", type=float, nargs=2, default=[0.0, 200.0], metavar=("MIN", "MAX"),
                   help="flexible headroom above the base, W (default 0 200)")
    g.add_argument("--power-cap-step-seconds", type=float, nargs=2, default=[600.0, 900.0], metavar=("MIN", "MAX"),
                   help="duration of each cap step, s (default 600 900)")
    g.add_argument("--power-profile", action="append", default=[],
                   help="power_cap: power profile from replay/profile_power.py, once (all instances) or once per --url")
    g.add_argument("--power-csv", action="append", default=[],
                   help="power_cap: each instance's gpu_sampler CSV, once per --url "
                        "(default: OUT_DIR/gpu_<PORT>.csv, as run_experiment.sh writes them)")
    g.add_argument("--power-rank", choices=["prefill", "context", "binned"], default="binned",
                   help="power_cap: order of offloading: most prefill power, smallest context, or smallest context "
                        "bin then most prefill power (default binned)")
    g.add_argument("--power-bins", type=lambda v: [int(x) for x in v.split(",")], default=[32_000, 64_000, 128_000],
                   help="power_cap: context bin edges in tokens (default 32000,64000,128000)")
    g.add_argument("--power-delta", type=float, default=60.0,
                   help="power_cap: sessions whose last turn ended this recently (s) count as active (default 60)")
    g.add_argument("--power-cooldown", type=float, default=60.0,
                   help="power_cap: after offloading, an instance is not checked, and a moved session not moved, "
                        "again for this long (s, default 60)")
    g.add_argument("--power-window", type=float, default=30.0, help="power_cap: power averaged over this long (s, default 30)")
    g.add_argument("--power-min-move-w", type=float, default=0.5,
                   help="power_cap: a session whose estimated prefill power is below this (W) is not moved, but "
                        "to empty an instance (default 0.5)")
    g.add_argument("--power-max-moves", type=int, default=None,
                   help="power_cap: at most this many sessions moved per decision (default: no limit; a cap below "
                        "the decode floor can only be met by emptying the instance)")
    g.add_argument("--power-target-max-kv", type=float, default=90.0,
                   help="power_cap: never move onto an instance with requests waiting, or past this KV cache use "
                        "(%%: its mean over --power-window plus the contexts moved there, out of the profile's c_max; "
                        "default 90)")
    g.add_argument("--power-check-interval", type=float, default=5.0, help="power_cap: seconds between checks (default 5)")
    p.add_argument("--on-move", choices=["wait", "recompute"], default="wait",
                   help="when a session moves: load its KV from the shared pool, or recompute it")
    p.add_argument("--kv-pool-db", default=f"/dev/shm/{os.environ.get('KV_POOL_NAME', 'kvpool')}.db",
                   help="the shared KV pool's index, read for migration_end times "
                        "(default: /dev/shm/$KV_POOL_NAME.db, KV_POOL_NAME defaults to kvpool)")
    args = p.parse_args()
    if args.slots is not None and args.slots < 1:
        p.error("--slots must be at least 1")
    if args.warm_start and args.slots is None:
        p.error("--warm-start needs --slots (it warm-starts the first N sessions)")
    if args.sessions and (args.slots is not None or args.warm_start):
        p.error("--sessions sets the sessions and their start turns: not with --slots or --warm-start")
    if args.policy == "adversarial" and len(args.url) != 2:
        p.error("--policy adversarial needs exactly 2 instances (--url twice)")
    if args.policy == "tput_opt" and len(args.decode_profile) not in (1, len(args.url)):
        p.error("--policy tput_opt needs --decode-profile once (all instances) or once per --url")
    if args.power_caps and args.power_cap_random:
        p.error("give --power-caps or --power-cap-random, not both")
    if args.policy == "power_cap":
        if not (args.power_caps or args.power_cap_random):
            p.error("--policy power_cap needs --power-caps FILE or --power-cap-random")
        if len(args.power_profile) not in (1, len(args.url)):
            p.error("--policy power_cap needs --power-profile once (all instances) or once per --url")
    if args.power_csv and len(args.power_csv) != len(args.url):
        p.error("--power-csv: once per --url")
    if len(args.url) == 1 and args.policy != "sticky":
        p.error(f"one instance (--url once): only --policy sticky (with nowhere else to go, {args.policy} could "
                f"only make the same choice)")
    asyncio.run(main(args))
