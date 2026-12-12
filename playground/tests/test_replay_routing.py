"""Tests for replay.py's routing across instances (step 4). No GPU needed; run inside the container:

    apptainer exec "$SIF" python3 tests/test_replay_routing.py

Starts two mock vLLM servers, which record every request they receive, generates a small trace, runs
replay.py under each policy and on-move setting, and checks the results against what the servers
actually received:
  - each call reached the instance it logged, with its X-Request-Id; every prompt starts with the
    shared system prompt; no session is replayed twice
  - routing happens at the routing points: every call of a turn runs on the instance of its turn_start
    event (unless --migrate call); moved_from is set exactly when that differs from the previous turn's; only
    the first call of a moved turn is marked 'moved', and with --on-move recompute exactly those calls
    opt out of loading
  - the run ends at --duration, or earlier once every session has finished; running out of sessions
    is reported (sessions_exhausted, run_end)
  - every finished turn has a turn_end (same instance, its number of LLM calls, after its last call)
  - turn_start carries the turn's context (first call's prompt length); round_robin places new sessions round
    robin and never moves them (--migrate is refused for it)
  - --slots: the first N sessions start Poisson, each later one when a slot frees up by the trace's idle times
    alone (replay.start_times), on time, the same for every policy; live_sessions is recorded right
  - least_loaded: every placement follows the rule, from what the router saw then (active sessions, recorded
    with each decision); ties stay put. Without --migrate it only places (nothing moves); with --migrate turn,
    sessions move at turn starts only; with --migrate call, also within turns, every moved call marked, with its
    migration_end (from the session's call before it) and, with --on-move recompute, opting out of loading
  - --sessions (from sample_sessions.py) on one instance: exactly the listed sessions, in order, from their
    start turns, nothing recycled; with --slots and --warm-start, the usual slot schedule over the listed order
    and warm start turns; lists that cannot run as given, start turns with --warm-start, and other policies on
    one instance, refused;
    each run sends its own token IDs (--token-salt), the same calls and lengths, and a given salt repeats them
  - a custom policy, written as a new file in replay/policies/: listed under --policy with its own options;
    route_session places; route_turn / route_call are asked only as --migrate allows and their answers are
    used; every decision sees its session (status, turn, call, times) and a consistent cluster; naming a
    virtual location sends the session there (virtual_move by "policy"); decisions see locations and caps
  - --topology (locations A and C with a GPU each, virtual B; the mocks keep a real index-only KV pool as the
    pool tier would, with the topology's links): instances and locations from the file, per-location caps
    logged; sessions a policy tells to leave (state.leave) do so at once or after their call, make no more calls,
    and their virtual_move matches the pool (every chunk of their last call's context at B, pre-copied when told
    and the rest when leaving, over the topology's link, or already streamed there over a continuous one;
    kv_arrived_at = the last arrival)
  - --warm-start: the first N sessions start at warm_turn's turn, at once; measurement_start comes when the last
    of them finished its first call; their first calls (only) are marked warmup
  - finished calls count vLLM's output tokens; a call stopped mid-stream is marked partial and counts the tokens it
    received (the mocks send 1-3 tokens per chunk and log how many they sent)
  - every moved turn has one migration_end: with a pool, at the end of the moved call's wait (the mocks
    write pool-style `waits` records for some calls, a moment after the response, like vLLM) or at its
    send time if it did not wait; with recompute or no pool, at the call's first token
(The mock servers print errors when the replay aborts their streams at its time limit; that is expected.)
"""
import collections, json, os, random, sqlite3, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "replay", "replay.py")
MOCK = r'''# Mock vLLM: /v1/models, /tokenize, streaming /v1/completions; records every request it receives.
import asyncio, json, sqlite3, sys, time
from aiohttp import web
port = int(sys.argv[1]); log = open(f"received_{port}.jsonl", "a")
pool = None
if len(sys.argv) > 3:   # keep a KV pool as vLLM's pool tier would (index-only): see record_context
    import hashlib; spec = json.loads(sys.argv[3]); sys.path.insert(0, spec["kvshare"])
    from kv_pool import KVPool, network_config
    pool = KVPool(spec["name"], {"slot_bytes": 1000, "stores_data": False}, network_config(**spec["network"]))
    pool.register_site(spec["site"], None)
async def record_context(rid, tokens):
    """Store the context's chunks (one per full 16 tokens, keyed by a hash of the whole prefix, like vLLM's
    block hashes) and, a moment after the response like vLLM, record the request's keys."""
    keys = [hashlib.sha1(json.dumps(tokens[:16 * (i + 1)]).encode()).digest() for i in range(len(tokens) // 16)]
    pool.mark_ready(pool.reserve(keys, spec["site"]))
    await asyncio.sleep(0.2)
    pool.record_request(spec["site"], f"cmpl-{rid}-0-ab12", keys)
async def record_wait(rid, first, until):   # like the pool tier: written when the request finishes
    await asyncio.sleep(0.3)
    db = sqlite3.connect("waits.db", timeout=10)
    with db:
        db.execute("INSERT INTO waits VALUES (?, ?, ?, ?, ?)", (f"site-{port}", f"cmpl-{rid}-0-ab12", first, until, 3))
    db.close()
async def models(r): return web.json_response({"data": [{"id": "m", "max_model_len": int(sys.argv[2])}]})
async def tokenize(r):
    b = await r.json(); return web.json_response({"tokens": [1000 + ord(c) % 5000 for c in b["prompt"]], "count": 0, "max_model_len": 0})
async def comp(r):
    b = await r.json(); n = b["max_tokens"]; rid = r.headers.get("X-Request-Id")
    # requests whose id ends in an even hex digit "wait" 0.05 s for 3 chunks (unless they opt out of loading)
    wait = [time.time(), time.time() + 0.05] if rid and not b.get("kv_transfer_params") and int(rid[-1], 16) % 2 == 0 else None
    log.write(json.dumps({"port": port, "request_id": rid, "kv": b.get("kv_transfer_params"), "wait": wait,
                          "prompt_len": len(b["prompt"]), "head": b["prompt"][:40], "tail": b["prompt"][-20:]}) + "\n"); log.flush()
    resp = web.StreamResponse(); await resp.prepare(r); await asyncio.sleep(0.05)
    sent = 0   # tokens go out 1-3 per chunk, as vLLM merges outputs the client has not read yet
    try:
        while sent < n:
            if r.transport is None or r.transport.is_closing():   # the client went away (e.g. aborted)
                break
            k = min(n - sent, 1 + sent % 3)
            await resp.write(b"data: " + json.dumps({"choices": [{"text": "x" * k, "token_ids": [7] * k}]}).encode() + b"\n\n")
            sent += k
            await asyncio.sleep(0.002 * k)
    finally:   # how many tokens went out before the stream ended (the replay may abort it)
        with open(f"sent_{port}.jsonl", "a") as f: f.write(json.dumps({"request_id": rid, "sent": sent}) + "\n")
    usage = {"prompt_tokens": len(b["prompt"]), "completion_tokens": n}
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")
    if wait and not pool: asyncio.create_task(record_wait(rid, *wait))
    if pool: asyncio.create_task(record_context(rid, b["prompt"] + [7] * sent))
    return resp
app = web.Application(); app.router.add_get("/v1/models", models); app.router.add_post("/tokenize", tokenize); app.router.add_post("/v1/completions", comp)
web.run_app(app, host="127.0.0.1", port=port, print=None)
'''


def make_inputs(sessions=12, turns=3):
    rng = random.Random(1)

    def calls(n, start):
        out, p = [], start
        for i in range(n):
            o = rng.randint(5, 30)
            c = {"prompt_tokens": p, "cache_read": max(0, p - 50), "output_tokens": o, "tool_idle": 0.1}
            out.append(c)
            p += o + rng.randint(10, 60)
        return out

    with open("traces.jsonl", "w") as f:
        for s in range(sessions):
            all_turns, start = [], 300
            for t in range(turns):
                cs = calls(3, start)
                peak = max(c["prompt_tokens"] + c["output_tokens"] for c in cs)   # as traces/prepare_trace.py
                all_turns.append({"think_time": 0 if t == 0 else 0.3, "max_context": peak, "calls": cs})
                start = cs[-1]["prompt_tokens"] + 80
            f.write(json.dumps({"session_id": f"S{s}", "turns": all_turns}) + "\n")
    with open("system_prompt.txt", "w") as f:
        f.write("You are a helpful agent. " * 8)   # the mock tokenizes one token per character
    with open("mock_vllm.py", "w") as f:
        f.write(MOCK)
    db = sqlite3.connect("waits.db")   # same table as kvshare/kv_pool.py's
    db.execute("CREATE TABLE waits (site TEXT, req_id TEXT, first_wait_at REAL, wait_until REAL, chunks INTEGER, "
               "PRIMARY KEY (site, req_id))")
    db.commit()
    db.close()


PORTS = [18401, 18402]
failures = []
loaded_moves = collections.Counter()   # moved turns over all runs with a pool: waited for it / KV ready at send
partials = collections.Counter()       # calls stopped mid-stream over all runs (check_output_counts)


def check(cond, msg):
    print(f"   {'OK  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def run(name, urls, *extra, duration=60, interarrival=0.4, kv_pool_db="waits.db", ports=PORTS):
    for port in ports:   # truncate (the mocks keep these files open in append mode)
        open(f"received_{port}.jsonl", "w").close()
        open(f"sent_{port}.jsonl", "w").close()
    out = f"out_{name}"
    cmd = [sys.executable, R, "--trace", "traces.jsonl", "--out-dir", out, "--mean-interarrival", str(interarrival),
           "--duration", str(duration), "--system-prompt", "system_prompt.txt", "--kv-pool-db", kv_pool_db]
    for port in urls:
        cmd += ["--url", f"http://127.0.0.1:{port}"]
    start = time.monotonic()
    proc = subprocess.run(cmd + list(extra), capture_output=True, text=True)
    elapsed = time.monotonic() - start
    calls = [json.loads(l) for l in open(f"{out}/calls.jsonl")]
    events = [json.loads(l) for l in open(f"{out}/events.jsonl")]
    received = {}
    for port in ports:
        for l in open(f"received_{port}.jsonl"):
            r = json.loads(l)
            if r["request_id"]:
                received[r["request_id"]] = r
    print(f"[{name}] {len(calls)} calls, {sum(e['event'] == 'session_start' for e in events)} sessions, "
          f"{elapsed:.1f}s; replay said: {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr[-300:]}")
    return calls, events, received, proc, elapsed


def check_output_counts(calls, ports):
    """Finished calls count vLLM's output tokens and are not partial; a call stopped mid-stream (aborted)
    is partial and counts the tokens it received: what the server had sent, but for a chunk or two still
    on their way; it is never more."""
    stopped = [c for c in calls if c["status"] != "ok" and c["ttft_s"] is not None]
    sent, deadline = {}, time.time() + 3
    while True:   # (a mock writes what it sent once it notices the client left, which can come after the run)
        for port in ports:
            if os.path.exists(f"sent_{port}.jsonl"):
                for line in open(f"sent_{port}.jsonl"):
                    r = json.loads(line)
                    sent[r["request_id"]] = r["sent"]
        if all(c["request_id"] in sent for c in stopped) or time.time() > deadline:
            break
        time.sleep(0.1)
    ok = [c for c in calls if c["status"] == "ok"]
    check(all(not c["partial"] and c["output_tokens"] == c["output_tokens_target"] for c in ok),
          "finished calls: not partial, output_tokens = vLLM's count")
    wrong = [c for c in stopped if not (c["partial"] and c["request_id"] in sent and
                                        sent[c["request_id"]] - 6 <= c["output_tokens"] <= sent[c["request_id"]])]
    check(not wrong, f"calls stopped mid-stream ({len(stopped)}): partial, output_tokens = the tokens received "
                     f"(within two chunks of what the server sent)" + (f"; first wrong: {wrong[0]}" if wrong else ""))
    partials["stopped mid-stream"] += len(stopped)
    partials["multi-token chunks among them"] += sum(1 for c in stopped if c["output_tokens"] >= 2)


def common(calls, events, received, proc, ports, per_call=False):
    ok_calls = [c for c in calls if c["status"] == "ok"]
    check("(0 failed)" in proc.stdout, "no session failed")
    check(all(c["status"] in ("ok", "aborted") for c in calls), "no call errors")
    check(all(c["request_id"] in received for c in ok_calls), "every completed call reached a server with its X-Request-Id")
    check(all(received[c["request_id"]]["port"] == ports[c["instance"]] for c in ok_calls),
          "each call went to the instance it logged")
    system = [1000 + ord(ch) % 5000 for ch in open("system_prompt.txt").read()]
    check(all(received[c["request_id"]]["head"] == system[:len(received[c["request_id"]]["head"])] for c in ok_calls),
          f"every prompt starts with the {len(system)}-token shared system prompt")
    ids = [e["session_id"] for e in events if e["event"] == "session_start"]
    check(len(ids) == len(set(ids)), f"no session replayed twice ({len(ids)} sessions)")
    ends = [e for e in events if e["event"] == "run_end"]
    check(len(ends) == 1 and events[-1]["event"] == "run_end", "exactly one run_end event, the last one")
    check_turns(calls, events, per_call)
    check_turn_ends(calls, events)
    check_output_counts(calls, ports)
    first_calls = {(c["session"], c["turn"]): c for c in calls if c["agent"] == "main" and c["call"] == 0}
    starts = [e for e in events if e["event"] == "turn_start"]
    check(all(e["context_tokens"] == first_calls[(e["session"], e["turn"])]["prompt_tokens_target"]
              for e in starts if (e["session"], e["turn"]) in first_calls),
          "turn_start's context_tokens is the prompt length of the turn's first call")
    return ok_calls


def check_turn_ends(calls, events):
    """Every turn of a finished session has a turn_end after its last call; cut sessions miss at most
    the turn they were cut in."""
    starts = {(e["session"], e["turn"]): e for e in events if e["event"] == "turn_start"}
    ends = {(e["session"], e["turn"]): e for e in events if e["event"] == "turn_end"}
    finished = {e["session"] for e in events if e["event"] == "session_end"}
    cut = {e["session"]: e["turn"] for e in events if e["event"] == "session_cut"}
    left = {e["session"]: e["turn"] for e in events if e["event"] == "virtual_move"}   # (mid-turn: no turn_end)
    per_turn = collections.defaultdict(list)
    for c in calls:
        per_turn[(c["session"], c["turn"])].append(c)
    problems = []
    for key, start in starts.items():
        end = ends.get(key)
        if end is None:
            if key[0] in finished or key[1] not in (cut.get(key[0]), left.get(key[0])):
                problems.append(f"turn {key} has no turn_end")
            continue
        last = max(c["start_time"] + c["e2e_s"] for c in per_turn[key])
        last_instance = max(per_turn[key], key=lambda c: c["start_time"])["instance"] if per_turn[key] else start["instance"]
        if end["instance"] != last_instance or end["llm_calls"] != len(per_turn[key]) \
                or not start["time"] <= last <= end["time"] or abs(end["duration_s"] - (end["time"] - start["time"])) > 0.01:
            problems.append(f"turn {key}: turn_end {end} does not match its calls")
    check(not problems and len(ends) > 0, f"every finished turn has a matching turn_end ({len(ends)})"
                                          + (f": {problems[:3]}" if problems else ""))


def check_migrations(ok_calls, events, received, kv, calls=None):
    """One migration_end per moved call (completed), at the time the KV was ready, from the instance of
    the session's call before it."""
    migrations = {(e["session"], e["turn"], e["call"]): e for e in events if e["event"] == "migration_end"}
    moved_calls = {(c["session"], c["turn"], c["call"]): c for c in ok_calls if c["moved"]}
    before = previous_instances(calls if calls is not None else ok_calls, events)
    check(len(migrations) == sum(e["event"] == "migration_end" for e in events) and migrations.keys() == moved_calls.keys(),
          f"one migration_end per moved call ({len(migrations)} vs {len(moved_calls)})")
    problems, waited = [], 0
    for key, m in migrations.items():
        c = moved_calls.get(key)
        if c is None:
            continue
        wait = received[c["request_id"]]["wait"]
        if kv == "loaded" and wait:
            expect, waited = wait[1], waited + 1
        elif kv == "loaded":
            expect = c["start_time"]
        else:
            expect = c["start_time"] + c["ttft_s"]
        if m["kv"] != kv or m["from_instance"] != before[c["request_id"]] or m["to_instance"] != c["instance"] \
                or m["request_id"] != c["request_id"] or abs(m["time"] - expect) > 1e-6 \
                or (kv == "loaded" and m["chunks_waited"] != (3 if wait else 0)):
            problems.append(f"{key}: {m}")
    check(not problems, f"migration_end ({kv}): instances and KV-ready time match"
                        + (f" ({waited} waited for the pool, {len(migrations) - waited} did not)" if kv == "loaded" else "")
                        + (f": {problems[:2]}" if problems else ""))
    if kv == "loaded":   # checked over all runs at the end (each case has a 1/2 chance per move)
        loaded_moves["waited"] += waited
        loaded_moves["ready"] += len(migrations) - waited


def previous_instances(calls, events):
    """For each call (by request id): the instance of the session's call before it (any status), or the
    session's start instance for its first call."""
    start = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    by_session, before = collections.defaultdict(list), {}
    for c in calls:
        by_session[c["session"]].append(c)
    for session, cs in by_session.items():
        previous = start[session]
        for c in sorted(cs, key=lambda c: c["start_time"]):
            before[c["request_id"]] = previous
            previous = c["instance"]
    return before


def check_turns(calls, events, per_call=False):
    """Routing: each turn's first call runs on its turn_start's instance, moved_from matches the session's
    call before it, and a call is marked 'moved' exactly when it runs elsewhere than that call; only first
    calls of turns move, unless per_call (--route-every call)."""
    problems, before = [], previous_instances(calls, events)
    starts = {(e["session"], e["turn"]): e for e in events if e["event"] == "turn_start"}
    for c in calls:
        moved = c["instance"] != before[c["request_id"]]
        if c["moved"] != moved:
            problems.append(f"call {c['request_id']}: moved {c['moved']}, but it ran on {c['instance']} after {before[c['request_id']]}")
        if c["call"] == 0:
            e = starts[(c["session"], c["turn"])]
            if c["instance"] != e["instance"] or e.get("moved_from") != (before[c["request_id"]] if moved else None):
                problems.append(f"call {c['request_id']}: not on its turn's instance, or moved_from does not match")
        elif moved and not per_call:
            problems.append(f"call {c['request_id']}: a later call of a turn moved")
    check(not problems, f"every turn starts on its instance; 'moved' and moved_from match the session's calls "
                        f"({sum(c['moved'] for c in calls)} moved calls{', any call may move' if per_call else ''})"
                        + (f": {problems[:3]}" if problems else ""))
    return {(e["session"], e["turn"]) for e in events if "moved_from" in e}


def check_slots(events, config, proc, slots):
    """--slots: the schedule follows replay.start_times exactly (from the trace and seed only), sessions start on
    time, and the live count, while above `slots` because the mocks' calls take time, is recorded right."""
    sys.path.insert(0, os.path.dirname(R))
    from replay import start_times
    order = [json.loads(line) for line in open("traces.jsonl")]
    rng = random.Random(config["seed"])
    rng.shuffle(order)
    expected = start_times(order, config["mean_interarrival"], rng, slots, config["max_model_len"])
    starts = sorted((e for e in events if e["event"] == "session_start"), key=lambda e: e["session"])
    check(len(starts) == len(order), f"every session started ({len(starts)})")
    check([(e["slot"], e["scheduled_at"]) for e in starts] == [(slot, round(t, 3)) for t, slot in expected[:len(starts)]],
          "each session got the slot and start time of the precomputed schedule")
    late = [e["time"] - config["start_time"] - e["scheduled_at"] for e in starts]
    check(all(-0.01 < d < 0.1 for d in late), f"and started on time (at most {max(late):.3f}s late)")
    ends = [e["time"] for e in events if e["event"] in ("session_end", "session_clipped", "session_cut")]
    for e in starts:   # live = started before (or with) this one, minus ended before it
        live = sum(s["time"] <= e["time"] for s in starts) - sum(t < e["time"] for t in ends)
        if e["live_sessions"] != live:
            check(False, f"session {e['session']}: live_sessions {e['live_sessions']}, expected {live}")
            break
    else:
        check(True, "live_sessions counts the sessions running at each start")
    most = max(e["live_sessions"] for e in starts)
    check(most > slots, f"the mocks' calls take time, so sessions outlast their slot: up to {most} live with {slots} slots")
    check(f"at most {most} sessions were live at once ({slots} slots)" in proc.stdout, "the end-of-run summary reports it")


def check_least(events, policy="least_loaded"):
    """least_loaded: every placement follows the rule, from what the router saw then (recorded in
    session_start / turn_start): the fewest active sessions, ties staying put (a new session: the
    lowest index)."""
    key = "active_sessions"
    no_calls = {(e["session"], e["turn"]) for e in events if e["event"] == "turn_end" and e["llm_calls"] == 0}
    home, wrong, checked = {}, [], 0
    for e in sorted((e for e in events if e["event"] in ("session_start", "turn_start")), key=lambda e: e["time"]):
        seen, here = e[key], home.get(e["session"])
        if e["event"] == "session_start":
            checked += 1
            if e["instance"] != min(range(len(seen)), key=lambda i: (seen[i], i)):
                wrong.append(e)
        elif e["turn"] > 0 and (e["session"], e["turn"]) not in no_calls:
            checked += 1
            if e["instance"] != min(range(len(seen)), key=lambda i: (seen[i], i != here, i)):
                wrong.append(e)
        home[e["session"]] = e["instance"]
    check(checked > 0 and not wrong, f"{policy}: all {checked} placements follow the rule (ties stay put)"
                                     + (f"; first wrong: {wrong[0]}" if wrong else ""))
    ties = sum(1 for e in events if e["event"] == "turn_start" and e["turn"] > 0 and len(set(e[key])) == 1)
    print(f"   ({ties} placements were ties)")


def check_warm_start(calls, events, config, slots):
    """--warm-start: the first `slots` sessions start at replay.warm_turn's turn (its own seeded random
    stream), skip the turns before it and start it at once without moving; later sessions start at turn
    0; the schedule uses the time left from each first turn; measurement_start comes once, when the
    last of the warm sessions finished its first call (or ended); exactly the calls of the warm
    sessions' first calls (only) are marked warmup."""
    sys.path.insert(0, os.path.dirname(R))
    from replay import start_times, warm_turn
    order = [json.loads(line) for line in open("traces.jsonl")]
    rng = random.Random(config["seed"])
    rng.shuffle(order)                     # (rng is now where replay.py's schedule starts)
    warm_rng = random.Random(f"{config['seed']}-warm")
    firsts = [warm_turn(order[i], config["max_model_len"], warm_rng) for i in range(slots)]
    starts = {e["session"]: e for e in events if e["event"] == "session_start"}
    check([starts[i].get("first_turn") for i in range(slots)] == firsts and any(firsts),
          f"the first {slots} sessions start at their warm_turn: {firsts}")
    check(all("first_turn" not in e for i, e in starts.items() if i >= slots), "later sessions start at turn 0")
    turns = collections.defaultdict(list)
    for e in events:
        if e["event"] == "turn_start":
            turns[e["session"]].append(e)
    check(all(min(t["turn"] for t in turns[i]) == (firsts[i] if i < slots else 0) for i in turns),
          "no session plays a turn before its first turn")
    first_events = [min(turns[i], key=lambda t: t["turn"]) for i in range(slots) if turns[i]]
    check(all("moved_from" not in t and t["time"] - starts[t["session"]]["time"] < 0.05 for t in first_events),
          "a warm session starts its first turn at once (no think time), where it was placed")
    expected = start_times(order, config["mean_interarrival"], rng, slots, config["max_model_len"],
                           firsts + [0] * (len(order) - slots))
    check([(starts[i]["slot"], starts[i]["scheduled_at"]) for i in sorted(starts)] ==
          [(slot, round(t, 3)) for t, slot in expected[:len(starts)]], "slots free up by the time left from each first turn")
    over = []
    for i in range(slots):   # when session i's first call ended (its record is written then), or the session did
        end = [c["start_time"] + c["e2e_s"] for c in calls if c["session"] == i and c["turn"] == firsts[i] and c["call"] == 0
               and c["e2e_s"] is not None]
        end += [e["time"] for e in events if e.get("session") == i and e["event"] in ("session_end", "session_clipped", "session_cut")]
        over.append(min(end))
    marks = [e["time"] for e in events if e["event"] == "measurement_start"]
    check(len(marks) == 1 and abs(marks[0] - max(over)) < 0.05,
          f"measurement_start once, when the last warm session's first call ended ({marks} vs {max(over):.3f})")
    expected_warmup = {(c["session"], c["turn"], c["call"]) for c in calls
                       if c["session"] < slots and c["turn"] == firsts[c["session"]] and c["agent"] == "main" and c["call"] == 0}
    check({(c["session"], c["turn"], c["call"]) for c in calls if c["warmup"]} == expected_warmup and expected_warmup,
          f"exactly the warm sessions' first calls ({len(expected_warmup)}) are marked warmup, not the rest of their first turns")


CUSTOM_POLICY = os.path.join(os.path.dirname(R), "policies", f"zz_test_custom_{os.getpid()}.py")
CUSTOM_SOURCE = """
import json
from policies import Router, register


@register
class TestCustom(Router):
    \"\"\"Written by tests/test_replay_routing.py (and removed after it): logs what every decision sees.\"\"\"
    name = "test_custom"

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument("--test-log", help="where TestCustom logs its decisions")
        parser.add_argument("--test-virtual", help="send session 0 there at its second turn")
        parser.add_argument("--test-stay", action="store_true", help="never move sessions between GPUs")
        parser.add_argument("--test-leave-at", type=float, help="at the first decision this many s after the start, "
                            "tell the oldest live session at each location with GPUs to leave (state.leave)")
        parser.add_argument("--test-leave-to", help="... for this virtual location")

    def log(self, decision, session, info, state):
        workers = [{"index": w.index, "location": w.location, "active": w.active_sessions,
                    "in_flight": w.calls_in_flight, "sessions": sorted(w.sessions),
                    "statuses": [s.status for s in w.sessions.values()], "power_w": w.power_w,
                    "metrics": w.metrics} for w in state.workers]
        with open(self.args.test_log, "a") as f:
            f.write(json.dumps({"decision": decision, "now": state.now, "session": session.index,
                                "worker": session.worker, "status": session.status, "turn": session.turn,
                                "call": session.call, "turn_arrived_at": session.turn_arrived_at,
                                "assigned_at": session.assigned_at, "info": vars(info) if info else None,
                                "workers": workers, "live": sorted(state.sessions),
                                "locations": {n: [l.virtual, l.cap_w, l.power_w] for n, l in state.locations.items()}})
                    + "\\n")

    def maybe_leave(self, state):
        if self.args.test_leave_at is None or getattr(self, "left", False) \
                or state.now - state.start < self.args.test_leave_at:
            return
        told = []
        for w in state.workers:
            here = sorted(s for s, x in w.sessions.items() if x.leaving is None)
            if here:
                told.append([here[0], w.location])
        if not told:   # (no session placed yet: at a later decision)
            return
        self.left = True
        for s, _ in told:
            state.leave(state.sessions[s], self.args.test_leave_to)
        with open(self.args.test_log, "a") as f:
            f.write(json.dumps({"decision": "leave", "now": state.now, "told": told}) + "\\n")

    def route_session(self, session, state):
        self.log("session", session, None, state)
        self.maybe_leave(state)
        return session.index % len(state.workers)

    def route_turn(self, session, turn, state):
        self.log("turn", session, turn, state)
        self.maybe_leave(state)
        if self.args.test_virtual and session.index == 0 and turn.index == 1:
            return self.args.test_virtual
        return session.worker if self.args.test_stay else (session.worker + 1) % len(state.workers)

    def route_call(self, session, call, state):
        self.log("call", session, call, state)
        self.maybe_leave(state)
        return session.worker
"""


def check_custom_policy():
    """A policy written as a new file in replay/policies/ (TestCustom above): it shows up under --policy with its
    own options, its decisions are used and are only asked for as --migrate allows, and every decision sees the
    session it is for (status, turn, call, times) and a cluster whose bookkeeping adds up."""
    def logged(path):
        return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def consistent(entries):
        problems = []
        for e in (e for e in entries if e["decision"] != "leave"):
            for w in e["workers"]:
                if w["active"] != sum(st != "think" for st in w["statuses"]) or \
                        w["in_flight"] != sum(st.startswith("llm") for st in w["statuses"]):
                    problems.append(f"worker {w['index']}: counts do not match its sessions' statuses: {w}")
                if w["power_w"] != [None, None, None] or w["metrics"] != {}:
                    problems.append(f"no gpu_<PORT>.csv here, but power/metrics: {w['power_w']}, {w['metrics']}")
            here = [x for w in e["workers"] for x in w["sessions"]] + ([e["session"]] if e["decision"] == "session" else [])
            if sorted(here) != e["live"] or e["session"] not in e["live"]:   # (a session being placed: on no worker yet)
                problems.append(f"the workers' sessions {sorted(here)} are not the live sessions {e['live']}")
            if e["decision"] == "session" and (e["worker"] is not None or e["status"] != "think"):
                problems.append(f"route_session: a new session has no worker yet and is between turns: {e}")
            if e["decision"] == "turn" and not (e["status"] == "think" and e["info"]["session"] == e["session"]
                                                and e["info"]["index"] == e["turn"]
                                                and e["info"]["arrived_at"] == e["turn_arrived_at"] <= e["now"]
                                                and e["session"] in e["workers"][e["worker"]]["sessions"]):
                problems.append(f"route_turn: wrong view of its session: {e}")
            if e["decision"] == "call" and not (e["status"] == "tool" and e["info"]["turn"] == e["turn"]
                                                and e["info"]["session"] == e["session"] and e["info"]["index"] >= 1
                                                and e["call"] == e["info"]["index"] - 1):
                problems.append(f"route_call: wrong view of its session: {e}")
        return problems

    helped = subprocess.run([sys.executable, R, "--help"], capture_output=True, text=True).stdout
    check("test_custom" in helped and "--test-log" in helped, "a new file in replay/policies/ adds a --policy and its options")

    calls, events, received, proc, _ = run("custom_place", PORTS, "--policy", "test_custom", "--test-log", "log_place.jsonl")
    ok = common(calls, events, received, proc, PORTS)
    entries = logged("log_place.jsonl")
    starts = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    check(starts and all(i == s % 2 for s, i in starts.items()), "route_session's answers place the sessions")
    check({e["decision"] for e in entries} == {"session"} and not any(c["moved"] for c in ok),
          "without --migrate, only route_session is asked: nothing moves")

    calls, events, received, proc, _ = run("custom_turn", PORTS, "--policy", "test_custom", "--migrate", "turn",
                                           "--test-log", "log_turn.jsonl")
    ok = common(calls, events, received, proc, PORTS)
    entries = logged("log_turn.jsonl")
    turns = collections.defaultdict(list)
    for e in events:
        if e["event"] == "turn_start":
            turns[e["session"]].append(e["instance"])
    check(turns and all(b == (a + 1) % 2 for t in turns.values() for a, b in zip(t, t[1:])),
          "--migrate turn: route_turn's answers move every later turn (here: to the other worker)")
    check({e["decision"] for e in entries} == {"session", "turn"}, "--migrate turn: route_call is never asked")
    problems = consistent(entries)

    calls, events, received, proc, _ = run("custom_call", PORTS, "--policy", "test_custom", "--migrate", "call",
                                           "--test-log", "log_call.jsonl")
    ok = common(calls, events, received, proc, PORTS)
    entries = logged("log_call.jsonl")
    check({e["decision"] for e in entries} == {"session", "turn", "call"}
          and not any(c["moved"] for c in ok if c["call"] > 0),
          "--migrate call: route_call is asked too (here it keeps every call on the turn's worker)")
    problems += consistent(entries)
    check(not problems, f"every decision saw its session and a consistent cluster ({len(entries)} decisions)"
          + (f": {problems[:2]}" if problems else ""))

TOPO_PORTS = [18403, 18404]


def check_topology():
    """--topology with locations A (port 18403) and C (18404) and the virtual location B, run with two mocks that
    keep a real KV pool with the topology's links (A -> B continuous: every chunk A stores is streamed to B; C -> B
    on demand, 0.1 s per chunk). Per-location caps; a policy (TestCustom) tells the oldest live session at A and
    at C to leave for B at 1.5 s (state.leave), and later sends one there by naming it from route_turn."""
    sys.path.insert(0, os.path.join(os.path.dirname(R), "..", "kvshare"))
    sys.path.insert(0, os.path.dirname(R))
    import topology
    from kv_pool import KVPool
    topo = {"locations": {"A": {"gpus": [{"id": "GPU-a", "port": TOPO_PORTS[0]}]}, "B": {"gpus": []},
                          "C": {"gpus": [{"id": "GPU-c", "port": TOPO_PORTS[1]}]}},
            "wan": {"bandwidth": 20000, "latency": 0.05},
            "wan_overrides": {"A->B": {"mode": "continuous", "bandwidth": 1e6, "latency": 0.01}}}
    json.dump(topo, open("topology.json", "w"))
    json.dump({"A": [[1, 300], [1, 200]], "C": [[5, 100]]}, open("loc_caps.json", "w"))
    with open("long_traces.jsonl", "w") as f:   # sessions live longer (think time 1 s), so some are live at 1.5-2 s
        for line in open("traces.jsonl"):
            t = json.loads(line)
            for turn in t["turns"][1:]:
                turn["think_time"] = 1.0
            f.write(json.dumps(t) + "\n")
    name = f"routing_{os.getpid()}"
    network = topology.network(topology.load("topology.json"))
    mocks = [subprocess.Popen([sys.executable, "mock_vllm.py", str(g["port"]), "4096", json.dumps(
                {"name": name, "site": g["site"], "network": network, "kvshare": os.path.join(os.path.dirname(R), "..", "kvshare")})],
                stderr=subprocess.DEVNULL) for g in topology.instances(topo)]
    time.sleep(2)
    try:
        calls, events, received, proc, _ = run("topology", [], "--topology", "topology.json", "--policy", "test_custom",
                                               "--migrate", "call", "--test-stay", "--test-leave-at", "1.5",
                                               "--test-leave-to", "B", "--test-log", "log_leave.jsonl",
                                               "--power-caps", "loc_caps.json", "--trace", "long_traces.jsonl",
                                               kv_pool_db=f"/dev/shm/{name}.db", ports=TOPO_PORTS, duration=60,
                                               interarrival=0.3)
        ok = common(calls, events, received, proc, TOPO_PORTS)
        config = json.load(open("out_topology/config.json"))
        check([(i["location"], i["site"]) for i in config["instances"]] == [("A", f"A/{TOPO_PORTS[0]}"), ("C", f"C/{TOPO_PORTS[1]}")],
              "the instances and their locations come from the topology")
        caps = sorted((e["location"], e["cap_w"]) for e in events if e["event"] == "power_cap")
        check(caps == [("A", 200.0), ("A", 300.0), ("C", 100.0)], f"each location's caps are logged ({caps})")
        leave = next((json.loads(l) for l in open("log_leave.jsonl") if '"leave"' in l), {"told": [], "now": 0})
        told = {s: loc for s, loc in leave["told"]}
        moves = {e["session"]: e for e in events if e["event"] == "virtual_move"}
        ended = {e["session"]: e["time"] for e in events if e["event"] in ("session_end", "session_cut")}
        check(sorted(told.values()) == ["A", "C"], f"the policy told one session at A and one at C to leave ({told})")
        problems = []
        for s, loc in told.items():
            if s not in moves:
                if s not in ended:
                    problems.append(f"session {s} was told to leave, but neither left nor ended")
                continue
            move = moves[s]
            if abs(move["told_at"] - leave["now"]) > 0.5 or move["from_location"] != loc or move["to_location"] != "B":
                problems.append(f"virtual_move {move} does not follow the policy's state.leave")
            if any(c["start_time"] > move["time"] for c in calls if c["session"] == s):
                problems.append(f"session {s} made calls after it left")
        check(not problems and len(moves) >= 2, f"the sessions told to leave did, and made no more calls ({len(moves)} left)"
              + (f": {problems[:2]}" if problems else ""))
        check(set(moves) == set(told), "no other session left")
        pool = KVPool(name, layout=None)
        bad, from_a, from_c = [], 0, 0
        for s, move in moves.items():
            last_call = max((c for c in ok if c["session"] == s), key=lambda c: c["start_time"])
            site, keys = pool.request_keys(move["request_id"])
            arrived = pool._db().execute(f"SELECT MAX(arrived_at), COUNT(*) FROM virtual_holdings WHERE site = 'B' AND key IN "
                                         f"({','.join('?' * len(keys))})", keys).fetchone()
            sent = pool._db().execute("SELECT src, departs_at, visible_at FROM transfers WHERE trigger = ? ORDER BY departs_at",
                                      (f"leave-s{s}",)).fetchall()
            if move["request_id"] != last_call["request_id"] or move["chunks"] != len(keys) or move["chunks_missing"] != 0 \
                    or move["chunks_sent"] + move["chunks_already_there"] != len(keys) \
                    or arrived[1] != len(keys) or abs(arrived[0] - move["kv_arrived_at"]) > 1e-6 \
                    or abs(move["transfer_s"] - (move["kv_arrived_at"] - move["sent_at"])) > 1e-6 \
                    or abs(move["total_s"] - (move["kv_arrived_at"] - move["told_at"])) > 1e-6 \
                    or not (move["told_at"] <= (move["precopy_at"] or move["told_at"]) <= move["time"] <= move["sent_at"]
                            < move["time"] + 2) \
                    or len(sent) != move["chunks_precopied"] + move["chunks_sent"]:   # (pre-copy + the rest)
                bad.append(f"session {s}: {move} vs keys {len(keys)}, arrivals {arrived}, sent {len(sent)}")
            if move["from_location"] == "A":   # every chunk was streamed to B as A stored it
                from_a += 1
                if move["chunks_sent"] or move["chunks_precopied"] or move["chunks_already_there"] != len(keys) \
                        or site != f"A/{TOPO_PORTS[0]}":
                    bad.append(f"session {s} at A: expected everything already at B: {move}")
            else:   # sent over C -> B (in the background from when it was told, then the rest), one chunk at a time:
                from_c += 1   # 0.05 s each + 0.05 s latency; but for the shared system prompt, which A streamed to B
                gaps = [b[1] - a[1] for a, b in zip(sent, sent[1:])]
                if not 0 < len(sent) or {src for src, _, _ in sent} != {f"C/{TOPO_PORTS[1]}"} \
                        or any(g < 0.05 - 1e-6 for g in gaps) or any(abs(v - d - 0.1) > 1e-6 for _, d, v in sent):
                    bad.append(f"session {s} at C: expected its chunks over C->B, one at a time: {move}, gaps {gaps[:3]}")
        check(not bad and from_a and from_c, f"each virtual_move matches the pool: its last call's chunks all at B, the last "
                                             f"arrival logged ({from_a} from A: streamed already; {from_c} from C: sent then, "
                                             f"but for the shared prefix)"
              + (f": {bad[:2]}" if bad else ""))
        print("   " + ", ".join(f"session {s}: {m['chunks']} chunks ({m['chunks_precopied']} ahead), all at B "
                                f"{m['total_s']:.2f}s after told"
                                for s, m in sorted(moves.items())))
        print("   a policy sends a session to the virtual location")
        calls, events, received, proc, _ = run("topology_policy", [], "--topology", "topology.json", "--policy", "test_custom",
                                               "--migrate", "turn", "--test-virtual", "B", "--test-log", "log_topo.jsonl",
                                               "--power-caps", "loc_caps.json", "--trace", "long_traces.jsonl",
                                               kv_pool_db=f"/dev/shm/{name}.db", ports=TOPO_PORTS, duration=60, interarrival=0.3)
        common(calls, events, received, proc, TOPO_PORTS)
        moves = [e for e in events if e["event"] == "virtual_move"]
        move = moves[0] if len(moves) == 1 else {}
        found = pool.request_keys(move["request_id"]) if move.get("request_id") else None
        check(len(moves) == 1 and move["session"] == 0 and move["to_location"] == "B"
              and move["turn"] == 1 and found and move["chunks"] == len(found[1]) and move["chunks_missing"] == 0
              and not any(c["session"] == 0 and c["turn"] >= 1 for c in calls),
              f"route_turn named the virtual location: session 0 left at its second turn with its KV "
              f"({move.get('chunks')} chunks)")
        entries = [json.loads(l) for l in open("log_topo.jsonl")]
        seen = entries[-1]["locations"]
        check(seen["B"][0] is True and seen["A"][0] is False and seen["A"][1] in (300.0, 200.0) and seen["C"][1] == 100.0,
              f"decisions see the locations, which are virtual, and each one's cap now ({seen})")
        bad = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "0.2",
                              "--duration", "5", "--topology", "topology.json", "--policy", "test_custom", "--test-leave-at", "0",
                              "--test-leave-to", "B", "--test-log", "log_bad.jsonl", "--kv-pool-db", f"/dev/shm/{name}.db"],
                             capture_output=True, text=True, timeout=60)
        check(bad.returncode != 0 and "without --migrate" in bad.stdout + bad.stderr,
              "state.leave without --migrate (placement only) is refused")
    finally:
        for m in mocks:
            m.terminate()
        for path in [f"/dev/shm/{name}.db", f"/dev/shm/{name}.data", f"/dev/shm/{name}.db-wal", f"/dev/shm/{name}.db-shm"]:
            if os.path.exists(path):
                os.remove(path)

    def refused(*extra):
        return subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival",
                               "1", "--duration", "5", *extra], capture_output=True, text=True)
    bad = refused("--topology", "topology.json", "--url", f"http://127.0.0.1:{PORTS[0]}")
    check(bad.returncode != 0 and "not both" in bad.stderr, "--topology with --url is refused")


os.chdir(tempfile.mkdtemp(prefix="routing_test_"))
make_inputs()
with open(CUSTOM_POLICY, "w") as f:   # (removed at the end)
    f.write(CUSTOM_SOURCE)
procs = [subprocess.Popen([sys.executable, "mock_vllm.py", str(p), "4096"], stderr=subprocess.DEVNULL) for p in PORTS]
time.sleep(2)
try:
    calls, events, received, proc, _ = run("single", [PORTS[0]])
    ok = common(calls, events, received, proc, PORTS[:1])
    check(all(c["instance"] == 0 and not c["moved"] for c in ok), "one instance: everything on it, nothing moves")

    calls, events, received, proc, _ = run("round_robin", PORTS)   # (the default policy)
    ok = common(calls, events, received, proc, PORTS)
    starts = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    check([starts[i] for i in sorted(starts)] == [i % 2 for i in sorted(starts)],
          "round_robin: new sessions are placed round robin (0, 1, 0, 1, ...)")
    check(all(c["instance"] == starts[c["session"]] for c in ok), "every call stays on its session's instance")
    check(not any(c["moved"] for c in ok) and not any("moved_from" in e for e in events), "nothing moves")
    check(not any(r["kv"] for r in received.values()), "no request opted out of loading")
    bad = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
                          "--duration", "5", *[a for p in PORTS for a in ("--url", f"http://127.0.0.1:{p}")],
                          "--migrate", "turn"], capture_output=True, text=True)
    check(bad.returncode != 0 and "round_robin never migrates" in bad.stderr, "round_robin with --migrate is refused")

    print("-- least_loaded: placement only (the default)")
    calls, events, received, proc, _ = run("place_least_loaded", PORTS, "--policy", "least_loaded", interarrival=0.15)
    ok = common(calls, events, received, proc, PORTS)
    home = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    check(not any(c["moved"] for c in ok) and not any("moved_from" in e for e in events)
          and all(c["instance"] == home[c["session"]] for c in ok),
          "least_loaded without --migrate: nothing moves, every call runs where its session was placed")
    check(len(set(home.values())) == 2, "both instances got sessions")
    check_least([e for e in events if e["event"] == "session_start"])

    print("-- least_loaded --migrate turn")
    for on_move in ["wait", "recompute"]:
        calls, events, received, proc, _ = run(f"least_{on_move}", PORTS, "--policy", "least_loaded", "--migrate", "turn",
                                               "--on-move", on_move, interarrival=0.15)
        ok = common(calls, events, received, proc, PORTS)
        moved = [c for c in ok if c["moved"]]
        check(len(moved) > 0 and all(c["call"] == 0 for c in moved),
              f"sessions moved at turn boundaries only ({len(moved)} moved turns)")
        opted = {c["request_id"] for c in ok if received[c["request_id"]]["kv"] == {"max_load_tokens": 0}}
        expected = {c["request_id"] for c in moved} if on_move == "recompute" else set()
        check(opted == expected, f"on-move {on_move}: {'only the first calls of moved turns' if expected else 'no call'} "
                                 f"opted out of loading")
        check_migrations(ok, events, received, "loaded" if on_move == "wait" else "recomputed", calls)
        check_least(events)

    calls, events, received, proc, _ = run("least_no_pool", PORTS, "--policy", "least_loaded", "--migrate", "turn",
                                           interarrival=0.15, kv_pool_db="no_such_pool.db")
    ok = common(calls, events, received, proc, PORTS)
    check_migrations(ok, events, received, "recomputed", calls)

    print("-- least_loaded --migrate call")
    for on_move in ["wait", "recompute"]:
        calls, events, received, proc, _ = run(f"per_call_{on_move}", PORTS, "--policy", "least_loaded",
                                               "--migrate", "call", "--on-move", on_move, interarrival=0.15)
        ok = common(calls, events, received, proc, PORTS, per_call=True)
        within = [c for c in ok if c["moved"] and c["call"] > 0]
        check(len(within) > 0, f"calls moved within turns, not only at turn starts ({len(within)})")
        opted = {c["request_id"] for c in ok if received[c["request_id"]]["kv"] == {"max_load_tokens": 0}}
        expected = {c["request_id"] for c in ok if c["moved"]} if on_move == "recompute" else set()
        check(opted == expected, f"on-move {on_move}: {'exactly the moved calls' if expected else 'no call'} opted out of loading")
        check_migrations(ok, events, received, "loaded" if on_move == "wait" else "recomputed", calls)

    print("-- a custom policy (a new file in replay/policies/)")
    check_custom_policy()

    print("-- --topology, per-location caps and moves to a virtual location")
    check_topology()

    print("-- trace format")
    with open("old_traces.jsonl", "w") as f:   # built by the old prepare_trace.py (calls carry "subagents")
        for line in open("traces.jsonl"):
            t = json.loads(line)
            for turn in t["turns"]:
                for c in turn["calls"]:
                    c["subagents"] = []
            f.write(json.dumps(t) + "\n")
    old = subprocess.run([sys.executable, R, "--trace", "old_traces.jsonl", "--out-dir", "out_old", "--mean-interarrival",
                          "1", "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}"], capture_output=True, text=True)
    check(old.returncode != 0 and "rebuild it" in old.stdout + old.stderr, "a trace from the old prepare_trace.py is refused")

    print("-- --slots")
    schedules = []
    for policy in ["round_robin", "least_loaded"]:
        calls, events, received, proc, _ = run(f"slots_{policy}", PORTS, "--policy", policy, "--slots", "3",
                                               duration=60, interarrival=0.2)
        common(calls, events, received, proc, PORTS)
        check_slots(events, json.load(open(f"out_slots_{policy}/config.json")), proc, slots=3)
        schedules.append([(e["session"], e["slot"], e["scheduled_at"]) for e in events if e["event"] == "session_start"])
    check(sorted(schedules[0]) == sorted(schedules[1]), "both policies got exactly the same arrivals (session, slot, time)")
    calls, events, received, proc, _ = run("warm", PORTS, "--policy", "least_loaded", "--migrate", "turn", "--slots", "3", "--warm-start",
                                           duration=60, interarrival=0.2)
    common(calls, events, received, proc, PORTS)
    check_warm_start(calls, events, json.load(open("out_warm/config.json")), slots=3)
    nowarm = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
                             "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}", "--warm-start"], capture_output=True, text=True)
    check(nowarm.returncode != 0 and "--warm-start needs --slots" in nowarm.stderr, "--warm-start without --slots is refused")
    nslots = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
                             "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}", "--slots", "0"], capture_output=True, text=True)
    check(nslots.returncode != 0 and "--slots" in nslots.stderr, "--slots 0 is refused")

    print("-- how the run ends")
    calls, events, received, proc, elapsed = run("all_finish", PORTS, duration=120, interarrival=0.2)
    common(calls, events, received, proc, PORTS)
    end = events[-1]
    check(sum(e["event"] == "session_start" for e in events) == 12, "all 12 sessions of the trace started, once each")
    check(any(e["event"] == "sessions_exhausted" for e in events) and end["sessions_exhausted"],
          "running out of sessions was recorded")
    check(end["reason"] == "all_sessions_finished" and sum(e["event"] == "session_end" for e in events) == 12,
          "the run ended because every session finished")
    check(elapsed < 60, f"and it stopped early ({elapsed:.0f}s of the 120s limit)")
    check("ran out of sessions" in proc.stdout and "trace ran out of sessions" in proc.stdout,
          "the output reports that the trace ran out")

    print("-- a session list (--sessions) on one instance")
    S = os.path.join(os.path.dirname(R), "sample_sessions.py")
    sampled = subprocess.run([sys.executable, S, "--trace", "traces.jsonl", "-n", "5", "--warm", "2", "--seed", "3",
                              "--out", "sessions.txt"], capture_output=True, text=True)
    listed = [line.split() for line in open("sessions.txt") if line.strip() and not line.startswith("#")]
    check(sampled.returncode == 0 and len(listed) == 5 and len({i for i, _ in listed}) == 5,
          f"sample_sessions.py lists 5 different sessions: {listed}")
    calls, events, received, proc, elapsed = run("listed", [PORTS[0]], "--sessions", "sessions.txt",
                                                 duration=120, interarrival=0.3)
    common(calls, events, received, proc, [PORTS[0]])
    starts = [e for e in events if e["event"] == "session_start"]
    check([e["session_id"] for e in starts] == [i for i, _ in listed],
          "exactly the listed sessions started, in the listed order, and no other")
    check([e.get("first_turn", 0) for e in starts] == [int(t) for _, t in listed],
          "each from its listed start turn")
    turns = {(e["session_id"], e["turn"]) for e in events if e["event"] == "turn_start"}
    check(all((i, int(t)) in turns and not any(sid == i and k < int(t) for sid, k in turns) for i, t in listed),
          "no turn before a session's start turn ran")
    warm = {e["session"] for e in starts if int(dict(listed)[e["session_id"]]) > 0}
    check(all(c["warmup"] == (c["session"] in warm and c["turn"] == int(dict(listed)[c["session_id"]]) and c["call"] == 0)
              for c in calls), "only the warm sessions' first calls are marked warmup")
    check((any(e["event"] == "measurement_start" for e in events)) == bool(warm), "measurement_start when sessions start warm")
    end = events[-1]
    check(end["reason"] == "all_sessions_finished" and end["sessions_started"] == 5 and elapsed < 60,
          f"the run ended once the listed sessions had finished ({elapsed:.0f}s of the 120s limit), nothing recycled")
    check(all(c["instance"] == 0 for c in calls), "one instance: every call ran on it")
    check(open("out_listed/sessions.txt").read() == open("sessions.txt").read(), "the list is kept with the results")

    def tails(calls, received):   # each call's last prompt tokens, by (session, turn, agent, call)
        return {(c["session"], c["turn"], c["agent"], c["call"]): received[c["request_id"]]["tail"]
                for c in calls if c["status"] == "ok"}
    first = tails(calls, received)
    salt = json.load(open("out_listed/config.json"))["token_salt"]
    again_calls, _, again_received, _, _ = run("listed_again", [PORTS[0]], "--sessions", "sessions.txt",
                                               duration=120, interarrival=0.3)
    same_calls, _, same_received, _, _ = run("listed_same_salt", [PORTS[0]], "--sessions", "sessions.txt",
                                             "--token-salt", salt, duration=120, interarrival=0.3)
    again, same = tails(again_calls, again_received), tails(same_calls, same_received)
    shared = set(first) & set(again)
    check(isinstance(salt, str) and len(salt) == 12 and json.load(open("out_listed_again/config.json"))["token_salt"] != salt,
          "each run gets its own token salt, saved in config.json")
    check(shared and all(first[k] != again[k] for k in shared),
          f"the same sessions in another run send different tokens ({len(shared)} calls compared)")
    check(set(first) & set(same) and all(first[k] == same[k] for k in set(first) & set(same)),
          "with the first run's --token-salt, exactly the same tokens")
    check(sorted((c["session"], c["turn"], c["call"], c["prompt_tokens"]) for c in calls if c["status"] == "ok")
          == sorted((c["session"], c["turn"], c["call"], c["prompt_tokens"]) for c in again_calls if c["status"] == "ok"),
          "and the same calls and prompt lengths")

    def refused(*extra, urls=(PORTS[0],)):
        cmd = [sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
               "--duration", "5", *[a for u in urls for a in ("--url", f"http://127.0.0.1:{u}")], *extra]
        return subprocess.run(cmd, capture_output=True, text=True)
    with open("bad_sessions.txt", "w") as f:
        f.write("# a list that cannot run as given\nS1\nS1 1\nNOPE\nS2 9\nS3 0\n")
    bad = refused("--sessions", "bad_sessions.txt", "--max-context", "100000")
    check(bad.returncode != 0 and "S1: listed more than once" in bad.stderr and "NOPE: not in the trace" in bad.stderr
          and "S2: start turn 9" in bad.stderr and "S3" not in bad.stderr,
          "a list that cannot run as given is refused, naming every problem")
    peaks = {json.loads(l)["session_id"]: max(t["max_context"] for t in json.loads(l)["turns"]) for l in open("traces.jsonl")}
    small = refused("--sessions", "sessions.txt", "--max-context", str(max(peaks[i] for i, _ in listed) - 1))
    check(small.returncode != 0 and "left out by --max-context" in small.stderr, "sessions left out by --max-context are refused")
    both = refused("--sessions", "sessions.txt", "--slots", "3", "--warm-start")
    check(both.returncode != 0 and "sets start turns, but --warm-start chooses them" in both.stdout + both.stderr,
          "a list with start turns and --warm-start is refused (both would choose them)")

    print("-- a session list with --slots and --warm-start: the usual arrivals, sessions from the list")
    subprocess.run([sys.executable, S, "--trace", "traces.jsonl", "-n", "8", "--seed", "5", "--out", "cold.txt"],
                   check=True, capture_output=True)
    cold = [line.split()[0] for line in open("cold.txt") if line.strip() and not line.startswith("#")]
    calls, events, received, proc, _ = run("listed_slots", [PORTS[0]], "--sessions", "cold.txt", "--slots", "3",
                                           "--warm-start", duration=120, interarrival=0.3)
    common(calls, events, received, proc, [PORTS[0]])
    config = json.load(open("out_listed_slots/config.json"))
    sys.path.insert(0, os.path.dirname(R))
    from replay import start_times, warm_turn
    by_id = {json.loads(l)["session_id"]: json.loads(l) for l in open("traces.jsonl")}
    order = [by_id[i] for i in cold]
    warm_rng = random.Random(f"{config['seed']}-warm")
    first = [warm_turn(t, config["max_model_len"], warm_rng) if k < 3 else 0 for k, t in enumerate(order)]
    expected = start_times(order, config["mean_interarrival"], random.Random(config["seed"]), 3, config["max_model_len"], first)
    starts = sorted((e for e in events if e["event"] == "session_start"), key=lambda e: e["session"])
    check([e["session_id"] for e in starts] == cold, "exactly the listed sessions started, in the listed order")
    check([(e["slot"], e["scheduled_at"]) for e in starts] == [(slot, round(t, 3)) for t, slot in expected],
          "on the usual --slots schedule (replay.start_times over the listed order)")
    check([e.get("first_turn", 0) for e in starts] == first, f"--warm-start chose the first 3 sessions' start turns ({first[:3]})")
    check(all(c["warmup"] == (c["session"] < 3 and c["turn"] == first[c["session"]] and c["call"] == 0) for c in calls)
          and any(e["event"] == "measurement_start" for e in events),
          "their first calls are marked warmup, and measurement_start is written")
    one = refused("--policy", "least_loaded")
    check(one.returncode != 0 and "only --policy round_robin" in one.stderr, "one instance: other policies are refused")

    with open("long_outputs.jsonl", "w") as f:   # every call generates 1000 tokens (2 s with the mocks)
        for line in open("traces.jsonl"):
            t = json.loads(line)
            for turn in t["turns"]:
                for c in turn["calls"]:
                    c["output_tokens"] = 1000
            f.write(json.dumps(t) + "\n")
    calls, events, received, proc, _ = run("cut_mid_stream", PORTS, "--trace", "long_outputs.jsonl", duration=1.5, interarrival=0.1)
    check_output_counts(calls, PORTS)
    stopped = [c for c in calls if c["partial"] and c["output_tokens"]]
    check(len(stopped) >= 5 and all(0 < c["output_tokens"] < 1000 for c in stopped),
          f"cut at the time limit mid-decode: {len(stopped)} partial calls, with {sorted(c['output_tokens'] for c in stopped)} tokens")

    calls, events, received, proc, elapsed = run("time_limit", PORTS, duration=2, interarrival=0.5)
    common(calls, events, received, proc, PORTS)
    end = events[-1]
    cut = sum(e["event"] == "session_cut" for e in events)
    check(end["reason"] == "duration" and not end["sessions_exhausted"]
          and not any(e["event"] == "sessions_exhausted" for e in events), "the time limit ended the run, trace not exhausted")
    check(cut > 0 and end["sessions_cut"] == cut, f"sessions still running were cut ({cut}) and counted")
    check(elapsed < 10, f"it stopped at the limit ({elapsed:.1f}s)")

    calls, events, received, proc, elapsed = run("exhausted_then_limit", PORTS, duration=1.5, interarrival=0.01)
    common(calls, events, received, proc, PORTS)
    end = events[-1]
    check(end["reason"] == "duration" and end["sessions_exhausted"] and end["sessions_cut"] > 0,
          "trace ran out, then the time limit cut the sessions still running; both reported")
    check(partials["stopped mid-stream"] > 0, f"some runs stopped calls mid-stream, so partial counts were checked ({dict(partials)})")
    check(loaded_moves["waited"] > 0 and loaded_moves["ready"] > 0,
          f"over all runs, both cases of a move occurred: waited for the pool ({loaded_moves['waited']}), "
          f"KV ready at send time ({loaded_moves['ready']})")
finally:
    for p in procs:
        p.terminate()
    os.remove(CUSTOM_POLICY)
print("PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
