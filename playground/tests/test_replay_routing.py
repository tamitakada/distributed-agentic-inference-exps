"""Tests for replay.py's routing across instances (step 4). No GPU needed; run inside the container:

    apptainer exec "$SIF" python3 tests/test_replay_routing.py

Starts two mock vLLM servers, which record every request they receive, generates a small trace, runs
replay.py under each policy and on-move setting, and checks the results against what the servers
actually received:
  - each call reached the instance it logged, with its X-Request-Id; every prompt starts with the
    shared system prompt; no session is replayed twice
  - routing happens at turn boundaries: every call of a turn runs on the instance
    of its turn_start event; moved_from is set exactly when that differs from the previous turn's; only
    the first call of a moved turn is marked 'moved', and with --on-move recompute exactly those calls
    opt out of loading; sticky never moves
  - the run ends at --duration, or earlier once every session has finished; running out of sessions
    is reported (sessions_exhausted, run_end)
  - every finished turn has a turn_end (same instance, its number of LLM calls, after its last call)
  - turn_start carries the turn's context (first call's prompt length); sticky places new sessions round
    robin; adversarial places every session whose peak context is >= --state-threshold on instance 0, smaller
    ones on instance 1, never moves them (default threshold: the median peak context over the sessions, so
    half of them are large), and refuses a single instance
  - tput_opt: every turn's instance follows the rule applied to the estimates it recorded (highest total,
    ties within 1% to the most even plan, then the smaller backlog, then staying put); it refuses to run without a decode profile
  - --slots: the first N sessions start Poisson, each later one when a slot frees up by the trace's idle times
    alone (replay.start_times), on time, the same for every policy; live_sessions is recorded right
  - --route-every call: calls move within turns too; every moved call is marked, has its migration_end (from the
    session's call before it) and, with --on-move recompute, opts out of loading
  - --sessions (from sample_sessions.py) on one instance: exactly the listed sessions, in order, from their
    start turns, nothing recycled; lists that cannot run as given, and other policies on one instance, refused;
    each run sends its own token IDs (--token-salt), the same calls and lengths, and a given salt repeats them
  - power_cap (fake power readings): round-robin placement during the warm-up, then placement by power headroom;
    sessions offloaded only from the instance over its cap, their later calls on the new instance, caps logged;
    with --placement-only: placement by headroom and no moves
  - --placement-only: the policy places new sessions (least_context: by its rule) and nothing ever moves
  - least_loaded and least_context: every placement follows the rule, from what the router saw then
    (calls in flight / active context, recorded with each decision); ties stay put
  - --warm-start: the first N sessions start at warm_turn's turn, at once; measurement_start comes when the last
    of them finished its first call; their first calls (only) are marked warmup
  - finished calls count vLLM's output tokens; a call stopped mid-stream is marked partial and counts the tokens it
    received (the mocks send 1-3 tokens per chunk and log how many they sent)
  - every moved turn has one migration_end: with a pool, at the end of the moved call's wait (the mocks
    write pool-style `waits` records for some calls, a moment after the response, like vLLM) or at its
    send time if it did not wait; with recompute or no pool, at the call's first token
(The mock servers print errors when the replay aborts their streams at its time limit; that is expected.)
"""
import collections, json, os, random, sqlite3, statistics, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "replay", "replay.py")
MOCK = r'''# Mock vLLM: /v1/models, /tokenize, streaming /v1/completions; records every request it receives.
import asyncio, json, sqlite3, sys, time
from aiohttp import web
port = int(sys.argv[1]); log = open(f"received_{port}.jsonl", "a")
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
    if wait: asyncio.create_task(record_wait(rid, *wait))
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


def run(name, urls, *extra, duration=60, interarrival=0.4, kv_pool_db="waits.db"):
    for port in PORTS:   # truncate (the mocks keep these files open in append mode)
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
    for port in PORTS:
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


def check_adversarial(calls, events, threshold):
    sessions = [e for e in events if e["event"] == "session_start"]
    peaks = {json.loads(l)["session_id"]: max(t["max_context"] for t in json.loads(l)["turns"])
             for l in open("traces.jsonl")}
    check(all(e["peak_context_tokens"] == peaks[e["session_id"]] for e in sessions),
          "session_start's peak_context_tokens is the session's largest context in the trace")
    wrong = [e for e in sessions if e["instance"] != (0 if e["peak_context_tokens"] >= threshold else 1)]
    check(not wrong, f"adversarial (threshold {threshold}): every session peaking at >= {threshold} tokens is placed "
                     f"on instance 0, every smaller one on instance 1" + (f": {wrong[:2]}" if wrong else ""))
    large = sum(e["instance"] == 0 for e in sessions)
    check(0 < large < len(sessions), f"both kinds of sessions occurred ({large} large, {len(sessions) - large} small)")
    home = {e["session"]: e["instance"] for e in sessions}
    check(not any("moved_from" in e for e in events) and all(c["instance"] == home[c["session"]] for c in calls),
          "nothing moves: every call runs on its session's instance")


def check_tput_opt(events):
    """Every turn's choice follows the rule, applied to the estimates the router recorded."""
    starts = sorted((e for e in events if e["event"] == "turn_start"), key=lambda e: e["time"])
    home, wrong = {}, []
    for e in starts:
        plans = e["tput_plans"]
        totals = [sum(p) for p in plans]
        tied = [i for i, t in enumerate(totals) if t >= max(totals) * 0.99]
        waiting = e["tput_waiting_tokens"]
        expected = min(tied, key=lambda i: (max(plans[i]) - min(plans[i]), waiting[i], i != home.get(e["session"]), i))
        if e["instance"] != expected or len(plans) != 2 or any(len(p) != 2 for p in plans):
            wrong.append(e)
        home[e["session"]] = e["instance"]
    check(not wrong, f"tput_opt: all {len(starts)} turns (first turns too) went where the rule says, given the recorded "
                     f"estimates" + (f": {wrong[:2]}" if wrong else ""))
    # each estimate counts exactly the other sessions in a turn (calls or tool time) on that instance
    spans = collections.defaultdict(list)   # session -> [(start, end, instance)] of its turns
    ends = {(e["session"], e["turn"]): e["time"] for e in events if e["event"] == "turn_end"}
    stop = {e["session"]: e["time"] for e in events if e["event"] in ("session_cut", "session_end")}
    for e in starts:
        spans[e["session"]].append((e["time"], ends.get((e["session"], e["turn"]), stop.get(e["session"], 1e20)), e["instance"]))
    mismatched = []
    for e in starts:
        for target, plan in enumerate(e["tput_plans"]):
            for j, x in enumerate(plan):
                if j == target:
                    continue
                busy_j = any(s != e["session"] and a < e["time"] < b and i == j for s, sp in spans.items() for a, b, i in sp)
                if (x > 0) != busy_j:
                    mismatched.append((e["session"], e["turn"], target, j))
    check(not mismatched, "tput_opt counts every session in a turn (also while it waits on tools), and only those"
                          + (f": {mismatched[:3]}" if mismatched else ""))
    busy = [e for e in starts if sum(x > 0 for x in e["tput_plans"][e["instance"]]) > 1]
    check(len(busy) > 0, f"some decisions were made while the other instance was busy ({len(busy)})")
    used = {e["instance"] for e in starts}
    check(used == {0, 1}, "both instances were used")


def check_turn_ends(calls, events):
    """Every turn of a finished session has a turn_end after its last call; cut sessions miss at most
    the turn they were cut in."""
    starts = {(e["session"], e["turn"]): e for e in events if e["event"] == "turn_start"}
    ends = {(e["session"], e["turn"]): e for e in events if e["event"] == "turn_end"}
    finished = {e["session"] for e in events if e["event"] == "session_end"}
    cut = {e["session"]: e["turn"] for e in events if e["event"] == "session_cut"}
    per_turn = collections.defaultdict(list)
    for c in calls:
        per_turn[(c["session"], c["turn"])].append(c)
    problems = []
    for key, start in starts.items():
        end = ends.get(key)
        if end is None:
            if key[0] in finished or cut.get(key[0]) != key[1]:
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
    from replay import idle_time, start_times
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


def check_least(events, policy):
    """least_loaded / least_context: every placement follows the rule, from what the router saw then
    (recorded in session_start / turn_start): the smallest count, ties staying put (a new session: the
    lowest index)."""
    key = "active_sessions" if policy == "least_loaded" else "active_context_tokens"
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


def check_power_cap():
    """--policy power_cap with fake power readings: instance 0 draws 420 W, instance 1 150 W, both capped at
    300 W. Two runs:
      - with --slots 4 --warm-start: the 4 warm sessions are placed round robin; after the warm-up every new
        session goes to instance 1 (the one with headroom), the monitor moves sessions off instance 0 only, to
        instance 1 (whole plans that cover the 120 W excess), and a moved session's later calls run there;
      - with --placement-only: every session goes to instance 1 and nothing is checked or moved.
    Caps are logged, and the policy refuses to run without caps."""
    with open("caps.json", "w") as f:
        json.dump([[[1000, 300]], [[1000, 300]]], f)
    with open("power_profile.json", "w") as f:   # 10 J per token: any session that prefilled covers the excess
        json.dump({"prefill": [{"prompt_tokens": 1000, "joules_per_token": 10}], "idle_w": 50,
                   "decode": [{"batch": 1, "context": 1000, "p50_w": 200}]}, f)
    stop = threading.Event()

    def write_power():   # as gpu_sampler.py would, every 0.2 s
        with open("power_0.csv", "w") as a, open("power_1.csv", "w") as b:
            for f in (a, b):
                f.write("time,power_w\n")
            while not stop.is_set():
                a.write(f"{time.time()},420\n"); b.write(f"{time.time()},150\n")
                a.flush(); b.flush()
                time.sleep(0.2)

    writer = threading.Thread(target=write_power)
    writer.start()
    try:
        check_power_cap_runs()
    finally:
        stop.set()
        writer.join()


def check_power_cap_runs():
    options = ["--policy", "power_cap", "--power-caps", "caps.json", "--power-profile", "power_profile.json",
               "--power-csv", "power_0.csv", "--power-csv", "power_1.csv", "--power-rank", "prefill",
               "--power-check-interval", "0.3", "--power-window", "1", "--power-cooldown", "0.6", "--power-delta", "1"]
    calls, events, received, proc, _ = run("power_cap", PORTS, *options, "--slots", "4", "--warm-start", interarrival=0.3)
    ok = common(calls, events, received, proc, PORTS, per_call=True)
    starts = sorted((e for e in events if e["event"] == "session_start"), key=lambda e: e["session"])
    placements = {e["session"]: e for e in events if e["event"] == "power_place"}
    check([e["instance"] for e in starts[:4]] == [0, 1, 0, 1] and not set(placements) & {0, 1, 2, 3},
          "the warm sessions are placed round robin")
    check(len(placements) == len(starts) - 4 and all(e["instance"] == 1 for e in starts[4:])
          and all(placements[e["session"]]["instance"] == 1 for e in starts[4:]),
          f"after the warm-up, every new session goes to the instance with headroom ({len(placements)} placements)")
    mark = [e["time"] for e in events if e["event"] == "measurement_start"]
    decisions = [e for e in events if e["event"] == "power_offload"]
    moves = [(d["time"], m["session"], m["to"]) for d in decisions for m in d["moves"]]
    check(decisions and mark and all(d["time"] >= mark[0] for d in decisions), "no checks before the warm-up is over")
    check(decisions and all(d["instance"] == 0 and d["targets"] == [1] and d["power_w"] == 420 and d["cap_w"] == 300
                            for d in decisions) and moves
          and all((d["outcome"] == "moved") == bool(d["moves"]) for d in decisions)
          and all(d["planned_w"] >= 119.5 for d in decisions if d["moves"]),
          f"only instance 0 (over its cap) offloads, to instance 1, plans that cover the excess "
          f"({len(decisions)} checks, {len(moves)} sessions moved)")
    wrong = [c for t, session, to in moves for c in ok
             if c["session"] == session and c["start_time"] > t + 0.05 and c["instance"] != to]
    check(not wrong, "after a move, the session's later calls run on its new instance" + (f": {wrong[:1]}" if wrong else ""))
    check(all(c["instance"] == 1 for c in ok if c["moved"]), "every move went to instance 1")
    check_migrations(ok, events, received, "loaded", calls)
    caps = [e for e in events if e["event"] == "power_cap"]
    check(sorted((e["instance"], e["cap_w"]) for e in caps) == [(0, 300.0), (1, 300.0)], "each instance's cap is logged")
    config = json.load(open("out_power_cap/config.json"))
    check(config["power_cap_schedules"] == [[[0.0, 300.0]], [[0.0, 300.0]]], "the cap schedules are in config.json")

    placed_calls, placed_events, placed_received, placed_proc, _ = run(
        "power_cap_placement", PORTS, *options, "--placement-only", interarrival=0.3)
    common(placed_calls, placed_events, placed_received, placed_proc, PORTS)
    placed_starts = [e for e in placed_events if e["event"] == "session_start"]
    check(placed_starts and all(e["instance"] == 1 for e in placed_starts)
          and len([e for e in placed_events if e["event"] == "power_place"]) == len(placed_starts),
          "--placement-only: every session is placed on the instance with headroom")
    check(not [e for e in placed_events if e["event"] == "power_offload"] and not any(c["moved"] for c in placed_calls),
          "--placement-only: no checks, no moves")

    refused = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
                              "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}", "--policy", "power_cap",
                              "--power-profile", "power_profile.json"], capture_output=True, text=True)
    check(refused.returncode != 0 and "--power-caps" in refused.stderr, "power_cap without caps is refused")


os.chdir(tempfile.mkdtemp(prefix="routing_test_"))
make_inputs()
procs = [subprocess.Popen([sys.executable, "mock_vllm.py", str(p), "4096"], stderr=subprocess.DEVNULL) for p in PORTS]
time.sleep(2)
try:
    calls, events, received, proc, _ = run("single", [PORTS[0]])
    ok = common(calls, events, received, proc, PORTS[:1])
    check(all(c["instance"] == 0 and not c["moved"] for c in ok), "one instance: everything on it, nothing moves")

    calls, events, received, proc, _ = run("sticky", PORTS, "--policy", "sticky")
    ok = common(calls, events, received, proc, PORTS)
    starts = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    check([starts[i] for i in sorted(starts)] == [i % 2 for i in sorted(starts)],
          "new sessions are placed round robin (0, 1, 0, 1, ...)")
    check(all(c["instance"] == starts[c["session"]] for c in ok), "every call stays on its session's instance")
    check(not any(c["moved"] for c in ok) and not any("moved_from" in e for e in events), "nothing moves")
    check(not any(r["kv"] for r in received.values()), "no request opted out of loading")

    for on_move in ["wait", "recompute"]:
        calls, events, received, proc, _ = run(f"least_{on_move}", PORTS, "--policy", "least_loaded",
                                               "--on-move", on_move, interarrival=0.15)
        ok = common(calls, events, received, proc, PORTS)
        moved = [c for c in ok if c["moved"]]
        check(len(moved) > 0, f"sessions moved at turn boundaries ({len(moved)} moved turns)")
        opted = {c["request_id"] for c in ok if received[c["request_id"]]["kv"] == {"max_load_tokens": 0}}
        expected = {c["request_id"] for c in moved} if on_move == "recompute" else set()
        check(opted == expected, f"on-move {on_move}: {'only the first calls of moved turns' if expected else 'no call'} "
                                 f"opted out of loading")
        check_migrations(ok, events, received, "loaded" if on_move == "wait" else "recomputed", calls)
        check_least(events, "least_loaded")

    print("-- --placement-only")
    for policy in ["least_loaded", "least_context"]:
        calls, events, received, proc, _ = run(f"place_{policy}", PORTS, "--policy", policy, "--placement-only", interarrival=0.15)
        ok = common(calls, events, received, proc, PORTS)
        home = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
        check(not any(c["moved"] for c in ok) and not any("moved_from" in e for e in events)
              and all(c["instance"] == home[c["session"]] for c in ok),
              f"{policy} --placement-only: nothing moves, every call runs where its session was placed")
        check_least([e for e in events if e["event"] == "session_start"], policy)

    print("-- --route-every call")
    for on_move in ["wait", "recompute"]:
        calls, events, received, proc, _ = run(f"per_call_{on_move}", PORTS, "--policy", "least_context",
                                               "--route-every", "call", "--on-move", on_move, interarrival=0.15)
        ok = common(calls, events, received, proc, PORTS, per_call=True)
        within = [c for c in ok if c["moved"] and c["call"] > 0]
        check(len(within) > 0, f"calls moved within turns, not only at turn starts ({len(within)})")
        opted = {c["request_id"] for c in ok if received[c["request_id"]]["kv"] == {"max_load_tokens": 0}}
        expected = {c["request_id"] for c in ok if c["moved"]} if on_move == "recompute" else set()
        check(opted == expected, f"on-move {on_move}: {'exactly the moved calls' if expected else 'no call'} opted out of loading")
        check_migrations(ok, events, received, "loaded" if on_move == "wait" else "recomputed", calls)
    calls, events, received, proc, _ = run("per_call_placement", PORTS, "--policy", "least_context", "--route-every", "call",
                                           "--placement-only", interarrival=0.15)
    ok = common(calls, events, received, proc, PORTS)
    check(not any(c["moved"] for c in ok), "--route-every call with --placement-only: nothing moves")

    print("-- power_cap")
    check_power_cap()

    print("-- least_context")
    calls, events, received, proc, _ = run("least_context", PORTS, "--policy", "least_context", interarrival=0.15)
    ok = common(calls, events, received, proc, PORTS)
    check_least(events, "least_context")
    check(any(c["moved"] for c in ok), f"sessions moved at turn boundaries ({sum(c['moved'] for c in ok)} moved turns)")
    check_migrations(ok, events, received, "loaded", calls)

    calls, events, received, proc, _ = run("least_no_pool", PORTS, "--policy", "least_loaded", interarrival=0.15,
                                           kv_pool_db="no_such_pool.db")
    ok = common(calls, events, received, proc, PORTS)
    check_migrations(ok, events, received, "recomputed", calls)

    calls, events, received, proc, _ = run("threshold_high", PORTS, "--policy", "threshold", "--move-threshold", "1000",
                                           interarrival=0.15)
    ok = common(calls, events, received, proc, PORTS)
    check(not any(c["moved"] for c in ok), "threshold too high to reach: nothing moves")

    calls, events, received, proc, _ = run("threshold_1", PORTS, "--policy", "threshold", "--move-threshold", "1",
                                           interarrival=0.1)
    ok = common(calls, events, received, proc, PORTS)
    check(any(c["moved"] for c in ok), f"threshold 1 under load: sessions move ({sum(c['moved'] for c in ok)} turns)")

    print("-- adversarial")
    peaks = sorted(max(t["max_context"] for t in json.loads(line)["turns"]) for line in open("traces.jsonl"))
    threshold = peaks[2 * len(peaks) // 3]
    calls, events, received, proc, _ = run("adversarial", PORTS, "--policy", "adversarial",
                                           "--state-threshold", str(threshold), interarrival=0.15)
    common(calls, events, received, proc, PORTS)
    check_adversarial(calls, events, threshold)

    calls, events, received, proc, _ = run("adversarial_default", PORTS, "--policy", "adversarial", interarrival=0.15)
    ok = common(calls, events, received, proc, PORTS)
    config = json.load(open("out_adversarial_default/config.json"))
    check(config["state_threshold"] == int(statistics.median(peaks)),
          f"default threshold is the median peak context over the sessions ({config['state_threshold']})")
    large = sum(e["instance"] == 0 for e in events if e["event"] == "session_start")
    check(large == 6, f"so half of the 12 sessions count as large ({large})")
    check_adversarial(calls, events, config["state_threshold"])

    single = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_adv_single",
                             "--mean-interarrival", "1", "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}",
                             "--policy", "adversarial"], capture_output=True, text=True)
    check(single.returncode != 0 and "exactly 2 instances" in single.stdout + single.stderr,
          "adversarial with one instance is refused")

    print("-- tput_opt")
    with open("profile.json", "w") as f:   # 40 ms + 20 ms x context / 3000 tokens (small: the cache limit matters)
        json.dump({"model": "m", "c_max": 3000, "t_min_s": 0.04, "t_max_s": 0.06}, f)
    calls, events, received, proc, _ = run("tput_opt", PORTS, "--policy", "tput_opt", "--decode-profile", "profile.json",
                                           interarrival=0.1)
    ok = common(calls, events, received, proc, PORTS)
    check_tput_opt(events)
    if any(c["moved"] for c in ok):
        check_migrations(ok, events, received, "loaded", calls)
    config = json.load(open("out_tput_opt/config.json"))
    check(config["decode_profiles"] == [json.load(open("profile.json"))] * 2, "config.json records the profile of each instance")
    for extra, message in [([], "tput_opt without --decode-profile is refused"),
                           (["--decode-profile", "profile.json"] * 3, "tput_opt with 3 profiles for 2 instances is refused")]:
        bad = subprocess.run([sys.executable, R, "--trace", "traces.jsonl", "--out-dir", "out_bad", "--mean-interarrival", "1",
                              "--duration", "5", "--url", f"http://127.0.0.1:{PORTS[0]}", "--url", f"http://127.0.0.1:{PORTS[1]}",
                              "--policy", "tput_opt"] + extra, capture_output=True, text=True)
        check(bad.returncode != 0 and "--decode-profile" in bad.stderr, message)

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
    for policy in ["sticky", "least_loaded"]:
        calls, events, received, proc, _ = run(f"slots_{policy}", PORTS, "--policy", policy, "--slots", "3",
                                               duration=60, interarrival=0.2)
        common(calls, events, received, proc, PORTS)
        check_slots(events, json.load(open(f"out_slots_{policy}/config.json")), proc, slots=3)
        schedules.append([(e["session"], e["slot"], e["scheduled_at"]) for e in events if e["event"] == "session_start"])
    check(sorted(schedules[0]) == sorted(schedules[1]), "both policies got exactly the same arrivals (session, slot, time)")
    calls, events, received, proc, _ = run("warm", PORTS, "--policy", "least_context", "--slots", "3", "--warm-start",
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
    both = refused("--sessions", "sessions.txt", "--slots", "3")
    check(both.returncode != 0 and "not with --slots or --warm-start" in both.stderr, "--sessions with --slots is refused")
    one = refused("--policy", "least_loaded")
    check(one.returncode != 0 and "only --policy sticky" in one.stderr, "one instance: other policies are refused")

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
print("PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
