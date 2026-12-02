"""Tests for replay.py's routing across instances (step 4). No GPU needed; run inside the container:

    apptainer exec "$SIF" python3 tests/test_replay_routing.py

Starts two mock vLLM servers, which record every request they receive, generates a small trace, runs
replay.py under each policy and on-move setting, and checks the results against what the servers
actually received: each call reached the instance it logged, with its X-Request-Id; sticky never moves;
'moved' marks exactly the calls on another instance than the agent's previous call; with --on-move
recompute exactly the moved calls opt out of loading; every prompt starts with the shared system prompt;
sessions keep arriving after the trace is used up. (The mock servers print errors when the replay aborts
their streams at its time limit; that is expected.)
"""
import collections, json, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "replay", "replay.py")
MOCK = r'''# Mock vLLM: /v1/models, /tokenize, streaming /v1/completions; records every request it receives.
import asyncio, json, sys
from aiohttp import web
port = int(sys.argv[1]); log = open(f"received_{port}.jsonl", "a")
async def models(r): return web.json_response({"data": [{"id": "m", "max_model_len": int(sys.argv[2])}]})
async def tokenize(r):
    b = await r.json(); return web.json_response({"tokens": [1000 + ord(c) % 5000 for c in b["prompt"]], "count": 0, "max_model_len": 0})
async def comp(r):
    b = await r.json(); n = b["max_tokens"]
    log.write(json.dumps({"port": port, "request_id": r.headers.get("X-Request-Id"), "kv": b.get("kv_transfer_params"),
                          "prompt_len": len(b["prompt"]), "head": b["prompt"][:40]}) + "\n"); log.flush()
    resp = web.StreamResponse(); await resp.prepare(r); await asyncio.sleep(0.05)
    for i in range(n):
        await resp.write(b"data: " + json.dumps({"choices": [{"text": "x", "token_ids": [7]}]}).encode() + b"\n\n")
        await asyncio.sleep(0.002)
    usage = {"prompt_tokens": len(b["prompt"]), "completion_tokens": n}
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n"); return resp
app = web.Application(); app.router.add_get("/v1/models", models); app.router.add_post("/tokenize", tokenize); app.router.add_post("/v1/completions", comp)
web.run_app(app, host="127.0.0.1", port=port, print=None)
'''


def make_inputs():
    rng = random.Random(1)

    def calls(n, start, sub=False):
        out, p = [], start
        for i in range(n):
            o = rng.randint(5, 30)
            c = {"prompt_tokens": p, "cache_read": max(0, p - 50), "output_tokens": o, "tool_idle": 0.1, "subagents": []}
            if sub and i == 1:
                c["subagents"] = [[{"prompt_tokens": 40, "cache_read": 0, "output_tokens": 5, "tool_idle": 0.05, "subagents": []},
                                   {"prompt_tokens": 80, "cache_read": 40, "output_tokens": 5, "tool_idle": 0.0, "subagents": []}]]
            out.append(c)
            p += o + rng.randint(10, 60)
        return out

    with open("traces.jsonl", "w") as f:
        for s in range(6):
            t1 = calls(4, 300, sub=True)
            t2 = calls(3, t1[-1]["prompt_tokens"] + 80)
            turns = [{"think_time": 0, "max_context": 2000, "calls": t1},
                     {"think_time": 0.3, "max_context": 2000, "calls": t2}]
            f.write(json.dumps({"session_id": f"S{s}", "turns": turns}) + "\n")
    with open("system_prompt.txt", "w") as f:
        f.write("You are a helpful agent. " * 8)   # the mock tokenizes one token per character
    with open("mock_vllm.py", "w") as f:
        f.write(MOCK)

PORTS = [18401, 18402]
failures = []


def check(cond, msg):
    print(f"   {'OK  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def run(name, urls, *extra, duration=6, interarrival=0.4):
    for port in PORTS:   # truncate (the mocks keep these files open in append mode)
        open(f"received_{port}.jsonl", "w").close()
    out = f"out_{name}"
    cmd = [sys.executable, R, "--trace", "traces.jsonl", "--out-dir", out, "--mean-interarrival", str(interarrival),
           "--duration", str(duration), "--system-prompt", "system_prompt.txt"]
    for port in urls:
        cmd += ["--url", f"http://127.0.0.1:{port}"]
    proc = subprocess.run(cmd + list(extra), capture_output=True, text=True)
    calls = [json.loads(l) for l in open(f"{out}/calls.jsonl")]
    events = [json.loads(l) for l in open(f"{out}/events.jsonl")]
    received = {}
    for port in PORTS:
        if os.path.exists(f"received_{port}.jsonl"):
            for l in open(f"received_{port}.jsonl"):
                r = json.loads(l)
                if r["request_id"]:
                    received[r["request_id"]] = r
    print(f"[{name}] {len(calls)} calls, {sum(e['event'] == 'session_start' for e in events)} sessions; "
          f"replay said: {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr[-300:]}")
    return calls, events, received, proc


def common(calls, events, received, proc, ports):
    ok_calls = [c for c in calls if c["status"] == "ok"]
    check("0 failed" in proc.stdout, "no session failed")
    check(all(c["status"] in ("ok", "aborted") for c in calls), "no call errors")
    check(all(c["request_id"] in received for c in ok_calls), "every completed call reached a server with its X-Request-Id")
    check(all(received[c["request_id"]]["port"] == ports[c["instance"]] for c in ok_calls),
          "each call went to the instance it logged")
    system = [1000 + ord(ch) % 5000 for ch in open("system_prompt.txt").read()]
    heads = [received[c["request_id"]] for c in ok_calls]
    check(all(h["head"] == system[:len(h["head"])] for h in heads),
          f"every prompt starts with the {len(system)}-token shared system prompt")
    repeats = [e["repeat"] for e in events if e["event"] == "session_start"]
    check(max(repeats) >= 1, f"sessions kept arriving after the 6 traces were used up (repeat up to {max(repeats)})")
    return ok_calls


def per_agent(calls):
    agents = collections.defaultdict(list)
    for c in sorted(calls, key=lambda c: c["start_time"]):
        agents[(c["session"], c["agent"])].append(c)
    return agents


os.chdir(tempfile.mkdtemp(prefix="routing_test_"))
make_inputs()
procs = [subprocess.Popen([sys.executable, "mock_vllm.py", str(p), "4096"], stderr=subprocess.DEVNULL) for p in PORTS]
time.sleep(2)
try:
    calls, events, received, proc = run("single", [PORTS[0]])
    ok = common(calls, events, received, proc, PORTS[:1])
    check(all(c["instance"] == 0 and not c["moved"] for c in ok), "one instance: everything on it, nothing moves")

    calls, events, received, proc = run("sticky", PORTS, "--policy", "sticky")
    ok = common(calls, events, received, proc, PORTS)
    starts = {e["session"]: e["instance"] for e in events if e["event"] == "session_start"}
    check(set(starts.values()) == {0, 1}, "new sessions start on both instances")
    check(all(c["instance"] == starts[c["session"]] for c in ok), "every call (subagents too) stays on its session's instance")
    check(not any(c["moved"] for c in ok), "nothing moves")
    check(not any(r["kv"] for r in received.values()), "no request opted out of loading")

    for on_move in ["wait", "recompute"]:
        calls, events, received, proc = run(f"least_{on_move}", PORTS, "--policy", "least_loaded", "--on-move", on_move,
                                            interarrival=0.2)
        ok = common(calls, events, received, proc, PORTS)
        moved = [c for c in ok if c["moved"]]
        check(len(moved) > 0, f"agents moved ({len(moved)} of {len(ok)} calls)")
        agents = per_agent(ok)
        check(all(c["moved"] == (i > 0 and c["instance"] != prev["instance"])
                  for calls_ in agents.values() for i, (prev, c) in enumerate(zip([None] + calls_, calls_))),
              "'moved' marks exactly the calls on another instance than the agent's previous call")
        opted = {c["request_id"] for c in ok if received[c["request_id"]]["kv"] == {"max_load_tokens": 0}}
        expected = {c["request_id"] for c in moved} if on_move == "recompute" else set()
        check(opted == expected, f"on-move {on_move}: {'only moved calls' if expected else 'no call'} opted out of loading")

    calls, events, received, proc = run("threshold_high", PORTS, "--policy", "threshold", "--move-threshold", "1000",
                                        interarrival=0.2)
    ok = common(calls, events, received, proc, PORTS)
    check(not any(c["moved"] for c in ok), "threshold too high to reach: nothing moves")

    calls, events, received, proc = run("threshold_1", PORTS, "--policy", "threshold", "--move-threshold", "1",
                                        interarrival=0.1)
    ok = common(calls, events, received, proc, PORTS)
    check(any(c["moved"] for c in ok), f"threshold 1 under load: agents move ({sum(c['moved'] for c in ok)} calls)")
finally:
    for p in procs:
        p.terminate()
print("PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
