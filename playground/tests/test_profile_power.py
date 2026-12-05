"""Test of replay/profile_power.py against a mock vLLM with a known power law (no GPU; about a minute):

    python3 tests/test_profile_power.py

The mock draws 87 W idle, 230 W + 2 W per sequence while decoding, and 400 W while prefilling, which
takes 1 s per 20,000 uncached tokens, one prompt at a time; a prompt seen before is cached (no
prefill). It integrates its power into an energy counter, which the test's meter reads (as NVML's).
So the profile must find idle 87 W, decode P50 230 + 2 x batch W, and (400 - 232) / 20,000 J per
uncached token above the decode floor (batch 1: 232 W).
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "replay"))
import profile_power  # noqa: E402  (needs the path above)

MOCK = r'''
import asyncio, json, sys, time
from aiohttp import web
SPEED, STEP = 20000, 0.01
state = {"prefilling": False, "decoding": 0, "energy": 0.0, "since": time.monotonic()}
cached, lock = set(), asyncio.Lock()
def power():
    if state["prefilling"]: return 400.0
    return 230.0 + 2 * state["decoding"] if state["decoding"] else 87.0
def settle():   # add the energy used since the last change
    now = time.monotonic(); state["energy"] += power() * (now - state["since"]); state["since"] = now
def change(key, value):
    settle(); state[key] = value
async def prefill(prompt):
    if tuple(prompt) in cached: return
    async with lock:
        change("prefilling", True); await asyncio.sleep(len(prompt) / SPEED); change("prefilling", False)
    cached.add(tuple(prompt))
async def models(r): return web.json_response({"data": [{"id": "mock-model", "max_model_len": 100000}]})
async def meter(r):
    settle(); return web.json_response({"power_w": power(), "energy_j": state["energy"]})
async def comp(r):
    b = await r.json(); n = b["max_tokens"]
    await prefill(b["prompt"])
    if not b.get("stream"):
        return web.json_response({"choices": [{"text": "x"}]})
    resp = web.StreamResponse(); await resp.prepare(r)
    change("decoding", state["decoding"] + 1)
    try:
        for i in range(n):
            await asyncio.sleep(STEP)
            await resp.write(b"data: " + json.dumps({"choices": [{"text": "x", "token_ids": [7]}]}).encode() + b"\n\n")
    finally:
        change("decoding", state["decoding"] - 1)
    await resp.write(b"data: [DONE]\n\n"); return resp
app = web.Application(); app.router.add_get("/v1/models", models); app.router.add_get("/power", meter)
app.router.add_post("/v1/completions", comp)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
'''


class MockMeter:
    """Reads the mock's power and energy counter, as NvmlMeter reads the card's."""

    def __init__(self, url):
        self.url = url

    def read(self):
        with urllib.request.urlopen(f"{self.url}/power") as resp:
            m = json.load(resp)
        return m["power_w"], m["energy_j"]


os.chdir(tempfile.mkdtemp(prefix="power_profile_test_"))
with open("mock.py", "w") as f:
    f.write(MOCK)
server = subprocess.Popen([sys.executable, "mock.py", "18651"])
time.sleep(1.5)
failures = []
try:
    url = "http://127.0.0.1:18651"
    args = profile_power.parse(["--url", url, "--out", "power.json", "--c-max", "100000", "--idle-seconds", "1.5",
                                "--batches", "1,4,200", "--contexts", "1000", "--output-tokens", "300",
                                "--prefill-lengths", "2000,8000", "--prefill-seconds", "2"])
    result = asyncio.run(profile_power.profile(args, MockMeter(url)))
    saved = json.load(open("power.json"))
    decode = {p["batch"]: p for p in result["decode"]}
    true_jpt = (400 - 232) / 20000
    checks = [(saved == json.loads(json.dumps(result)), "the profile is written to --out"),
              (abs(result["idle_w"] - 87) < 1, f"idle {result['idle_w']:.1f} W (true 87)"),
              (sorted(decode) == [1, 4], "batches that do not fit in the KV cache are skipped (200 x 1300 tokens)"),
              (abs(decode[1]["p50_w"] - 232) < 1 and abs(decode[4]["p50_w"] - 238) < 1,
               f"decode P50 {decode[1]['p50_w']:.1f} W at batch 1 (true 232), {decode[4]['p50_w']:.1f} W at batch 4 (true 238)"),
              (result["decode_floor_w"] == decode[1]["p50_w"], "the decode floor is the lowest decode P50"),
              (all(abs(p["joules_per_token"] - true_jpt) / true_jpt < 0.15 for p in result["prefill"]),
               f"joules per uncached token above decoding: {[round(p['joules_per_token'] * 1000, 2) for p in result['prefill']]} mJ "
               f"(true {true_jpt * 1000:.2f})"),
              (all(abs(p["mean_w"] - 400) < 30 for p in result["prefill"]),
               f"prefill keeps the GPU busy: {[round(p['mean_w']) for p in result['prefill']]} W (true 400)")]
    for ok, message in checks:
        print(f"   {'OK  ' if ok else 'FAIL'} {message}")
        if not ok:
            failures.append(message)
finally:
    server.terminate()
print("PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
