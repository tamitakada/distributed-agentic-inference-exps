"""Test of replay/profile_decode.py against a mock vLLM whose decode step takes exactly
T(C) = 20 ms + 0.5 us x C (C: context tokens of the requests decoding at that moment). The fitted
t_min and t_max must come out close to the true 20 ms and 40 ms. No GPU needed (about a minute):

    python3 tests/test_profile_decode.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = r'''
import asyncio, json, sys
from aiohttp import web
T_MIN, PER_TOKEN, active = 0.020, 0.5e-6, {}
async def models(r): return web.json_response({"data": [{"id": "mock-model", "max_model_len": 30000}]})
async def comp(r):
    b = await r.json(); n = b["max_tokens"]
    if not b.get("stream"):
        return web.json_response({"choices": [{"text": "x"}]})
    resp = web.StreamResponse(); await resp.prepare(r)
    key = object(); active[key] = len(b["prompt"])
    try:
        for i in range(n):
            await asyncio.sleep(T_MIN + PER_TOKEN * sum(active.values()))
            active[key] += 1
            await resp.write(b"data: " + json.dumps({"choices": [{"text": "x", "token_ids": [7]}]}).encode() + b"\n\n")
    finally:
        del active[key]
    await resp.write(b"data: [DONE]\n\n"); return resp
app = web.Application(); app.router.add_get("/v1/models", models); app.router.add_post("/v1/completions", comp)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
'''

os.chdir(tempfile.mkdtemp(prefix="profile_test_"))
with open("mock.py", "w") as f:
    f.write(MOCK)
os.makedirs("logs")
with open("logs/vllm_18601.log", "w") as f:
    f.write("INFO ... [kv_cache_utils.py:1] GPU KV cache size: 40,000 tokens\n")
server = subprocess.Popen([sys.executable, "mock.py", "18601"])
time.sleep(1.5)
failures = []
try:
    run = subprocess.run([sys.executable, os.path.join(HERE, "..", "replay", "profile_decode.py"),
                          "--url", "http://127.0.0.1:18601", "--out", "profile.json", "--output-tokens", "64"],
                         capture_output=True, text=True, timeout=600)
    print(run.stdout, run.stderr[-2000:])
    profile = json.load(open("profile.json"))
    checks = [(profile["c_max"] == 40000, f"c_max read from the vLLM log ({profile['c_max']})"),
              (profile["model"] == "mock-model", "model recorded"),
              (abs(profile["t_min_s"] - 0.020) < 0.003, f"t_min {profile['t_min_s'] * 1000:.1f} ms (true 20 ms)"),
              (abs(profile["t_max_s"] - 0.040) < 0.004, f"t_max {profile['t_max_s'] * 1000:.1f} ms (true 40 ms)"),
              (profile["r2"] > 0.95, f"straight line fits (R^2 {profile['r2']:.3f})"),
              (len(profile["points"]) == 5, "one point per fill plus the near-empty batch")]
    for ok, message in checks:
        print(f"   {'OK  ' if ok else 'FAIL'} {message}")
        if not ok:
            failures.append(message)
finally:
    server.terminate()
print("PASS" if not failures else f"FAIL ({len(failures)})")
sys.exit(1 if failures else 0)
