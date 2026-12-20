"""Minimal stand-in for a vLLM OpenAI server with automatic prefix caching (test use only).

Implements /v1/completions (token-id prompts, streaming + usage.prompt_tokens_details.cached_tokens),
/v1/models, /reset_prefix_cache and /metrics. Latency model: one GPU (prefills serialised),
TTFT = queue + base + uncached_tokens * prefill_s_per_tok, decode = out_tokens * decode_s_per_tok,
plus an optional one-way network delay to emulate a remote node.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import time

from aiohttp import web

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--block", type=int, default=16)
ap.add_argument("--capacity-blocks", type=int, default=100000)
ap.add_argument("--base", type=float, default=0.004)
ap.add_argument("--prefill", type=float, default=2e-5)
ap.add_argument("--decode", type=float, default=0.002)
ap.add_argument("--net-delay", type=float, default=0.0, help="one-way seconds")
a = ap.parse_args()

cache: "collections.OrderedDict[str, None]" = collections.OrderedDict()
gpu = asyncio.Lock()
stats = {"queries": 0, "hits": 0}


def block_hashes(ids):
    h, out = b"", []
    for i in range(0, len(ids) - len(ids) % a.block, a.block):
        h = hashlib.sha1(h + json.dumps(ids[i:i + a.block]).encode()).digest()
        out.append(h.hex())
    return out


async def completions(req):
    await asyncio.sleep(a.net_delay)
    body = await req.json()
    ids = body["prompt"]
    n_out = int(body.get("max_tokens", 16))
    hs = block_hashes(ids)
    async with gpu:
        hit = 0
        for h in hs:
            if h in cache:
                hit += 1
                cache.move_to_end(h)
            else:
                break
        cached = min(hit * a.block, len(ids) - 1)
        stats["queries"] += len(ids)
        stats["hits"] += cached
        await asyncio.sleep(a.base + (len(ids) - cached) * a.prefill)
        for h in hs:
            cache[h] = None
            cache.move_to_end(h)
        while len(cache) > a.capacity_blocks:
            cache.popitem(last=False)
    usage = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out,
             "prompt_tokens_details": {"cached_tokens": cached}}
    if not body.get("stream"):
        await asyncio.sleep(n_out * a.decode + a.net_delay)
        return web.json_response({"choices": [{"text": "x" * n_out, "index": 0}], "usage": usage})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    await asyncio.sleep(a.net_delay)
    for i in range(n_out):
        await resp.write(f"data: {json.dumps({'choices': [{'text': 'x', 'index': 0}]})}\n\n".encode())
        if i < n_out - 1:
            await asyncio.sleep(a.decode)
    await resp.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    return resp


async def reset(req):
    cache.clear()
    return web.json_response({"ok": True})


async def metrics(req):
    return web.Response(text=f"vllm:prefix_cache_queries_total {stats['queries']}\n"
                             f"vllm:prefix_cache_hits_total {stats['hits']}\n")


async def models(req):
    return web.json_response({"data": [{"id": "mock"}]})


app = web.Application(client_max_size=1 << 30)
app.add_routes([web.post("/v1/completions", completions), web.post("/reset_prefix_cache", reset),
                web.get("/metrics", metrics), web.get("/v1/models", models)])
web.run_app(app, port=a.port, print=None)
