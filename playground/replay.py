"""Trace-driven replay of SWE-chat sessions against one vLLM instance.

Usage:
    python3 replay.py --url http://127.0.0.1:8100 --trace traces.jsonl --out-dir results/run1 \
        --num-sessions 50 --mean-interarrival 60 --duration 3600

Sessions start as a Poisson process. Each session replays its turns:
  user prompt -> the original number of LLM calls, each with the recorded prompt/output length
  -> after each call: idle for the recorded tool time (subagents are replayed concurrently instead)
  -> wait the recorded user think time -> next prompt.
Prompts are synthetic token IDs. Each agent keeps its own growing token sequence, so prefix-cache
reuse in vLLM matches what a real harness would send.
--token-scale f multiplies every prompt, cached-prefix and output length by f (default 1 = as recorded),
e.g. to fit long sessions into a small GPU; timing and session structure are unchanged.
--max-context N samples only sessions that fit entirely within N tokens, so none get clipped.

Outputs in --out-dir:
  config.json    run arguments, model, max_model_len, sampled session ids
  calls.jsonl    one line per LLM call (latency breakdown, token counts, prefix-cache hits)
  events.jsonl   session_start / turn_start / session_end / session_clipped / session_cut
"""
import argparse
import asyncio
import json
import math
import os
import random
import time

import aiohttp

VOCAB = (1000, 100_000)   # random prompt tokens come from this ID range (stays clear of special tokens)


def scale_trace(trace, factor):
    """Multiply all token counts of a session by factor. Rounding down keeps each agent's context
    growing monotonically (floor(a + b) >= floor(a) + floor(b)), so prefix reuse is preserved."""
    def scale_calls(calls):
        return [{**c,
                 "prompt_tokens": max(1, math.floor(c["prompt_tokens"] * factor)),
                 "cache_read": math.floor(c["cache_read"] * factor),
                 "output_tokens": max(1, math.floor(c["output_tokens"] * factor)),
                 "subagents": [scale_calls(sub) for sub in c["subagents"]]}
                for c in calls]

    def max_context(calls):
        return max(max([c["prompt_tokens"] + c["output_tokens"]] + [max_context(s) for s in c["subagents"]])
                   for c in calls)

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
    """The token sequence one agent (main agent or a subagent) has built up so far."""

    def __init__(self, rng):
        self.rng = rng
        self.tokens = []

    def random_tokens(self, n):
        return [self.rng.randrange(*VOCAB) for _ in range(n)]

    def next_prompt(self, length, cache_read):
        if length >= len(self.tokens):       # usual case: the context grew, reuse all of it
            keep = len(self.tokens)
        else:                                 # context shrank (e.g. compaction): reuse what the original did
            keep = min(cache_read, length)
        self.tokens = self.tokens[:keep] + self.random_tokens(length - keep)
        return self.tokens

    def append_output(self, token_ids, expected):
        missing = max(0, expected - len(token_ids))   # pad if the server returned no token ids
        self.tokens = self.tokens + token_ids + self.random_tokens(missing)


def timing_metrics(t_send, token_times, usage):
    """Client-side latency breakdown. ttft = queueing + prefill; decode = first -> last token."""
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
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
    def __init__(self, http, url, model, max_model_len, cache_reported, out_dir):
        self.http, self.url, self.model, self.max_model_len = http, url, model, max_model_len
        self.cache_reported = cache_reported   # does this vLLM report cached tokens when streaming?
        self.calls = JsonlLog(f"{out_dir}/calls.jsonl")
        self.events = JsonlLog(f"{out_dir}/events.jsonl")

    async def session(self, index, trace, rng):
        tags = {"session": index, "session_id": trace["session_id"]}
        self.events.write(event="session_start", time=time.time(), turns_total=len(trace["turns"]), **tags)
        context, turn = Context(rng), 0
        try:
            for turn, t in enumerate(trace["turns"]):
                await asyncio.sleep(t["think_time"])
                if t["max_context"] > self.max_model_len:
                    self.events.write(event="session_clipped", time=time.time(), turn=turn,
                                      needed_context=t["max_context"], max_model_len=self.max_model_len, **tags)
                    return
                self.events.write(event="turn_start", time=time.time(), turn=turn, **tags)
                await self.agent(t["calls"], context, rng, {**tags, "turn": turn, "agent": "main"})
            self.events.write(event="session_end", time=time.time(), **tags)
        except asyncio.CancelledError:   # replay time limit reached
            self.events.write(event="session_cut", time=time.time(), turn=turn, **tags)
            raise

    async def agent(self, calls, context, rng, tags):
        """Replay one agent loop: LLM call, then tools (idle) and subagents concurrently, repeat."""
        for i, call in enumerate(calls):
            await self.llm_call(call, context, {**tags, "call": i})
            subagents = [self.agent(sub, Context(rng), rng, {**tags, "agent": f"{tags['agent']}/sub{k}"})
                         for k, sub in enumerate(call["subagents"])]
            await asyncio.gather(asyncio.sleep(call["tool_idle"]), *subagents)

    async def llm_call(self, call, context, tags):
        n_out = call["output_tokens"]
        prompt = context.next_prompt(call["prompt_tokens"], call["cache_read"])
        body = {"model": self.model, "prompt": prompt, "temperature": 0.0,
                "max_tokens": n_out, "min_tokens": n_out, "ignore_eos": True,   # exactly n_out tokens
                "stream": True, "stream_options": {"include_usage": True},
                "return_token_ids": True}
        record = {**tags, "start_time": time.time(), "prompt_tokens_target": len(prompt),
                  "output_tokens_target": n_out, "status": "ok"}
        t_send, token_times, output_ids, usage = time.monotonic(), [], [], {}
        try:
            async with self.http.post(f"{self.url}/v1/completions", json=body) as resp:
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
        except asyncio.CancelledError:
            record["status"] = "aborted"
            raise
        except Exception as e:
            record["status"] = "error"
            record["error"] = str(e)[:500]
        finally:
            record.update(timing_metrics(t_send, token_times, usage))
            if self.cache_reported and usage and record["cached_tokens"] is None:   # vLLM omits zero hits
                record["cached_tokens"], record["cache_hit_rate"] = 0, 0.0
            self.calls.write(**record)
        context.append_output(output_ids[:n_out], n_out)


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


async def main(args):
    with open(args.trace) as f:
        traces = [json.loads(line) for line in f]
    if args.max_context:   # keep only sessions whose every call fits (after --token-scale)
        traces = [t for t in traces
                  if max(turn["max_context"] for turn in t["turns"]) * args.token_scale <= args.max_context]
        print(f"{len(traces)} sessions fit entirely within {args.max_context} tokens")
    if not traces:
        raise SystemExit("no sessions to replay: raise --max-context or lower --token-scale")
    if len(traces) < args.num_sessions:
        print(f"only {len(traces)} sessions available; replaying those instead of {args.num_sessions}")
    rng = random.Random(args.seed)
    sessions = rng.sample(traces, min(args.num_sessions, len(traces)))
    if args.token_scale != 1:
        sessions = [scale_trace(s, args.token_scale) for s in sessions]
    os.makedirs(args.out_dir, exist_ok=True)

    connector = aiohttp.TCPConnector(limit=0)   # no client-side connection cap (it would add queueing)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=None),
                                     read_bufsize=2**24) as http:   # first streamed chunk can carry all prompt ids
        async with http.get(f"{args.url}/v1/models") as resp:
            served = (await resp.json())["data"][0]
        model, max_model_len = served["id"], served["max_model_len"]
        cache_reported = await cached_tokens_reported(http, args.url, model)
        if not cache_reported:
            print("WARNING: this vLLM does not report cached tokens in streamed responses, so cached_tokens in "
                  "calls.jsonl will be empty. Use the prefix-cache counters in gpu.csv for the hit rate over time.")

        with open(f"{args.out_dir}/config.json", "w") as f:
            json.dump({**vars(args), "model": model, "max_model_len": max_model_len,
                       "cached_tokens_reported": cache_reported, "start_time": time.time(),
                       "session_ids": [s["session_id"] for s in sessions]}, f, indent=2)

        replayer = Replayer(http, args.url, model, max_model_len, cache_reported, args.out_dir)
        tasks = []
        try:
            async with asyncio.timeout(args.duration):
                for i, trace in enumerate(sessions):
                    session_rng = random.Random(f"{args.seed}-{i}")
                    tasks.append(asyncio.create_task(replayer.session(i, trace, session_rng)))
                    await asyncio.sleep(rng.expovariate(1 / args.mean_interarrival))
                await asyncio.gather(*tasks)
        except TimeoutError:
            print(f"time limit of {args.duration}s reached; aborting in-flight sessions")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)   # let cancelled sessions log themselves


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="vLLM base URL, e.g. http://127.0.0.1:8100")
    p.add_argument("--trace", required=True, help="traces.jsonl from prepare_trace.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num-sessions", type=int, required=True)
    p.add_argument("--mean-interarrival", type=float, required=True,
                   help="mean seconds between session starts (Poisson process)")
    p.add_argument("--duration", type=float, required=True, help="replay time limit in seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--token-scale", type=float, default=1.0,
                   help="multiply all prompt/output token counts by this factor (e.g. 0.3 for small GPUs)")
    p.add_argument("--max-context", type=int, default=None,
                   help="only sample sessions whose largest call (prompt + output, after --token-scale) "
                        "fits in this many tokens, e.g. the server's max model len")
    asyncio.run(main(p.parse_args()))
