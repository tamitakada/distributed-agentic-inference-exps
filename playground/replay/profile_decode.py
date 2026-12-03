"""Measure an instance's decode step time and write the decode profile that --policy tput_opt uses.

Usage (against one instance started with launch_vllm.sh, same model and settings as the experiment):
    apptainer exec "$SIF" python3 replay/profile_decode.py --url http://127.0.0.1:8100 --out data/profile.json

Model: each decode step makes one token per running sequence and takes
    T(C) = t_min + (t_max - t_min) * C / c_max
for C context tokens in the batch, where c_max is the GPU's KV cache capacity in tokens (read from
the instance's vLLM log). For a few batch fills (fractions of c_max) it runs --sequences sequences
with fresh random prompts that together hold that many tokens and measures the time per token while
all of them decode. Each prompt is computed once beforehand (max_tokens=1), so the measured requests
find it in the prefix cache and start decoding together. A straight-line fit gives t_min and t_max.
Takes a few minutes; the big fills dominate.
"""
import argparse
import asyncio
import json
import random
import re
import statistics
import time
import urllib.parse

import aiohttp

VOCAB = (1000, 100_000)   # as replay.py: random token IDs clear of special tokens


async def complete(http, url, model, prompt, n_out, stream):
    body = {"model": model, "prompt": prompt, "max_tokens": n_out, "min_tokens": n_out, "ignore_eos": True,
            "temperature": 0.0, "stream": stream}
    times = []
    async with http.post(f"{url}/v1/completions", json=body) as resp:
        resp.raise_for_status()
        if not stream:
            await resp.read()
            return times
        async for line in resp.content:
            if line.startswith(b"data: {") and any(c.get("text") or c.get("token_ids")
                                                   for c in json.loads(line[6:]).get("choices", [])):
                times.append(time.monotonic())
    return times


async def measure(http, url, model, sequences, prompt_tokens, n_out, rng):
    """Seconds per decode step with `sequences` sequences of prompt_tokens each decoding together."""
    prompts = [[rng.randrange(*VOCAB) for _ in range(prompt_tokens)] for _ in range(sequences)]
    for prompt in prompts:                                   # compute each prompt once (prefix cache)
        await complete(http, url, model, prompt, 1, stream=False)
    runs = await asyncio.gather(*(complete(http, url, model, p, n_out, stream=True) for p in prompts))
    start, end = max(r[0] for r in runs), min(r[-1] for r in runs)   # while all of them decode
    steps = []
    for times in runs:
        inside = [t for t in times if start <= t <= end]
        if len(inside) > 1:
            steps.append((inside[-1] - inside[0]) / (len(inside) - 1))
    if not steps:
        raise SystemExit("the sequences did not decode together; raise --output-tokens")
    return statistics.median(steps)


def kv_capacity(log_path):
    with open(log_path) as f:
        found = re.findall(r"GPU KV cache size: ([\d,]+) tokens", f.read())
    if not found:
        raise SystemExit(f"no 'GPU KV cache size' line in {log_path}; pass --c-max")
    return int(found[-1].replace(",", ""))


async def main(args):
    port = urllib.parse.urlparse(args.url).port
    c_max = args.c_max or kv_capacity(args.vllm_log or f"logs/vllm_{port}.log")
    rng = random.Random()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), read_bufsize=2**24) as http:
        async with http.get(f"{args.url}/v1/models") as resp:
            served = (await resp.json())["data"][0]
        model, max_len = served["id"], served["max_model_len"]
        await measure(http, args.url, model, 1, 256, 16, rng)   # warm-up
        points = []
        for fill in [0.0] + args.fills:   # 0.0: one short sequence, for the step time at an almost empty batch
            sequences = 1 if fill == 0 else max(args.sequences, -(-int(fill * c_max) // (max_len - args.output_tokens)))
            prompt = 256 if fill == 0 else int(fill * c_max / sequences) - args.output_tokens
            step = statistics.median([await measure(http, args.url, model, sequences, prompt, args.output_tokens, rng)
                                      for _ in range(args.repeats)])
            context = sequences * (prompt + args.output_tokens // 2)   # average context while decoding
            points.append({"sequences": sequences, "context_tokens": context, "step_s": step})
            print(f"  {sequences} x {prompt} tokens: {context} context tokens, {step * 1000:.1f} ms per step")

    xs, ys = [p["context_tokens"] for p in points], [p["step_s"] for p in points]
    slope, intercept = statistics.linear_regression(xs, ys)
    fitted = [intercept + slope * x for x in xs]
    r2 = 1 - sum((y - f) ** 2 for y, f in zip(ys, fitted)) / sum((y - statistics.mean(ys)) ** 2 for y in ys)
    profile = {"model": model, "url": args.url, "c_max": c_max, "t_min_s": intercept,
               "t_max_s": intercept + slope * c_max, "r2": r2, "points": points,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(args.out, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"T(C) = {intercept * 1000:.1f} ms + {slope * 1e6:.3f} us x C  (R^2 {r2:.3f}); "
          f"t_min {intercept * 1000:.1f} ms, t_max {profile['t_max_s'] * 1000:.1f} ms at c_max {c_max}; wrote {args.out}")
    if r2 < 0.9:
        print("WARNING: the straight line fits poorly; check the points above (noise from other jobs on the GPU?)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="the instance to profile, e.g. http://127.0.0.1:8100")
    p.add_argument("--out", required=True, help="where to write the profile (JSON)")
    p.add_argument("--vllm-log", help="the instance's log, for its KV cache size (default: logs/vllm_<PORT>.log)")
    p.add_argument("--c-max", type=int, help="KV cache capacity in tokens, instead of reading it from the log")
    p.add_argument("--fills", type=lambda s: [float(x) for x in s.split(",")], default=[0.25, 0.5, 0.75, 0.9],
                   help="batch fills to measure, as fractions of c_max (default 0.25,0.5,0.75,0.9)")
    p.add_argument("--sequences", type=int, default=4, help="sequences per batch (default 4)")
    p.add_argument("--output-tokens", type=int, default=128, help="tokens decoded per sequence (default 128)")
    p.add_argument("--repeats", type=int, default=2, help="measurements per fill; the median is used (default 2)")
    asyncio.run(main(p.parse_args()))
