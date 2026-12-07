"""Measure an instance's power profile, for --policy power_cap: idle power, decode power by batch and
context, and the energy of prefilling uncached prompt tokens.

Usage (one instance started with launch_vllm.sh, same model and settings as the experiment; best on a
card with nothing else running on it, as NVML measures the whole card, not one MIG slice):
    apptainer exec --nv "$SIF" python3 replay/profile_power.py --url http://127.0.0.1:8100 \
        --device-uuid MIG-xxxx --out data/power_profile.json

Measures, in order (about 10 minutes with the defaults):
  idle      no requests for --idle-seconds: median power (W)
  decode    for each batch size in --batches and context in --contexts (skipped if it would not fit in
            the KV cache): that many fresh prompts are computed once (max_tokens=1), then all of them
            generate --output-tokens tokens together (their prompts are in the prefix cache, so no
            prefill); P50 and P90 power while all of them decode (W)
  prefill   for each prompt length in --prefill-lengths: fresh (uncached) prompts with max_tokens=1, two
            at a time so the GPU always has one to work on, for --prefill-seconds; from the energy
            counter: joules per uncached token above decoding,
                joules_per_token = (energy - decode_floor_w x seconds) / tokens
            where decode_floor_w is the lowest decode P50 measured (what the GPU draws while decoding
            anyway), and joules_per_token_total = energy / tokens
power_cap uses idle_w, the median decode P50 as its decode floor, and each prefill measurement's energy
(re-taken above that floor) and mean_w (the prefill peak): see power_model in replay.py.
Power is sampled every 0.25 s (NVML averages it over about a second); energy is read from the card's
energy counter, which is exact however short the prefills are.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
import urllib.parse

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_decode import VOCAB, complete, kv_capacity  # noqa: E402  (needs the path above)


class NvmlMeter:
    """The card's power (W) and energy counter (J), from NVML (as gpu_sampler.py reads them)."""

    def __init__(self, device_uuid):
        import pynvml
        from gpu_sampler import find_card
        pynvml.nvmlInit()
        self.nv, self.card = pynvml, find_card(device_uuid)

    def read(self):
        return (self.nv.nvmlDeviceGetPowerUsage(self.card) / 1000,
                self.nv.nvmlDeviceGetTotalEnergyConsumption(self.card) / 1000)


class Recorder:
    """Samples the meter's power every `every` seconds in the background, with timestamps."""

    def __init__(self, meter, every=0.25):
        self.meter, self.every, self.samples, self.task = meter, every, [], None

    async def loop(self):
        while True:
            power, _ = await asyncio.to_thread(self.meter.read)
            self.samples.append((time.monotonic(), power))
            await asyncio.sleep(self.every)

    def between(self, start, end):
        return [p for t, p in self.samples if start <= t <= end]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


async def measure_decode(http, url, model, recorder, batch, context, n_out, rng):
    prompts = [[rng.randrange(*VOCAB) for _ in range(context)] for _ in range(batch)]
    await asyncio.gather(*(complete(http, url, model, prompt, 1, stream=False) for prompt in prompts))
    runs = await asyncio.gather(*(complete(http, url, model, prompt, n_out, stream=True) for prompt in prompts))
    start, end = max(r[0] for r in runs), min(r[-1] for r in runs)   # while all of them decode
    samples = recorder.between(start + 0.5, end - 0.5)
    if len(samples) < 4:
        raise SystemExit(f"too few power samples while decoding (batch {batch}, context {context}): "
                         f"raise --output-tokens")
    return {"batch": batch, "context": context, "p50_w": statistics.median(samples),
            "p90_w": percentile(samples, 0.9), "samples": len(samples)}


async def measure_prefill(http, url, model, meter, length, seconds, rng):
    tokens, deadline = 0, None

    async def worker():
        nonlocal tokens
        while time.monotonic() < deadline:
            await complete(http, url, model, [rng.randrange(*VOCAB) for _ in range(length)], 1, stream=False)
            tokens += length

    _, energy0 = await asyncio.to_thread(meter.read)
    t0 = time.monotonic()
    deadline = t0 + seconds
    await asyncio.gather(worker(), worker())
    _, energy1 = await asyncio.to_thread(meter.read)
    return {"prompt_tokens": length, "tokens": tokens, "seconds": time.monotonic() - t0, "energy_j": energy1 - energy0}


async def profile(args, meter):
    port = urllib.parse.urlparse(args.url).port
    c_max = args.c_max or kv_capacity(args.vllm_log or f"logs/vllm_{port}.log")
    rng = random.Random()
    recorder = Recorder(meter)
    recorder.task = asyncio.create_task(recorder.loop())
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), read_bufsize=2**24) as http:
        async with http.get(f"{args.url}/v1/models") as resp:
            model = (await resp.json())["data"][0]["id"]
        await complete(http, args.url, model, [rng.randrange(*VOCAB) for _ in range(256)], 16, stream=False)  # warm-up

        await asyncio.sleep(2)
        t0 = time.monotonic()
        await asyncio.sleep(args.idle_seconds)
        idle = statistics.median(recorder.between(t0, time.monotonic()))
        print(f"  idle: {idle:.0f} W")

        decode = []
        for context in args.contexts:
            for batch in args.batches:
                if batch * (context + args.output_tokens) > 0.9 * c_max:
                    print(f"  decode batch {batch} x {context} tokens: skipped (more than 90% of the KV cache)")
                    continue
                point = await measure_decode(http, args.url, model, recorder, batch, context, args.output_tokens, rng)
                decode.append(point)
                print(f"  decode batch {batch} x {context} tokens: P50 {point['p50_w']:.0f} W, P90 {point['p90_w']:.0f} W")
        floor = min(p["p50_w"] for p in decode)

        prefill = []
        for length in args.prefill_lengths:
            point = await measure_prefill(http, args.url, model, meter, length, args.prefill_seconds, rng)
            point["mean_w"] = point["energy_j"] / point["seconds"]
            point["joules_per_token"] = (point["energy_j"] - floor * point["seconds"]) / point["tokens"]
            point["joules_per_token_total"] = point["energy_j"] / point["tokens"]
            prefill.append(point)
            print(f"  prefill {length} tokens: {point['tokens'] / point['seconds']:.0f} tokens/s at "
                  f"{point['mean_w']:.0f} W: {point['joules_per_token'] * 1000:.2f} mJ per token above decoding "
                  f"({point['joules_per_token_total'] * 1000:.2f} mJ in all)")
    recorder.task.cancel()
    result = {"model": model, "url": args.url, "device": args.device_uuid, "c_max": c_max, "idle_w": idle,
              "decode": decode, "decode_floor_w": floor, "prefill": prefill,
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")
    if any(p["joules_per_token"] <= 0 for p in prefill):
        print("WARNING: some prefill measurements are not above the decode floor (noise, or other jobs on the card?)")
    return result


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda v: [int(x) for x in v.split(",")]   # noqa: E731
    p.add_argument("--url", required=True, help="the instance to profile, e.g. http://127.0.0.1:8100")
    p.add_argument("--device-uuid", help="its GPU-... or MIG-... UUID from `nvidia-smi -L` (for the power readings)")
    p.add_argument("--out", required=True, help="where to write the profile (JSON)")
    p.add_argument("--vllm-log", help="the instance's log, for its KV cache size (default: logs/vllm_<PORT>.log)")
    p.add_argument("--c-max", type=int, help="KV cache capacity in tokens, instead of reading it from the log")
    p.add_argument("--idle-seconds", type=float, default=30.0, help="idle measurement (default 30 s)")
    p.add_argument("--batches", type=ints, default=[1, 2, 4, 8, 16], help="decode batch sizes (default 1,2,4,8,16)")
    p.add_argument("--contexts", type=ints, default=[8000, 64000], help="decode prompt lengths (default 8000,64000)")
    p.add_argument("--output-tokens", type=int, default=400, help="tokens decoded per sequence (default 400)")
    p.add_argument("--prefill-lengths", type=ints, default=[1000, 4000, 16000, 64000],
                   help="uncached prompt lengths (default 1000,4000,16000,64000)")
    p.add_argument("--prefill-seconds", type=float, default=20.0, help="prefill measurement per length (default 20 s)")
    return p.parse_args(argv)


if __name__ == "__main__":
    arguments = parse()
    if not arguments.device_uuid:
        raise SystemExit("--device-uuid is needed for the power readings")
    asyncio.run(profile(arguments, NvmlMeter(arguments.device_uuid)))
