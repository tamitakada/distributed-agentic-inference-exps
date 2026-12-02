"""Send one fixed prompt to a vLLM instance and record what came back. Used by the KV pool tests.

Usage:
    python3 tests/check_kv_pool.py --url http://127.0.0.1:8100 --out cold.json [--prompt-tokens 8000] [--seed 0]
                             [--no-load]

Saves the generated token ids and their log-probabilities (greedy decoding), the request latency,
and how many prompt tokens were reused from vLLM's GPU prefix cache and from the offloading
connector (the instance's CPU tier or the shared pool). --no-load makes the instance compute the
prompt from scratch even if the pool has its KV (GPU prefix-cache hits are still used).

The prompt is a random --pattern-tokens sequence (chosen by --seed) repeated to --prompt-tokens. The
model then predicts the continuation confidently, so tiny numerical differences do not flip the
greedy choice.
"""
import argparse
import json
import random
import time
import urllib.request

COUNTERS = {"gpu_cache_hit_tokens": "vllm:prefix_cache_hits_total",
            "connector_hit_tokens": "vllm:external_prefix_cache_hits_total"}


def make_prompt(seed, prompt_tokens, pattern_tokens=128):
    rng = random.Random(seed)
    pattern = [rng.randrange(1000, 100_000) for _ in range(pattern_tokens)]
    return (pattern * (prompt_tokens // len(pattern) + 1))[:prompt_tokens]


def model_id(url):
    return json.load(urllib.request.urlopen(f"{url}/v1/models"))["data"][0]["id"]


def read_counters(url):
    """vLLM's cumulative prefix-cache hit counters, in tokens."""
    text = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    totals = dict.fromkeys(COUNTERS, 0.0)
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        for column, metric in COUNTERS.items():
            if name == metric:
                totals[column] += float(line.rsplit(" ", 1)[1])
    return totals


def complete(url, prompt, output_tokens=64, no_load=False, request_id=None):
    """One greedy completion; returns output token ids, their log-probabilities and the latency.
    request_id becomes part of vLLM's request id (X-Request-Id), e.g. to find its transfers."""
    body = {"model": model_id(url), "prompt": prompt, "max_tokens": output_tokens, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True, "logprobs": 1}
    if no_load:
        body["kv_transfer_params"] = {"max_load_tokens": 0}
    headers = {"Content-Type": "application/json", **({"X-Request-Id": request_id} if request_id else {})}
    request = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    choice = json.load(urllib.request.urlopen(request, timeout=600))["choices"][0]
    return {"output_token_ids": choice["token_ids"], "output_logprobs": choice["logprobs"]["token_logprobs"],
            "latency_s": time.monotonic() - start, "prompt_tokens": len(prompt)}


def probe(url, prompt, output_tokens=64, no_load=False, request_id=None):
    """complete() plus where the prompt's KV came from. Only meaningful if no other request runs."""
    before = read_counters(url)
    result = complete(url, prompt, output_tokens, no_load, request_id)
    after = read_counters(url)
    return {**result, **{k: after[k] - before[k] for k in COUNTERS}}


def compare(a, b):
    """Returns (index of the first differing output token or None, largest log-probability difference)."""
    first = next((i for i, (x, y) in enumerate(zip(a["output_token_ids"], b["output_token_ids"])) if x != y), None)
    return first, max(abs(x - y) for x, y in zip(a["output_logprobs"], b["output_logprobs"]))


def describe(name, run):
    return (f"{name:9s}: {run['latency_s']:6.2f}s, prompt tokens reused from GPU cache "
            f"{run['gpu_cache_hit_tokens']:.0f}, from connector (CPU tier or pool) "
            f"{run['connector_hit_tokens']:.0f} (of {run['prompt_tokens']})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt-tokens", type=int, default=8000)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-load", action="store_true")
    args = p.parse_args()

    result = probe(args.url, make_prompt(args.seed, args.prompt_tokens), args.output_tokens, args.no_load)
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(describe(args.out, result))


if __name__ == "__main__":
    main()
