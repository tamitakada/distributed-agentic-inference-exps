"""Send one fixed prompt to a vLLM instance and record what came back. Used by test_kv_pool.sh.

Usage:
    python3 check_kv_pool.py --url http://127.0.0.1:8100 --out cold.json [--prompt-tokens 8000]

Saves the generated token ids and their log-probabilities (greedy decoding), the request latency,
and how many prompt tokens were served from vLLM's GPU prefix cache and from the offloading
connector (CPU tier or shared pool) for this request.

The prompt is a random --pattern-tokens sequence repeated to --prompt-tokens. The model then predicts
the continuation confidently, so tiny numerical differences do not flip the greedy choice.
"""
import argparse
import json
import random
import time
import urllib.request

COUNTERS = {"gpu_cache_hit_tokens": "vllm:prefix_cache_hits_total",
            "connector_hit_tokens": "vllm:external_prefix_cache_hits_total"}


def read_counters(url):
    text = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    totals = dict.fromkeys(COUNTERS, 0.0)
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        for column, metric in COUNTERS.items():
            if name == metric:
                totals[column] += float(line.rsplit(" ", 1)[1])
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt-tokens", type=int, default=8000)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--pattern-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = json.load(urllib.request.urlopen(f"{args.url}/v1/models"))["data"][0]["id"]
    rng = random.Random(args.seed)
    pattern = [rng.randrange(1000, 100_000) for _ in range(args.pattern_tokens)]
    prompt = (pattern * (args.prompt_tokens // len(pattern) + 1))[:args.prompt_tokens]
    body = {"model": model, "prompt": prompt, "max_tokens": args.output_tokens, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True, "logprobs": 1}

    before = read_counters(args.url)
    start = time.monotonic()
    request = urllib.request.Request(f"{args.url}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    response = json.load(urllib.request.urlopen(request, timeout=600))
    latency = time.monotonic() - start
    after = read_counters(args.url)

    result = {"output_token_ids": response["choices"][0]["token_ids"],
              "output_logprobs": response["choices"][0]["logprobs"]["token_logprobs"],
              "latency_s": latency,
              **{k: after[k] - before[k] for k in COUNTERS},
              "prompt_tokens": len(prompt)}
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(f"{args.out}: latency {latency:.2f}s, prompt tokens {len(prompt)}, "
          f"from GPU cache {result['gpu_cache_hit_tokens']:.0f}, "
          f"from connector {result['connector_hit_tokens']:.0f}")


if __name__ == "__main__":
    main()
