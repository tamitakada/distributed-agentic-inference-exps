#!/usr/bin/env python3
"""Sweep prompt length against a running vLLM server and record the KV-cache
footprint of prefilling N tokens, using vLLM's own block accounting.

For each N:
  1. Wait until the server's KV usage is back to idle.
  2. Send N random token IDs with max_tokens=1 (prefill only) and
     kv_transfer_params={"do_remote_decode": true}. That makes the server
     (started by serve.sh with NixlConnector) hold the blocks after prefill.
  3. Read vllm:kv_cache_usage_perc -> blocks held -> bytes per GPU.

Bytes per block per GPU come from the server log ("Available KV cache memory"
for each TP rank) divided by the number of GPU blocks. Under TP, vLLM gives
every rank the same number of blocks of the same size (each rank holds its
shard of the KV heads), so the per-GPU figure is the same for every rank.

Stdlib only, so it runs with the container's python3.
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

GIB = 1024 ** 3


# --------------------------------------------------------------------------- HTTP
def http_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def http_post_json(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_healthy(base, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            http_get(base + "/health", timeout=5)
            return
        except Exception:
            time.sleep(2)
    sys.exit(f"server at {base} not healthy after {timeout}s")


# ------------------------------------------------------------------------ metrics
USAGE_RE = re.compile(r'^vllm:(?:kv|gpu)_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)')


def scrape(base):
    """Return (kv usage fraction, cache_config_info labels)."""
    usage, info = None, {}
    for line in http_get(base + "/metrics").splitlines():
        m = USAGE_RE.match(line)
        if m:
            usage = max(usage or 0.0, float(m.group(1)))
        elif line.startswith("vllm:cache_config_info{"):
            info = dict(re.findall(r'(\w+)="([^"]*)"', line))
    return usage, info


def parse_server_log(path):
    """Per-rank available KV memory, KV capacity in tokens, block count (if logged)."""
    avail, kv_tokens, nblocks = {}, None, None
    if not path or not os.path.exists(path):
        return avail, kv_tokens, nblocks
    with open(path, errors="replace") as f:
        for line in f:
            m = re.search(r"Available KV cache memory: ([\d.]+) GiB", line)
            if m:
                r = re.search(r"TP(\d+)", line) or re.search(r"rank[ =:]?(\d+)", line)
                rank = int(r.group(1)) if r else len(avail)
                avail[rank] = float(m.group(1)) * GIB
            m = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
            if m:
                kv_tokens = int(m.group(1).replace(",", ""))
            m = re.search(r"(?:# GPU blocks|num_gpu_blocks)\D{0,5}(\d+)", line)
            if m:
                nblocks = int(m.group(1))
    return avail, kv_tokens, nblocks


# --------------------------------------------------------- analytic cross-check
def load_cfg(model_dir):
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    for k in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(k), dict):
            merged = dict(cfg)
            merged.update(cfg[k])
            return merged
    return cfg


def expected_bytes_per_gpu(cfg, tp, kv_dtype, n, block):
    """Expected KV bytes per GPU from config.json. Returns None for architectures
    it doesn't model (Mamba/linear-attention hybrids). Sliding-window figures are
    approximate (vLLM frees out-of-window blocks with a block of slack)."""
    L = cfg.get("num_hidden_layers")
    if not L:
        return None
    if kv_dtype.startswith("fp8"):
        b = 1
    else:
        dt = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
        b = {"float32": 4, "float16": 2, "bfloat16": 2}.get(dt, 2)
    pad = (lambda t: math.ceil(t / block) * block) if block else (lambda t: t)

    if cfg.get("kv_lora_rank"):  # MLA (DeepSeek-style): one latent vector, replicated per rank
        per_tok = (cfg["kv_lora_rank"] + cfg.get("qk_rope_head_dim", 64)) * b
        return L * pad(n) * per_tok

    nh = cfg.get("num_attention_heads")
    kvh = cfg.get("num_key_value_heads") or nh
    hd = cfg.get("head_dim") or cfg["hidden_size"] // nh
    per_tok = 2 * max(1, kvh // tp) * hd * b  # K and V; heads replicated if TP > kv heads

    types = cfg.get("layer_types")
    if types:
        if any(t not in ("full_attention", "sliding_attention") for t in types):
            return None
        win = cfg.get("sliding_window")
        return sum(pad(min(n, win) if (t == "sliding_attention" and win) else n) * per_tok
                   for t in types)
    return L * pad(n) * per_tok


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--server-log", required=True, help="stdout/stderr log of the vLLM server")
    ap.add_argument("--model-dir", required=True,
                    help="dir holding the model's config.json (local dir or HF cache snapshot)")
    ap.add_argument("--name", default=None, help="label for the CSV (default: dir name)")
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--start", type=int, default=256)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=None, help="optional cap on N")
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--idle-timeout", type=float, default=180,
                    help="max wait for held blocks to be released between points")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in --out and skip those prompt lengths")
    a = ap.parse_args()

    base = a.url.rstrip("/")
    wait_healthy(base, 1800)

    m = json.loads(http_get(base + "/v1/models"))["data"][0]
    model_id, mml = m["id"], m.get("max_model_len")
    cfg = load_cfg(a.model_dir)

    usage0, info = scrape(base)
    if usage0 is None:
        sys.exit("no vllm:kv_cache_usage_perc metric on /metrics")
    avail, kv_tokens, nb_log = parse_server_log(a.server_log)
    block = int(info["block_size"]) if info.get("block_size", "").isdigit() else None
    nb = int(info["num_gpu_blocks"]) if info.get("num_gpu_blocks", "").isdigit() else nb_log
    if not avail:
        sys.exit("couldn't find 'Available KV cache memory' in the server log")
    if len(avail) < a.tp:
        print(f"warning: found available-memory lines for {len(avail)} of {a.tp} ranks",
              file=sys.stderr)
    pool_bytes = min(avail.values())          # vLLM sizes every rank's pool to the minimum
    block_bytes = pool_bytes / nb if nb else None
    if mml is None:
        mml = kv_tokens or 1 << 30
    print(f"model={model_id} TP={a.tp} kv_dtype={a.kv_dtype} max_model_len={mml} "
          f"block_size={block} num_gpu_blocks={nb} pool/GPU={pool_bytes / GIB:.2f} GiB "
          f"capacity={kv_tokens} tokens", flush=True)

    # Sweep points: start, start*f, ... and finally the largest prompt allowed.
    top = mml - 1 if a.max_tokens is None else min(mml - 1, a.max_tokens)
    pts, n = [], a.start
    while n < top:
        pts.append(n)
        n = max(n + 1, int(n * a.factor))
    pts.append(top)

    vocab = int(cfg.get("vocab_size") or 32000)
    lo, hi = min(1000, vocab // 10), min(vocab, 32000) - 1
    rng = random.Random(a.seed)
    eps = 0.5 / (nb - 1) if nb else 1e-4

    def wait_idle():
        t0 = time.time()
        while time.time() - t0 < a.idle_timeout:
            u, _ = scrape(base)
            if u is not None and u <= eps:
                return True
            time.sleep(0.5)
        return False

    fields = ["model", "tp", "kv_dtype", "n_tokens", "prompt_tokens_reported", "block_size",
              "num_gpu_blocks", "kv_usage_frac", "blocks_used", "kv_bytes_per_gpu",
              "kv_bytes_all_gpus", "bytes_per_token_per_gpu", "expected_bytes_per_gpu",
              "prefill_s"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stop_reason = "reached max_model_len"

    # Resume: keep complete rows from an interrupted run, drop a half-written last line.
    done, kept = set(), []
    if a.resume and os.path.exists(a.out):
        with open(a.out, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("n_tokens", "").isdigit() and r.get("prefill_s"):
                    done.add(int(r["n_tokens"]))
                    kept.append(r)
        if done:
            print(f"resuming: {len(done)} prompt lengths already measured "
                  f"(up to N={max(done)}), skipping them", flush=True)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in kept:
            w.writerow(r)
        fh.flush()
        for i, n in enumerate(pts):
            if n in done:
                continue
            if not wait_idle():
                stop_reason = "KV blocks from the previous request were never released"
                break
            body = {
                "model": model_id,
                "prompt": [rng.randrange(lo, hi) for _ in range(n)],
                "max_tokens": 1,
                "temperature": 0,
                "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False,
                                       "remote_engine_id": None, "remote_block_ids": None,
                                       "remote_host": None, "remote_port": None},
            }
            t0 = time.time()
            try:
                resp = http_post_json(base + "/v1/completions", body, a.request_timeout)
            except urllib.error.HTTPError as e:
                stop_reason = f"N={n} rejected: HTTP {e.code} {e.read().decode()[:300]}"
                break
            except Exception as e:  # timeout / connection reset -> likely crash or OOM
                try:
                    http_get(base + "/health", timeout=5)
                    stop_reason = f"N={n}: request failed ({e!r}); server still up"
                except Exception:
                    stop_reason = f"N={n}: server died during prefill (OOM?) ({e!r})"
                break
            dt = time.time() - t0

            u = 0.0
            for _ in range(5):                 # gauge updates once per engine step
                time.sleep(0.1)
                u = max(u, scrape(base)[0] or 0.0)
            # vLLM reserves one "null" block, so usage = used / (num_gpu_blocks - 1)
            blocks = round(u * (nb - 1)) if nb else None
            if u <= eps:
                sys.exit(f"N={n}: KV usage is 0 right after prefill, so the blocks were not "
                         "held. Check that NixlConnector loaded (see the server log).")
            per_gpu = blocks * block_bytes if nb else u * pool_bytes
            exp = expected_bytes_per_gpu(cfg, a.tp, a.kv_dtype, n, block)
            row = {
                "model": a.name or os.path.basename(a.model_dir.rstrip("/")), "tp": a.tp,
                "kv_dtype": a.kv_dtype, "n_tokens": n,
                "prompt_tokens_reported": resp.get("usage", {}).get("prompt_tokens"),
                "block_size": block, "num_gpu_blocks": nb, "kv_usage_frac": f"{u:.6g}",
                "blocks_used": blocks, "kv_bytes_per_gpu": int(per_gpu),
                "kv_bytes_all_gpus": int(per_gpu * a.tp),
                "bytes_per_token_per_gpu": f"{per_gpu / n:.1f}",
                "expected_bytes_per_gpu": "" if exp is None else int(exp),
                "prefill_s": f"{dt:.3f}",
            }
            w.writerow(row)
            fh.flush()
            ratio = f"  measured/expected={per_gpu / exp:.3f}" if exp else ""
            print(f"N={n:>9}  usage={u:7.4f}  per-GPU={per_gpu / 2**20:10.1f} MiB  "
                  f"({per_gpu / n:,.0f} B/token){ratio}  prefill={dt:.2f}s", flush=True)

    meta = {"model": model_id, "tp": a.tp, "kv_dtype": a.kv_dtype, "max_model_len": mml,
            "block_size": block, "num_gpu_blocks": nb, "kv_capacity_tokens": kv_tokens,
            "available_kv_bytes_per_rank": avail, "stop_reason": stop_reason}
    with open(os.path.splitext(a.out)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {stop_reason}")


if __name__ == "__main__":
    main()
