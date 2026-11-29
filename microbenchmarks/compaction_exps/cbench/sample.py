"""Sample Claude Code sessions from SWE-chat into context-size buckets.

Context size = tokens of the full rendered agent context (system prompt + synthesized
tools + whole replayed session) under the served model's chat template, i.e. the same
quantity the runner reports as `tokens_before`.

Bucket edges like "25K,50K,100K,200K,400K,800K,1M" define half-open intervals
[25K,50K), [50K,100K), ..., with the last one closed: [800K,1M]. K = 1,000, M = 1,000,000.

To avoid downloading every transcript, candidates for a bucket are those whose transcript
file size makes membership plausible (a generous bytes-per-token range), visited in a
seeded random order; each candidate is downloaded, replayed and counted exactly, and kept
if its exact count falls in the bucket. Counts are cached, so a session measured while
filling one bucket is reused for others. Selection within a bucket is uniform over the
plausible candidates, independent of file size.

Usage:
  python -m cbench.sample --buckets 25K,50K,100K,200K,400K,800K,1M --per-bucket 5 \
      --model qwen3.8-27b --out runs/manifest.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

DATASET = "SALT-NLP/SWE-chat"
DEFAULT_REVISION = "df393df57195593d4227aefc31f691f01d4b81a5"  # v2 release (2026-10-02)
MIN_BYTES_PER_TOKEN = 2.0   # generous plausibility bounds for raw Claude Code JSONL
MAX_BYTES_PER_TOKEN = 20.0


def parse_size(s: str) -> int:
    m = re.fullmatch(r"\s*([\d.]+)\s*([kKmM]?)\s*", s)
    if not m:
        raise ValueError(f"Bad size {s!r}")
    mult = {"": 1, "k": 1_000, "m": 1_000_000}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


def parse_buckets(spec: str) -> list[tuple[int, int, str]]:
    edges = [parse_size(x) for x in spec.split(",") if x.strip()]
    if len(edges) < 2 or edges != sorted(edges):
        raise ValueError("Need at least two increasing bucket edges")
    out = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        last = i == len(edges) - 2
        label = f"[{lo},{hi}{']' if last else ')'}"
        out.append((lo, hi, label))
    return out


def in_bucket(n: int, lo: int, hi: int, last: bool) -> bool:
    return lo <= n <= hi if last else lo <= n < hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buckets", required=True, help="Comma-separated edges, e.g. 25K,50K,100K,1M")
    ap.add_argument("--per-bucket", type=int, required=True)
    ap.add_argument("--out", required=True, help="Manifest JSON path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--data-dir", default="data", help="Download/cache directory")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="Served model name (for /tokenize)")
    ap.add_argument("--hf-tokenizer", default="Qwen/Qwen3.8-27B",
                    help="HF repo for local token counting fallback")
    ap.add_argument("--count-mode", choices=["auto", "server", "local"], default="auto")
    ap.add_argument("--max-downloads", type=int, default=2000)
    ap.add_argument("--offline", action="store_true",
                    help="Use only files already in --data-dir (no Hub access)")
    args = ap.parse_args(argv)

    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    from .render import events_to_chat
    from .replay import convert_session
    from .tokcount import TokenCounter
    from .vllm_client import VLLMClient

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    def dl(fn: str) -> str:
        if args.offline:
            return str(data_dir / fn)
        return hf_hub_download(DATASET, fn, repo_type="dataset", revision=args.revision,
                               local_dir=str(data_dir))

    print("Loading session tables...", file=sys.stderr)
    sessions = pd.read_parquet(dl("sessions.parquet"), columns=["session_id", "agent", "kind"])
    logs = pd.read_parquet(dl("session_logs.parquet"), columns=["session_id", "transcript_path"])
    df = sessions.merge(logs, on="session_id")
    df = df[(df.agent == "Claude Code") & (df.kind.fillna("") == "")]
    df = df[df.transcript_path.fillna("").str.len() > 0]

    print("Listing transcript sizes...", file=sys.stderr)
    sizes = {}
    if args.offline:
        for tp in df.transcript_path:
            fp = data_dir / tp
            if fp.exists():
                sizes[tp] = fp.stat().st_size
    else:
        for f in HfApi().list_repo_tree(DATASET, path_in_repo="transcripts", repo_type="dataset",
                                        revision=args.revision):
            if getattr(f, "size", None) is not None:
                sizes[f.path] = f.size
    df = df.assign(bytes=df.transcript_path.map(sizes)).dropna(subset=["bytes"])
    print(f"{len(df)} Claude Code sessions with transcripts", file=sys.stderr)

    client = VLLMClient(args.base_url, args.model)
    counter = TokenCounter(client, args.hf_tokenizer, args.count_mode)
    template_kwargs = {"enable_thinking": True, "preserve_thinking": True}

    cache_path = data_dir / "token_counts.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["session_id"]] = rec

    def measure(row) -> dict:
        if row.session_id in cache:
            return cache[row.session_id]
        local = dl(row.transcript_path)
        rs = convert_session(local, session_id=row.session_id)
        msgs = events_to_chat(rs.events)
        n, method = counter.count(msgs, rs.tools, False, template_kwargs)
        rec = {"session_id": row.session_id, "bytes": int(row.bytes), "tokens": n,
               "count_method": method, "transcript_local": local, "stats": rs.stats}
        cache[row.session_id] = rec
        with open(cache_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    buckets = parse_buckets(args.buckets)
    selected: dict[str, list[dict]] = {b[2]: [] for b in buckets}
    used: set[str] = set()
    downloads = 0
    for bi, (lo, hi, label) in enumerate(buckets):
        last = bi == len(buckets) - 1
        plaus = df[(df.bytes / MAX_BYTES_PER_TOKEN <= hi) & (df.bytes / MIN_BYTES_PER_TOKEN >= lo)]
        order = list(plaus.itertuples(index=False))
        random.Random(f"{args.seed}:{label}").shuffle(order)
        for row in order:
            if len(selected[label]) >= args.per_bucket:
                break
            if row.session_id in used:
                continue
            if row.session_id not in cache:
                if downloads >= args.max_downloads:
                    print("Reached --max-downloads", file=sys.stderr)
                    break
                downloads += 1
            try:
                rec = measure(row)
            except Exception as e:  # malformed transcript etc.
                print(f"  skip {row.session_id}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            if in_bucket(rec["tokens"], lo, hi, last):
                selected[label].append({**rec, "bucket": label, "bucket_lo": lo, "bucket_hi": hi})
                used.add(row.session_id)
        n = len(selected[label])
        flag = "" if n >= args.per_bucket else "  (WARNING: fewer than requested)"
        print(f"{label}: {n}/{args.per_bucket}{flag}", file=sys.stderr)

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": DATASET,
        "revision": args.revision, "buckets": args.buckets, "per_bucket": args.per_bucket,
        "seed": args.seed, "count_template_kwargs": template_kwargs,
        "sessions": [s for label in selected for s in selected[label]],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest['sessions'])} sessions to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
