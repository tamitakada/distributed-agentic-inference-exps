"""Cross-agent state dependency analysis over sandbox events (from `kvmig sandbox`).

Question answered: besides the KV cache, what state would have to move between nodes?

Two architectures are reported:
  centralised sandbox (the claim): every agent's tools run in one sandbox; sandbox state never
      crosses nodes. Cross-node traffic = inference requests/responses only (measured in replay).
  per-node sandbox (the counterargument): agents placed on node B get their own sandbox copy.
      State must then be synced, either
        on-demand: only when an agent reads something an agent on the other node changed, or
        eager:     every write is replicated to the other node.

Dependency rules (events in recorded order, per reader agent r and path p):
  content  : r reads/execs p, and another agent wrote p since r last saw it
             -> bytes_delta = sum of changed-region sizes of those writes, bytes_full = size of p
  listing  : r lists directory d, and another agent created/deleted entries of d since r last saw it
  metadata : r stats/probes p, and another agent created/deleted/changed p since r last saw it
  process  : r reads output of a background process another agent started
Base-checkout reads (never written in-session) are not dependencies: every sandbox starts from
the same commit.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

from .trace import parse_session
from .workload import Tok, build_workload, kv_bytes_per_token

CACHE_MARKERS = ("__pycache__", ".pyc", ".pytest_cache", "/node_modules/.cache", ".mypy_cache", ".ruff_cache")


def path_class(p: str, cwd: str, home: str = "/kvmig_home") -> str:
    if any(m in p for m in CACHE_MARKERS):
        return "build-cache"
    if "/.git/" in p or p.endswith("/.git"):
        return "git"
    if p.startswith("/tmp"):
        return "tmp"
    if p.startswith(cwd):
        return "workspace"
    if p.startswith(home) or p.startswith("/kvmig_home"):
        return "home"
    return "other"


def analyze(events: list[dict], cwd: str, moved: set[str], home: str = "/kvmig_home"):
    writes: dict[str, list[dict]] = collections.defaultdict(list)       # path -> write records
    children_ops: dict[str, list[dict]] = collections.defaultdict(list)  # dir -> create/delete of entries
    last_seen: dict[tuple[str, str], int] = {}
    bg_owner: dict[str, str] = {}
    edges, ww = [], []
    node = lambda a: "B" if a in moved else "A"

    def others_since(recs, reader, since):
        return [w for w in recs if w["seq"] > since and w["agent"] != reader]

    for e in events:
        if e.get("type") != "tool" or not e.get("executed"):
            continue
        a, seq = e["agent"], e["seq"]
        reads = {}
        for acc in e.get("accesses", []):
            kind = {"read": "content", "exec": "content", "dirlist": "listing",
                    "meta": "metadata", "probe": "metadata"}.get(acc["cat"])
            if kind:   # strongest kind per path in this event
                order = ["metadata", "listing", "content"]
                if acc["path"] not in reads or order.index(kind) > order.index(reads[acc["path"]][0]):
                    reads[acc["path"]] = (kind, acc.get("size", 0))
        written_now = {w["path"] for w in e.get("writes", [])}
        for p, (kind, size) in reads.items():
            if p in written_now and kind != "content":
                continue
            since = last_seen.get((a, p), -1)
            if kind == "listing":
                recs = others_since(children_ops.get(p, []), a, since)
            else:
                recs = others_since(writes.get(p, []), a, since)
                if kind == "metadata":
                    recs = [w for w in recs if w["op"] in ("create", "delete", "mkdir", "rmdir")
                            or not w.get("touched_only")]
            if recs:
                for w in {w["agent"] for w in recs}:
                    sub = [x for x in recs if x["agent"] == w]
                    edges.append({
                        "seq": seq, "ts": e.get("ts"), "reader": a, "writer": w, "path": p, "kind": kind,
                        "class": path_class(p, cwd, home), "cross_node": node(a) != node(w),
                        "writes": len(sub),
                        "bytes_delta": sum(x["delta"] for x in sub) if kind == "content" else
                        (sum(len(os.path.basename(x["path"])) + 1 for x in sub) if kind == "listing" else 64),
                        "bytes_full": size if kind == "content" else 0,
                        "tool": e["tool"]})
            last_seen[(a, p)] = seq
        for w in e.get("writes", []):
            rec = {"seq": seq, "agent": a, "op": w["op"], "delta": w["delta"], "size": w["size"],
                   "touched_only": w.get("touched_only", False), "path": w["path"]}
            prev = writes[w["path"]]
            if prev and prev[-1]["agent"] != a and last_seen.get((a, w["path"]), -1) < prev[-1]["seq"]:
                ww.append({"seq": seq, "path": w["path"], "first": prev[-1]["agent"], "second": a,
                           "cross_node": node(a) != node(prev[-1]["agent"]), "class": path_class(w["path"], cwd, home)})
            prev.append(rec)
            last_seen[(a, w["path"])] = seq
            if w["op"] in ("create", "delete", "mkdir", "rmdir"):
                children_ops[os.path.dirname(w["path"])].append(rec)
        if e.get("bg_launch"):
            bg_owner[e["tool_use_id"]] = a
        src = e.get("process_read_of")
        if src and bg_owner.get(src) and bg_owner[src] != a:
            w = bg_owner[src]
            edges.append({"seq": seq, "ts": e.get("ts"), "reader": a, "writer": w, "path": f"process:{src}",
                          "kind": "process", "class": "process", "cross_node": node(a) != node(w), "writes": 1,
                          "bytes_delta": e.get("output_bytes", 0), "bytes_full": e.get("output_bytes", 0),
                          "tool": e["tool"]})
    return edges, ww, writes


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig deps")
    ap.add_argument("--events", required=True)
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--move", default="subagents", help="same spec as replay: which agents go to node B")
    ap.add_argument("--tokenizer", default="claude", help="claude (calibrated approx., default) | claude:<chars/token> | bytes | <HF tokenizer dir>")
    ap.add_argument("--vocab-size", type=int, default=32000, help="served model vocab size (synthetic ids stay below it)")
    ap.add_argument("--tokens", default="usage", choices=["usage", "text"],
                    help="usage: context sizes from recorded API usage (default, includes hidden injections); "
                         "text: tokenise transcript text with --tokenizer")
    ap.add_argument("--chars-per-token", type=float, default=3.5,
                    help="for visible-text estimates in usage mode (output fallback, system-prefix split)")
    ap.add_argument("--model-config", help="replay model config, for scaled KV bytes")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--kv-ref-config", nargs="*", default=[],
                    help="config.json(s) of realistic production-size models for an unscaled KV comparison")
    ap.add_argument("--include-build-cache", action="store_true",
                    help="count __pycache__ etc. as dependencies (default: reported separately)")
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args(argv)

    from .replay import select_moved
    sess = parse_session(a.trace)
    events = [json.loads(l) for l in open(a.events)]
    meta = next(e for e in events if e.get("type") == "meta")
    tools = [e for e in events if e.get("type") == "tool"]
    tok = Tok(a.tokenizer, a.vocab_size, sess)
    wl_full = build_workload(sess, tok, 1.0, mode=a.tokens, chars_per_token=a.chars_per_token)
    if meta.get("network") is False:
        print("note: tools ran without network access (default); network-dependent outputs diverge by design")
    moved = select_moved(wl_full, a.move)
    edges, ww, writes = analyze(tools, meta["cwd"], moved, meta.get("home", "/kvmig_home"))

    ts = [e["ts"] for e in tools if e.get("ts")] + [e["ts_result"] for e in tools if e.get("ts_result")]
    span_min = max(1e-9, (max(ts) - min(ts)) / 60) if ts else float("nan")

    def summarize(es):
        by = collections.defaultdict(lambda: {"n": 0, "bytes_delta": 0, "bytes_full": 0})
        for x in es:
            k = (x["kind"], x["class"])
            by[k]["n"] += 1
            by[k]["bytes_delta"] += x["bytes_delta"]
            by[k]["bytes_full"] += x["bytes_full"]
        return {f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())}

    dep = [x for x in edges if a.include_build_cache or x["class"] != "build-cache"]
    cross = [x for x in dep if x["cross_node"]]
    all_writes = [w for recs in writes.values() for w in recs]
    eager_cross = [w for w in all_writes]  # every write must reach the other node under eager replication

    # harness-level inter-agent messages (exist in every architecture; they are context tokens)
    spawn_bytes = sum(e["input_bytes"] for e in tools if e["category"] == "harness" and e.get("child"))
    result_bytes = sum(e["recorded_output_bytes"] for e in tools if e["category"] == "harness" and e.get("child"))
    todo_bytes = sum(e["input_bytes"] for e in tools if e["tool"] in ("TodoWrite",))

    exec_ = [e for e in tools if e.get("executed")]
    fidelity = collections.Counter(e.get("match") for e in exec_)
    untraced = sum(1 for e in exec_ if not e.get("traced"))
    cats = collections.Counter(e["category"] for e in tools)

    # KV comparison: state you would move for the moved agents (final context, no compaction)
    def kv_for(cfg, scale):
        wl = build_workload(sess, tok, scale, mode=a.tokens, chars_per_token=a.chars_per_token)
        kvb = kv_bytes_per_token(cfg)
        toks = {aid: wl.agents[aid].calls[-1].shadow_len for aid in moved if wl.agents[aid].calls}
        return {"config": cfg, "scale": scale, "kv_bytes_per_token": kvb, "tokens": sum(toks.values()),
                "kv_bytes": sum(toks.values()) * kvb}
    kv = []
    if a.model_config:
        kv.append(kv_for(a.model_config, a.scale))
    for cfg in a.kv_ref_config:
        kv.append(kv_for(cfg, 1.0))

    summary = {
        "session": meta.get("session"), "moved": sorted(moved), "span_minutes": span_min,
        "tool_calls": len(tools), "by_category": dict(cats), "executed": len(exec_),
        "untraced_executed": untraced, "output_fidelity": dict(fidelity),
        "cross_agent_dependencies": {"n": len(dep), "bytes_delta": sum(x["bytes_delta"] for x in dep),
                                     "bytes_full": sum(x["bytes_full"] for x in dep),
                                     "per_minute": len(dep) / span_min, "by_kind_class": summarize(dep)},
        "cross_node_dependencies": {"n": len(cross), "bytes_delta": sum(x["bytes_delta"] for x in cross),
                                    "bytes_full": sum(x["bytes_full"] for x in cross),
                                    "per_minute": len(cross) / span_min, "by_kind_class": summarize(cross)},
        "build_cache_dependencies_excluded": 0 if a.include_build_cache else
        sum(1 for x in edges if x["class"] == "build-cache"),
        "write_write_cross_agent": {"n": len(ww), "cross_node": sum(1 for x in ww if x["cross_node"])},
        "eager_replication": {"writes": len(eager_cross), "bytes_delta": sum(w["delta"] for w in eager_cross)},
        "harness_messages": {"spawn_prompt_bytes": spawn_bytes, "subagent_result_bytes": result_bytes,
                             "todo_bytes": todo_bytes},
        "kv": kv,
    }
    with open(a.out + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(a.out + "_edges.csv", "w", newline="") as f:
        if edges:
            w = csv.DictWriter(f, fieldnames=list(edges[0].keys()))
            w.writeheader()
            w.writerows(edges)

    mv = summary["moved"]
    print(f"session {summary['session']}  moved {len(mv)} agents {mv[:4]}{' ...' if len(mv) > 4 else ''}  "
          f"span {span_min:.1f} min")
    print(f"tool calls {len(tools)} {dict(cats)}; executed {len(exec_)} (untraced {untraced}); "
          f"output fidelity {dict(fidelity)}")
    for name in ("cross_agent_dependencies", "cross_node_dependencies"):
        d = summary[name]
        print(f"{name:<26} n={d['n']:<5} delta={d['bytes_delta']:>10,} B  full={d['bytes_full']:>10,} B  "
              f"{d['per_minute']:.2f}/min")
        for k, v in d["by_kind_class"].items():
            print(f"    {k:<28} n={v['n']:<5} delta={v['bytes_delta']:>10,}  full={v['bytes_full']:>10,}")
    print(f"build-cache deps excluded: {summary['build_cache_dependencies_excluded']}; "
          f"write-write conflicts {summary['write_write_cross_agent']}")
    print(f"eager replication of all writes: {summary['eager_replication']}")
    print(f"harness messages: {summary['harness_messages']}")
    for k in kv:
        print(f"KV of moved agents ({k['config']}, scale {k['scale']}): {k['tokens']:,} tokens x "
              f"{k['kv_bytes_per_token']:,} B = {k['kv_bytes'] / 1e6:,.1f} MB")


if __name__ == "__main__":
    main()
