"""Replay a parsed multi-agent session on a physical deployment under placement conditions.

Deployment (kvmig.deploy): every distinct recorded model has its own vLLM server on its own GPU,
per node. An agent's calls go to its model's server on the node the condition places it on, so
main and subagents all run on real servers, and moving an agent means moving it to its model's
server on node B.

Conditions (S = set of moved agents, default: all subagents):
  C0   all agents on A                                   baseline
  C0B  all agents on B                                   A/A control (node asymmetry)
  C1   S on B for the whole session, B pre-warmed        static split
  C1c  same as C1, no pre-warm                           static split, cold
  C2   S on A until their call k, then on B; B kept
       current by shadow prefill of every A-call of S    live migration, warm   <- the hypothesis
  C3   same placement as C2, no warming                  live migration, cold

"Warm" = B holds exactly what A holds for the agents in S:
  * pre-warm: the part of S's system prompt that is shared with already-running agents
    (A has it cached from the parent by the time S is spawned);
  * shadow: after each S-call served on A, B prefills (prompt + output) with max_tokens=1.
    Shadows run in the background during tool time. Before an agent's first call on B the
    harness waits for its pending shadows and records that wait as `barrier_wait` (the cost
    of the "always up to date" assumption, if it is not met for free).

Each run prepends a per-run nonce block so no run can hit cache entries of a previous run,
and calls /reset_prefix_cache when the server allows it (vLLM: VLLM_SERVER_DEV_MODE=1).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx

from .deploy import legacy as legacy_deployment
from .deploy import load as load_deployment
from .deploy import model_key, url_of
from .trace import parse_session
from .workload import Tok, Workload, apply_window, build_workload, load_estimator

CONDITIONS = ["C0", "C0B", "C1", "C1c", "C2", "C3"]


class Node:
    """One vLLM server: a (model, node) endpoint on its own GPU."""

    def __init__(self, name: str, url: str, block: int, label: str | None = None, gpu=None):
        self.name, self.url, self.block = name, url.rstrip("/"), block
        self.label, self.gpu = label or name, gpu
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(None), limits=httpx.Limits(max_connections=64))
        self.model = None
        self.seen: set[int] = set()

    async def init(self, model: str | None):
        if model:
            self.model = model
        else:
            r = await self.client.get(self.url + "/v1/models")
            self.model = r.json()["data"][0]["id"]

    # -- client-side model of the prefix cache (what *should* be cached) -------------
    def _chain(self, ids):
        h = 0
        for i in range(0, len(ids) - len(ids) % self.block, self.block):
            h = hash((h, tuple(ids[i:i + self.block])))
            yield h

    def expected_cached(self, ids) -> int:
        n = 0
        for h in self._chain(ids):
            if h not in self.seen:
                break
            n += 1
        return min(n * self.block, max(0, len(ids) - 1))

    def remember(self, ids):
        self.seen.update(self._chain(ids))

    async def reset(self) -> bool:
        self.seen.clear()
        try:
            r = await self.client.post(self.url + "/reset_prefix_cache")
            return r.status_code < 300
        except httpx.HTTPError:
            return False

    async def complete(self, ids: list[int], out_len: int, stream: bool = True) -> dict:
        body = {"model": self.model, "prompt": ids, "max_tokens": out_len, "min_tokens": out_len,
                "ignore_eos": True, "temperature": 0.0, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        raw = json.dumps(body).encode()
        exp = self.expected_cached(ids)
        t0 = time.perf_counter()
        ttft, down, usage = None, 0, None
        if stream:
            async with self.client.stream("POST", self.url + "/v1/completions", content=raw,
                                          headers={"Content-Type": "application/json"}) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    down += len(line) + 1
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    if ttft is None and d.get("choices"):
                        ttft = time.perf_counter() - t0
                        self.remember(ids)
                    if d.get("usage"):
                        usage = d["usage"]
        else:
            r = await self.client.post(self.url + "/v1/completions", content=raw,
                                       headers={"Content-Type": "application/json"})
            r.raise_for_status()
            down = len(r.content)
            usage = r.json().get("usage")
            self.remember(ids)
        e2e = time.perf_counter() - t0
        cached = None
        if usage and usage.get("prompt_tokens_details"):
            cached = usage["prompt_tokens_details"].get("cached_tokens")
        return {"node": self.name, "endpoint": self.label, "gpu": self.gpu, "prompt_len": len(ids), "out_len": out_len, "expected_cached": exp,
                "cached": cached, "ttft": ttft, "e2e": e2e, "bytes_up": len(raw), "bytes_down": down,
                "t_send": t0}


def select_moved(wl: Workload, spec: str) -> set[str]:
    subs = {a for a in wl.agents if a != "main"}
    if spec == "subagents":
        return subs
    if spec.startswith("type:"):
        return {a for a in subs if wl.agents[a].subagent_type == spec[5:]}
    if spec.startswith("model:"):   # partition by model: every agent (main included) served by that model
        return {a for a in wl.agents if (wl.agents[a].model or "") == spec[6:]}
    if spec.startswith("first:"):
        n = int(spec[6:])
        order = sorted(subs, key=lambda a: (wl.agents[a].spawn_call or ("", 0))[1])
        return set(order[:n])
    return set(spec.split(","))


class Cluster:
    """All endpoints of a deployment; routes an agent to its model's server on a node."""

    def __init__(self, cfg: dict, wl: Workload, block: int):
        self.cfg = cfg
        self.eps: dict[tuple[str, str], Node] = {}
        for mkey, m in cfg["models"].items():
            for node, ep in m.get("endpoints", {}).items():
                self.eps[(mkey, node)] = Node(node, url_of(cfg, mkey, node), block, f"{mkey}@{node}", ep.get("gpu"))
        self.mkey = {aid: model_key(cfg, W.model) for aid, W in wl.agents.items()}

    def has(self, aid: str, node: str) -> bool:
        return (self.mkey[aid], node) in self.eps

    def ep(self, aid: str, node: str) -> Node:
        try:
            return self.eps[(self.mkey[aid], node)]
        except KeyError:
            raise RuntimeError(f"no endpoint for model {self.mkey[aid]} on node {node}") from None

    def all(self) -> list[Node]:
        return list(self.eps.values())


def feasible(cond: str, cl: Cluster, wl: Workload, moved: set[str]) -> str | None:
    """None if every endpoint the condition needs exists, else the reason it cannot run."""
    need = []
    for aid in wl.agents:
        if cond == "C0" or (aid not in moved and cond != "C0B"):
            need.append((aid, "A"))
        elif cond == "C0B":
            need.append((aid, "B"))
        else:
            need.append((aid, "B"))
            if cond in ("C2", "C3"):
                need.append((aid, "A"))
    miss = sorted({f"{cl.mkey[a]}@{n}" for a, n in need if not cl.has(a, n)})
    return f"missing endpoints {miss}" if miss else None


def migrate_index(n_calls: int, spec: str) -> int:
    k = round(float(spec[5:]) * n_calls) if spec.startswith("frac:") else int(spec)
    return max(0, min(k, n_calls - 1))


async def run_once(wl: Workload, cond: str, cl: Cluster, moved: set[str], args, run_id: str,
                   tok: Tok) -> tuple[list[dict], dict]:
    nonce = tok.synthetic(args.block_size, f"nonce-{run_id}")
    rows: list[dict] = []
    call_done = {(a, c.idx): asyncio.Event() for a, W in wl.agents.items() for c in W.calls}
    agent_done = {a: asyncio.Event() for a in wl.agents}
    pending: dict[str, list[asyncio.Task]] = {a: [] for a in wl.agents}
    k_of = {a: migrate_index(len(wl.agents[a].calls), args.migrate_at) for a in moved}
    warm = cond in ("C1", "C2")
    t_base = [None]

    def placement(aid: str, j: int) -> str:
        if cond == "C0":
            return "A"
        if cond == "C0B":
            return "B"
        if aid not in moved:
            return "A"
        if cond in ("C1", "C1c"):
            return "B"
        return "B" if j >= k_of[aid] else "A"          # C2, C3

    def tool_seconds(c) -> float:
        base = {"recorded": c.tool_wait, "zero": 0.0}.get(args.tool_time)
        if base is None:
            base = float(args.tool_time)
        if args.max_tool_wait is not None:
            base = min(base, args.max_tool_wait)
        return base * args.time_scale

    async def shadow(aid, j, ids, kind):
        r = await cl.ep(aid, "B").complete(ids, 1, stream=False)
        r.update(run=run_id, cond=cond, agent=aid, call=j, kind=kind, barrier_wait=0.0,
                 t_rel=r["t_send"] - (t_base[0] or r["t_send"]))
        rows.append(r)

    # window start state (untimed): each agent's existing context lives where the agent lives;
    # in warm conditions moved agents' state is also replicated to B
    t_pre = time.perf_counter()
    for aid, W in wl.agents.items():
        if W.pre:
            ids = nonce + W.system + W.stream[W.pre[0]:W.pre[1]].tolist()
            home = placement(aid, 0)
            r = await cl.ep(aid, home).complete(ids, 1, stream=False)
            r.update(run=run_id, cond=cond, agent=aid, call=-2, kind="pre", barrier_wait=0.0, t_rel=0.0)
            rows.append(r)
            if warm and aid in moved and home == "A":
                await shadow(aid, -2, ids, "pre")
    t_pre = time.perf_counter() - t_pre

    # pre-warm: what A already holds for S when S starts (the shared system prefix)
    t_prewarm = 0.0
    if warm:
        t = time.perf_counter()
        for aid in sorted(moved):
            W = wl.agents[aid]
            if W.shared_len > 0:
                await shadow(aid, -1, nonce + W.system[:W.shared_len], "prewarm")
        t_prewarm = time.perf_counter() - t

    async def run_agent(aid: str):
        W = wl.agents[aid]
        if W.spawn_call and W.spawn_call in call_done:
            await call_done[W.spawn_call].wait()
        for j, c in enumerate(W.calls):
            if j > 0:
                prev = W.calls[j - 1]
                waits = [asyncio.sleep(tool_seconds(prev))]
                waits += [agent_done[ch].wait() for ch in prev.children if ch in agent_done]
                await asyncio.gather(*waits)
                if args.human_time == "recorded" and c.human_gap:
                    await asyncio.sleep(c.human_gap * args.time_scale)
            node = placement(aid, j)
            barrier = 0.0
            if node == "B" and pending[aid]:
                t = time.perf_counter()
                await asyncio.gather(*pending[aid])
                pending[aid].clear()
                barrier = time.perf_counter() - t
            r = await cl.ep(aid, node).complete(nonce + W.prompt(c), c.out_len)
            r.update(run=run_id, cond=cond, agent=aid, call=c.idx, pos=j, kind="call", barrier_wait=barrier,
                     moved=aid in moved, migrated_here=(cond in ("C2", "C3") and aid in moved and j == k_of[aid]),
                     t_rel=r["t_send"] - t_base[0], rec_latency=c.rec_latency, out_source=c.out_source)
            rows.append(r)
            call_done[(aid, c.idx)].set()
            if cond == "C2" and aid in moved and node == "A" and j + 1 < len(W.calls):
                pending[aid].append(asyncio.create_task(shadow(aid, c.idx, nonce + W.shadow(c), "shadow")))
        agent_done[aid].set()

    t_base[0] = time.perf_counter()
    await asyncio.gather(*(run_agent(a) for a in wl.agents))
    for ts in pending.values():
        if ts:
            await asyncio.gather(*ts)
    makespan = time.perf_counter() - t_base[0]
    return rows, {"run": run_id, "cond": cond, "makespan": makespan, "prewarm_s": t_prewarm, "pre_s": t_pre,
                  "k": k_of, "moved": sorted(moved)}


async def amain(args):
    sess = parse_session(args.trace)
    vocab = args.vocab_size
    if args.deployment:
        vs = [m.get("vocab_size") for m in json.loads(Path(args.deployment).read_text())["models"].values()]
        vocab = min([v for v in vs if v] or [vocab])
    tok = Tok(args.tokenizer, vocab, sess)
    wl = build_workload(sess, tok, args.scale, keep_thinking=args.keep_thinking,
                        estimator=load_estimator(args.output_estimator), estimate_for=args.estimate_output,
                        mode=args.tokens, chars_per_token=args.chars_per_token)
    wl = apply_window(wl, args.window)
    if args.max_model_len and wl.max_prompt() + args.block_size > args.max_model_len:
        raise SystemExit(f"max prompt {wl.max_prompt()} exceeds --max-model-len {args.max_model_len}; "
                         f"lower --scale")
    moved = select_moved(wl, args.move)
    if not moved:
        raise SystemExit("no agents selected by --move")
    if args.deployment:
        cfg = load_deployment(args.deployment)
    elif args.node_a and args.node_b:
        cfg = legacy_deployment(args.node_a, args.node_b)
    else:
        raise SystemExit("give --deployment deploy.json (one server per model per node) or --node-a/--node-b")
    cl = Cluster(cfg, wl, args.block_size)
    for n in cl.all():
        await n.init(args.model)
    print("deployment:")
    for (mkey, node), n in sorted(cl.eps.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        agents = [a for a in wl.agents if cl.mkey[a] == mkey]
        print(f"  {node} gpu{n.gpu}  {mkey:<26} {n.url:<30} served={n.model}  agents={len(agents)} "
              f"(moved {sum(1 for a in agents if a in moved)})")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "workload": wl.to_summary(),
                                                 "moved": sorted(moved)}, indent=1))
    conds = []
    for c in args.conditions.split(","):
        why = feasible(c, cl, wl, moved)
        if why:
            print(f"skipping {c}: {why}")
        else:
            conds.append(c)
    rng = random.Random(args.seed)
    freq, fruns = open(out / "requests.jsonl", "a"), open(out / "runs.jsonl", "a")
    reset_ok = None

    async def one(cond, rep):
        nonlocal reset_ok
        ok = all([await n.reset() for n in cl.all()])
        if reset_ok is None:
            reset_ok = ok
            if not ok:
                print("note: /reset_prefix_cache unavailable; isolation relies on per-run nonce "
                      "(set VLLM_SERVER_DEV_MODE=1 on the servers to enable it)")
        run_id = f"{cond}-r{rep}-{rng.getrandbits(32):08x}"
        rows, meta = await run_once(wl, cond, cl, moved, args, run_id, tok)
        meta["rep"] = rep
        for r in rows:
            r["rep"] = rep
        if rep >= 0:
            for r in rows:
                freq.write(json.dumps(r) + "\n")
            fruns.write(json.dumps(meta) + "\n")
            freq.flush(); fruns.flush()
        bad = [r for r in rows if r["kind"] == "call" and r["cached"] is not None
               and r["cached"] < r["expected_cached"] - args.block_size]
        print(f"rep {rep:>3} {cond:<4} makespan {meta['makespan']:.3f}s  requests {len(rows)}"
              + (f"  WARNING: {len(bad)} calls got fewer cached tokens than expected (eviction?)" if bad else ""))
        await asyncio.sleep(args.pause)

    for w in range(args.warmup):
        await one("C0", -1 - w)
    for rep in range(args.reps):
        order = conds[:]
        rng.shuffle(order)
        for cond in order:
            await one(cond, rep)
    freq.close(); fruns.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig replay")
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="claude", help="claude (calibrated approx., default) | claude:<chars/token> | bytes | <HF tokenizer dir>")
    ap.add_argument("--vocab-size", type=int, default=32000, help="served model vocab size (synthetic ids stay below it)")
    ap.add_argument("--tokens", default="usage", choices=["usage", "text"],
                    help="usage: context sizes from recorded API usage (default, includes hidden injections); "
                         "text: tokenise transcript text with --tokenizer")
    ap.add_argument("--chars-per-token", type=float, default=3.5,
                    help="for visible-text estimates in usage mode (output fallback, system-prefix split)")
    ap.add_argument("--scale", type=float, default=1.0, help="token-count scale factor (0,1]")
    ap.add_argument("--deployment", help="deploy.json: one vLLM server per (model, node), each on its own GPU")
    ap.add_argument("--node-a", help="single-server-per-node shortcut (all models share it; tests only)")
    ap.add_argument("--node-b")
    ap.add_argument("--model", help="served model name (default: first from /v1/models)")
    ap.add_argument("--conditions", default="C0,C0B,C1,C2,C3")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--window", help="all | spawns[:PAD] | spawn:N[:PAD] | main:S:E  (see workload.apply_window)")
    ap.add_argument("--max-tool-wait", type=float, help="cap any single recorded tool wait (seconds, before --time-scale)")
    ap.add_argument("--move", default="subagents", help="subagents | model:<M> | type:<T> | first:<n> | id1,id2")
    ap.add_argument("--migrate-at", default="1", help="call index k within each moved agent, or frac:<x>")
    ap.add_argument("--tool-time", default="recorded", help="recorded | zero | <seconds>")
    ap.add_argument("--human-time", default="skip", choices=["skip", "recorded"])
    ap.add_argument("--time-scale", type=float, default=1.0, help="multiplies tool/human waits")
    ap.add_argument("--keep-thinking", action="store_true")
    ap.add_argument("--output-estimator", help="module:function (default kvmig.estimators:estimate_subagent_output_tokens)")
    ap.add_argument("--estimate-output", default="subagents", choices=["subagents", "all", "none"])
    ap.add_argument("--block-size", type=int, default=16, help="must match vLLM --block-size")
    ap.add_argument("--max-model-len", type=int)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    asyncio.run(amain(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
