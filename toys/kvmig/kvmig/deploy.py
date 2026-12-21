"""Physical deployment: one vLLM server per (source model, node), each pinned to its own GPU.

Every distinct model in the session (e.g. claude-opus-4-6 for main, claude-sonnet-4-6 and
claude-haiku-4-5 for subagents) is served by its own vLLM instance on its own GPU. All agents that
used a model in the recording send their requests to that model's server on the node they are
placed on. Two models never share a GPU; the config is rejected if they would.

deploy.json
-----------
{
  "nodes": {"A": {"host": "nodeA"}, "B": {"host": "nodeB"}},
  "models": {
    "opus":   {"match": ["claude-opus-4-6"],   "replay_model": "models/opus-proxy",
               "max_model_len": 200000, "gpu_util": 0.9, "vocab_size": 151936,
               "endpoints": {"A": {"gpu": 0, "port": 8000}}},
    "sonnet": {"match": ["claude-sonnet-4-6"], "replay_model": "models/sonnet-proxy", ...,
               "endpoints": {"A": {"gpu": 1, "port": 8001}, "B": {"gpu": 0, "port": 8001}}}
  }
}
`match` lists the recorded model names (or globs like "claude-sonnet-*") served by that entry;
`replay_model` is what vLLM actually loads for it (set via `plan --map` / `--map-file`, or edit).
A model needs an endpoint on B only if its agents are moved there (or for the C0B control).

Commands
  kvmig deploy plan   --trace ... [--window W] --move model:X --out deploy.json   draft a config
  kvmig deploy launch --config deploy.json --node A    start this node's servers (one per GPU)
  kvmig deploy check  --config deploy.json             reachability + one-model-per-GPU check
  kvmig deploy stop   --config deploy.json --node A
`launch` runs on the node itself (e.g. via `srun -w <node>` or ssh). It sets CUDA_VISIBLE_DEVICES
per server and records each GPU's UUID (nvidia-smi) in deploy_state/<node>.json; `check` uses those
UUIDs to verify that no two models landed on the same physical GPU.
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SERVE = HERE / "cluster" / "serve_vllm.sh"


# ----------------------------------------------------------------------------- config
def load(path: str) -> dict:
    cfg = json.loads(Path(path).read_text())
    validate(cfg)
    return cfg


def url_of(cfg: dict, mkey: str, node: str) -> str | None:
    ep = cfg["models"][mkey].get("endpoints", {}).get(node)
    if not ep:
        return None
    if ep.get("url"):
        return ep["url"].rstrip("/")
    return f"http://{cfg['nodes'][node]['host']}:{ep['port']}"


def validate(cfg: dict):
    errs = []
    used_gpu: dict[tuple[str, str], str] = {}
    used_url: dict[str, str] = {}
    for mkey, m in cfg["models"].items():
        for node, ep in m.get("endpoints", {}).items():
            if node not in cfg["nodes"]:
                errs.append(f"{mkey}: unknown node {node}")
                continue
            if "gpu" not in ep:
                errs.append(f"{mkey}@{node}: no gpu index")
            else:
                k = (node, str(ep["gpu"]))
                if k in used_gpu:
                    errs.append(f"GPU {ep['gpu']} on node {node} assigned to both {used_gpu[k]} and {mkey}: "
                                f"each model must run on its own GPU")
                used_gpu[k] = mkey
            u = url_of(cfg, mkey, node)
            if u in used_url:
                errs.append(f"{mkey}@{node} and {used_url[u]} share endpoint {u}")
            used_url[u] = f"{mkey}@{node}"
    if errs:
        raise SystemExit("invalid deployment:\n  " + "\n  ".join(errs))


def model_key(cfg: dict, recorded_model: str | None) -> str:
    """Exact name first, then glob patterns (e.g. "claude-sonnet-*"), most specific (longest) first."""
    rm = recorded_model or ""
    for mkey, m in cfg["models"].items():
        if rm in m.get("match", []):
            return mkey
    pats = sorted(((pat, mkey) for mkey, m in cfg["models"].items() for pat in m.get("match", [])),
                  key=lambda x: -len(x[0].replace("*", "")))
    for pat, mkey in pats:
        if fnmatch.fnmatchcase(rm, pat):
            return mkey
    raise SystemExit(f"deployment has no entry matching recorded model {recorded_model!r} (add it, or a '*' entry)")


def legacy(node_a: str, node_b: str) -> dict:
    """--node-a/--node-b without a config: one shared model entry (all agents on one server per node)."""
    return {"nodes": {"A": {"host": "A"}, "B": {"host": "B"}},
            "models": {"all": {"match": ["*"], "endpoints": {"A": {"url": node_a, "gpu": "?"},
                                                              "B": {"url": node_b, "gpu": "?"}}}}}


# ----------------------------------------------------------------------------- mapping
def parse_mapping(items: list[str], map_file: str | None) -> list[tuple[str, str, str | None]]:
    """Source-model pattern -> replay model (HF id or local dir) [-> config.json for sizing].

    --map 'claude-sonnet-5-5=Qwen/Qwen3-4B'   --map 'claude-opus-4-8*=/models/qwen3-14b@/models/qwen3-14b/config.json'
    --map-file mapping.json:  {"claude-sonnet-5-5": "Qwen/Qwen3-4B",
                               "claude-opus-4-8*": {"model": "Qwen/Qwen3-14B", "config": "cfg/qwen3-14b.json",
                                                    "max_model_len": 131072, "gpu_util": 0.92,
                                                    "extra_args": "--quantization awq", "weight_bits": 4}}
    Patterns are globs; the most specific one wins. Returns [(pattern, model, config, extra)]."""
    out = []
    if map_file:
        for pat, v in json.loads(Path(map_file).read_text()).items():
            if isinstance(v, str):
                out.append((pat, v, None, {}))
            else:
                extra = {k: v[k] for k in ("max_model_len", "gpu_util", "vocab_size", "served_name",
                                           "extra_args", "weight_bits", "dtype") if k in v}
                out.append((pat, v["model"], v.get("config"), extra))
    for it in items or []:
        pat, rhs = it.split("=", 1)
        model, _, cfgp = rhs.partition("@")
        out.append((pat.strip(), model.strip(), cfgp.strip() or None, {}))
    return out


def resolve_mapping(mapping, recorded_model: str):
    best = None
    for pat, model, cfgp, extra in mapping:
        if pat == recorded_model or fnmatch.fnmatchcase(recorded_model, pat):
            spec = len(pat.replace("*", "")) + (1000 if pat == recorded_model else 0)
            if best is None or spec > best[0]:
                best = (spec, model, cfgp, extra)
    return best[1:] if best else (None, None, {})


def hf_cache_config(repo_id: str) -> str | None:
    """config.json of a Hugging Face repo id already in the local cache ($HF_HOME/hub)."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snaps = sorted((home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots").glob("*/config.json"))
    return str(snaps[-1]) if snaps else None


def replay_config(model: str | None, cfgp: str | None, fallback: str | None) -> str | None:
    """config.json used for sizing: explicit, else <model dir>/config.json if local, else the
    Hugging Face cache copy of a repo id, else fallback."""
    if cfgp:
        return cfgp
    if model and (Path(model) / "config.json").exists():
        return str(Path(model) / "config.json")
    if model and "/" in model and not Path(model).exists():
        return hf_cache_config(model) or fallback
    return fallback


def resolve_model(model: str, base: Path | None = None) -> str:
    """Absolute path for a local model dir (relative to cwd, else to the config file's folder);
    anything else (a repo id) is returned unchanged."""
    for root in [Path.cwd()] + ([base] if base else []):
        p = (root / model) if not Path(model).is_absolute() else Path(model)
        if p.exists():
            return str(p.resolve())
    return model


# ----------------------------------------------------------------------------- plan
def cmd_plan(a):
    from .profile import peak_resident
    from .replay import select_moved
    from .trace import parse_session
    from .workload import Tok, apply_window, build_workload
    sess = parse_session(a.trace)
    wl = apply_window(build_workload(sess, Tok("claude", 32000, sess), a.scale), a.window)
    moved = select_moved(wl, a.move)
    by_model = collections.defaultdict(list)
    for aid, W in wl.agents.items():
        by_model[W.model or "unknown"].append(aid)
    moved_models = {wl.agents[x].model for x in moved}
    mapping = parse_mapping(a.map, a.map_file)
    models, gA, gB = {}, 0, 0
    # one server (and GPU) per distinct *recorded* model, even if two map to the same replay weights
    for i, (rm, aids) in enumerate(sorted(by_model.items(), key=lambda kv: -len(kv[1]))):
        key = rm.replace("claude-", "").replace("/", "_")
        sub = Workloadlike(wl, aids)
        peak, _ = peak_resident(sub, sess)
        mp = max(c.shadow_len for x in aids for c in wl.agents[x].calls)
        eps = {"A": {"gpu": gA, "port": a.base_port + i}}
        gA += 1
        if rm in moved_models or a.b_all:
            eps["B"] = {"gpu": gB, "port": a.base_port + i}
            gB += 1
        rmodel, cfgp, extra = resolve_mapping(mapping, rm)
        if rmodel is None and mapping:
            print(f"warning: no --map entry matches {rm}")
        rmodel = rmodel or a.replay_model or f"<replay model for {rm}>"
        if not rmodel.startswith("<"):
            rmodel = resolve_model(rmodel)
        cfg_used = replay_config(rmodel, cfgp, a.model_config)
        vocab = a.vocab_size
        if cfg_used and Path(cfg_used).exists():
            c = json.loads(Path(cfg_used).read_text())
            vocab = c.get("text_config", c).get("vocab_size", vocab)
        models[key] = {"match": [rm], "replay_model": rmodel, "replay_config": cfg_used,
                       "served_name": extra.get("served_name", key),
                       "max_model_len": extra.get("max_model_len", a.max_model_len or int(mp * 1.05 + 1024)),
                       "gpu_util": extra.get("gpu_util", 0.90), "vocab_size": extra.get("vocab_size", vocab),
                       "extra_args": extra.get("extra_args", ""), "weight_bits": extra.get("weight_bits", 16),
                       "dtype": extra.get("dtype", "float16"),
                       "_agents": len(aids), "_peak_resident_tokens": peak, "_max_prompt_tokens": mp,
                       "_moved_agents": sum(1 for x in aids if x in moved), "endpoints": eps}
    cfg = {"nodes": {"A": {"host": a.host_a}, "B": {"host": a.host_b}}, "models": models}
    validate(cfg)
    Path(a.out).write_text(json.dumps(cfg, indent=1))
    print(f"wrote {a.out}: {len(models)} models -> node A needs {gA} GPU(s), node B needs {gB} GPU(s)")
    for k, m in models.items():
        print(f"  {k:<22} {m['match'][0]:<28} -> {m['replay_model']:<26} agents={m['_agents']:<3} "
              f"moved={m['_moved_agents']:<3} " + "  ".join(f"{n}:gpu{e['gpu']}:{e['port']}" for n, e in m["endpoints"].items()))
    from .profile import embedding_bytes, param_bytes
    from .workload import kv_bytes_per_token
    print(f"GPU fit per model ({a.gpu_gb} GB GPU, util 0.9, 1.5 GB runtime overhead):")
    worst = 1.0
    for k, m in models.items():
        cp = m.get("replay_config")
        if not cp or not Path(cp).exists():
            print(f"  {k:<22} no config.json for {m['replay_model']} (give MODEL@config.json or --model-config)")
            continue
        kvb = kv_bytes_per_token(cp)
        emb = embedding_bytes(cp)          # quantised checkpoints keep embeddings / LM head at 16 bits
        wb = (param_bytes(cp) - emb) * m.get("weight_bits", 16) / 16 + emb
        budget = a.gpu_gb * m["gpu_util"] * 1e9 - wb - 1.5e9
        need = m["_peak_resident_tokens"] * kvb
        if budget <= 0:
            print(f"  {k:<22} weights {wb / 1e9:.1f} GB: DOES NOT FIT on a {a.gpu_gb} GB GPU at all")
            continue
        s_fit = a.scale * budget / need if need else 1.0
        worst = min(worst, s_fit)
        print(f"  {k:<22} weights {wb / 1e9:5.2f} GB  KV {kvb:>7,} B/tok  need {need / 1e9:6.2f} GB of "
              f"{budget / 1e9:5.2f} GB  " + ("fits" if need <= budget else f"DOES NOT FIT: --scale <= {s_fit:.3f}"))
    if worst < a.scale:
        print(f"=> one --scale for all models: <= {worst:.3f} (token counts must scale uniformly)")
    if not a.b_all:
        print("note: C0B (all-on-B control) needs every model on B; re-plan with --b-all if B has the GPUs")


class Workloadlike:
    def __init__(self, wl, aids):
        self.agents = {x: wl.agents[x] for x in aids}


# ----------------------------------------------------------------------------- launch / stop / check
def _state_path(a, node):
    d = Path(a.state_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{node}.json"


def _gpu_uuid(idx) -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(idx)],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _wait_up(url, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=5) as r:
                return json.loads(r.read())["data"][0]["id"]
        except Exception:
            time.sleep(3)
    return None


def cmd_launch(a):
    cfg = load(a.config)
    node = a.node
    procs, state = [], {"node": node, "servers": []}
    logs = Path(a.state_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for mkey, m in cfg["models"].items():
        ep = m.get("endpoints", {}).get(node)
        if not ep:
            continue
        if str(m.get("replay_model", "")).startswith("<"):
            raise SystemExit(f"{mkey}: set replay_model in {a.config}")
        model = resolve_model(str(m["replay_model"]), Path(a.config).resolve().parent)
        looks_local = model.startswith(("/", "./", "../", "models/")) or model.count("/") != 1
        if looks_local and not Path(model).exists():
            raise SystemExit(f"{mkey}: model folder {model} not found (check the download, or use an absolute path "
                             f"in {a.config})")
        if not looks_local and not Path(model).exists() and not hf_cache_config(model):
            print(f"warning: {mkey}: {model} is not a local folder and not in the HF cache at "
                  f"{os.environ.get('HF_HOME', '~/.cache/huggingface')}; servers run offline", file=sys.stderr)
        env = dict(os.environ, MODEL=model, PORT=str(ep["port"]), GPU=str(ep["gpu"]),
                   MAX_LEN=str(m.get("max_model_len", 32768)), GPU_UTIL=str(m.get("gpu_util", 0.9)),
                   SERVED_NAME=m.get("served_name", mkey), TP="1", EXTRA=m.get("extra_args", ""),
                   DTYPE=m.get("dtype", "float16"))
        log = open(logs / f"{node}_{mkey}.log", "w")
        p = subprocess.Popen(["bash", str(SERVE)], env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        procs.append((mkey, ep, p))
        state["servers"].append({"model": mkey, "gpu": ep["gpu"], "gpu_uuid": _gpu_uuid(ep["gpu"]),
                                 "port": ep["port"], "pid": p.pid, "log": str(logs / f"{node}_{mkey}.log")})
        print(f"started {mkey} on node {node} GPU {ep['gpu']} port {ep['port']} (pid {p.pid})")
    if not procs:
        raise SystemExit(f"no endpoints for node {node} in {a.config}")
    uu = [s["gpu_uuid"] for s in state["servers"] if s["gpu_uuid"]]
    if len(uu) != len(set(uu)):
        for _, _, p in procs:
            os.killpg(p.pid, signal.SIGTERM)
        raise SystemExit("two servers resolved to the same physical GPU UUID; stopped them all")
    _state_path(a, node).write_text(json.dumps(state, indent=1))
    for mkey, ep, p in procs:
        name = _wait_up(f"http://localhost:{ep['port']}", a.timeout)
        print(f"  {mkey}: {'UP as ' + name if name else 'NOT UP (see log)'}")
        if p.poll() is not None:
            print(f"  {mkey}: process exited with {p.returncode}")


def cmd_stop(a):
    sp = _state_path(a, a.node)
    if not sp.exists():
        raise SystemExit(f"no state for node {a.node}")
    for s in json.loads(sp.read_text())["servers"]:
        try:
            os.killpg(s["pid"], signal.SIGTERM)
            print(f"stopped {s['model']} (pid {s['pid']})")
        except ProcessLookupError:
            pass
    sp.unlink()


def cmd_check(a):
    cfg = load(a.config)
    ok = True
    for mkey, m in cfg["models"].items():
        for node in m.get("endpoints", {}):
            u = url_of(cfg, mkey, node)
            name = _wait_up(u, 5)
            print(f"{mkey:<28} {node} gpu{m['endpoints'][node]['gpu']:<3} {u:<32} {'up: ' + name if name else 'DOWN'}")
            ok &= name is not None
    for node in cfg["nodes"]:
        sp = _state_path(a, node)
        if sp.exists():
            ss = json.loads(sp.read_text())["servers"]
            uu = [s["gpu_uuid"] for s in ss if s["gpu_uuid"]]
            dup = len(uu) != len(set(uu))
            print(f"node {node}: {len(ss)} servers on GPUs {[s['gpu'] for s in ss]}"
                  + (" -- DUPLICATE PHYSICAL GPU" if dup else " (distinct physical GPUs)" if uu else ""))
            ok &= not dup
    print("OK" if ok else "PROBLEMS FOUND")
    sys.exit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig deploy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--trace", nargs="+", required=True)
    p.add_argument("--window")
    p.add_argument("--move", default="subagents")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--host-a", default="nodeA")
    p.add_argument("--host-b", default="nodeB")
    p.add_argument("--base-port", type=int, default=8000)
    p.add_argument("--map", action="append", default=[],
                   help="recorded-model pattern -> replay model, e.g. 'claude-sonnet-5-5=Qwen/Qwen3-4B' or "
                        "'claude-opus-*=/models/qwen3-14b@/models/qwen3-14b/config.json' (repeatable)")
    p.add_argument("--map-file", help="JSON {pattern: model | {model, config, max_model_len, gpu_util}}")
    p.add_argument("--replay-model", help="replay model for recorded models no --map entry matches")
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--vocab-size", type=int, default=151936)
    p.add_argument("--b-all", action="store_true", help="also put every model on B (enables the C0B control)")
    p.add_argument("--model-config", help="fallback config.json for sizing models whose mapping gives none")
    p.add_argument("--gpu-gb", type=float, default=16.0)
    p.add_argument("--out", default="deploy.json")
    for name in ("launch", "stop", "check"):
        q = sub.add_parser(name)
        q.add_argument("--config", default="deploy.json")
        q.add_argument("--state-dir", default="deploy_state")
        if name != "check":
            q.add_argument("--node", required=True)
        if name == "launch":
            q.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args(argv)
    {"plan": cmd_plan, "launch": cmd_launch, "stop": cmd_stop, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
