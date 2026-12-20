"""Turn a parsed Session into a replayable token-level workload.

Every request is built from token-id lists, never from re-tokenised strings, so that
context(j+1) is an exact token prefix extension of context(j) + output(j). This keeps the
prefix-cache structure of the real session independent of chat templates and BPE merges.

Scaling (--scale s, 0 < s <= 1):
  * each transcript item (message block) keeps its first max(1, round(s * n)) tokens;
  * the hidden system-prompt/tool-definition prefix (estimated from recorded usage) is
    replaced by synthetic tokens of length round(s * hidden);
  * output lengths are round(s * recorded output_tokens).
Because each item is scaled independently and deterministically, which parts are shared
between calls and between agents is preserved exactly; only absolute lengths shrink.

Sharing between agents: the recorded cache_read_input_tokens on a subagent's first call
tells how much of its hidden prefix was a cache hit on Anthropic's side (i.e. shared with
an earlier agent, normally the parent's tool definitions). Subagent system prompt =
shared block[:that many tokens] + private tokens.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .trace import Session, estimate_hidden_prefix


# ----------------------------------------------------------------------------- tokenizer
class Tok:
    """Token-id source for the replay.

    spec:
      "claude"      (default) approximate Claude's tokenizer: each text gets round(chars / r) tokens,
                    r = chars-per-token calibrated from this session's recorded usage (see
                    calibrate_chars_per_token). Token ids are deterministic pseudo-random ids derived
                    from the text, so identical texts give identical ids (prefix sharing preserved).
                    With random-weight replay models only counts and sharing matter, and this
                    reproduces Claude's counts better than borrowing another model's tokenizer.
      "claude:3.4"  same with a fixed ratio
      "bytes"       one token per UTF-8 byte (tests only)
      <path>        a Hugging Face tokenizer directory (real tokenisation of the text)
    vocab: vocabulary size of the served model; synthetic ids stay inside [1000, vocab-1000).
    """

    def __init__(self, spec: str | None = "claude", vocab: int = 32000, sess: Session | None = None):
        self.path = spec or "claude"
        self.ratio = None
        self.tk = None
        if self.path == "bytes":
            self.vocab, self.safe_lo, self.safe_hi = 1256, 1000, 1255
        elif self.path.startswith("claude"):
            self.ratio = float(self.path.split(":")[1]) if ":" in self.path else \
                (calibrate_chars_per_token(sess)["ratio"] if sess is not None else 3.5)
            self.vocab, self.safe_lo, self.safe_hi = vocab, 1000, max(1001, vocab - 1000)
        else:
            from transformers import AutoTokenizer
            self.tk = AutoTokenizer.from_pretrained(self.path)
            self.vocab = len(self.tk)
            self.safe_lo, self.safe_hi = 1000, max(1001, min(self.vocab, self.tk.vocab_size) - 1000)

    def count(self, s: str) -> int:
        if not s:
            return 0
        if self.ratio:
            return max(1, round(len(s) / self.ratio))
        return len(self.encode(s))

    def encode(self, s: str):
        if not s:
            return []
        if self.path == "bytes":
            return np.frombuffer(s.encode("utf-8"), np.uint8).astype(np.int32) + 1000
        if self.ratio:
            n = self.count(s)
            seed = int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "little")
            return np.random.default_rng(seed).integers(self.safe_lo, self.safe_hi, n, dtype=np.int32)
        return self.tk.encode(s, add_special_tokens=False)

    def synthetic(self, n: int, seed: str) -> list[int]:
        r = random.Random(hashlib.sha256(seed.encode()).hexdigest())
        return [r.randrange(self.safe_lo, self.safe_hi) for _ in range(n)]


def calibrate_chars_per_token(sess: Session, min_delta: int = 50) -> dict:
    """Chars per Claude token, from consecutive calls of the same agent: the growth of recorded
    input tokens (input + cache_creation + cache_read) equals the tokens of the context added in
    between (previous output + new tool results / messages). Pairs spanning a compaction, with
    images, or with non-positive growth are skipped."""
    num = den = 0
    ratios = []
    for A in sess.agents.values():
        for c, n in zip(A.calls, A.calls[1:]):
            if n.ctx_start != c.ctx_start:
                continue
            added = A.items[c.ctx_end:n.ctx_end]
            if any(it.kind == "image" for it in added):
                continue
            chars = sum(len(it.text) for it in added if it.in_context)
            d = n.recorded_input_total - c.recorded_input_total
            if d < min_delta or chars <= 0:
                continue
            num += chars
            den += d
            ratios.append(chars / d)
    if not den:
        return {"ratio": 3.5, "pairs": 0, "median": None, "note": "no usable pairs; default 3.5"}
    return {"ratio": num / den, "pairs": len(ratios), "median": float(np.median(ratios)),
            "p10": float(np.percentile(ratios, 10)), "p90": float(np.percentile(ratios, 90))}


def kv_bytes_per_token(config_path: str | None, dtype_bytes: int = 2) -> int | None:
    if not config_path:
        return None
    p = Path(config_path)
    if p.is_dir():
        p = p / "config.json"
    c = json.loads(p.read_text())
    c = c.get("text_config", c)
    L = c["num_hidden_layers"]
    h = c["num_attention_heads"]
    kv = c.get("num_key_value_heads", h)
    hd = c.get("head_dim") or c["hidden_size"] // h
    return 2 * L * kv * hd * dtype_bytes


# ----------------------------------------------------------------------------- workload
@dataclass
class WCall:
    agent: str
    idx: int
    ctx_lo: int                 # prompt = agent.system + agent.stream[ctx_lo:ctx_hi]
    ctx_hi: int
    shadow_hi: int              # shadow = agent.system + agent.stream[ctx_lo:shadow_hi]
    out_len: int
    tool_wait: float            # recorded seconds of non-spawn tool time after this call
    children: list[str]         # subagents the NEXT call of this agent waits for (from timestamps)
    human_gap: float            # recorded human think time before this call
    rec_latency: float | None   # recorded API latency (t_end - t_req)
    rec_input: int
    rec_cached: int
    rec_output: int             # usage.output_tokens as recorded
    out_source: str             # recorded | estimator | fallback
    sys_len: int = 0

    @property
    def prompt_len(self) -> int:
        return self.sys_len + self.ctx_hi - self.ctx_lo

    @property
    def shadow_len(self) -> int:
        return self.sys_len + self.shadow_hi - self.ctx_lo


@dataclass
class WAgent:
    id: str
    parent: str | None
    spawn_call: tuple[str, int] | None   # (parent agent, call idx) that spawned it
    subagent_type: str | None
    model: str | None
    system: list[int]
    stream: np.ndarray                   # all in-context tokens of this agent, in order (scaled)
    shared_len: int = 0                  # leading system tokens shared with already-running agents
    calls: list[WCall] = field(default_factory=list)
    pre: tuple[int, int] | None = None   # context held before a replay window opens (stream lo, hi)

    def prompt(self, c: WCall) -> list[int]:
        return self.system + self.stream[c.ctx_lo:c.ctx_hi].tolist()

    def shadow(self, c: WCall) -> list[int]:
        return self.system + self.stream[c.ctx_lo:c.shadow_hi].tolist()


@dataclass
class Workload:
    scale: float
    agents: dict[str, WAgent]
    hidden_full: dict[str, int]
    shared_full: dict[str, int]
    info: dict

    def max_prompt(self) -> int:
        return max((c.shadow_len for a in self.agents.values() for c in a.calls), default=0)

    def to_summary(self) -> dict:
        return {"scale": self.scale, "max_prompt": self.max_prompt(), **self.info,
                "agents": {a.id: {"parent": a.parent, "type": a.subagent_type, "model": a.model,
                                  "calls": len(a.calls), "system_tokens": len(a.system),
                                  "prompt_tokens": [c.prompt_len for c in a.calls],
                                  "out_tokens": [c.out_len for c in a.calls],
                                  "out_source": [c.out_source for c in a.calls]}
                           for a in self.agents.values()}}


def _scaled(n: int, s: float) -> int:
    return 0 if n == 0 else max(1, round(n * s))


def load_estimator(spec: str | None):
    """'module:function' -> callable, default kvmig.estimators:estimate_subagent_output_tokens."""
    import importlib
    spec = spec or "kvmig.estimators:estimate_subagent_output_tokens"
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def build_workload(sess: Session, tok: Tok, scale: float, image_tokens: int = 1500,
                   keep_thinking: bool = False, estimator=None, estimate_for: str = "subagents",
                   mode: str = "usage", chars_per_token: float = 3.5) -> Workload:
    """mode="usage" (default): context sizes come from the recorded API usage, so hidden per-turn
    injections (system reminders, hook output) that the transcript does not store are included.
    mode="text": context built by tokenising the transcript text with `tok`."""
    if mode == "usage":
        return _build_usage(sess, tok, scale, estimator or load_estimator(None), estimate_for,
                            chars_per_token, keep_thinking)
    from .trace import child_waits, human_gap_before, tool_wait_after

    estimator = estimator or load_estimator(None)
    session_ctx = _prepare_estimator(estimator, sess, estimate_for)
    full_cache: dict[str, np.ndarray] = {}

    def item_ids(it) -> np.ndarray:
        a = full_cache.get(it.key)
        if a is None:
            ids = tok.synthetic(image_tokens, it.key) if it.kind == "image" else tok.encode(it.text)
            a = full_cache[it.key] = np.asarray(ids, dtype=np.int32)
        return a

    def in_ctx(it) -> bool:
        return it.in_context or (keep_thinking and it.kind == "thinking")

    # --- hidden prefix estimation (unscaled, our tokenizer): cumulative visible tokens per item
    hidden, shared = {}, {}
    for aid, A in sess.agents.items():
        cum = np.zeros(len(A.items) + 1, dtype=np.int64)
        cum[1:] = np.cumsum([len(item_ids(it)) if in_ctx(it) else 0 for it in A.items])
        vis = [int(cum[c.ctx_end] - cum[c.ctx_start]) for c in A.calls]
        hidden[aid] = estimate_hidden_prefix(A.calls, vis)
    main_hidden = hidden.get("main", 0)
    for aid, A in sess.agents.items():
        if aid == "main" or not A.calls:
            shared[aid] = hidden[aid]
            continue
        cr = int(A.calls[0].usage.get("cache_read_input_tokens", 0))
        same = A.model == sess.agents["main"].model if "main" in sess.agents else True
        shared[aid] = min(cr, hidden[aid], main_hidden) if same else 0

    shared_block = tok.synthetic(_scaled(max([main_hidden] + list(shared.values())), scale), "shared-tools")

    spawn_loc: dict[str, tuple[str, int]] = {}
    for aid, A in sess.agents.items():
        for c in A.calls:
            for tu in c.tool_uses:
                child = sess.spawned_by.get(tu.tool_use_id)
                if child:
                    spawn_loc[child] = (aid, c.idx)

    agents: dict[str, WAgent] = {}
    n_est = collections.Counter()
    for aid, A in sess.agents.items():
        sh = _scaled(shared[aid], scale)
        priv = max(0, _scaled(hidden[aid], scale) - sh)
        # subagents of the same type share one system prompt, as in Claude Code
        system = shared_block[:sh] + tok.synthetic(priv, f"private-{A.model}-{A.subagent_type or aid}")
        # one token stream per agent; item i occupies stream[off[i]:off[i+1]]
        parts, off = [], [0]
        for it in A.items:
            if in_ctx(it):
                ids = item_ids(it)
                parts.append(ids[:_scaled(len(ids), scale)])
                off.append(off[-1] + len(parts[-1]))
            else:
                off.append(off[-1])
        stream = np.concatenate(parts) if parts else np.zeros(0, np.int32)
        WA = WAgent(aid, A.parent, spawn_loc.get(aid), A.subagent_type, A.model, system, stream,
                    shared_len=sh if aid != "main" else 0)
        is_sub = aid != "main"
        for c in A.calls:
            out_items = A.items[c.out_start:c.out_end]
            vis_out = sum(len(item_ids(it)) for it in out_items if it.kind != "image")
            out_tok, src, rec_out = _output_tokens(sess, A, c, tok, estimator, estimate_for, out_items,
                                                   session_ctx=session_ctx)
            n_est[src] += 1
            if not out_tok:
                out_tok = vis_out
            tw, _ = tool_wait_after(sess, c)
            children = child_waits(sess, A, c.idx + 1) if c.idx + 1 < len(A.calls) else []
            lat = (c.t_end - c.t_req) if (c.t_end and c.t_req) else None
            WA.calls.append(WCall(aid, c.idx, off[c.ctx_start], off[c.ctx_end], off[c.out_end],
                                  max(1, _scaled(out_tok, scale)), tw, children,
                                  human_gap_before(sess, A, c.idx), lat, c.recorded_input_total,
                                  int(c.usage.get("cache_read_input_tokens", 0)), rec_out, src,
                                  sys_len=len(system)))
        agents[aid] = WA
    info = {"session_id": sess.session_id, "cwd": sess.cwd, "tokenizer": tok.path,
            "chars_per_token": tok.ratio, "output_token_sources": dict(n_est), "estimator_ctx": session_ctx}
    return Workload(scale, agents, hidden, shared, info)


def _prepare_estimator(estimator, sess, estimate_for):
    """Run the estimator's once-per-session step (e.g. wrapper-overhead fit), if it has one."""
    prep = getattr(estimator, "prepare", None)
    if prep is None or estimate_for == "none":
        return {}
    return prep(sess) or {}


def _output_tokens(sess, A, c, tok, estimator, estimate_for, out_items, cpt=None, session_ctx=None):
    from .trace import next_call_content, visible_output
    is_sub = A.id != "main"
    count = (lambda t: max(1, round(len(t) / cpt)) if t else 0) if cpt else tok.count
    vis_out = sum(count(it.text) for it in out_items if it.kind != "image")
    rec_out = c.recorded_output
    if estimate_for == "all" or (estimate_for == "subagents" and is_sub):
        nc = next_call_content(A, c.idx)
        est = estimator({
            "session_id": sess.session_id, "agent_id": A.id, "is_subagent": is_sub,
            "subagent_type": A.subagent_type, "model": c.model, "parent": A.parent,
            "call_idx": c.idx, "n_calls": len(A.calls),
            "recorded_usage": dict(c.usage), "recorded_output_tokens": rec_out,
            "input_tokens_total": c.recorded_input_total,
            "output_blocks": [{"kind": it.kind, "text": it.text, "tool": it.tool_name} for it in out_items],
            "visible_output_tokens": vis_out, "tokenizer": f"chars/{cpt}" if cpt else tok.path,
            "has_thinking": any(it.kind == "thinking" for it in out_items),
            "t_req": c.t_req, "t_first": c.t_first, "t_end": c.t_end, "stop_reason": c.stop_reason,
            # inputs of kvmig.subagent_output.estimate_subagent_output
            "visible_output": visible_output(A, c),
            "next_prompt_growth": nc["growth"], "next_content_pieces": nc["pieces"],
            "next_content_images": nc["images"], "next_has_user_prompt": nc["user_prompt"],
            "session_ctx": session_ctx or {},
        })
        if est is not None:
            return int(est), "estimator", rec_out
        return max(rec_out, vis_out), "fallback", rec_out
    return (rec_out or vis_out), "recorded", rec_out


def _build_usage(sess, tok, scale, estimator, estimate_for, cpt, keep_thinking):
    session_ctx = _prepare_estimator(estimator, sess, estimate_for)
    """Context of call j has exactly recorded_input_total(j) tokens (scaled). Between calls the
    context grows by the recorded delta; the first part of each delta is the previous call's
    output (so a shadow prefill of prompt+output is a true prefix of the next prompt). A negative
    delta (compaction / context clearing) restarts the context after the agent's system prefix.
    System prefix = first call's input minus the visible text before it (at `cpt` chars/token);
    for subagents its first `cache_read` tokens are shared with the parent."""
    from .trace import child_waits, human_gap_before, tool_wait_after

    spawn_loc: dict[str, tuple[str, int]] = {}
    for aid, A in sess.agents.items():
        for c in A.calls:
            for tu in c.tool_uses:
                child = sess.spawned_by.get(tu.tool_use_id)
                if child:
                    spawn_loc[child] = (aid, c.idx)

    def text_tokens(items):
        return sum(max(1, round(len(it.text) / cpt)) for it in items if it.in_context and it.text)

    hidden, shared = {}, {}
    for aid, A in sess.agents.items():
        if not A.calls:
            hidden[aid] = 0
            continue
        c0 = A.calls[0]
        first = c0.recorded_input_total or text_tokens(A.items[:c0.ctx_end])
        hidden[aid] = max(0, first - text_tokens(A.items[c0.ctx_start:c0.ctx_end]))
    main_model = sess.agents["main"].model if "main" in sess.agents else None
    for aid, A in sess.agents.items():
        cr = int(A.calls[0].usage.get("cache_read_input_tokens", 0)) if A.calls else 0
        if aid == "main":
            shared[aid] = hidden[aid]
        elif A.model != main_model:   # provider prefix caches are per model: nothing shared with main
            shared[aid] = 0
        else:
            shared[aid] = min(cr, hidden[aid], hidden.get("main", 0))
    shared_block = tok.synthetic(_scaled(max(shared.values(), default=0), scale), "shared-tools")
    rng_cache: dict[str, np.random.Generator] = {}

    agents: dict[str, WAgent] = {}
    n_src = collections.Counter()
    resets = 0
    for aid, A in sess.agents.items():
        sh = _scaled(shared[aid], scale)
        sys_len = _scaled(hidden[aid], scale)
        system = shared_block[:sh] + tok.synthetic(max(0, sys_len - sh), f"private-{A.model}-{A.subagent_type or aid}")
        rng = rng_cache.setdefault(aid, np.random.default_rng(
            int.from_bytes(hashlib.blake2b(aid.encode(), digest_size=8).digest(), "little")))
        gen = lambda n: rng.integers(tok.safe_lo, tok.safe_hi, max(0, n), dtype=np.int32)
        parts: list[np.ndarray] = []
        length = 0          # tokens in stream so far
        ctx_lo = 0
        prev_total = None
        prev_out_ctx = 0
        WA = WAgent(aid, A.parent, spawn_loc.get(aid), A.subagent_type, A.model, system,
                    np.zeros(0, np.int32), shared_len=sh if aid != "main" else 0)
        pending = []
        for c in A.calls:
            out_items = A.items[c.out_start:c.out_end]
            out_tok, src, rec_out = _output_tokens(sess, A, c, tok, estimator, estimate_for, out_items, cpt,
                                                   session_ctx=session_ctx)
            n_src[src] += 1
            total = c.recorded_input_total
            if not total:   # no usage recorded: grow by visible text
                base = prev_total if prev_total is not None else hidden[aid]
                total = base + text_tokens(A.items[(A.calls[c.idx - 1].ctx_end if c.idx else 0):c.ctx_end])
            target = _scaled(total, scale) - len(system)       # tokens this prompt needs after the system
            if prev_total is not None and total < prev_total:  # compaction / clearing: restart after system
                resets += 1
                ctx_lo = length
            have = length - ctx_lo
            if target > have:
                parts.append(gen(target - have))
                length += target - have
            ctx_hi = ctx_lo + max(0, target) if target > 0 else ctx_lo
            ctx_hi = min(ctx_hi, length)
            out_scaled = max(1, _scaled(out_tok, scale))
            pending.append((c, ctx_lo, ctx_hi, out_scaled, src, rec_out))
            prev_total = total
        stream = np.concatenate(parts) if parts else np.zeros(0, np.int32)
        WA.stream = stream
        # shadow of call j = prompt(j) + the part of the next delta that is j's output
        for i, (c, lo, hi, out_scaled, src, rec_out) in enumerate(pending):
            nxt_hi = pending[i + 1][2] if i + 1 < len(pending) and pending[i + 1][1] == lo else hi
            shadow_hi = min(hi + out_scaled, max(hi, nxt_hi))
            tw, _ = tool_wait_after(sess, c)
            children = child_waits(sess, A, c.idx + 1) if c.idx + 1 < len(A.calls) else []
            lat = (c.t_end - c.t_req) if (c.t_end and c.t_req) else None
            WA.calls.append(WCall(aid, c.idx, lo, hi, shadow_hi, out_scaled, tw, children,
                                  human_gap_before(sess, A, c.idx), lat, c.recorded_input_total,
                                  int(c.usage.get("cache_read_input_tokens", 0)), rec_out, src,
                                  sys_len=len(system)))
        agents[aid] = WA
    info = {"session_id": sess.session_id, "cwd": sess.cwd, "mode": "usage", "tokenizer": tok.path,
            "context_resets": resets, "output_token_sources": dict(n_src), "estimator_ctx": session_ctx}
    return Workload(scale, agents, hidden, shared, info)


# ----------------------------------------------------------------------------- windowing
def spawn_points(wl: Workload) -> list[tuple[int, str, int]]:
    """(main call index, child agent, child's last call count) for every linked spawn by main."""
    out = []
    for aid, W in wl.agents.items():
        if W.spawn_call and W.spawn_call[0] == "main":
            out.append((W.spawn_call[1], aid, len(W.calls)))
    return sorted(out)


def apply_window(wl: Workload, spec: str | None) -> Workload:
    """Keep a contiguous range of main's calls plus every subagent spawned inside it (recursively).

    spec:
      None / "all"            whole session
      "main:S:E"              main calls S..E-1 (original indices)
      "spawns[:PAD]"          from PAD calls before the first spawn to PAD calls after main resumes
                              from the last one
      "spawn:N[:PAD]"         around the N-th spawn (0-based, in main-call order)
    Contexts keep their full history. WAgent.pre = (lo, hi) marks the context an agent already
    had when the window opens; the replay prefills it (untimed) where that agent lives.
    """
    if not spec or spec == "all":
        return wl
    main = wl.agents["main"]
    idx = [c.idx for c in main.calls]
    sp = spawn_points(wl)
    parts = spec.split(":")
    if parts[0] == "main":
        s, e = int(parts[1]), int(parts[2])
    elif parts[0] in ("spawns", "spawn"):
        if not sp:
            raise SystemExit("no linked subagent spawns in this session")
        pad = int(parts[-1]) if (parts[0] == "spawns" and len(parts) > 1) or len(parts) > 2 else 2
        chosen = sp if parts[0] == "spawns" else [sp[int(parts[1])]]
        s = chosen[0][0] - pad
        # main resumes after its children finish: the first main call that waits on them, + pad
        last_parent_call = chosen[-1][0]
        e = last_parent_call + 1 + pad
        for j, c in enumerate(main.calls):
            if c.idx == last_parent_call:
                e = main.calls[min(j + 1 + pad, len(main.calls) - 1)].idx + 1
    else:
        raise SystemExit(f"bad --window {spec}")
    s, e = max(0, s), min(max(idx) + 1, e)
    keep = {"main"}
    changed = True
    while changed:
        changed = False
        for aid, W in wl.agents.items():
            if aid in keep or not W.spawn_call:
                continue
            par, ci = W.spawn_call
            if par in keep and (par != "main" or s <= ci < e):
                keep.add(aid)
                changed = True
    agents = {}
    for aid in keep:
        W = wl.agents[aid]
        calls = [c for c in W.calls if aid != "main" or s <= c.idx < e]
        if not calls:
            continue
        nw = WAgent(W.id, W.parent, W.spawn_call, W.subagent_type, W.model, W.system, W.stream,
                    W.shared_len, calls)
        first = calls[0]
        before = [c for c in W.calls if c.idx < first.idx and c.ctx_lo == first.ctx_lo]
        nw.pre = (first.ctx_lo, before[-1].shadow_hi) if before else None
        agents[aid] = nw
    info = dict(wl.info, window=spec, window_main_calls=[s, e])
    return Workload(wl.scale, agents, wl.hidden_full, wl.shared_full, info)
