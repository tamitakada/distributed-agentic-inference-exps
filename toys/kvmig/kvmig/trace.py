"""Parse a Claude Code session transcript (as found in SWE-chat) into a per-agent call graph.

Handles both transcript layouts Claude Code has used:
  * old: subagent ("sidechain") lines interleaved in the main JSONL, isSidechain=true,
         each subagent identified by the root of its parentUuid chain;
  * new: one extra JSONL per subagent (agent-<id>.jsonl) whose lines carry `agentId`.
Pass every JSONL that belongs to the session; lines are merged and de-duplicated by uuid.

Output model
------------
Session.agents[agent_id] -> Agent with an ordered list of context Items and LLM Calls.
For call j of an agent:
    context(j) = system prompt + items[:call.ctx_end]   (filtered by Item.in_context)
    output(j)  = items[call.out_start:call.out_end]
and context(j+1) always starts with context(j) + output(j) (the exact-prefix property the
replay relies on). Thinking blocks count toward output length but are kept out of later
context by default, mirroring how the Anthropic API drops prior-turn thinking.
"""
from __future__ import annotations

import collections
import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

SPAWN_TOOLS = {"Task", "Agent"}


def _ts(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


@dataclass
class Item:
    kind: str            # user_text | tool_result | assistant_text | tool_use | thinking | image
    text: str
    key: str             # stable id (used to cache tokenisation and to keep scaling deterministic)
    ts: float | None
    in_context: bool = True
    tool_use_id: str | None = None
    tool_name: str | None = None
    tool_input: dict | None = None
    compact_reset: bool = False   # context restarts at this item (compaction summary)
    raw: str | None = None        # piece text as sent (tool_result: its text content, no wrapper)
    countable: bool = True        # False if a block can't be token-counted (e.g. tool_reference)
    in_tool_result: bool = False  # image item that sits inside a tool_result


@dataclass
class Call:
    agent: str
    idx: int
    msg_id: str
    model: str | None
    ctx_start: int       # first item in context (after a compaction reset), inclusive
    ctx_end: int         # context = items[ctx_start:ctx_end]
    out_start: int
    out_end: int
    usage: dict
    t_req: float | None  # ts of last input item before the call (≈ request sent)
    t_first: float | None
    t_end: float | None
    tool_uses: list[Item] = field(default_factory=list)
    stop_reason: str | None = None   # set on the line that carries the final usage

    @property
    def recorded_input_total(self) -> int:
        u = self.usage
        return int(u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                   + u.get("cache_read_input_tokens", 0))

    @property
    def recorded_output(self) -> int:
        return int(self.usage.get("output_tokens", 0))


@dataclass
class Agent:
    id: str
    model: str | None = None
    parent: str | None = None
    spawn_tool_use_id: str | None = None
    subagent_type: str | None = None
    items: list[Item] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)


@dataclass
class Session:
    session_id: str | None
    cwd: str | None
    agents: dict[str, Agent]
    tool_results: dict[str, Item]          # tool_use_id -> result item
    tool_use_owner: dict[str, str]         # tool_use_id -> agent id
    tool_use_item: dict[str, Item]
    spawned_by: dict[str, str]             # tool_use_id (Task) -> child agent id

    def all_calls(self) -> list[Call]:
        cs = [c for a in self.agents.values() for c in a.calls]
        return sorted(cs, key=lambda c: (c.t_req or 0, c.agent, c.idx))


# ----------------------------------------------------------------------------- rendering
def _render_tool_result_content(c: Any) -> tuple[str, int, bool]:
    """Return (text, n_images, countable). Blocks other than text/image (e.g. tool_reference)
    make the result uncountable for token estimation."""
    if c is None:
        return "", 0, True
    if isinstance(c, str):
        return c, 0, True
    parts, imgs, ok = [], 0, True
    for b in c:
        if isinstance(b, dict):
            if b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif b.get("type") == "image":
                imgs += 1
            else:
                ok = False
                parts.append(json.dumps(b, sort_keys=True))
        else:
            parts.append(str(b))
    return "\n".join(parts), imgs, ok


def _items_from_message(line: dict, idx_base: str) -> list[Item]:
    msg = line.get("message") or {}
    role = msg.get("role") or line.get("type")
    content = msg.get("content")
    ts = _ts(line.get("timestamp"))
    out: list[Item] = []
    reset = bool(line.get("isCompactSummary"))
    if isinstance(content, str):
        kind = "assistant_text" if role == "assistant" else "user_text"
        out.append(Item(kind, content, f"{idx_base}:0", ts, compact_reset=reset, raw=content))
        return out
    for i, b in enumerate(content or []):
        key = f"{idx_base}:{i}"
        t = b.get("type")
        if t == "text":
            out.append(Item("assistant_text" if role == "assistant" else "user_text",
                            b.get("text", ""), key, ts, raw=b.get("text", "")))
        elif t == "thinking":
            out.append(Item("thinking", b.get("thinking", ""), key, ts, in_context=False))
        elif t == "redacted_thinking":
            out.append(Item("thinking", b.get("data", ""), key, ts, in_context=False))
        elif t == "tool_use":
            inp = b.get("input") or {}
            txt = f"<tool_use name={b.get('name')}>{json.dumps(inp, sort_keys=True)}</tool_use>"
            out.append(Item("tool_use", txt, key, ts, tool_use_id=b.get("id"),
                            tool_name=b.get("name"), tool_input=inp))
        elif t == "tool_result":
            txt, imgs, ok = _render_tool_result_content(b.get("content"))
            out.append(Item("tool_result", f"<tool_result>{txt}</tool_result>", key, ts,
                            tool_use_id=b.get("tool_use_id"), raw=txt, countable=ok))
            for k in range(imgs):
                out.append(Item("image", "", f"{key}:img{k}", ts, in_tool_result=True))
        elif t == "image":
            out.append(Item("image", "", key, ts, raw=""))
        else:
            out.append(Item("user_text", json.dumps(b, sort_keys=True), key, ts, countable=False))
    if out and reset:
        out[0].compact_reset = True
    return out


# ----------------------------------------------------------------------------- loading
SUBAGENT_FILE = re.compile(r"^(?P<agent>[^/_]+)__(?P<tool_use>toolu_[A-Za-z0-9]+)\.jsonl$")


def _unwrap_progress(d: dict) -> dict | None:
    """Claude Code <= ~2.1.6x embeds subagent messages in the main transcript as
    {"type": "progress", "data": {"type": "agent_progress", "agentId", "message": <line>}}."""
    data = d.get("data") or {}
    if data.get("type") != "agent_progress" or not isinstance(data.get("message"), dict):
        return None
    inner = data["message"]
    if inner.get("type") not in ("user", "assistant"):
        return None
    out = dict(inner)
    out.update(agentId=str(data.get("agentId") or d.get("parentToolUseID")), isSidechain=True,
               sessionId=d.get("sessionId"), cwd=d.get("cwd"),
               _spawn_tool_use_id=d.get("parentToolUseID"),
               timestamp=inner.get("timestamp") or d.get("timestamp"))
    return out


def load_lines(paths: list[str | Path]) -> list[dict]:
    """Read main + subagent transcripts. Subagent files named <agentId>__<toolu_id>.jsonl
    (Claude Code >= ~2.1.2xx) are linked to their spawning tool_use via the file name."""
    seen, lines = set(), []
    for p in paths:
        fm = SUBAGENT_FILE.match(Path(p).name)
        with open(p) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if d.get("type") == "progress":
                    d = _unwrap_progress(d)
                    if d is None:
                        continue
                if fm:
                    d.setdefault("agentId", fm.group("agent"))
                    d["_spawn_tool_use_id"] = fm.group("tool_use")
                u = d.get("uuid")
                if u and u in seen:
                    continue
                if u:
                    seen.add(u)
                lines.append(d)
    # stable chronological order (file order breaks ties)
    order = {id(d): i for i, d in enumerate(lines)}
    lines.sort(key=lambda d: (_ts(d.get("timestamp")) or 0, order[id(d)]))
    return lines


def _agent_of(line: dict, by_uuid: dict[str, dict], cache: dict[str, str]) -> str:
    if line.get("agentId"):
        return str(line["agentId"])
    if not line.get("isSidechain"):
        return "main"
    u = line.get("uuid")
    if u in cache:
        return cache[u]
    chain, cur = [], line
    while True:
        chain.append(cur.get("uuid"))
        p = cur.get("parentUuid")
        if p is None or p not in by_uuid or not by_uuid[p].get("isSidechain"):
            root = cur.get("uuid") or "side"
            break
        cur = by_uuid[p]
        if cur.get("uuid") in cache:
            root = cache[cur["uuid"]]
            break
    aid = root if root.startswith("side") else f"side-{root[:8]}"
    for c in chain:
        if c:
            cache[c] = aid
    return aid


def parse_session(paths: list[str | Path]) -> Session:
    lines = load_lines(paths)
    by_uuid = {d["uuid"]: d for d in lines if d.get("uuid")}
    agent_cache: dict[str, str] = {}
    agents: dict[str, Agent] = {}
    session_id = cwd = None
    # per agent: msg_id -> list of items (output group), insertion bookkeeping
    groups: dict[str, list[tuple[str, Any]]] = {}   # agent -> list of ("items", [Item]) / ("call", msg_id)
    call_meta: dict[tuple[str, str], dict] = {}
    explicit_spawn: dict[str, str] = {}

    for n, d in enumerate(lines):
        t = d.get("type")
        if t not in ("user", "assistant"):
            continue
        session_id = session_id or d.get("sessionId")
        cwd = cwd or d.get("cwd")
        aid = _agent_of(d, by_uuid, agent_cache)
        agents.setdefault(aid, Agent(aid))
        if d.get("_spawn_tool_use_id") and aid != "main":
            explicit_spawn.setdefault(aid, d["_spawn_tool_use_id"])
        g = groups.setdefault(aid, [])
        items = _items_from_message(d, f"{aid}:{d.get('uuid') or n}")
        msg = d.get("message") or {}
        if t == "assistant" and msg.get("model") == "<synthetic>":
            # client-generated message (interruption, API error notice): context, not an API call
            for it in items:
                it.kind = "assistant_text" if it.kind in ("assistant_text", "user_text") else it.kind
            g.append(("items", items))
        elif t == "assistant":
            mid = msg.get("id") or d.get("requestId") or d.get("uuid")
            key = (aid, mid)
            if key not in call_meta:
                call_meta[key] = {"items": [], "usage": {}, "model": msg.get("model"),
                                  "ts": [], "stop_reason": None}
                g.append(("call", mid))
            cm = call_meta[key]
            cm["items"].extend(items)
            if msg.get("stop_reason"):
                cm["stop_reason"] = msg["stop_reason"]
            for k, v in (msg.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    cm["usage"][k] = max(cm["usage"].get(k, 0), v)
            if d.get("timestamp"):
                cm["ts"].append(_ts(d["timestamp"]))
        else:
            g.append(("items", items))

    tool_results: dict[str, Item] = {}
    tool_use_owner: dict[str, str] = {}
    tool_use_item: dict[str, Item] = {}
    for aid, g in groups.items():
        A = agents[aid]
        ctx_start = 0
        last_input_ts = None
        for kind, payload in g:
            if kind == "items":
                for it in payload:
                    if it.compact_reset:
                        ctx_start = len(A.items)
                    A.items.append(it)
                    if it.kind == "tool_result" and it.tool_use_id:
                        tool_results[it.tool_use_id] = it
                    last_input_ts = it.ts or last_input_ts
            else:
                cm = call_meta[(aid, payload)]
                out_start = len(A.items)
                A.items.extend(cm["items"])
                tus = [it for it in cm["items"] if it.kind == "tool_use"]
                for it in tus:
                    tool_use_owner[it.tool_use_id] = aid
                    tool_use_item[it.tool_use_id] = it
                ts = [x for x in cm["ts"] if x is not None]
                A.calls.append(Call(aid, len(A.calls), payload, cm["model"], ctx_start, out_start,
                                    out_start, len(A.items), cm["usage"], last_input_ts,
                                    min(ts) if ts else None, max(ts) if ts else None, tus,
                                    cm["stop_reason"]))
                last_input_ts = max(ts) if ts else last_input_ts

    for A in agents.values():
        ms = collections.Counter(c.model for c in A.calls if c.model)
        A.model = ms.most_common(1)[0][0] if ms else None

    # link subagents to the Task tool_use that spawned them: explicit id first, else prompt match
    spawned_by: dict[str, str] = {}
    spawn_tus = [it for it in tool_use_item.values() if it.tool_name in SPAWN_TOOLS]
    for aid, tuid in explicit_spawn.items():
        if tuid in tool_use_item:
            it = tool_use_item[tuid]
            A = agents[aid]
            A.parent = tool_use_owner.get(tuid)
            A.spawn_tool_use_id = tuid
            A.subagent_type = (it.tool_input or {}).get("subagent_type")
            spawned_by[tuid] = aid
    for aid, A in agents.items():
        if aid == "main" or A.spawn_tool_use_id:
            continue
        first_user = next((it for it in A.items if it.kind == "user_text"), None)
        if first_user is None:
            continue
        for it in spawn_tus:
            if it.tool_use_id in spawned_by:
                continue
            prompt = (it.tool_input or {}).get("prompt", "")
            if prompt and prompt.strip() == first_user.text.strip():
                A.parent = tool_use_owner.get(it.tool_use_id)
                A.spawn_tool_use_id = it.tool_use_id
                A.subagent_type = (it.tool_input or {}).get("subagent_type")
                spawned_by[it.tool_use_id] = aid
                break
        if A.parent is None:
            A.parent = "main"
    return Session(session_id, cwd, agents, tool_results, tool_use_owner, tool_use_item, spawned_by)


# ----------------------------------------------------------------------------- timing helpers
def tool_wait_after(sess: Session, call: Call) -> tuple[float, list[str]]:
    """Seconds spent in non-spawn tools after `call`, and child agents it waits for."""
    end = call.t_end or 0.0
    waits, children = [0.0], []
    for tu in call.tool_uses:
        if tu.tool_name in SPAWN_TOOLS and tu.tool_use_id in sess.spawned_by:
            children.append(sess.spawned_by[tu.tool_use_id])
            continue
        r = sess.tool_results.get(tu.tool_use_id)
        if r is not None and r.ts is not None:
            waits.append(max(0.0, r.ts - end))
    return max(waits), children


_OWNER_CACHE: dict[int, dict] = {}


def child_waits(sess: Session, A: Agent, j: int, slack: float = 1.0) -> list[str]:
    """Subagents of A that call j had to wait for, inferred from recorded timestamps: children
    (spawned by any earlier call of A) whose last call ended between A's call j-1 ending and call j
    being sent. Covers blocking spawns and async agents whose completion notification triggered
    call j; async agents still running when call j is sent are not waited for."""
    if j == 0:
        return []
    prev, cur = A.calls[j - 1], A.calls[j]
    if prev.t_end is None or cur.t_req is None:
        return []
    cache = _OWNER_CACHE.setdefault(id(sess), {})
    if A.id not in cache:
        where = {t.tool_use_id: c.idx for c in A.calls for t in c.tool_uses}
        cache[A.id] = [(cid, where[C.spawn_tool_use_id], C.calls[-1].t_end)
                       for cid, C in sess.agents.items()
                       if C.parent == A.id and C.calls and C.spawn_tool_use_id in where]
    out = []
    for cid, owner_call, end in cache[A.id]:
        if owner_call >= j:
            continue
        if end is not None and prev.t_end - slack <= end <= cur.t_req + slack:
            out.append(cid)
    return out


def human_gap_before(sess: Session, A: Agent, j: int) -> float:
    """Seconds of human think time between call j-1 and call j (0 if none)."""
    if j == 0:
        return 0.0
    prev, cur = A.calls[j - 1], A.calls[j]
    texts = [it for it in A.items[prev.out_end:cur.ctx_end] if it.kind == "user_text"]
    if not texts or prev.t_end is None or cur.t_req is None:
        return 0.0
    return max(0.0, (texts[-1].ts or cur.t_req) - (prev.t_end or 0))


def estimate_hidden_prefix(calls: list[Call], visible_tokens: list[int]) -> int:
    """Recorded input tokens not explained by the visible transcript = hidden system prompt + tools."""
    diffs = [c.recorded_input_total - v for c, v in zip(calls, visible_tokens)
             if c.recorded_input_total > 0]
    return max(0, int(statistics.median(diffs))) if diffs else 0


# ----------------------------------------------------------------------------- next-call content
def visible_output(A: Agent, c: Call) -> str:
    """What call c visibly generated: text, thinking text and tool_use inputs (as JSON), concatenated."""
    parts = []
    for it in A.items[c.out_start:c.out_end]:
        if it.kind == "assistant_text":
            parts.append(it.raw if it.raw is not None else it.text)
        elif it.kind == "thinking":
            parts.append(it.text)
        elif it.kind == "tool_use":
            parts.append(json.dumps(it.tool_input or {}))
    return "".join(parts)


def next_call_content(A: Agent, j: int) -> dict:
    """New input between call j and call j+1 of agent A, in the form the output estimator wants.

    growth   : prompt(j+1) - prompt(j) (prompt = input + cache_read + cache_creation), or None
               if there is no next call, a compaction in between, missing usage, or growth < 0
    pieces   : text of each new content piece (each tool_result, each user text block; an image
               block on its own is a piece ""), or None if any piece can't be counted
    images   : images among the new content, including images inside tool results
    user_prompt : True if the new content includes user text (not only tool results)
    """
    out = {"growth": None, "pieces": None, "images": 0, "user_prompt": False}
    if j + 1 >= len(A.calls):
        return out
    c, n = A.calls[j], A.calls[j + 1]
    new = A.items[c.out_end:n.ctx_end]
    pieces, images, ok = [], 0, True
    for it in new:
        if it.compact_reset:
            ok = False
        if it.kind == "tool_result":
            ok &= it.countable
            pieces.append(it.raw if it.raw is not None else "")
        elif it.kind == "image":
            images += 1
            if not it.in_tool_result:
                pieces.append("")
        elif it.kind == "user_text":
            out["user_prompt"] = True
            ok &= it.countable
            pieces.append(it.raw if it.raw is not None else it.text)
        else:                       # synthetic assistant text or anything unexpected
            ok = False
    out["images"] = images
    out["pieces"] = pieces if ok else None
    if (n.ctx_start == c.ctx_start and c.recorded_input_total > 0 and n.recorded_input_total > 0
            and not any(it.compact_reset for it in new)):
        g = n.recorded_input_total - c.recorded_input_total
        out["growth"] = g if g >= 0 else None
    return out
