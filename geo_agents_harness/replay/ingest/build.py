"""Turn parsed Claude Code transcripts into an IR Session.

The trace tells us each call's exact prompt size (from usage) but not how many
tokens each piece of that prompt had. Building segments therefore works like this:

1. **Exact totals come from usage.** Every call's prompt is built to sum to
   ``input + cache_read + cache_creation`` exactly.
2. **Growth between calls is split, not guessed whole.** For call k of an agent,
   ``growth = prompt_k - prompt_{k-1}``. That growth is the previous call's output
   coming back into context, plus the new pieces (tool results, user text, ...).
   The output part is capped at the previous call's ``output_tokens``. The new
   pieces get the rest, split in proportion to their character counts.
3. **Leftovers become PADDING.** If the growth is much larger than the new
   pieces' estimated size, the excess is something the transcript doesn't show,
   and it goes into a PADDING segment instead of inflating a known piece.
4. **The hidden prefix** (system prompt + tool definitions) is whatever the first
   call's prompt holds beyond its visible pieces. It is one segment per agent
   role, reused by later subagents of the same role in the session.
5. **Context that shrinks** without a compaction marker (e.g. Claude Code
   rewrote or truncated it) starts a new context epoch: hidden prefix + one
   PADDING segment for the rewritten history + the new pieces.

Character counts are only used to *split* known totals, so the chars-per-token
ratio affects how tokens are divided among pieces, never the totals.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from ..ir import (
    Agent, Gap, GapKind, LLMCall, LLMCallRecord, SandboxKind, Segment, SegmentKind, Session, ToolCall,
)
from .claude_code import SPAWN_TOOLS, ApiCall, ParsedTranscript, Piece


class IngestError(ValueError):
    """The transcript can't be turned into a replayable session."""


@dataclass
class IngestConfig:
    chars_per_token: float = 3.5
    # Growth beyond the new pieces' estimated size is moved to a PADDING segment
    # when it exceeds max(padding_min_tokens, padding_ratio * estimate).
    padding_min_tokens: int = 32
    padding_ratio: float = 0.25
    # Allowed recorded cache_read above the structural shared prefix before a call
    # is counted in report.cache_read_above_structure.
    cache_check_slack: int = 64


@dataclass
class IngestReport:
    calls: int = 0
    prompt_tokens: int = 0
    padding_tokens: int = 0
    injected_tokens: int = 0
    hidden_tokens: int = 0
    compactions: int = 0
    rewrites: int = 0                   # context shrank with no compaction marker
    clipped_gaps: int = 0               # negative recorded gaps set to 0
    unresolved_tool_results: int = 0    # tool_result with no matching tool_use
    unanswered_tool_uses: int = 0
    cache_read_above_structure: int = 0
    skipped_lines: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "skipped_lines"}
        d["skipped_lines"] = dict(self.skipped_lines)
        return d


@dataclass
class SubagentInput:
    """A parsed subagent transcript plus what the dataset says about it."""

    parsed: ParsedTranscript
    agent_id: str | None = None         # e.g. from subagent_tasks; derived from tool_use_id if None


def estimate_tokens(chars: int, cfg: IngestConfig) -> int:
    return max(1, math.ceil(chars / cfg.chars_per_token)) if chars > 0 else 1


def allocate(weights: list[int], total: int) -> list[int]:
    """Split ``total`` into integers proportional to ``weights`` (largest remainder).

    The result always sums to ``total`` (or is all zeros if total <= 0).
    """
    if total <= 0 or not weights:
        return [0] * len(weights)
    wsum = sum(weights)
    if wsum <= 0:
        weights, wsum = [1] * len(weights), len(weights)
    raw = [total * w / wsum for w in weights]
    out = [math.floor(x) for x in raw]
    short = total - sum(out)
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[:short]:
        out[i] += 1
    return out


class _SessionBuilder:
    def __init__(self, session: Session, cfg: IngestConfig, report: IngestReport):
        self.s = session
        self.cfg = cfg
        self.report = report
        self.hidden_by_role: dict[str, str] = {}             # role -> hidden segment id
        self.results: dict[str, tuple[str, float | None]] = {}   # tool_use_id -> (segment id, ts)
        self.call_end: dict[str, float | None] = {}              # call id -> recorded end

    # ---- segments --------------------------------------------------------------

    def _seg(self, sid: str, kind: SegmentKind, tokens: int) -> str:
        self.s.add_segment(Segment(sid, kind, tokens))
        if kind is SegmentKind.PADDING:
            self.report.padding_tokens += tokens
        elif kind is SegmentKind.INJECTED:
            self.report.injected_tokens += tokens
        return sid

    def _pieces_to_segments(self, prefix: str, pieces: list[Piece], total: int) -> list[str]:
        """Create segments for ``pieces`` summing to exactly ``total`` tokens."""
        if total <= 0:
            return []
        if not pieces:
            return [self._seg(f"{prefix}.pad", SegmentKind.PADDING, total)]
        est = [estimate_tokens(p.chars, self.cfg) for p in pieces]
        est_sum = sum(est)
        excess = total - est_sum
        ids: list[str] = []
        if excess > max(self.cfg.padding_min_tokens, self.cfg.padding_ratio * est_sum):
            ids.append(self._seg(f"{prefix}.pad", SegmentKind.PADDING, excess))
            sizes = est
        else:
            sizes = allocate(est, total)
        for i, (p, n) in enumerate(zip(pieces, sizes)):
            if n <= 0:
                continue
            sid = self._seg(f"{prefix}.in{i}", p.kind, n)
            ids.append(sid)
            if p.kind is SegmentKind.TOOL_RESULT and p.tool_use_id:
                self.results[p.tool_use_id] = (sid, p.ts)
        return ids

    def _hidden(self, agent_id: str, role: str, first: ApiCall, prompt: int) -> tuple[str, int]:
        """Hidden prefix segment for this agent: reuse the role's segment if it fits."""
        est = sum(estimate_tokens(p.chars, self.cfg) for p in first.inputs)
        sid = self.hidden_by_role.get(role)
        if sid is not None:
            size = self.s.segments[sid].tokens
            if prompt - size >= len(first.inputs):
                return sid, size
        size = max(1, prompt - est)
        name = f"hidden.{role}" if role not in self.hidden_by_role else f"hidden.{agent_id}"
        self._seg(name, SegmentKind.SYSTEM_PROMPT, size)
        self.hidden_by_role.setdefault(role, name)
        self.report.hidden_tokens += size
        return name, size

    # ---- one agent -------------------------------------------------------------

    def add_agent(self, agent_id: str, role: str, parsed: ParsedTranscript, *,
                  parent_id: str | None = None, spawn_tool: dict | None = None,
                  spawn_call_id: str | None = None,
                  subagents: dict[str, SubagentInput] | None = None) -> None:
        subagents = subagents or {}
        self.report.skipped_lines.update(parsed.skipped)
        if not parsed.calls:
            raise IngestError(f"agent {agent_id!r}: transcript has no API calls")

        spawn_input = (spawn_tool or {}).get("input") or {}
        self.s.add_agent(Agent(
            id=agent_id, role=role, parent_id=parent_id,
            spawned_by_tool_call=(spawn_tool or {}).get("id"),
            model=parsed.calls[0].model,
            isolation=SandboxKind.WORKTREE if spawn_input.get("isolation") == "worktree" else SandboxKind.SHARED,
        ))

        built: list[dict] = []          # per call: fields for LLMCall, filled in below
        prev_prompt: tuple[str, ...] = ()
        prev_tokens = 0
        epoch = 0
        hidden_id, hidden_tok = None, 0
        spawned: list[tuple[dict, str]] = []     # (tool_use block, issuing call id)

        for k, call in enumerate(parsed.calls):
            cid = f"{agent_id}/{k}"
            if not call.usage_complete():
                raise IngestError(f"call {cid}: usage is missing fields")
            rec = LLMCallRecord(**{f: call.usage[f] for f in
                                   ("input_tokens", "cache_read_input_tokens",
                                    "cache_creation_input_tokens", "output_tokens")})
            P = rec.prompt_tokens
            prefix = cid

            if k == 0:
                hidden_id, hidden_tok = self._hidden(agent_id, role, call, P)
                prompt = (hidden_id, *self._pieces_to_segments(prefix, call.inputs, P - hidden_tok))
            elif call.compaction_before or P < prev_tokens:
                epoch += 1
                if call.compaction_before:
                    self.report.compactions += 1
                    body = self._pieces_to_segments(prefix, call.inputs, P - hidden_tok)
                else:
                    # Shrank without a marker: keep the new pieces, pad the rewritten history.
                    self.report.rewrites += 1
                    est = sum(estimate_tokens(p.chars, self.cfg) for p in call.inputs)
                    room = P - hidden_tok
                    new_tok = min(est, room)
                    hist = room - new_tok
                    body = ([self._seg(f"{prefix}.rewritten", SegmentKind.PADDING, hist)] if hist > 0 else []) \
                        + self._pieces_to_segments(prefix, call.inputs, new_tok)
                prompt = (hidden_id, *body)
            else:
                growth = P - prev_tokens
                est = sum(estimate_tokens(p.chars, self.cfg) for p in call.inputs) if call.inputs else 0
                prev = built[-1]
                back = min(prev["output_tokens"], max(0, growth - est))
                tail: list[str] = []
                if back > 0:
                    prev["output_segment"] = self._seg(f"{prev['id']}.out", SegmentKind.ASSISTANT_OUTPUT, back)
                    tail.append(prev["output_segment"])
                tail += self._pieces_to_segments(prefix, call.inputs, growth - back)
                prompt = (*prev_prompt, *tail)

            built.append({
                "id": cid, "agent_id": agent_id, "seq": k, "input_segments": prompt,
                "output_tokens": rec.output_tokens, "output_segment": None, "recorded": rec,
                "recorded_start": call.start_ts, "recorded_end": call.end_ts,
                "model": call.model, "context_epoch": epoch, "call": call,
            })
            prev_prompt, prev_tokens = prompt, P
            self.report.calls += 1
            self.report.prompt_tokens += P
            for tu in call.tool_uses:
                if tu.get("name") in SPAWN_TOOLS:
                    spawned.append((tu, cid))

        for b in built:
            self.call_end[b["id"]] = b["recorded_end"]

        # Subagents first, so parent calls can wait on their last call (JOIN).
        sub_last: dict[str, tuple[str, float | None]] = {}   # spawn tool_use_id -> (last call id, end ts)
        for tu, cid in spawned:
            sub = subagents.get(tu["id"])
            if sub is None:
                raise IngestError(f"spawn {tu['id']!r} has no subagent transcript")
            inp = tu.get("input") or {}
            sub_id = sub.agent_id or f"sub-{tu['id']}"
            self.add_agent(sub_id, str(inp.get("subagent_type") or "general-purpose"), sub.parsed,
                           parent_id=agent_id, spawn_tool=tu, spawn_call_id=cid, subagents=subagents)
            if not inp.get("run_in_background"):
                n = len(sub.parsed.calls)
                sub_last[tu["id"]] = (f"{sub_id}/{n - 1}", sub.parsed.calls[-1].end_ts)

        # Gaps, then the LLMCall objects.
        for k, b in enumerate(built):
            call: ApiCall = b.pop("call")
            gaps: list[Gap] = []
            if k == 0 and spawn_call_id is not None:
                gaps.append(self._gap(spawn_call_id, GapKind.SPAWN, call.start_ts,
                                      self.call_end.get(spawn_call_id)))
            elif k > 0:
                prev_end = built[k - 1]["recorded_end"]
                joins = [p for p in call.inputs if p.kind is SegmentKind.TOOL_RESULT and p.tool_use_id in sub_last]
                other_results = [p for p in call.inputs if p.kind is SegmentKind.TOOL_RESULT
                                 and p.tool_use_id not in sub_last]
                has_user = any(p.kind is SegmentKind.USER_PROMPT for p in call.inputs)
                if has_user:
                    gaps.append(self._gap(built[k - 1]["id"], GapKind.HUMAN, call.start_ts, prev_end))
                elif other_results:
                    ts = max((p.ts for p in other_results if p.ts is not None), default=call.start_ts)
                    gaps.append(self._gap(built[k - 1]["id"], GapKind.TOOL, ts, prev_end))
                elif joins:
                    gaps.append(Gap(built[k - 1]["id"], GapKind.OTHER, 0.0))
                else:
                    gaps.append(self._gap(built[k - 1]["id"], GapKind.OTHER, call.start_ts, prev_end))
                for p in joins:
                    last_id, last_end = sub_last[p.tool_use_id]
                    gaps.append(self._gap(last_id, GapKind.JOIN, call.start_ts, last_end))
            b["gaps"] = tuple(gaps)
            self.s.add_llm_call(LLMCall(**b))

        # Tool calls issued by this agent.
        for b in built:
            for tu in parsed.calls[b["seq"]].tool_uses:
                tid = tu["id"]
                seg, rts = self.results.get(tid, (None, None))
                if seg is None:
                    self.report.unanswered_tool_uses += 1
                inp = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                is_spawn = tu.get("name") in SPAWN_TOOLS and tid in subagents
                dur = None
                if rts is not None and b["recorded_end"] is not None:
                    dur = max(0.0, rts - b["recorded_end"])
                self.s.add_tool_call(ToolCall(
                    id=tid, name=str(tu.get("name")), issued_by=b["id"], input=inp,
                    recorded_duration_s=dur, result_segment=seg,
                    spawns_agent=(subagents[tid].agent_id or f"sub-{tid}") if is_spawn else None,
                    background=bool(inp.get("run_in_background")),
                ))

    def _gap(self, on: str, kind: GapKind, start: float | None, prev_end: float | None) -> Gap:
        if start is None or prev_end is None:
            return Gap(on, kind, 0.0)
        g = start - prev_end
        if g < 0:
            self.report.clipped_gaps += 1
            g = 0.0
        return Gap(on, kind, g)


def build_session(session_id: str, main: ParsedTranscript, subagents: dict[str, SubagentInput] | None = None,
                  *, source: str = "", metadata: dict | None = None,
                  config: IngestConfig | None = None) -> tuple[Session, IngestReport]:
    """Build a Session from a main transcript and its subagent transcripts.

    subagents: keyed by the tool_use_id of the Agent/Task call that spawned each one.
    Raises IngestError when a call lacks usage or a spawn has no transcript.
    """
    cfg = config or IngestConfig()
    report = IngestReport()
    session = Session(id=session_id, source=source, metadata=dict(metadata or {}))
    b = _SessionBuilder(session, cfg, report)
    b.add_agent("main", "main", main, subagents=subagents or {})

    report.unresolved_tool_results = sum(1 for tid in b.results if tid not in session.tool_calls)

    # Sanity check: a call can't read more from the cache than it structurally shares
    # with the previous call of the same agent (or, for a first call, its hidden prefix).
    for agent in session.agents.values():
        prev = None
        for lc in session.llm_calls_of(agent.id):
            shared = session.shared_prefix_tokens(prev.input_segments, lc.input_segments) if prev \
                else session.segments[lc.input_segments[0]].tokens
            if lc.recorded and lc.recorded.cache_read_input_tokens > shared + cfg.cache_check_slack:
                report.cache_read_above_structure += 1
            prev = lc

    session.metadata.setdefault("claude_code_version", main.version)
    session.metadata.setdefault("cwd", main.cwd)
    session.metadata["ingest"] = report.as_dict()
    return session, report
