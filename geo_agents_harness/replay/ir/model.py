"""Core intermediate representation (IR) for replaying agent sessions.

A session is compiled into a dependency DAG of LLM requests. The IR is
deliberately independent of any trace format (ingest builds it) and of any
serving engine (tokens/engine consume it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator


class SegmentKind(str, Enum):
    """Context segment type enum definition"""

    SYSTEM_PROMPT       = "system_prompt"           # hidden system prompt (main agent or subagent type)
    TOOL_SCHEMAS        = "tool_schemas"            # tool definitions, also hidden from transcripts
    USER_PROMPT         = "user_prompt"
    ASSISTANT_OUTPUT    = "assistant_output"        # what a request's output contributes to later context
    TOOL_RESULT         = "tool_result"
    COMPACTION_SUMMARY  = "compaction_summary" 
    INJECTED            = "injected"                # prompt tokens that were not received in the initial user prompt; e.g. user interruption, project context, skill lists, etc.   
    PADDING             = "padding"                 # reconciliation filler so totals match recorded usage
    WARM                = "warm"                    # cached before the session started (e.g. by earlier sessions); the replay pre-loads it


class GapKind(str, Enum):
    """Idle segment type enum definition"""

    HUMAN               = "human"                   # user think/typing time before a new prompt
    TOOL                = "tool"                    # tool execution between tool_use and the follow-up request
    SPAWN               = "spawn"                   # gap between parent emitted an Agent/Task tool_use & subagent's first request
    JOIN                = "join"                    # gap between subagent finished & parent may continue
    OTHER               = "other"                   # harness overhead or unexplained delay


class SandboxKind(str, Enum):
    """Isolation level of agent sandbox (tool execution environment)"""

    SHARED              = "shared"                  # uses the session's sandbox/working directory (Claude Code default)
    WORKTREE            = "worktree"                # own git worktree


@dataclass(frozen=True)
class Segment:
    """A segment or block of context (input prompt of an LLM call)"""
    
    id                  : str
    kind                : SegmentKind
    tokens              : int
    
    # Segments with the same share_key get identical synthetic token ids across
    # sessions (e.g. one Claude Code system prompt version). None = unique to
    # this session. Affects prefix caching behavior in vLLM.
    share_key           : str | None = None


@dataclass(frozen=True)
class Gap:
    """Gap instance with duration and type : GapKind"""

    on                  : str                       # id of the request that must complete first
    kind                : GapKind
    gap_s               : float                     # recorded delay after `on` completes before this request may start


@dataclass(frozen=True)
class LLMCallRecord:
    """Metrics of 1 LLM call as recorded in trace"""

    input_tokens                : int               # uncached prompt tokens that remained uncached after call
    cache_read_input_tokens     : int               # cached prompt tokens
    cache_creation_input_tokens : int               # uncached prompt tokens that were cached after call
    output_tokens               : int               # generated tokens

    @property
    def prompt_tokens(self) -> int:
        """n total prompt tokens, both cached and uncached"""
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens


@dataclass(frozen=True)
class ToolCall:
    """Tool call representation"""

    id                  : str                                               # tool_use_id from the trace
    name                : str
    issued_by           : str                                               # issuer request id
    input               : dict[str, Any]    = field(default_factory=dict)
    recorded_duration_s : float | None      = None
    result_segment      : str | None        = None                          # segment holding the tool_result in later context
    spawns_agent        : str | None        = None                          # agent id, for Agent/Task tool calls
    background          : bool              = False


@dataclass(frozen=True)
class LLMCall:
    """Single LLM call representation"""

    id                  : str
    agent_id            : str                           # issuing agent id
    seq                 : int                           # 0-based call order within its agent
    input_segments      : tuple[str, ...]               # seq of segment ids forming call prompt
    output_tokens       : int                           # num tokens to decode
    output_segment      : str | None            = None  # segment id of output      
    gaps                : tuple[Gap, ...]       = ()    # seq of gaps the call must wait on before start
    recorded            : LLMCallRecord | None  = None  # metrics of call from trace
    recorded_start      : float | None          = None  # epoch seconds (best estimate)
    recorded_end        : float | None          = None
    model               : str | None            = None
    context_epoch       : int                   = 0     # incremented after each compaction
    output_estimated    : bool                  = False # output_tokens estimated: the trace's count isn't final


@dataclass(frozen=True)
class Agent:
    """Single agent representation"""

    id                  : str
    role                : str                                 # "main" or a subagent type, e.g. "Explore"
    parent_id           : str | None    = None
    spawned_by_tool_call: str | None    = None
    model               : str | None    = None
    isolation           : SandboxKind   = SandboxKind.SHARED


@dataclass
class Session:
    id                  : str
    source              : str = ""                          # e.g. "swe-chat"
    segments            : dict[str, Segment]    = field(default_factory=dict)
    agents              : dict[str, Agent]      = field(default_factory=dict)
    llm_calls           : dict[str, LLMCall]    = field(default_factory=dict)
    tool_calls          : dict[str, ToolCall]   = field(default_factory=dict)
    metadata            : dict[str, Any]        = field(default_factory=dict)

    # ---- construction helpers (fail fast on duplicate ids) -------------------

    def add_segment(self, seg: Segment) -> Segment:
        _put(self.segments, seg.id, seg, "segment")
        return seg

    def add_agent(self, agent: Agent) -> Agent:
        _put(self.agents, agent.id, agent, "agent")
        return agent

    def add_llm_call(self, lc: LLMCall) -> LLMCall:
        _put(self.llm_calls, lc.id, lc, "llm call")
        return lc

    def add_tool_call(self, tc: ToolCall) -> ToolCall:
        _put(self.tool_calls, tc.id, tc, "tool call")
        return tc

    # ---- queries -------------------------------------------------------------

    def prompt_tokens(self, call_id: str) -> int:
        """Total prompt tokens for an LLM call, summed over its segments."""
        return sum(self.segments[s].tokens for s in self.llm_calls[call_id].input_segments)

    def llm_calls_of(self, agent_id: str) -> list[LLMCall]:
        """List of LLM calls issued to a given agent during this session, ordered from earliest invocation first"""
        return sorted((lc for lc in self.llm_calls.values() if lc.agent_id == agent_id), 
                      key=lambda lc: lc.seq)

    def roots(self) -> list[LLMCall]:
        """LLMCalls with no dependencies (session entry points)."""
        return [lc for lc in self.llm_calls.values() if not lc.gaps]

    def children(self) -> dict[str, list[str]]:
        """Map LLM call id -> ids of LLM calls that depend on it."""
        out: dict[str, list[str]] = {cid: [] for cid in self.llm_calls}
        for lc in self.llm_calls.values():
            for g in lc.gaps:
                if g.on in out:
                    out[g.on].append(lc.id)
        return out

    def topological_order(self) -> list[str]:
        """Kahn's algorithm; ties broken by recorded_start, then insertion order.

        Raises ValueError on a cycle or a dangling dependency.
        """
        order_key = {rid: i for i, rid in enumerate(self.llm_calls)}
        indeg: dict[str, int] = {}
        for r in self.llm_calls.values():
            for d in r.gaps:
                if d.on not in self.llm_calls:
                    raise ValueError(f"LLM call {r.id!r} depends on unknown call {d.on!r}")
            indeg[r.id] = len({d.on for d in r.gaps})
        kids = self.children()

        def key(rid: str) -> tuple[float, int]:
            start = self.llm_calls[rid].recorded_start
            return (start if start is not None else float("inf"), order_key[rid])

        ready = sorted((rid for rid, n in indeg.items() if n == 0), key=key)
        out: list[str] = []
        while ready:
            rid = ready.pop(0)
            out.append(rid)
            for child in set(kids[rid]):
                indeg[child] -= 1
                if indeg[child] == 0:
                    ready.append(child)
            ready.sort(key=key)
        if len(out) != len(self.llm_calls):
            stuck = sorted(set(self.llm_calls) - set(out))
            raise ValueError(f"dependency cycle among llm_calls: {stuck[:10]}")
        return out

    def t0(self) -> float | None:
        """Earliest recorded start, used as the session's time origin."""
        starts = [r.recorded_start for r in self.llm_calls.values() if r.recorded_start is not None]
        return min(starts) if starts else None

    def iter_shared_prefix_pairs(self) -> Iterator[tuple[str, str, int]]:
        """For each llm call, the earlier llm call (topological order) in the same
        session sharing the longest segment prefix with it, and that prefix
        length in tokens. LLMCalls that share nothing are skipped.

        This only describes structure. Whether that prefix would actually be
        cached depends on TTLs and capacity, which the kv module decides.
        """
        seen: list[str] = []
        for rid in self.topological_order():
            segs = self.llm_calls[rid].input_segments
            best_id, best_tok = None, 0
            for prev in seen:
                tok = self.shared_prefix_tokens(segs, self.llm_calls[prev].input_segments)
                if tok > best_tok:
                    best_id, best_tok = prev, tok
            if best_id is not None:
                yield rid, best_id, best_tok
            seen.append(rid)

    def shared_prefix_tokens(self, a: tuple[str, ...], b: tuple[str, ...]) -> int:
        """Count shared prefix tokens amongst segment id lists [a] and [b]"""
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += self.segments[x].tokens
        return n


def _put(d: dict, key: str, value: Any, what: str) -> None:
    if key in d:
        raise ValueError(f"duplicate {what} id {key!r}")
    d[key] = value
