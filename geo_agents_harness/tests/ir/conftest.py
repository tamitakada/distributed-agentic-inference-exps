"""A small hand-built session used across IR tests.

Timeline (main agent M, subagent X spawned by M's Agent tool call):

  m0: [sys, tools, u0]                         -> emits Bash tool_use t_bash
  m1: [sys, tools, u0, a0, r_bash]             -> emits Agent tool_use t_agent (spawns X)
      x0: [xsys, xtask]                        -> emits Grep tool_use t_grep
      x1: [xsys, xtask, xa0, r_grep]           -> final subagent answer
  m2: [sys, tools, u0, a0, r_bash, a1, r_agent] -> ends turn
  (human thinks 40s)
  m3: [..., a2, u1]                            -> final
"""

import pytest

from replay.ir import (
    Agent, Gap, GapKind, LLMCall, Segment, SegmentKind, Session, ToolCall, LLMCallRecord,
)

F, W = SegmentKind.FRESH, SegmentKind.WARM


@pytest.fixture
def session() -> Session:
    s = Session(id="sess-1", source="test")
    for sid, kind, tok in [
        ("sys", W, 3000),
        ("tools", W, 9000),
        ("u0", F, 120),
        ("a0", F, 80),
        ("r_bash", F, 400),
        ("a1", F, 60),
        ("r_agent", F, 500),
        ("a2", F, 300),
        ("u1", F, 40),
        ("a3", F, 200),
        ("xsys", W, 1500),
        ("xtask", F, 90),
        ("xa0", F, 50),
        ("r_grep", F, 2000),
        ("xa1", F, 450),
    ]:
        s.add_segment(Segment(sid, kind, tok))

    s.add_agent(Agent("M", "main"))
    s.add_agent(Agent("X", "Explore", parent_id="M", spawned_by_tool_call="t_agent"))

    base = ("sys", "tools", "u0")
    s.add_llm_call(LLMCall("m0", "M", 0, base, output_tokens=150,
                          recorded=LLMCallRecord(120, 0, 12000, 150), recorded_start=100.0, recorded_end=103.0))
    s.add_llm_call(LLMCall("m1", "M", 1, base + ("a0", "r_bash"), 90,
                          gaps=(Gap("m0", GapKind.TOOL, 1.2),),
                          recorded=LLMCallRecord(0, 12120, 480, 90), recorded_start=104.2, recorded_end=106.0))
    s.add_llm_call(LLMCall("x0", "X", 0, ("xsys", "xtask"), 50,
                          gaps=(Gap("m1", GapKind.SPAWN, 0.05),),
                          recorded=LLMCallRecord(90, 0, 1500, 50), recorded_start=106.05, recorded_end=107.0))
    s.add_llm_call(LLMCall("x1", "X", 1, ("xsys", "xtask", "xa0", "r_grep"), 450,
                          gaps=(Gap("x0", GapKind.TOOL, 0.3),),
                          recorded=LLMCallRecord(0, 1590, 2050, 450), recorded_start=107.3, recorded_end=112.0))
    s.add_llm_call(LLMCall("m2", "M", 2, base + ("a0", "r_bash", "a1", "r_agent"), 300,
                          gaps=(Gap("x1", GapKind.JOIN, 0.1),),
                          recorded=LLMCallRecord(0, 12600, 560, 300), recorded_start=112.1, recorded_end=118.0))
    s.add_llm_call(LLMCall("m3", "M", 3, base + ("a0", "r_bash", "a1", "r_agent", "a2", "u1"), 200,
                          gaps=(Gap("m2", GapKind.HUMAN, 40.0),),
                          recorded=LLMCallRecord(40, 13160, 300, 200), recorded_start=158.0, recorded_end=161.0))

    s.add_tool_call(ToolCall("t_bash", "Bash", "m0", {"command": "ls"}, 1.2))
    s.add_tool_call(ToolCall("t_agent", "Agent", "m1", {"subagent_type": "Explore"}, 6.0,
                             spawns_agent="X"))
    s.add_tool_call(ToolCall("t_grep", "Grep", "x0", {"pattern": "foo"}, 0.3))
    return s
