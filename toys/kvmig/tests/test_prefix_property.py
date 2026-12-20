"""Invariant the replay depends on: context(j+1) starts with context(j) + output(j), at any scale,
and subagents' system prompts share exactly `shared_len` leading tokens with the parent's."""
import sys

from kvmig.trace import parse_session
from kvmig.workload import Tok, build_workload

paths = sys.argv[1:]
sess = parse_session(paths)
tok = Tok("bytes")
for mode, s in [(m, x) for m in ("usage", "text") for x in (1.0, 0.5, 0.1, 0.01)]:
    wl = build_workload(sess, tok, s, mode=mode)
    for aid, A in wl.agents.items():
        for c, n in zip(A.calls, A.calls[1:]):
            P, S = A.prompt(n), A.shadow(c)
            assert P[:len(S)] == S, f"prefix broken: {aid} call {c.idx} scale {s}"
            assert A.prompt(c) == S[:c.prompt_len]
        if A.shared_len:
            main = wl.agents["main"].system
            assert A.system[:A.shared_len] == main[:A.shared_len], f"shared prefix broken: {aid}"
    print(f"{mode} scale {s}: OK, max prompt {wl.max_prompt()} tokens")
