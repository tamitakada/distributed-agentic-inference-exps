"""Pure transformations on sessions. Every function returns a new Session."""

from __future__ import annotations

import math
from dataclasses import replace

from .model import Session, LLMCallRecord


def _scale(n: int, factor: float, min_tokens: int) -> int:
    if n == 0: return 0

    # + 0.5 ensures n * factor is always rounded up (e.g. 2.1 -> 2, but 2.5 -> 3)
    return max(min_tokens, math.floor(n * factor + 0.5))


def scale_tokens(session: Session,
                 input_scale: float = 1.0,
                 output_scale: float | None = None,
                 *,
                 min_tokens: int = 1) -> Session:
    
    """Scale token counts so a session fits on smaller hardware.

    * Every segment is scaled independently and rounded, with non-empty
      segments kept at >= ``min_tokens``.
    * ``output_tokens`` uses ``output_scale`` (defaults to ``input_scale``).
    * Recorded usage is scaled the same way, so recorded and replayed numbers
      stay comparable. A scaled prompt's segment total can differ from its
      scaled recorded total by up to about ``len(input_segments) / 2`` from
      rounding, or more when ``min_tokens`` inflates tiny segments. Compare
      *ratios* (hit rate) when that matters.

    The scale factors are stored in ``metadata["token_scale"]`` (multiplied in
    if the session was already scaled).
    """
    if input_scale <= 0:
        raise ValueError("input_scale must be > 0")
    
    output_scale = input_scale if output_scale is None else output_scale
    if output_scale <= 0:
        raise ValueError("output_scale must be > 0")

    out = Session(id=session.id,
                  source=session.source,
                  agents=dict(session.agents),
                  tool_calls=dict(session.tool_calls),
                  metadata=dict(session.metadata))
    for seg in session.segments.values():
        out.segments[seg.id] = replace(seg, tokens=_scale(seg.tokens, input_scale, min_tokens))

    for r in session.llm_calls.values():
        rec = r.recorded
        if rec is not None:
            rec = LLMCallRecord(
                input_tokens=_scale(rec.input_tokens, input_scale, 0),
                cache_read_input_tokens=_scale(rec.cache_read_input_tokens, input_scale, 0),
                cache_creation_input_tokens=_scale(rec.cache_creation_input_tokens, input_scale, 0),
                output_tokens=_scale(rec.output_tokens, output_scale, 0))
        out.llm_calls[r.id] = replace(
            r,
            output_tokens=_scale(r.output_tokens, output_scale, min_tokens),
            recorded=rec)

    prev = session.metadata.get("token_scale", {"input": 1.0, "output": 1.0})
    out.metadata["token_scale"] = {
        "input": prev["input"] * input_scale,
        "output": prev["output"] * output_scale,
    }
    return out
