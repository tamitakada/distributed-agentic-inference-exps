"""Output-token estimators.

Claude Code records a subagent call's usage at the start of streaming, so its `output_tokens`
is partial (often 1-9). The replay needs each call's real output length (it sets decode time).

The default estimator wraps kvmig.subagent_output (the geo_agents_harness method, integrated
unchanged). This file only assembles that module's inputs from the parsed transcript:

  per session (prepare):  wrapper overhead = fit_wrapper_overhead() on main-agent tool-loop steps
                          (main call has a stop_reason, next call's new input is only tool
                          results, no compaction, growth >= 0, every piece countable)
  per call:               model, recorded output_tokens, visible output (text + thinking text +
                          tool_use inputs as JSON), and from the next call of the same agent:
                          prompt growth, new content pieces, image count

Estimator protocol (to plug in your own with --output-estimator module:function):
  fn(call: dict) -> int | None          None = use kvmig's fallback
  fn.prepare(sess) -> dict  (optional)  run once per session; result arrives as call["session_ctx"]
"""
from __future__ import annotations

import sys

from .trace import next_call_content


def _so():
    try:
        from . import subagent_output
    except ImportError as e:   # ctok missing or Python < 3.12
        raise SystemExit("the subagent output estimator needs `pip install ctok` (Python >= 3.12): "
                         f"{e}") from e
    return subagent_output


def prepare(sess) -> dict:
    """Fit the per-piece message-wrapper overhead on this session's main-agent tool-loop steps."""
    so = _so()
    A = sess.agents.get("main")
    steps, skipped = [], 0
    if A is None:
        return {"wrapper_overhead": 0.0, "fit_steps": 0}
    for j, c in enumerate(A.calls[:-1]):
        if not c.stop_reason:                      # output count not final
            continue
        nc = next_call_content(A, j)
        if nc["growth"] is None or nc["pieces"] is None or nc["user_prompt"] or not nc["pieces"]:
            continue
        try:
            version = so.tokenizer_version(c.model)
        except ValueError:
            skipped += 1
            continue
        content = so.count_content(nc["pieces"], nc["images"], version)
        steps.append((nc["growth"], c.recorded_output, content, len(nc["pieces"])))
    overhead = so.fit_wrapper_overhead(steps)
    print(f"[estimator] wrapper overhead {overhead:.2f} tokens/piece fitted on {len(steps)} main-agent "
          f"tool-loop steps" + (f" ({skipped} skipped: non-Claude model name)" if skipped else ""),
          file=sys.stderr)
    return {"wrapper_overhead": overhead, "fit_steps": len(steps)}


def estimate_subagent_output_tokens(call: dict) -> int | None:
    """Estimated final output tokens of one call (unscaled), via kvmig.subagent_output."""
    so = _so()
    ctx = call.get("session_ctx") or {}
    try:
        return so.estimate_subagent_output(
            call["model"], int(call["recorded_output_tokens"] or 0), call["visible_output"],
            next_prompt_growth=call["next_prompt_growth"],
            next_content_pieces=call["next_content_pieces"],
            next_content_images=call["next_content_images"],
            wrapper_overhead=ctx.get("wrapper_overhead", 0.0))
    except ValueError:          # model name that doesn't identify a Claude version
        return None


estimate_subagent_output_tokens.prepare = prepare
