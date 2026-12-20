"""Output-token estimators.

The `output_tokens` that Claude Code writes for subagent calls are unreliable. They are often
streaming snapshots taken at the first content block (values like 1-9) rather than the final count.
The replay needs each call's real output length, because that sets decode time and therefore the
session's timeline.

Fill in `estimate_subagent_output_tokens` with your estimator. It is called once per LLM call of
every subagent (or of every agent, with `--estimate-output all`). Return an int (tokens, unscaled:
--scale is applied afterwards), or None to use the fallback: max(recorded output_tokens, visible
output tokens counted with the replay tokenizer).

Use a different function without editing this file:  --output-estimator mymodule:myfunc
"""
from __future__ import annotations


def estimate_subagent_output_tokens(call: dict) -> int | None:
    """Estimate the true output token count of one subagent LLM call.

    `call` contains:
      session_id, agent_id, is_subagent, subagent_type, model, parent
      call_idx, n_calls                      position of this call within the agent
      recorded_usage                         the raw usage dict from the transcript (may be partial)
      recorded_output_tokens                 usage.output_tokens as recorded (unreliable for subagents)
      input_tokens_total                     input + cache_creation + cache_read tokens
      output_blocks                          [{"kind": assistant_text|tool_use|thinking, "text", "tool"}]
                                             thinking text may be empty/redacted even when thinking happened
      visible_output_tokens                  tokens of the visible output blocks (replay tokenizer)
      tokenizer                              which tokenizer produced visible_output_tokens
      has_thinking                           a thinking block is present
      t_req, t_first, t_end                  unix seconds: request sent (approx.), first and last line written

    Return: estimated output tokens (int), or None for the fallback.
    """
    # TODO: plug in your estimator here.
    return None
