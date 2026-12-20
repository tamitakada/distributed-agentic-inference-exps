"""Estimate a Claude Code subagent call's output tokens when the trace's count isn't final.

Claude Code usually records a subagent call's usage at the start of streaming,
so its output_tokens is a partial count. This module estimates the final count
the same way the geo_agents_harness ingest does:

  (a) from the next call: the next call's prompt growth, minus its new content
      counted with ctok, minus a per-piece message-wrapper overhead;
  (b) otherwise, or when (a) comes out <= 0: ctok's count of the call's visible
      output (text, thinking text, tool_use inputs as JSON). This is a lower
      bound, since transcripts hold summarized or omitted thinking.

The result is never below the recorded (partial) count, nor below 1.

The wrapper overhead is fitted per session on main-agent tool-loop steps, where
output counts are final (see fit_wrapper_overhead).

Requires: pip install ctok   (Python >= 3.12)

[kvmig] Integrated unchanged; the inputs are assembled from parsed transcripts in
kvmig/estimators.py.
"""

import re

import ctok

# Size stand-in for an image when counting new content. Transcripts don't keep
# image dimensions, so this is an assumed fixed size.
IMAGE_TOKENS = 1600

MODEL_VERSION = re.compile(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:[-.](\d{1,2})(?!\d))?")


def tokenizer_version(model: str) -> str:
    """The ctok tokenizer version for a Claude model name, e.g. "claude-opus-4-6" -> "3.0"."""
    match = MODEL_VERSION.search(model or "")
    if match is None:
        raise ValueError(f"model {model!r} doesn't identify a Claude version")

    version = float(f"{match.group(1)}.{match.group(2) or 0}")
    if version < 4.7:
        return "3.0"

    if version < 4.8:
        return "4.7"

    return "4.8"


def count_content(pieces: list[str], images: int, version: str) -> int:
    """Tokens of a call's new content: each piece's text counted with ctok, plus images."""
    return sum(ctok.token_count(text, version) for text in pieces) + images * IMAGE_TOKENS


def fit_wrapper_overhead(steps: list[tuple[int, int, int, int]]) -> float:
    """Message-wrapper tokens per new content piece, fitted on main-agent tool-loop steps.

    steps: one (growth, output_tokens, content_tokens, pieces) per step, where
      growth          next call's prompt tokens - this call's prompt tokens
      output_tokens   this call's output_tokens (final: the call has a stop_reason)
      content_tokens  the next call's new content counted with count_content()
      pieces          number of new content pieces in the next call

    Use only steps where the next call's new input is tool results (no user
    prompt), there is no compaction in between, growth >= 0, and the content can
    be counted (e.g. no tool_reference blocks). Prompt tokens are
    input_tokens + cache_read_input_tokens + cache_creation_input_tokens.

    Returns the median of (growth - output - content) / pieces, or 0.0 with no steps.
    """
    if not steps:
        return 0.0

    per_piece = sorted((growth - output - content) / max(1, pieces) for growth, output, content, pieces in steps)
    return per_piece[len(per_piece) // 2]


def estimate_subagent_output(model: str, recorded_output_tokens: int, visible_output: str, *,
                             next_prompt_growth: int | None = None,
                             next_content_pieces: list[str] | None = None,
                             next_content_images: int = 0,
                             wrapper_overhead: float = 0.0) -> int:
    """Estimated output_tokens of one subagent call.

    Required:
      model                    the call's model name, e.g. "claude-sonnet-4-5"
      recorded_output_tokens   the call's recorded (partial) output_tokens
      visible_output           what the call visibly generated: its text, thinking
                               text and tool_use inputs (as JSON), concatenated

    For estimate (a), pass all of these; leave them out to use (b) only:
      next_prompt_growth       next call's prompt tokens - this call's prompt tokens
                               (prompt = input + cache_read + cache_creation tokens).
                               Pass it only if the next call's prompt extends this
                               one's: no compaction in between and growth >= 0.
      next_content_pieces      the text of each new content piece in the next call's
                               input: each tool_result, each user text block, each
                               attachment (an image block on its own is a piece
                               with text ""). Leave None if any piece can't be
                               counted (e.g. a tool_reference block).
      next_content_images      number of images among the next call's new content,
                               including images inside tool results
      wrapper_overhead         from fit_wrapper_overhead() on the same session
    """
    version = tokenizer_version(model)
    guess = 0
    if next_prompt_growth is not None and next_content_pieces is not None:
        content = count_content(next_content_pieces, next_content_images, version)
        pieces = len(next_content_pieces)
        guess = round(next_prompt_growth - content - wrapper_overhead * pieces)

    if guess <= 0:
        guess = ctok.token_count(visible_output, version)

    return max(1, recorded_output_tokens, guess)


if __name__ == "__main__":
    overhead = fit_wrapper_overhead([(1500, 300, 1100, 3), (900, 200, 600, 3), (2400, 500, 1800, 3)])
    print("fitted overhead per piece:", overhead)
    print("(a):", estimate_subagent_output("claude-sonnet-4-5", 3, "Let me grep for it.",
                                           next_prompt_growth=1200,
                                           next_content_pieces=["match: src/app.py:12 def main()"],
                                           wrapper_overhead=overhead))
    print("(b):", estimate_subagent_output("claude-sonnet-4-5", 3, "Let me grep for it."))
