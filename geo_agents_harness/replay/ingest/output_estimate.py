"""Estimates of subagent output tokens, where the transcript's count isn't final.

Claude Code usually records a subagent call's usage at the start of streaming,
so its output_tokens isn't final. A call with a ``stop_reason`` keeps its
count, and a subagent's last call takes the count from the parent's tool
result. Every other subagent call is estimated:

  (a) when the next call's prompt grew from this one's: the growth, minus the
      next call's new content counted with ctok (an offline reconstruction of
      Claude's tokenizer), minus a per-piece message-wrapper overhead; else
  (b) ctok's count of the call's visible output, a lower bound since
      transcripts hold summarized thinking.

The overhead is fitted per session on the main agent's tool-loop steps, where
output counts are final: the median of (growth - output - counted content) per
new piece. An estimate is never below the recorded (partial) count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import ctok

from ..ir import LLMCallRecord
from .transcript import (
    ContentKind, USAGE_FIELDS, call_record, compacted, content_pieces, has_stop_reason, has_tool_reference,
    message, new_content, visible_output,
)

# Size stand-in for an image block when counting new content. Transcripts don't
# keep image dimensions, and Claude's image cost is about (width x height) / 750
# tokens, so a fixed size is assumed.
IMAGE_TOKENS = 1600

# Model name -> Claude tokenizer generation, as ctok names them.
MODEL_VERSION = re.compile(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:[-.](\d{1,2})(?!\d))?")


def tokenizer_version(model: str | None) -> str | None:
    """The ctok tokenizer version for a Claude model name, or None if the name
    doesn't identify a Claude version (e.g. an internal code name)."""
    match = MODEL_VERSION.search(model or "")
    if match is None:
        return None

    version = float(f"{match.group(1)}.{match.group(2) or 0}")
    if version < 4.7:
        return "3.0"

    if version < 4.8:
        return "4.7"

    return "4.8"


def counted_content(input_lines: list[dict], version: str) -> tuple[int, int] | None:
    """(tokens, pieces) of a call's new content, counted with ctok, or None when
    it holds a tool_reference (a tool definition the transcript doesn't include)."""
    if any(has_tool_reference(line) for line in input_lines):
        return None

    pieces = content_pieces(input_lines)
    tokens = sum(ctok.token_count(text, version) + images * IMAGE_TOKENS for _, text, images, _, _ in pieces)
    return tokens, len(pieces)


# --------------------------------------------------------------------------- the overhead fit

@dataclass(frozen=True)
class ToolLoopStep:
    """A main-agent call followed by a call that extends its context with tool results only.

    The main agent's output_tokens is final, so these steps are where the subagent
    output estimate can be fitted and checked.
    """

    call: int               # index of the first call among the transcript's calls
    output_tokens: int      # the first call's recorded (final) output
    growth: int             # next prompt - this prompt
    content_tokens: int     # the next call's new content, counted with ctok
    pieces: int             # number of new content pieces
    version: str            # ctok tokenizer version of the first call's model


def tool_loop_steps(calls: list[tuple[list[dict], list[dict]]]) -> list[ToolLoopStep]:
    """The main agent's tool-loop steps: no user prompt or compaction in between,
    growth >= 0, and content ctok can count.

    calls: the main agent's LLM calls, from transcript.split_calls().
    """
    steps = []
    for k in range(len(calls) - 1):
        (_, out), (next_inp, next_out) = calls[k], calls[k + 1]
        record, next_record = call_record(out), call_record(next_out)
        growth = next_record.prompt_tokens - record.prompt_tokens
        user_prompt = any(kind is ContentKind.USER_PROMPT for kind, _, _ in new_content(next_inp))
        if compacted(next_inp) or user_prompt or growth < 0:
            continue

        version = tokenizer_version(message(out[0]).get("model"))
        counted = counted_content(next_inp, version)
        if counted is None:
            continue

        tokens, pieces = counted
        steps.append(ToolLoopStep(k, record.output_tokens, growth, tokens, pieces, version))

    return steps


def fit_overhead(steps: list[ToolLoopStep]) -> float:
    """Message-wrapper tokens per new piece: the median of (growth - output - content) / pieces."""
    if not steps:
        return 0.0

    per_piece = sorted((s.growth - s.output_tokens - s.content_tokens) / max(1, s.pieces) for s in steps)
    return per_piece[len(per_piece) // 2]


def growth_estimate(growth: int, content_tokens: int, pieces: int, overhead: float) -> int:
    """Estimate (a) of a call's output: what the next prompt gained beyond its new content."""
    return round(growth - content_tokens - overhead * pieces)


def wrapper_overhead(calls: list[tuple[list[dict], list[dict]]]) -> tuple[float, int]:
    """(tokens per new piece, steps used) fitted on the main agent's tool-loop steps.

    With no steps the overhead is 0; with few it is noisier. Neither rejects the
    session: per-call estimates are meant to be read in aggregate.
    """
    steps = tool_loop_steps(calls)
    return fit_overhead(steps), len(steps)


# --------------------------------------------------------------------------- subagent calls

def final_output(record: LLMCallRecord, final_usage: object) -> int | None:
    """The output count the parent's tool result gives for a subagent's last
    call, if that usage describes the same call (its prompt matches)."""
    if not isinstance(final_usage, dict) or not isinstance(final_usage.get("output_tokens"), int):
        return None

    if sum(final_usage.get(f) or 0 for f in USAGE_FIELDS[:3]) != record.prompt_tokens:
        return None

    return final_usage["output_tokens"]


def needs_estimate(k: int, calls: list[tuple[list[dict], list[dict]]], final_usage: object) -> bool:
    """A subagent call whose recorded output count isn't final and has no stand-in."""
    out = calls[k][1]
    if has_stop_reason(out):
        return False

    return not (k == len(calls) - 1 and final_output(call_record(out), final_usage) is not None)


def subagent_outputs(calls: list[tuple[list[dict], list[dict]]], records: list[LLMCallRecord],
                     appends: list[bool], final_usage: object, overhead: float) -> tuple[list[int], list[bool]]:
    """Output tokens for a subagent's calls, and which of them are estimates.

    appends[k]: call k's prompt grew from call k-1's (no compaction in between).
    """
    outputs = []
    estimated = []
    last = len(calls) - 1
    for k, record in enumerate(records):
        if not needs_estimate(k, calls, final_usage):
            final = final_output(record, final_usage) if k == last else None
            outputs.append(record.output_tokens if final is None else final)
            estimated.append(False)
            continue

        version = tokenizer_version(message(calls[k][1][0]).get("model"))
        guess = 0
        counted = counted_content(calls[k + 1][0], version) if k < last and appends[k + 1] else None
        if counted is not None:
            tokens, pieces = counted
            guess = growth_estimate(records[k + 1].prompt_tokens - record.prompt_tokens, tokens, pieces, overhead)

        if guess <= 0:
            guess = ctok.token_count(visible_output(calls[k][1]), version)

        outputs.append(max(1, record.output_tokens, guess))
        estimated.append(True)

    return outputs, estimated
