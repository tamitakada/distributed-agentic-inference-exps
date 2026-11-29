"""Compaction policies implemented as OpenHands condensers.

All three subclass OpenHands' `LLMSummarizingCondenser`, take a `View` and return an
OpenHands `Condensation` event, so they can be dropped into an OpenHands `Agent`. For this
benchmark they ignore triggers: `condensation_requirement` always returns HARD, so a single
call to `condense()` compacts the entire session.

Policies
--------
summarize_all   (policy 1) Summarize every event after the system prompt; nothing kept.
                Summarizer input: OpenHands' separate summarization prompt.
head_tail       (policy 2) OpenHands default: keep the first `keep_first` events and the
                last `keep_last` events, summarize the middle. Boundaries respect
                OpenHands' manipulation indices (tool call/result pairs are atomic).
                Summarizer input: OpenHands' separate summarization prompt.
prefix_append   (policy 3) Send the agent's exact context (system prompt, tools, full
                history) with the summarization instruction appended as a final user
                message, so the agent's prefix cache can be reused. Post-compaction
                context = system prompt + summary.

Soft budget (the former "policy 4") is the `summary_token_budget` parameter on every
policy: when set, a length-limit sentence is appended to the summarization instruction.

The summarization rules are OpenHands' own `summarizing_system.j2` in every policy, so the
policies differ only in what the summarizer sees and what is kept afterwards.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, PrivateAttr

from openhands.sdk.context.condenser.base import (
    CondensationRequirement,
    NoCondensationAvailableException,
)
from openhands.sdk.context.condenser.llm_summarizing_condenser import (
    LLMSummarizingCondenser,
    _leading_system_prompt_index,
)
from openhands.sdk.context.prompts import render_template
from openhands.sdk.context.view import View
from openhands.sdk.event.condenser import Condensation
from openhands.sdk.event.llm_convertible import SystemPromptEvent
from openhands.sdk.llm import LLM, Message, TextContent

from .render import chat_digest, events_to_chat, full_event_string, messages_to_chat
from .vllm_client import CallResult, TokenizeError, VLLMClient, longest_common_prefix

import openhands.sdk.context.condenser as _cond_pkg

OH_PROMPT_DIR = os.path.join(os.path.dirname(_cond_pkg.__file__), "prompts")

PREFIX_PREAMBLE = (
    "The conversation history above is about to be cleared to free up context. "
    "Write a state summary of the ENTIRE conversation so far, so that you can continue "
    "the task from the summary alone. Do not call any tools; respond only with the "
    "summary.\n\nFollow these rules for the summary:\n\n"
)


def budget_clause(n: int) -> str:
    return (
        f"\n\nLENGTH LIMIT: Use at most {n} tokens for the summary. This limit applies to "
        f"the summary itself, not to any reasoning before it."
    )


def oh_rules_text() -> str:
    return render_template(OH_PROMPT_DIR, "summarizing_system.j2")


# --------------------------------------------------------------------------------------
# Backend: all measured LLM traffic goes through here
# --------------------------------------------------------------------------------------

@dataclass
class SummarizerBackend:
    client: VLLMClient
    max_output_tokens: int = 32768
    min_headroom: int = 1024
    sampling: dict[str, Any] | None = None
    preserve_thinking: bool = True
    warmup_prefix: bool = True  # simulate the agent having just processed the history

    def template_kwargs(self, enable_thinking: bool) -> dict[str, Any]:
        return {"enable_thinking": enable_thinking, "preserve_thinking": self.preserve_thinking}

    def summarize_separate(self, messages: list[dict], enable_thinking: bool) -> dict[str, Any]:
        tk = self.template_kwargs(enable_thinking)
        call = self.client.chat(
            messages, template_kwargs=tk, max_output_tokens=self.max_output_tokens,
            min_headroom=self.min_headroom, sampling=self.sampling,
        )
        return {"call": call, "template_kwargs": tk, "request_digest": chat_digest(messages)}

    def summarize_prefix(
        self, history: list[dict], tools: list[dict], instruction: str, enable_thinking: bool
    ) -> dict[str, Any]:
        tk = self.template_kwargs(enable_thinking)
        request = history + [{"role": "user", "content": instruction}]
        trace: dict[str, Any] = {"template_kwargs": tk, "request_digest": chat_digest(request)}

        # Token-level check that the summarization prompt really extends the agent prompt.
        try:
            warm_ids = self.client.tokenize_chat(history, tools, True, tk, return_tokens=True)
            req_ids = self.client.tokenize_chat(request, tools, True, tk, return_tokens=True)
        except TokenizeError as e:
            status = "skipped_context_overflow" if e.is_context_overflow else "error"
            trace["call"] = CallResult(status=status, error=str(e))
            return trace
        trace["warm_prompt_tokens"] = len(warm_ids)
        trace["lcp_tokens"] = longest_common_prefix(warm_ids, req_ids)

        if self.warmup_prefix:
            warm = self.client.chat(
                history, tools=tools, tool_choice="none", template_kwargs=tk,
                max_output_tokens=1, min_headroom=1, sampling=self.sampling,
                prompt_tokens_hint=len(warm_ids),
            )
            trace["warmup"] = warm
        trace["call"] = self.client.chat(
            request, tools=tools, tool_choice="none", template_kwargs=tk,
            max_output_tokens=self.max_output_tokens, min_headroom=self.min_headroom,
            sampling=self.sampling, prompt_tokens_hint=len(req_ids),
        )
        return trace


# --------------------------------------------------------------------------------------
# Condensers
# --------------------------------------------------------------------------------------

class _BenchCondenser(LLMSummarizingCondenser):
    """Shared parameters and plumbing for the benchmark policies."""

    policy: str = "base"
    summary_token_budget: int | None = Field(default=None, gt=0)
    enable_thinking: bool = True
    event_render: Literal["openhands", "full"] = "openhands"
    include_history_reasoning: bool = True
    agent_tools: list[dict[str, Any]] = Field(default_factory=list)

    _backend: SummarizerBackend | None = PrivateAttr(default=None)
    _trace: dict[str, Any] = PrivateAttr(default_factory=dict)

    def attach_backend(self, backend: SummarizerBackend) -> "_BenchCondenser":
        self._backend = backend
        return self

    @property
    def last_trace(self) -> dict[str, Any]:
        return self._trace

    def params(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "summary_token_budget": self.summary_token_budget,
            "enable_thinking": self.enable_thinking,
            "event_render": self.event_render,
            "include_history_reasoning": self.include_history_reasoning,
            "keep_first": self.keep_first,
        }

    # Ignore all triggers: one condense() call compacts the entire session.
    def condensation_requirement(self, view, agent_llm=None):  # noqa: ARG002
        return CondensationRequirement.HARD

    def hard_context_reset(self, view, agent_llm=None):  # noqa: ARG002
        return None  # measurement only: never fall back to truncation

    # -- separate-prompt summarization (policies 1 and 2) --
    def _separate_prompt_messages(self, forgotten) -> list[Message]:
        if self.event_render == "openhands":
            strings = [str(e) for e in forgotten]
        else:
            strings = [full_event_string(e, self.include_history_reasoning) for e in forgotten]
        system, user = self._build_summary_messages(strings)
        if self.summary_token_budget:
            text = system.content[0].text + budget_clause(self.summary_token_budget)
            system = Message(role="system", content=[TextContent(text=text)])
        return [system, user]

    def _summarize_separate(self, forgotten, offset: int) -> Condensation:
        msgs = self._separate_prompt_messages(forgotten)
        self._trace = {
            "summarizer_system_prompt": msgs[0].content[0].text,
            "summarizer_user_prompt_chars": len(msgs[1].content[0].text),
        }
        t0 = time.perf_counter()
        if self._backend is not None:
            trace = self._backend.summarize_separate(messages_to_chat(msgs), self.enable_thinking)
            call: CallResult = trace["call"]
            self._trace.update(trace)
            summary, resp_id = call.content, call.response_id or "none"
        else:  # production path: OpenHands LLM wrapper
            resp = self.llm.generate(messages=msgs, store=False)
            summary = "".join(c.text for c in resp.message.content if isinstance(c, TextContent))
            resp_id, call = resp.id, None
        self._trace["condense_wall_s"] = time.perf_counter() - t0
        if call is not None and call.status != "ok":
            raise NoCondensationAvailableException(f"{call.status}: {call.error}")
        return Condensation(
            forgotten_event_ids={e.id for e in forgotten},
            summary=summary, summary_offset=offset, llm_response_id=resp_id,
        )

    def _preserve_index(self, view: View) -> int:
        idx = _leading_system_prompt_index(view.events)
        return (idx + 1) if idx is not None else 0


class SummarizeAllCondenser(_BenchCondenser):
    """Policy 1: summarize everything after the system prompt; keep nothing else."""

    policy: str = "summarize_all"

    def get_condensation(self, view: View, agent_llm: LLM | None = None) -> Condensation:  # noqa: ARG002
        start = self._preserve_index(view)
        forgotten = view.events[start:]
        if not forgotten:
            raise NoCondensationAvailableException("Nothing to summarize.")
        return self._summarize_separate(forgotten, start)


class HeadTailCondenser(_BenchCondenser):
    """Policy 2: OpenHands default retention (head + tail kept, middle summarized)."""

    policy: str = "head_tail"
    keep_last: int = Field(default=35, ge=0)  # OpenHands default: max_size//2 - keep_first - 1

    def params(self) -> dict[str, Any]:
        return {**super().params(), "keep_last": self.keep_last}

    def get_condensation(self, view: View, agent_llm: LLM | None = None) -> Condensation:  # noqa: ARG002
        protected = max(self.keep_first, self._preserve_index(view))
        mi = view.manipulation_indices
        try:
            start = mi.find_next(protected)
            end = mi.find_next(max(len(view) - self.keep_last, start))
        except ValueError as e:
            raise NoCondensationAvailableException(str(e)) from e
        forgotten = view.events[start:end]
        if not forgotten:
            raise NoCondensationAvailableException(
                "Session too short for head/tail retention (nothing in the middle)."
            )
        return self._summarize_separate(forgotten, start)


class PrefixAppendCondenser(_BenchCondenser):
    """Policy 3: append the summarization request to the agent's own context."""

    policy: str = "prefix_append"

    def instruction(self) -> str:
        text = PREFIX_PREAMBLE + oh_rules_text()
        if self.summary_token_budget:
            text += budget_clause(self.summary_token_budget)
        return text

    def get_condensation(self, view: View, agent_llm: LLM | None = None) -> Condensation:  # noqa: ARG002
        start = self._preserve_index(view)
        forgotten = view.events[start:]
        if not forgotten:
            raise NoCondensationAvailableException("Nothing to summarize.")
        instruction = self.instruction()
        self._trace = {"summarizer_instruction": instruction}
        t0 = time.perf_counter()
        if self._backend is not None:
            history = events_to_chat(view.events, include_reasoning=self.include_history_reasoning)
            trace = self._backend.summarize_prefix(
                history, self.agent_tools, instruction, self.enable_thinking
            )
            self._trace.update(trace)
            call: CallResult = trace["call"]
            if call.status != "ok":
                self._trace["condense_wall_s"] = time.perf_counter() - t0
                raise NoCondensationAvailableException(f"{call.status}: {call.error}")
            summary, resp_id = call.content, call.response_id or "none"
        else:  # production path: same model, agent's own messages and tools
            from openhands.sdk.event.base import LLMConvertibleEvent

            sys_ev = next((e for e in view.events if isinstance(e, SystemPromptEvent)), None)
            msgs = LLMConvertibleEvent.events_to_messages(list(view.events))
            msgs.append(Message(role="user", content=[TextContent(text=instruction)]))
            resp = self.llm.generate(messages=msgs, tools=sys_ev.tools if sys_ev else None, store=False)
            summary = "".join(c.text for c in resp.message.content if isinstance(c, TextContent))
            resp_id = resp.id
        self._trace["condense_wall_s"] = time.perf_counter() - t0
        return Condensation(
            forgotten_event_ids={e.id for e in forgotten},
            summary=summary, summary_offset=start, llm_response_id=resp_id,
        )


POLICIES: dict[str, type[_BenchCondenser]] = {
    "summarize_all": SummarizeAllCondenser,
    "head_tail": HeadTailCondenser,
    "prefix_append": PrefixAppendCondenser,
}


def make_condenser(
    policy: str,
    llm: LLM,
    backend: SummarizerBackend | None,
    **params: Any,
) -> _BenchCondenser:
    cls = POLICIES[policy]
    if policy != "head_tail":
        params.pop("keep_last", None)
    cond = cls(llm=llm, **params)
    if backend is not None:
        cond.attach_backend(backend)
    return cond
