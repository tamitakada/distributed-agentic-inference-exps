"""Instrumented client for a local vLLM OpenAI-compatible server.

Why not OpenHands' `LLM` wrapper for the measured calls? It goes through LiteLLM (which
may add or normalize parameters and response fields), and its `tools=` argument requires
OpenHands ToolDefinition objects, which foreign-harness transcripts don't have. The
condensers still build their inputs with OpenHands' own serializers; only the HTTP call
is done here, so every request and response field is under our control and recorded.

Server requirements (see serve/serve_vllm.sh):
  --enable-prompt-tokens-details   -> usage.prompt_tokens_details.cached_tokens
  --reasoning-parser qwen3         -> reasoning returned separately from content
  VLLM_SERVER_DEV_MODE=1           -> POST /reset_prefix_cache (trial isolation)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx


@dataclass
class CallResult:
    status: str = "ok"  # ok | skipped_context_overflow | error
    error: str | None = None
    response_id: str | None = None
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    prompt_tokens_counted: int | None = None  # via /tokenize before the call
    max_tokens_sent: int | None = None
    ttft_s: float | None = None          # first token of any kind (reasoning or content)
    t_first_content_s: float | None = None
    total_s: float | None = None
    request_params: dict[str, Any] = field(default_factory=dict)

    @property
    def cached_tokens(self) -> int | None:
        d = self.usage.get("prompt_tokens_details") or {}
        return d.get("cached_tokens")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cached_tokens"] = self.cached_tokens
        return d


class VLLMClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 7200.0):
        self.base_url = base_url.rstrip("/")
        self.root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.model = model
        self.http = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=30.0))
        self._max_model_len: int | None = None

    # ---- server info ---------------------------------------------------------------
    def server_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        r = self.http.get(f"{self.base_url}/models")
        r.raise_for_status()
        models = r.json().get("data", [])
        info["models"] = models
        for m in models:
            if m.get("id") == self.model:
                self._max_model_len = m.get("max_model_len")
        info["max_model_len"] = self._max_model_len
        try:
            v = self.http.get(f"{self.root}/version")
            info["vllm_version"] = v.json().get("version") if v.status_code == 200 else None
        except Exception:
            info["vllm_version"] = None
        return info

    @property
    def max_model_len(self) -> int:
        if self._max_model_len is None:
            self.server_info()
        if self._max_model_len is None:
            raise RuntimeError(f"Model {self.model!r} not served at {self.base_url}")
        return self._max_model_len

    def reset_prefix_cache(self) -> bool:
        try:
            r = self.http.post(f"{self.root}/reset_prefix_cache")
            return r.status_code == 200
        except Exception:
            return False

    # ---- tokenization ----------------------------------------------------------------
    def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        template_kwargs: dict[str, Any] | None = None,
        return_tokens: bool = False,
    ) -> list[int] | int:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "add_special_tokens": False,
        }
        if tools:
            body["tools"] = tools
        if template_kwargs:
            body["chat_template_kwargs"] = template_kwargs
        r = self.http.post(f"{self.root}/tokenize", json=body)
        if r.status_code != 200:
            raise TokenizeError(r.status_code, r.text[:2000])
        d = r.json()
        return d["tokens"] if return_tokens else d["count"]

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        r = self.http.post(
            f"{self.root}/tokenize",
            json={"model": self.model, "prompt": text, "add_special_tokens": False},
        )
        if r.status_code != 200:
            raise TokenizeError(r.status_code, r.text[:2000])
        return r.json()["count"]

    # ---- generation --------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        template_kwargs: dict[str, Any] | None = None,
        max_output_tokens: int,
        min_headroom: int = 1024,
        sampling: dict[str, Any] | None = None,
        prompt_tokens_hint: int | None = None,
    ) -> CallResult:
        """Streaming chat call with timing. Clips max_tokens to the remaining context."""
        res = CallResult()
        try:
            n_prompt = prompt_tokens_hint
            if n_prompt is None:
                try:
                    n_prompt = self.tokenize_chat(
                        messages, tools, add_generation_prompt=True, template_kwargs=template_kwargs
                    )
                except TokenizeError as e:
                    res.status = "skipped_context_overflow" if e.is_context_overflow else "error"
                    res.error = str(e)
                    return res
            res.prompt_tokens_counted = n_prompt
            remaining = self.max_model_len - n_prompt
            if remaining < min_headroom:
                res.status = "skipped_context_overflow"
                res.error = f"prompt={n_prompt} max_model_len={self.max_model_len} headroom={remaining}"
                return res
            max_tokens = min(max_output_tokens, remaining)
            res.max_tokens_sent = max_tokens

            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if tools:
                body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
            if template_kwargs:
                body["chat_template_kwargs"] = template_kwargs
            if sampling:
                body.update(sampling)
            res.request_params = {k: v for k, v in body.items() if k not in ("messages", "tools")}
            res.request_params["n_tools"] = len(tools or [])

            content, reasoning = [], []
            t0 = time.perf_counter()
            with self.http.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
                if r.status_code != 200:
                    r.read()
                    res.status, res.error = "error", f"HTTP {r.status_code}: {r.text[:2000]}"
                    return res
                for line in r.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    res.response_id = res.response_id or chunk.get("id")
                    if chunk.get("usage"):
                        res.usage = chunk["usage"]
                    for ch in chunk.get("choices") or []:
                        delta = ch.get("delta") or {}
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        c = delta.get("content")
                        now = time.perf_counter() - t0
                        if (rc or c) and res.ttft_s is None:
                            res.ttft_s = now
                        if c and res.t_first_content_s is None:
                            res.t_first_content_s = now
                        if rc:
                            reasoning.append(rc)
                        if c:
                            content.append(c)
                        if ch.get("finish_reason"):
                            res.finish_reason = ch["finish_reason"]
            res.total_s = time.perf_counter() - t0
            res.content, res.reasoning = "".join(content), "".join(reasoning)
            return res
        except Exception as e:  # recorded, never fatal for the run
            res.status, res.error = "error", f"{type(e).__name__}: {e}"
            return res


class TokenizeError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"/tokenize failed (HTTP {status}): {body}")
        self.status, self.body = status, body

    @property
    def is_context_overflow(self) -> bool:
        b = self.body.lower()
        return any(k in b for k in ("maximum context length", "max_model_len", "too long", "exceeds"))


def longest_common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i
