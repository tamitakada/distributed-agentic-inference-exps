"""Count tokens of a rendered agent context.

Primary path: vLLM's /tokenize with the chat template (exactly what the server renders).
vLLM may refuse to tokenize prompts longer than --max-model-len, which matters for
bucketing sessions larger than the served context. In that case we fall back to the
model's HF tokenizer + chat template locally, applying the same preprocessing vLLM does
(tool-call arguments parsed from JSON strings into dicts). The method used is recorded.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from .vllm_client import TokenizeError, VLLMClient


class TokenCounter:
    def __init__(self, client: VLLMClient | None, hf_model: str | None, mode: str = "auto"):
        assert mode in ("auto", "server", "local")
        self.client, self.hf_model, self.mode = client, hf_model, mode
        self._tok = None

    def _local_tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.hf_model, trust_remote_code=True)
        return self._tok

    @staticmethod
    def _vllm_like(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = copy.deepcopy(messages)
        for m in out:
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
        return out

    def count_local(self, messages, tools, add_generation_prompt, template_kwargs) -> int:
        tok = self._local_tokenizer()
        ids = tok.apply_chat_template(
            self._vllm_like(messages), tools=tools or None, tokenize=True,
            add_generation_prompt=add_generation_prompt, **(template_kwargs or {}),
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return len(ids)

    def count(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        add_generation_prompt: bool = False,
        template_kwargs: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        if self.mode in ("auto", "server") and self.client is not None:
            try:
                return self.client.tokenize_chat(
                    messages, tools, add_generation_prompt, template_kwargs
                ), "server"
            except TokenizeError:
                if self.mode == "server":
                    raise
        return self.count_local(messages, tools, add_generation_prompt, template_kwargs), "local"
