"""Preflight checks for the vLLM server before running the benchmark.

  python serve/check_server.py --model qwen3.8-27b [--base-url http://127.0.0.1:8000/v1]

1. Server info (max_model_len, vLLM version) and /reset_prefix_cache availability.
2. Thinking toggle: enable_thinking=True returns reasoning; False returns none.
3. Prefix-cache reuse on a synthetic agent conversation (~N tokens, with tool calls and
   reasoning in history): warm-up, then the same history + an appended user message.
   Compares vLLM's reported cached_tokens with the token-level common prefix, with and
   without preserve_thinking. Hybrid models cache in blocks, so expect cached_tokens a bit
   below the common prefix; ~0 means prefix caching is not working for this model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cbench.vllm_client import VLLMClient, longest_common_prefix  # noqa: E402


def synthetic_history(n_rounds: int) -> tuple[list[dict], list[dict]]:
    tools = [{"type": "function", "function": {
        "name": "Bash", "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the failing test in parser.py."}]
    for i in range(n_rounds):
        msgs.append({"role": "assistant", "content": f"Checking step {i}.",
                     "reasoning_content": f"I think step {i} needs inspecting the logs. " * 5,
                     "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {
                         "name": "Bash", "arguments": json.dumps({"command": f"pytest -k t{i}"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "Bash",
                     "content": (f"line {i}: assertion failed in parse_row\n") * 40})
    return msgs, tools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=40, help="history size (~400 tokens/round)")
    a = ap.parse_args()
    c = VLLMClient(a.base_url, a.model)
    ok = True

    info = c.server_info()
    print(f"[info] vllm={info.get('vllm_version')} max_model_len={info.get('max_model_len')}")
    if not c.reset_prefix_cache():
        print("[FAIL] POST /reset_prefix_cache failed (start the server with VLLM_SERVER_DEV_MODE=1)")
        ok = False

    q = [{"role": "user", "content": "What is 17*23? Answer briefly."}]
    for think in (True, False):
        r = c.chat(q, template_kwargs={"enable_thinking": think}, max_output_tokens=2048)
        has = bool(r.reasoning.strip())
        good = has == think
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] enable_thinking={think}: reasoning={'yes' if has else 'no'} "
              f"({len(r.reasoning)} chars), answer={r.content.strip()[:60]!r}, status={r.status}")

    hist, tools = synthetic_history(a.rounds)
    req = hist + [{"role": "user", "content": "Summarize the conversation so far."}]
    for preserve in (True, False):
        tk = {"enable_thinking": False, "preserve_thinking": preserve}
        warm_ids = c.tokenize_chat(hist, tools, True, tk, return_tokens=True)
        req_ids = c.tokenize_chat(req, tools, True, tk, return_tokens=True)
        lcp = longest_common_prefix(warm_ids, req_ids)
        c.reset_prefix_cache()
        w = c.chat(hist, tools=tools, tool_choice="none", template_kwargs=tk, max_output_tokens=1, min_headroom=1)
        r = c.chat(req, tools=tools, tool_choice="none", template_kwargs=tk, max_output_tokens=64)
        cached = r.cached_tokens
        frac = (cached or 0) / max(lcp, 1)
        print(f"[{'info'}] preserve_thinking={preserve}: history={len(warm_ids)} tok, common prefix={lcp} "
              f"({lcp/len(warm_ids):.1%} of history), warm-up cached={w.cached_tokens}, "
              f"summarize cached={cached} ({frac:.1%} of common prefix), "
              f"ttft warm={w.ttft_s and round(w.ttft_s, 3)}s vs summarize={r.ttft_s and round(r.ttft_s, 3)}s")
        if preserve:
            if lcp < 0.95 * len(warm_ids):
                print("[FAIL] With preserve_thinking=True the appended request does not extend the history "
                      "prompt; the chat template rewrites earlier turns. Policy 3 cannot reuse the cache.")
                ok = False
            if cached is None:
                print("[FAIL] No cached_tokens in usage (start vLLM with --enable-prompt-tokens-details)")
                ok = False
            elif frac < 0.5:
                print("[FAIL] Prefix cache barely reused. Check hybrid prefix caching (--mamba-cache-mode) "
                      "support in this vLLM version.")
                ok = False
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
