"""The integrated subagent_output module must keep its formula: pin its own demo values, and check
that the adapter passes the assembled inputs through unchanged."""
from kvmig import subagent_output as so
from kvmig.estimators import estimate_subagent_output_tokens

ov = so.fit_wrapper_overhead([(1500, 300, 1100, 3), (900, 200, 600, 3), (2400, 500, 1800, 3)])
assert abs(ov - 33.333333333333336) < 1e-9, ov
a = so.estimate_subagent_output("claude-sonnet-4-5", 3, "Let me grep for it.", next_prompt_growth=1200,
                                next_content_pieces=["match: src/app.py:12 def main()"], wrapper_overhead=ov)
b = so.estimate_subagent_output("claude-sonnet-4-5", 3, "Let me grep for it.")
assert (a, b) == (1147, 13), (a, b)
assert so.tokenizer_version("claude-opus-4-6") == "3.0" and so.tokenizer_version("claude-opus-4-7") == "4.7"
assert so.tokenizer_version("claude-sonnet-5-5") == "4.8"
call = {"model": "claude-sonnet-4-5", "recorded_output_tokens": 3, "visible_output": "Let me grep for it.",
        "next_prompt_growth": 1200, "next_content_pieces": ["match: src/app.py:12 def main()"],
        "next_content_images": 0, "session_ctx": {"wrapper_overhead": ov}}
assert estimate_subagent_output_tokens(call) == a
assert estimate_subagent_output_tokens(dict(call, model="exact-dodo")) is None   # non-Claude name -> fallback
print("estimator: formula and adapter OK")
