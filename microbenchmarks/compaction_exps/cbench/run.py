"""Run each compaction policy once over each sampled session (offline replay).

Trial grid: sessions x policies x thinking{on,off} x budgets{none,n...} x repeats.
Trials run sequentially (clean latencies) and the prefix cache is reset before every
trial, so prefix_append's only cache hits come from its own warm-up request, which
simulates the agent having just processed the history.

Output (in --out-dir):
  run_config.json   arguments, server info, versions, prompt texts
  trials.jsonl      one record per trial (summary, reasoning, tokens, latencies, params)
Re-running with the same --out-dir resumes, skipping finished trials.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
import traceback
from importlib.metadata import version as pkg_version
from pathlib import Path


def parse_budgets(s: str) -> list[int | None]:
    out: list[int | None] = []
    for x in s.split(","):
        x = x.strip().lower()
        if x:
            out.append(None if x in ("none", "0", "off") else int(x))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--hf-tokenizer", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--count-mode", choices=["auto", "server", "local"], default="auto")
    ap.add_argument("--policies", default="summarize_all,head_tail,prefix_append")
    ap.add_argument("--thinking", default="on,off", help="Subset of on,off")
    ap.add_argument("--budgets", default="none,512,1024,2048",
                    help="Soft summary budgets; 'none' = no length instruction")
    ap.add_argument("--keep-first", type=int, default=4, help="OpenHands default_condenser value")
    ap.add_argument("--keep-last", type=int, default=35, help="head_tail only; OpenHands default 80//2-4-1")
    ap.add_argument("--event-render", choices=["openhands", "full"], default="openhands",
                    help="Summarizer input for policies 1-2: OpenHands str(event) previews, or full text")
    ap.add_argument("--no-history-reasoning", action="store_true",
                    help="Drop recorded (non-redacted) thinking from the replayed history")
    ap.add_argument("--no-preserve-thinking", action="store_true",
                    help="Do not pass preserve_thinking=True to the chat template")
    ap.add_argument("--max-output-tokens", type=int, default=32768,
                    help="Hard backstop on summarizer output (reasoning + summary)")
    ap.add_argument("--min-headroom", type=int, default=1024)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--no-reset-cache", action="store_true")
    ap.add_argument("--no-warmup", action="store_true", help="prefix_append without warm-up")
    ap.add_argument("--limit-sessions", type=int)
    args = ap.parse_args(argv)

    from openhands.sdk.context.view import View
    from openhands.sdk.llm import LLM

    from .condensers import (
        PREFIX_PREAMBLE, SummarizerBackend, budget_clause, make_condenser, oh_rules_text,
    )
    from .render import events_to_chat
    from .replay import convert_session
    from .tokcount import TokenCounter
    from .vllm_client import VLLMClient

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.jsonl"

    manifest = json.loads(Path(args.manifest).read_text())
    sessions = manifest["sessions"][: args.limit_sessions]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    thinking = [t.strip() == "on" for t in args.thinking.split(",") if t.strip()]
    budgets = parse_budgets(args.budgets)
    include_reasoning = not args.no_history_reasoning
    sampling = {k: v for k, v in {"temperature": args.temperature, "top_p": args.top_p,
                                  "top_k": args.top_k, "seed": args.seed}.items() if v is not None}

    client = VLLMClient(args.base_url, args.model)
    server = client.server_info()
    counter = TokenCounter(client, args.hf_tokenizer, args.count_mode)
    backend = SummarizerBackend(
        client=client, max_output_tokens=args.max_output_tokens, min_headroom=args.min_headroom,
        sampling=sampling or None, preserve_thinking=not args.no_preserve_thinking,
        warmup_prefix=not args.no_warmup,
    )
    # OpenHands requires an LLM on the condenser; it points at the same server and is only
    # used on the production (no-backend) path.
    llm = LLM(model=f"openai/{args.model}", base_url=args.base_url, api_key="EMPTY",
              usage_id="condenser")

    config = {
        "argv": sys.argv, "args": vars(args), "server": server, "manifest": args.manifest,
        "manifest_revision": manifest.get("revision"), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(), "python": platform.python_version(),
        "versions": {p: _safe_version(p) for p in ("openhands-sdk", "httpx")},
        "prompts": {
            "openhands_rules": oh_rules_text(), "prefix_preamble": PREFIX_PREAMBLE,
            "budget_clause_template": budget_clause(0).replace("0 tokens", "{n} tokens"),
        },
    }
    (out_dir / f"run_config_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(config, indent=2))

    done: set[str] = set()
    if trials_path.exists():
        for line in trials_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") in ("ok", "skipped_context_overflow", "skipped_too_short"):
                    done.add(rec["trial_id"])

    count_kwargs = {"enable_thinking": True, "preserve_thinking": not args.no_preserve_thinking}
    n_total = len(sessions) * len(policies) * len(thinking) * len(budgets) * args.repeats
    n_i = 0
    for s in sessions:
        sid = s["session_id"]
        rs = convert_session(s["transcript_local"], session_id=sid)
        view = View.from_events(rs.events)
        before, before_method = counter.count(
            events_to_chat(view.events, include_reasoning), rs.tools, False, count_kwargs
        )
        for rep in range(args.repeats):
            for policy in policies:
                for think in thinking:
                    for budget in budgets:
                        n_i += 1
                        tid = f"{sid}|{policy}|think={'on' if think else 'off'}|budget={budget}|rep={rep}"
                        if tid in done:
                            continue
                        print(f"[{n_i}/{n_total}] {tid} (before={before})", file=sys.stderr, flush=True)
                        rec = {
                            "trial_id": tid, "session_id": sid, "bucket": s.get("bucket"),
                            "policy": policy, "enable_thinking": think,
                            "summary_token_budget": budget, "repeat": rep,
                            "replay_stats": rs.stats, "n_tools_synthesized": len(rs.tools),
                            "tokens_before": before, "tokens_before_method": before_method,
                            "n_events_before": len(view),
                        }
                        try:
                            rec.update(run_trial(
                                policy, think, budget, before, args, rs, view, llm, backend,
                                client, counter, count_kwargs, include_reasoning, View,
                                events_to_chat, make_condenser,
                            ))
                        except Exception as e:
                            rec.update(status="error", error=f"{type(e).__name__}: {e}",
                                       traceback=traceback.format_exc())
                        rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        with open(trials_path, "a") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(f"    -> {rec.get('status')} after={rec.get('tokens_after')} "
                              f"summary_tokens={rec.get('summary_tokens')} "
                              f"latency={_fmt(rec.get('latency', {}).get('total_s'))}s",
                              file=sys.stderr, flush=True)
    return 0


def run_trial(policy, think, budget, before, args, rs, view, llm, backend, client, counter,
              count_kwargs, include_reasoning, View, events_to_chat, make_condenser):
    from openhands.sdk.context.condenser.base import NoCondensationAvailableException

    if not args.no_reset_cache:
        if not client.reset_prefix_cache():
            raise RuntimeError("POST /reset_prefix_cache failed; is VLLM_SERVER_DEV_MODE=1 set?")

    cond = make_condenser(
        policy, llm, backend, keep_first=args.keep_first, keep_last=args.keep_last,
        summary_token_budget=budget, enable_thinking=think, event_render=args.event_render,
        include_history_reasoning=include_reasoning, agent_tools=rs.tools,
    )
    out: dict = {"params": cond.params()}
    try:
        condensation = cond.condense(view)
    except NoCondensationAvailableException as e:
        tr = cond.last_trace
        call = tr.get("call")
        status = call.status if call is not None and call.status != "ok" else "skipped_too_short"
        if call is not None and call.status == "error":
            status = "error"
        out.update(status=status, error=str(e), trace=_trace_dict(tr))
        return out

    tr = cond.last_trace
    call = tr["call"]
    post_view = View.from_events(list(rs.events) + [condensation])
    after, after_method = counter.count(
        events_to_chat(post_view.events, include_reasoning), rs.tools, False, count_kwargs
    )
    summary_tokens = client.count_text(call.content)
    reasoning_tokens = client.count_text(call.reasoning)
    decode_s = (call.total_s - call.ttft_s) if (call.total_s and call.ttft_s) else None
    warm = tr.get("warmup")
    out.update(
        status="ok",
        summary=call.content,
        reasoning=call.reasoning,
        finish_reason=call.finish_reason,
        n_forgotten_events=len(condensation.forgotten_event_ids),
        n_events_after=len(post_view),
        tokens_after=after,
        tokens_after_method=after_method,
        compression_ratio=after / before if before else None,
        summary_tokens=summary_tokens,
        reasoning_tokens=reasoning_tokens,
        summary_within_budget=(summary_tokens <= budget) if budget else None,
        summarizer={
            "prompt_tokens_counted": call.prompt_tokens_counted,
            "usage": call.usage,
            "cached_tokens": call.cached_tokens,
            "max_tokens_sent": call.max_tokens_sent,
            "request_params": call.request_params,
            "response_id": call.response_id,
        },
        latency={
            "ttft_s": call.ttft_s, "t_first_content_s": call.t_first_content_s,
            "decode_s": decode_s, "total_s": call.total_s,
            "condense_wall_s": tr.get("condense_wall_s"),
            "warmup_total_s": warm.total_s if warm else None,
        },
        prefix={
            "warm_prompt_tokens": tr.get("warm_prompt_tokens"),
            "lcp_tokens": tr.get("lcp_tokens"),
            "warmup_cached_tokens": warm.cached_tokens if warm else None,
            "warmup_usage": warm.usage if warm else None,
            "summarize_cached_tokens": call.cached_tokens,
        } if policy == "prefix_append" else None,
        trace=_trace_dict(tr),
    )
    return out


def _trace_dict(tr: dict) -> dict:
    d = {}
    for k, v in tr.items():
        d[k] = v.to_dict() if hasattr(v, "to_dict") else v
    # The summary/reasoning text is stored at top level; avoid duplicating it here.
    for k in ("call", "warmup"):
        if isinstance(d.get(k), dict):
            d[k] = {kk: vv for kk, vv in d[k].items() if kk not in ("content", "reasoning")}
    return d


def _safe_version(p):
    try:
        return pkg_version(p)
    except Exception:
        return None


def _fmt(x):
    return f"{x:.2f}" if isinstance(x, (int, float)) else "-"


if __name__ == "__main__":
    raise SystemExit(main())
