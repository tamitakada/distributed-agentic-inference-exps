"""Profile a session: agent tree, models, token counts, tool usage, timing, and sizing for one GPU."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .trace import parse_session
from .workload import Tok, apply_window, build_workload, kv_bytes_per_token, load_estimator, spawn_points


def embedding_bytes(config_path: str, dtype_bytes: int = 2) -> int:
    """Input embedding + LM head (kept at 16 bits by AWQ/GPTQ checkpoints)."""
    p = Path(config_path)
    c = json.loads((p / "config.json" if p.is_dir() else p).read_text())
    c = c.get("text_config", c)
    return c.get("vocab_size", 32000) * c["hidden_size"] * (1 if c.get("tie_word_embeddings") else 2) * dtype_bytes


def param_bytes(config_path: str, dtype_bytes: int = 2) -> int:
    p = Path(config_path)
    c = json.loads((p / "config.json" if p.is_dir() else p).read_text())
    c = c.get("text_config", c)
    H, L, V = c["hidden_size"], c["num_hidden_layers"], c.get("vocab_size", 32000)
    nh = c["num_attention_heads"]
    kv = c.get("num_key_value_heads", nh)
    hd = c.get("head_dim") or H // nh
    I = c.get("intermediate_size", 4 * H)
    attn = H * nh * hd * 2 + H * kv * hd * 2
    mlp = 3 * H * I
    emb = V * H * (1 if c.get("tie_word_embeddings") else 2)
    return (L * (attn + mlp) + emb) * dtype_bytes


def peak_resident(wl, sess) -> tuple[int, float]:
    """Upper bound on tokens that must be cached at once on one node if every agent runs there:
    sweep over recorded agent lifetimes, each agent holding its largest context."""
    ev = []
    for aid, A in sess.agents.items():
        if not A.calls or aid not in wl.agents:
            continue
        t0 = A.calls[0].t_req or A.calls[0].t_end
        t1 = A.calls[-1].t_end or t0
        if t0 is None:
            continue
        if not wl.agents[aid].calls:
            continue
        size = max(c.shadow_len for c in wl.agents[aid].calls)
        ev += [(t0, 1, size), (t1, -1, size)]
    cur = peak = 0
    t_peak = 0.0
    for t, kind, size in sorted(ev, key=lambda x: (x[0], -x[1])):
        cur += size * kind
        if cur > peak:
            peak, t_peak = cur, t
    return peak, t_peak


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig profile")
    ap.add_argument("--trace", nargs="+", required=True, help="session JSONL(s), main + subagent files")
    ap.add_argument("--tokenizer", default="claude", help="claude (calibrated approx., default) | claude:<chars/token> | bytes | <HF tokenizer dir>")
    ap.add_argument("--vocab-size", type=int, default=32000, help="served model vocab size (synthetic ids stay below it)")
    ap.add_argument("--tokens", default="usage", choices=["usage", "text"],
                    help="usage: context sizes from recorded API usage (default, includes hidden injections); "
                         "text: tokenise transcript text with --tokenizer")
    ap.add_argument("--chars-per-token", type=float, default=3.5,
                    help="for visible-text estimates in usage mode (output fallback, system-prefix split)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--model-config", help="config.json (or model dir) of the replay model")
    ap.add_argument("--gpu-gb", type=float, help="GPU memory per node (e.g. 16 for one A16 GPU)")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--runtime-overhead-gb", type=float, default=1.5, help="CUDA context, activations, graphs")
    ap.add_argument("--output-estimator")
    ap.add_argument("--estimate-output", default="subagents", choices=["subagents", "all", "none"])
    ap.add_argument("--window", help="all | spawns[:PAD] | spawn:N[:PAD] | main:S:E")
    ap.add_argument("--agents", action="store_true", help="print every agent (default: summary if > 30)")
    ap.add_argument("--json", help="write the workload summary as JSON here")
    a = ap.parse_args(argv)

    sess = parse_session(a.trace)
    tok = Tok(a.tokenizer, a.vocab_size, sess)
    wl = build_workload(sess, tok, a.scale, estimator=load_estimator(a.output_estimator),
                        estimate_for=a.estimate_output,
                        mode=a.tokens, chars_per_token=a.chars_per_token)

    from .workload import calibrate_chars_per_token
    cal = calibrate_chars_per_token(sess)
    print(f"visible chars per recorded token: {cal['ratio']:.2f} over {cal['pairs']} call pairs (Claude itself is "
          f"~3-4; lower means hidden per-turn injections) -> context sizes taken from {a.tokens}")
    subs = [x for x in sess.agents if x != "main"]
    print(f"session {sess.session_id}  cwd={sess.cwd}")
    print(f"agents: main + {len(subs)} subagents; models: "
          f"{dict(collections.Counter(A.model for A in sess.agents.values()))}")
    spawn_total = sum(1 for A in sess.agents.values() for c in A.calls for tu in c.tool_uses
                      if tu.tool_name in ("Task", "Agent"))
    print(f"spawn calls {spawn_total}, linked to a transcript {len(sess.spawned_by)} "
          f"(unlinked spawns replay as recorded tool time)")
    rows = []
    for aid, A in sess.agents.items():
        W = wl.agents[aid]
        ins = [c.recorded_input_total for c in A.calls] or [0]
        rows.append((aid, str(A.parent)[:12], str(A.subagent_type)[:16], str(A.model)[:18], len(A.calls), max(ins),
                     sum(c.rec_output for c in W.calls), sum(c.out_len for c in W.calls),
                     wl.hidden_full[aid], wl.shared_full[aid]))
    hdr = f"{'agent':<20}{'parent':<13}{'type':<17}{'model':<19}{'calls':>6}{'rec_in_max':>11}" \
          f"{'out_rec':>9}{'out_used':>9}{'hidden':>8}{'shared':>8}"
    print(hdr)
    show = rows if (a.agents or len(rows) <= 30) else rows[:1] + sorted(rows[1:], key=lambda r: -r[5])[:15]
    for r in show:
        print(f"{r[0][:19]:<20}{r[1]:<13}{r[2]:<17}{r[3]:<19}{r[4]:>6}{r[5]:>11}{r[6]:>9}{r[7]:>9}{r[8]:>8}{r[9]:>8}")
    if len(show) < len(rows):
        print(f"  ... {len(rows) - len(show)} more agents (--agents to list all)")
    print(f"output token sources: {wl.info['output_token_sources']}"
          + ("   <- fill in kvmig/estimators.py" if wl.info["output_token_sources"].get("fallback") else ""))

    cnt = collections.Counter(tu.tool_name for A in sess.agents.values() for c in A.calls for tu in c.tool_uses)
    print(f"\ntool calls: {sum(cnt.values())}  {dict(cnt.most_common(15))}")

    calls = sess.all_calls()
    ts = [c.t_req for c in calls if c.t_req] + [c.t_end for c in calls if c.t_end]
    span = (max(ts) - min(ts)) if ts else 0
    tw = sum(wc.tool_wait for A in wl.agents.values() for wc in A.calls)
    hg = sum(wc.human_gap for A in wl.agents.values() for wc in A.calls)
    print(f"recorded span {span / 60:.1f} min; tool time {tw / 60:.1f} min; human gaps {hg / 60:.1f} min; "
          f"LLM calls {sum(len(A.calls) for A in wl.agents.values())}")

    sp = spawn_points(wl)
    if sp:
        print("\nspawns by main (main call idx -> subagent, its calls):")
        for ci, aid, n in sp[:25]:
            W = wl.agents[aid]
            print(f"  main#{ci:<6} -> {aid[:18]:<19} {str(W.subagent_type)[:22]:<23} {str(W.model)[:20]:<21} calls={n}")
    if a.window:
        wl = apply_window(wl, a.window)
        ncalls = sum(len(W.calls) for W in wl.agents.values())
        tw = sum(c.tool_wait for W in wl.agents.values() for c in W.calls)
        print(f"\nwindow {a.window}: main calls {wl.info['window_main_calls']}, agents {len(wl.agents)}, "
              f"LLM calls {ncalls}, recorded tool time {tw / 60:.1f} min")
    mp = wl.max_prompt()
    peak, _ = peak_resident(wl, sess)
    print(f"\nat scale {a.scale}: max prompt {mp:,} tokens; peak resident (all agents on one node) "
          f"{peak:,} tokens")
    kvb = kv_bytes_per_token(a.model_config)
    if kvb:
        print(f"KV {kvb:,} B/token -> max prompt {mp * kvb / 1e9:.2f} GB, peak resident {peak * kvb / 1e9:.2f} GB")
        if a.gpu_gb:
            wb = param_bytes(a.model_config)
            budget = a.gpu_gb * a.gpu_util * 1e9 - wb - a.runtime_overhead_gb * 1e9
            print(f"GPU {a.gpu_gb} GB x {a.gpu_util}: weights ~{wb / 1e9:.2f} GB, KV budget ~{budget / 1e9:.2f} GB")
            if budget <= 0:
                print("model does not fit")
            else:
                s_fit = a.scale * budget / (peak * kvb) if peak else float("inf")
                s_prompt = a.scale * budget / (mp * kvb) if mp else float("inf")
                print(f"  everything resident (no eviction, strictest): scale <= {min(1.0, s_fit):.4f}")
                print(f"  longest single prompt fits:                    scale <= {min(1.0, s_prompt):.4f}")
                print("  use the strictest bound for the main experiment; the cache-integrity check flags eviction")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(wl.to_summary(), f, indent=1)


if __name__ == "__main__":
    main()
