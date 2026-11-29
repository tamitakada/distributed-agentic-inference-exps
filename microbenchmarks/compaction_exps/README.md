# Compaction benchmark: OpenHands condensers on SWE-chat (Claude Code) sessions

Offline replay of real Claude Code sessions from SWE-chat into OpenHands, compacting each
session exactly once with each policy, against a local vLLM server running Qwen3.8-27B.
Nothing is generated after compaction; the outputs are the summaries, reasoning, token
counts and latencies.

## Policies

| `--policies` value | What the summarizer sees | What is kept afterwards |
|---|---|---|
| `summarize_all` (1) | OpenHands' separate summarization prompt over all events | system prompt + summary |
| `head_tail` (2) | Same prompt over the middle events | first `--keep-first` events + summary + last `--keep-last` events (OpenHands defaults 4 / 35) |
| `prefix_append` (3) | The agent's exact context (system prompt, tools, full history) + an appended summarization request, so the prefix cache is reused | system prompt + summary |

The soft budget is a parameter of every policy (`--budgets none,512,1024,2048`): when set,
"Use at most n tokens for the summary…" is appended to the summarization instruction. Thinking
is another factor (`--thinking on,off`). The trial grid is sessions × policies × thinking ×
budgets × `--repeats`.

All three are OpenHands `LLMSummarizingCondenser` subclasses (`cbench/condensers.py`) that
return OpenHands `Condensation` events, and all three use OpenHands' own summarization rules
(`summarizing_system.j2`), so they differ only in summarizer input and retention.

## Setup

**1. Client environment** (Python ≥ 3.12, no sudo):

```bash
python3.12 -m venv .venv && . .venv/bin/activate     # or: uv venv -p 3.12
pip install -r requirements.txt
hf auth login        # then accept the dataset terms at huggingface.co/datasets/SALT-NLP/SWE-chat
```

**2. Build the vLLM image** (once, rootless):

```bash
export SCRATCH=/path/to/scratch
bash serve/build_sif.sh                  # -> $SCRATCH/sif/vllm-openai_v0.27.1.sif
```

**3. Interactive allocation and server:**

```bash
salloc -p <partition> --gres=gpu:<N> --cpus-per-task=16 --mem=200G --time=12:00:00
srun --pty bash
SCRATCH=/path/to/scratch bash serve/serve_vllm.sh            # leave running (tmux helps)

# second shell on the same node
srun --jobid "$SLURM_JOB_ID" --overlap --pty bash
python serve/check_server.py --model qwen3.8-27b            # must pass before running
```

Server knobs are environment variables (`TP`, `MAX_MODEL_LEN`, `LONG_CONTEXT`, `QUANT`,
`KV_DTYPE`, `GPU_MEM_UTIL`, `EXTRA_ARGS`, …); the effective command is logged to
`$SCRATCH/logs/`. Speculative decoding (MTP) is off.

**Memory planning.** Qwen3.8-27B has 16 full-attention layers (the other 48 are Gated
DeltaNet, with fixed-size state), so KV cache is roughly 64 KiB/token in BF16: about 16 GiB
at 262K tokens and 64 GiB at 1M. BF16 weights are about 54 GB. On RTX Pro 6000s (96 GB each):

- Buckets up to 262K: one GPU in BF16 is enough.
- The 800K–1M bucket needs `LONG_CONTEXT=1` (YaRN; **verify the rope override against the
  Qwen3.8 model card** before using it) plus either `TP=2` or `KV_DTYPE=fp8`/`QUANT=fp8` on one
  GPU. YaRN can slightly change short-context behavior, so whichever configuration you choose,
  use it for every bucket you want to compare directly. Each run records the server config.
- If your "half partition" is a MIG slice, BF16 weights don't fit in 48 GB: use `QUANT=fp8`.

Trials that don't fit (prompt + `--min-headroom` > max_model_len) are recorded as
`skipped_context_overflow`, not dropped.

## Run

```bash
# 1. sample sessions (needs the server running, for exact token counts)
python -m cbench.sample --model qwen3.8-27b \
    --buckets 25K,50K,100K,200K,400K,800K,1M --per-bucket 5 --out runs/manifest.json

# 2. run the grid (resumable: re-run the same command to continue)
python -m cbench.run --model qwen3.8-27b --manifest runs/manifest.json --out-dir runs/exp1 \
    --policies summarize_all,head_tail,prefix_append --thinking on,off \
    --budgets none,512,1024,2048
```

Useful flags: `--event-render full` (feed policies 1–2 full event text instead of OpenHands'
500-character previews), `--no-history-reasoning` (drop recorded thinking from the history),
`--max-output-tokens` (hard backstop on reasoning + summary, default 32768),
`--temperature/--top-p/--top-k/--seed` (otherwise the model's generation defaults are used),
`--repeats` (latency variance), `--no-warmup` (policy 3 with a cold cache).

`python tests/smoke_test.py` runs the whole pipeline against a mock server (no GPU).

## Output

`runs/<exp>/trials.jsonl`, one record per trial:

- **Identity and parameters:** `trial_id`, `session_id`, `bucket`, `policy`,
  `enable_thinking`, `summary_token_budget`, `repeat`, and `params` (keep_first, keep_last,
  event_render, …).
- **Outputs:** `summary` and `reasoning` (exact text), `finish_reason`, `status` (`ok`,
  `skipped_context_overflow`, `skipped_too_short`, `error`).
- **Token counts:** `tokens_before` and `tokens_after` (full agent context under the chat
  template), `compression_ratio`, `summary_tokens`, `reasoning_tokens`,
  `summary_within_budget`, `n_events_before`, `n_forgotten_events`, `n_events_after`.
- **Summarizer request:** under `summarizer`, the `prompt_tokens_counted`, vLLM `usage`
  (including `cached_tokens`), and `request_params`.
- **Latency:** under `latency`, `ttft_s` (≈ prefill), `t_first_content_s`, `decode_s`,
  `total_s`, `condense_wall_s`, `warmup_total_s`.
- **Prefix (policy 3 only):** under `prefix`, `warm_prompt_tokens`, `lcp_tokens` (token-level
  common prefix between the agent prompt and the summarization prompt), and the warm-up and
  summarize `cached_tokens`.
- **Trace:** exact summarizer system prompt (policies 1–2) or appended instruction (policy 3),
  chat-template kwargs, and request digests.
- **Replay statistics:** `replay_stats` (dropped redacted thinking, omitted images, native
  compactions, chain reconstruction method, …).

`run_config_*.json` records arguments, server info (vLLM version, max_model_len), package
versions and the prompt templates.

## Design decisions to be aware of

- **Replay source.** Raw `transcripts/{session_id}.jsonl` files are used, because the
  `conversations` table truncates tool results to 10 KB. The main chain is rebuilt from the
  parentUuid DAG, so abandoned rewind branches and sidechains are excluded. Claude Code's own
  compaction boundaries are followed with `logicalParentUuid`, and its compaction summaries are
  dropped, since the history they replace is already included.
- **Missing harness context.** Claude Code's real system prompt and tool schemas aren't in the
  data. A fixed generic system prompt (`prompts/agent_system.txt`) is used, and tool schemas are
  synthesized from the tool calls observed in each session.
- **Thinking and images.** Redacted or empty thinking blocks are dropped. Non-redacted thinking
  becomes `reasoning_content` and is rendered with `preserve_thinking=True`. Without that flag,
  Qwen templates rewrite earlier turns when a new user message is appended, which breaks policy
  3's cache reuse. `check_server.py` measures this directly. Images are replaced by
  `[image omitted]`.
- **OpenHands fidelity.** History is rendered with OpenHands' own `events_to_messages` and
  `Message.to_chat_dict`, including its 50K-character tool-output truncation. Policies 1–2 feed
  the summarizer `str(event)` by default, which is what OpenHands does: 500-character previews,
  with tool calls shown only as name and call ID.
- **LLM transport.** The measured calls go through a thin instrumented HTTP client rather than
  OpenHands' LiteLLM-based `LLM`, so every request parameter, the reasoning field, cached-token
  counts and streaming timings are captured exactly. The condensers keep a production path
  through `self.llm` for use inside a real OpenHands agent.
- **Cache isolation.** The prefix cache is reset before every trial. Policy 3 then sends a
  1-token warm-up request with the agent's exact context, to simulate the agent having just
  processed the history. Its summarization `cached_tokens` should be close to `lcp_tokens`;
  hybrid-model caching is block-granular, so it will be slightly lower.
