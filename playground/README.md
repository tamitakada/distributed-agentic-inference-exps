# SWE-chat trace replay on vLLM

| File | What it does |
|---|---|
| `prepare_trace.py` | SWE-chat parquet → `traces.jsonl` (token counts, tool idle times, think times, subagents). Run once. |
| `launch_vllm.sh` | Starts one vLLM instance on one MIG slice (via Apptainer) and waits until it is ready. |
| `replay.py` | The client: Poisson session arrivals, mock harness, per-call logging. |
| `gpu_sampler.py` | Samples card power, energy counter and MIG memory at a fixed interval. |
| `run_experiment.sh` | Runs sampler + replay against one instance, with idle-power baselines before and after. |

## Steps

```bash
# 0. Download the needed tables (gated dataset: accept the terms on HF and `huggingface-cli login` first)
huggingface-cli download SALT-NLP/SWE-chat --repo-type dataset --local-dir data \
    --include conversations.parquet subagent_tasks.parquet conversations_subagents.parquet

# 1. Build the trace (needs pandas + pyarrow; `pip install --user pandas pyarrow` if missing)
python3 prepare_trace.py --data-dir data --out traces.jsonl

# 2. Start one instance per card (MIG UUIDs from `nvidia-smi -L`)
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3.8-27B-FP8
./launch_vllm.sh MIG-aaaa 8100
./launch_vllm.sh MIG-bbbb 8101

# 3. Run one client per instance (concurrently)
./run_experiment.sh MIG-aaaa 8100 results/card0 --trace traces.jsonl \
    --num-sessions 50 --mean-interarrival 60 --duration 3600 --seed 0 &
./run_experiment.sh MIG-bbbb 8101 results/card1 --trace traces.jsonl \
    --num-sessions 50 --mean-interarrival 60 --duration 3600 --seed 1 &
wait

# 4. Stop the servers
kill $(cat logs/vllm_8100.pid) $(cat logs/vllm_8101.pid)
```

## Outputs (per `OUT_DIR`)

- `calls.jsonl`: one row per LLM call: session/turn/agent/call index, `start_time`, `prompt_tokens`,
  `output_tokens` (from vLLM's usage), `cached_tokens` and `cache_hit_rate`, `ttft_s` (queueing + prefill),
  `decode_s`, `tpot_s`, `max_itl_s`, `e2e_s`, `status` (`ok` / `error` / `aborted`).
- `events.jsonl`: `session_start`, `turn_start`, `session_end`, `session_clipped` (turn index and the
  context it needed vs. `max_model_len`), `session_cut` (stopped by the time limit).
- `config.json`: arguments, model, `max_model_len`, sampled session ids.
- `gpu.csv`: `time, power_w, energy_j, mig_mem_used_gib, mig_mem_total_gib, gpu_util_pct, sm_clock_mhz, temp_c`.

All timestamps are Unix wall-clock seconds, so the files can be joined.

## Modeling decisions

- Only Claude Code sessions are used, because they have per-call token usage.
- One LLM call = one original API response (`response_id`). Prompt length = input + cache-creation + cache-read tokens.
- Prompts are random token IDs. Each agent keeps one growing token sequence (previous prompt + the tokens
  vLLM actually generated + new tokens), so prefix-cache reuse resembles a real harness. If the original
  context shrank (e.g. compaction), only the originally cached prefix is reused.
- Output length is forced with `min_tokens = max_tokens = n` and `ignore_eos`.
- Tool idle time = last tool result − end of the LLM response; parallel tools overlap.
- Subagents are replayed in place of their spawn tool's idle time, concurrently if launched together;
  the parent waits for all of them. Spawns without a recorded subagent transcript fall back to plain idle time.
- Think time = next user prompt − end of the previous turn.
- A session stops (logged as `session_clipped`) at the first turn whose largest call would exceed `max_model_len`.
