# SWE-chat trace replay on vLLM

| File | What it does |
|---|---|
| `prepare_trace.py` | SWE-chat parquet → `traces.jsonl` (token counts, tool idle times, think times, subagents). Run once. |
| `launch_vllm.sh` | Starts one vLLM instance on one GPU or MIG slice (via Apptainer) and waits until it is ready. |
| `replay.py` | The client: Poisson session arrivals, mock harness, per-call logging. |
| `gpu_sampler.py` | Samples GPU power/energy/utilization and vLLM's KV usage, queue and preemptions at a fixed interval. |
| `run_experiment.sh` | Runs sampler + replay against one instance, with idle-power baselines before and after. |
| `kv_pool.py` | Shared host-memory KV chunk pool (`/dev/shm` slots + SQLite index) usable by several processes. |
| `shared_pool_tier.py` | vLLM secondary tier that stores/loads KV chunks in that pool (plugs into vLLM's OffloadingConnector). |
| `check_kv_pool.py`, `test_kv_pool.sh` | End-to-end test of the shared pool on one instance (step 1). |
| `test_kv_share.py`, `test_kv_share.sh` | End-to-end test of two instances sharing one pool, incl. concurrency (step 2). |
| `cleanup.sh` | Stops every experiment process on this node, clears leftover shared memory, and checks GPU memory is free. |

## Steps

```bash
# 0. Download the needed tables (gated dataset: accept the terms on HF and `huggingface-cli login` first)
huggingface-cli download SALT-NLP/SWE-chat --repo-type dataset --local-dir data \
    --include conversations.parquet subagent_tasks.parquet conversations_subagents.parquet

# 1. Build the trace (needs pandas + pyarrow; `pip install --user pandas pyarrow` if missing)
python3 prepare_trace.py --data-dir data --out traces.jsonl

# 2. Start one instance per device. Use the GPU-... or MIG-... UUIDs from `nvidia-smi -L`.
#    Setup A: one MIG slice on each of two RTX Pro 6000s
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3.8-27B-FP8 MAX_MODEL_LEN=131072
./launch_vllm.sh MIG-aaaa 8100
./launch_vllm.sh MIG-bbbb 8101
#    Setup B: two whole A16 GPUs (MAX_MODEL_LEN unset = the model's own limit)
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3-4B; unset MAX_MODEL_LEN
./launch_vllm.sh GPU-aaaa 8100
./launch_vllm.sh GPU-bbbb 8101

# 3. Run one client per instance (concurrently), with the same UUID the instance runs on
./run_experiment.sh <UUID-0> 8100 results/dev0 --trace traces.jsonl \
    --num-sessions 50 --mean-interarrival 60 --duration 3600 --seed 0 &
./run_experiment.sh <UUID-1> 8101 results/dev1 --trace traces.jsonl \
    --num-sessions 50 --mean-interarrival 60 --duration 3600 --seed 1 &
wait

# 4. Stop everything (servers, engine processes, samplers, clients) before the next launch
./cleanup.sh
```

## Outputs (per `OUT_DIR`)

- `calls.jsonl`: one row per LLM call: session/turn/agent/call index, `start_time`, `prompt_tokens`,
  `output_tokens` (from vLLM's usage), `cached_tokens` and `cache_hit_rate`, `ttft_s` (queueing + prefill),
  `decode_s`, `tpot_s`, `max_itl_s`, `e2e_s`, `status` (`ok` / `error` / `aborted`).
- `events.jsonl`: `session_start`, `turn_start`, `session_end`, `session_clipped` (turn index and the
  context it needed vs. `max_model_len`), `session_cut` (stopped by the time limit).
- `config.json`: arguments, model, `max_model_len`, sampled session ids.
- `gpu.csv`: one row per second.
  - From the GPU: `power_w`, `energy_j` (cumulative), `gpu_util_pct`, `sm_clock_mhz`, `temp_c`. For a MIG slice
    these describe the whole card (assumes the other slice is idle), and `gpu_util_pct` is usually empty.
  - From vLLM's `/metrics`: `kv_cache_usage_pct`, `requests_running`, `requests_waiting`, and the cumulative counters
    `preemptions_total`, `prefix_cache_queries_total`, `prefix_cache_hits_total` (diff consecutive rows for rates;
    hits ÷ queries over an interval is the prefix-cache hit rate).
- `config.json` also records `cached_tokens_reported`: whether this vLLM version reports per-call cached tokens
  when streaming. If false, `cached_tokens` in `calls.jsonl` is empty; use the prefix-cache counters instead.

All timestamps are Unix wall-clock seconds, so the files can be joined.

## Modeling decisions

- Only Claude Code sessions are used, because they have per-call token usage. Sessions whose id starts with
  `agent-` are skipped: they are subagent transcripts (e.g. warm-up calls), not user sessions.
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

## Shared KV pool (KV sharing, step 1)

Requires vLLM 0.34 (uses its `OffloadingConnector` with `TieringOffloadingSpec`). Setting `KV_POOL_BYTES`
makes `launch_vllm.sh` add a secondary tier that copies every offloaded KV chunk into a pool in `/dev/shm`,
and loads chunks back from it when neither the GPU nor the instance's own CPU tier has them:

    GPU <-> instance CPU tier (vLLM, KV_CPU_BYTES) <-> shared pool (shared_pool_tier.py, KV_POOL_BYTES)

Instances started with the same `KV_POOL_NAME` share one pool; each chunk is stored once. Chunk size and
layout are taken from the running model, never assumed, and an instance whose layout differs from the
pool's refuses to start. Both sizes are in bytes and must fit in `/dev/shm` together; nothing is assumed
about the GPU or host memory. `cleanup.sh` deletes the pool unless `KEEP_KV_POOL=1`.

Test (stops/starts vLLM itself; checks that a fresh instance loads the KV from the pool and generates
identical output):

    KV_CPU_BYTES=$((4 * 2**30)) KV_POOL_BYTES=$((16 * 2**30)) MODEL=Qwen/Qwen3-4B ./test_kv_pool.sh <UUID> 8100

`KV_POOL_VERIFY=1` records a CRC32 checksum of every chunk stored and checks it on every load (a failing
chunk is logged as `KV pool checksum mismatch` and recomputed instead of loaded). It costs CPU time, so it
is meant for testing. `python3 kv_pool.py verify <pool name>` checks every chunk of a pool offline.

Two instances sharing one pool (step 2): KV computed on one is loaded by the other, live and under
concurrent load, and must reproduce the reference output exactly:

    KV_CPU_BYTES=... KV_POOL_BYTES=... MODEL=... ./test_kv_share.sh <UUID_A> 8100 <UUID_B> 8101
