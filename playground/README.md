# SWE-chat trace replay on vLLM

Run every command from this folder (the project root). For a one-page list of every setting, config file and argument, see REFERENCE.md.

```
launch_vllm.sh        start one vLLM instance on one GPU or MIG slice (via Apptainer), wait until ready
launch_cluster.sh     start every GPU of a topology file (locations, links, virtual locations), sharing one pool
run_experiment.sh     run one replay client across one or more instances (or a topology), with a GPU sampler
                      per instance, idle-power baselines before and after, and a copy of the KV pool's records
cleanup.sh            stop every experiment process on this node, clear leftover shared memory, check that
                      the devices you launched on are free again
plot_results.py       decode throughput over time, call/turn latency CDFs, live sessions (needs matplotlib)
replay/
  replay.py           the client: Poisson (or --slots) session arrivals, mock harness, routing, per-call logging
  sample_sessions.py  a random session list for replay.py --sessions (n sessions that can run as listed)
  trace_collector.py  receives vLLM's per-request traces (VLLM_TRACE=1): time queued and prefill time per call
  gpu_sampler.py      GPU power/energy/utilization and vLLM's KV usage, queue, preemptions, per second
  policies/           routing policies, one file each (round_robin.py, least_loaded.py, power_drain.py); __init__.py has the
                      Router base class, @register and the cluster state every decision sees
  skewed_sessions.py  a --sessions list that gives one GPU only large sessions and the other only small ones
                      under round_robin (synthetic imbalance)
  topology.py         topology files: validation, sites, the link of every direction (used by the scripts)
  cap_compliance.py   per-location power-cap compliance of a run (aggregate mean power per window)
  calibrate.py        measures this node's real copy paths (GPU <-> host, host <-> pool, disk, GPU <-> GPU)
examples/
  topology.json       two GPUs at A, one at C, virtual B; A -> B continuous
  caps_per_location.json  power caps per location of examples/topology.json (--power-caps)
  caps_200_400.json   power caps for two instances without a topology (locations = ports 8100, 8101):
                      200/400 W for 10 minutes, then swapped
traces/
  prepare_trace.py    SWE-chat parquet -> traces.jsonl (token counts, tool idle, think times)
  fetch_openhands_prompt.py   OpenHands' system prompt (release 1.6.0), for --system-prompt
kvshare/              loaded by vLLM (launch_vllm.sh puts this folder on its Python path)
  kv_pool.py          shared host-memory KV chunk pool (/dev/shm slots + SQLite index), emulated network
  shared_pool_tier.py vLLM secondary tier storing/loading KV chunks in that pool
tests/
  test_kv_pool_unit.py     unit tests (no GPU): pool, per-site capacity, emulated network, tier, stress
  test_replay_routing.py   routing, custom policies, --topology and virtual-location tests (no GPU, mock servers)
  test_topology.py         topology.py, cap_compliance.py, launch_cluster.sh/run_experiment.sh --topology,
                           calibrate.py (no GPU)
  test_policies.py         the policy API: registering, built-in rules, cluster state, power windows (no GPU)
  test_skewed_sessions.py  skewed_sessions.py: sizes, the list's pattern, placement under round_robin (no GPU)
  test_slots.py            the --slots start schedule and --warm-start's starting turns (no GPU)
  test_sessions.py         session lists: --sessions parsing and checks, sample_sessions.py (no GPU)
  test_tracing.py          VLLM_TRACE: trace_collector.py and launch_vllm.sh's tracing flags (no GPU)
  test_kv_pool.sh          end-to-end, one instance (step 1)      + check_kv_pool.py (shared helpers)
  test_kv_share.sh/.py     end-to-end, two instances sharing a pool (step 2)
  test_kv_network.sh/.py   end-to-end, emulated network (step 3)
  test_kv_capacity.sh/.py  end-to-end, each instance's own room in the pool (static split)
  test_kv_unlimited.sh/.py end-to-end, the unlimited index-only pool (KV_POOL_BYTES=unlimited)
  test_kv_disk.sh/.py      end-to-end, emulated disks (KV_DISK=1)
  test_kv_topology.sh/.py  end-to-end, a topology with a virtual location (launch_cluster.sh)
  run_tests.sbatch         all of the above as one Slurm batch job: sbatch tests/run_tests.sbatch
data/                 inputs: SWE-chat parquet files, traces.jsonl, openhands_system_prompt.txt
logs/                 created by launch_vllm.sh: vLLM logs, PID and device files
results/              one folder per run
```

## Steps

```bash
# 0. Download the needed tables (gated dataset: accept the terms on HF and `huggingface-cli login` first)
huggingface-cli download SALT-NLP/SWE-chat --repo-type dataset --local-dir data \
    --include conversations.parquet

# 1. Build the trace (needs pandas + pyarrow; `pip install --user pandas pyarrow` if missing)
python3 traces/prepare_trace.py --data-dir data --out data/traces.jsonl

# 2. Start one instance per device. Use the GPU-... or MIG-... UUIDs from `nvidia-smi -L`.
#    Setup A: one MIG slice on each of two RTX Pro 6000s
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3.8-27B-FP8 MAX_MODEL_LEN=131072
./launch_vllm.sh MIG-aaaa 8100
./launch_vllm.sh MIG-bbbb 8101
#    Setup B: two whole A16 GPUs (MAX_MODEL_LEN unset = the model's own limit)
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3-4B; unset MAX_MODEL_LEN
./launch_vllm.sh GPU-aaaa 8100
./launch_vllm.sh GPU-bbbb 8101

# 3. Optional: OpenHands' system prompt as a prefix shared by every session (needs internet once)
apptainer exec "$SIF" python3 traces/fetch_openhands_prompt.py --out data/openhands_system_prompt.txt

# 4. Run the replay. Independent instances: one client each, as before ...
./run_experiment.sh results/dev0 <UUID-0>:8100 -- --trace data/traces.jsonl --mean-interarrival 60 --duration 3600 &
./run_experiment.sh results/dev1 <UUID-1>:8101 -- --trace data/traces.jsonl --mean-interarrival 60 --duration 3600 --seed 1 &
wait
#    ... or one client routing sessions across both (start them with a shared KV pool, see below)
./run_experiment.sh results/shared <UUID-0>:8100 <UUID-1>:8101 -- --trace data/traces.jsonl \
    --mean-interarrival 30 --duration 3600 --policy least_loaded --migrate turn --on-move wait \
    --system-prompt data/openhands_system_prompt.txt
#    ... or a topology: locations, links and virtual locations in one file (see "Topologies")
KV_POOL_BYTES=$((64 * 2**30)) KV_CPU_BYTES=$((64 * 2**30)) ./launch_cluster.sh examples/topology.json
./run_experiment.sh results/topo --topology examples/topology.json -- --trace data/traces.jsonl \
    --mean-interarrival 30 --duration 3600 --policy power_drain --migrate call \
    --power-caps examples/caps_per_location.json

# 5. Stop everything (servers, engine processes, samplers, clients) before the next launch
./cleanup.sh
```

## Outputs (per `OUT_DIR`)

- `calls.jsonl`: one row per LLM call: session/turn/agent/call index, `start_time`, `prompt_tokens`,
  `output_tokens` (from vLLM's usage), `cached_tokens` and `cache_hit_rate`, `ttft_s` (queueing + prefill),
  `decode_s`, `tpot_s`, `max_itl_s`, `e2e_s`, `status` (`ok` / `error` / `aborted`), `partial` (true for a
  call that did not finish, e.g. aborted at the end of the run: its `output_tokens` are the tokens it
  generated until then, counted from the token ids as they streamed in, and its `decode_s`/`tpot_s`/`e2e_s`
  cover that part; count them in throughput, not in latency), `instance`, `warmup`, `moved` (true on the
  first call of a turn that moved the session), `request_id`.
- `events.jsonl`, per session: `session_start` (`instance`, `turns_total`, `peak_context_tokens`, `live_sessions`:
  sessions running at that moment, this one included; with `--slots` also `slot` and `scheduled_at`; with
  `--warm-start` also `first_turn`), `turn_start` (`turn`, `instance`, `context_tokens`, and `moved_from` when
  the session moved for this turn; both record `calls_in_flight` and `active_context_tokens`, what the router
  saw per instance just before placing the turn), `migration_end` (one per moved call, see Routing),
  `turn_end` (`turn`, `instance`, `llm_calls`, `duration_s`; written once the turn's last call
  and its tool time are done), then one of `session_end`, `session_clipped`
  (`turn` and the context it needed vs. `max_model_len`), `session_cut` (stopped by the time limit) or
  `virtual_move` (it left for a virtual location, see "Topologies").
  Per run: `power_cap` (`location`, `cap_w`), `sessions_exhausted` (every session of the trace has started) and, last, `run_end` (`reason`:
  `duration` or `all_sessions_finished`; `sessions_started`, `sessions_available`, `sessions_exhausted`,
  `sessions_cut`, `sessions_failed`).
- `config.json`: arguments, model, `max_model_len`, number of sessions available, `instances` (per instance:
  its URL and location; with a topology also its GPU and site), `topology_config`, `power_cap_schedules`.
- `topology.json` (with `--topology`) and `nvidia_smi_L.txt` (which MIG slices share a card), from
  `run_experiment.sh`.
- `gpu_<PORT>.csv`, one per instance: one row per second.
  - From the GPU: `power_w`, `energy_j` (cumulative), `gpu_util_pct`, `sm_clock_mhz`, `temp_c`. For a MIG slice
    these describe the whole card (assumes the other slice is idle), and `gpu_util_pct` is usually empty.
  - From vLLM's `/metrics`: `kv_cache_usage_pct`, `requests_running`, `requests_waiting`, and the cumulative counters
    `preemptions_total`, `prefix_cache_queries_total`, `prefix_cache_hits_total` (diff consecutive rows for rates;
    hits ÷ queries over an interval is the prefix-cache hit rate).
- `config.json` also records `cached_tokens_reported`: whether this vLLM version reports per-call cached tokens
  when streaming. If false, `cached_tokens` in `calls.jsonl` is empty; use the prefix-cache counters instead.

- `kv_pool.db`: a copy of the shared KV pool's index at the end of the run (holdings, transfers, waits, loads,
  evictions; with virtual locations also `virtual_holdings` and `requests`), if a pool was used.
- `vllm_<PORT>.log`: a copy of each instance's vLLM log, from its launch to the end of the run.

All timestamps are Unix wall-clock seconds, so the files can be joined.

## Bounded load: `--slots N`

Sessions in the trace last much longer than a run (long user think times between turns), so with a plain
Poisson process the number of live sessions keeps growing during a run and any interarrival eventually
overloads the instances. `--slots N` bounds it while keeping the arrivals the same for every policy:

- the first N sessions start as a Poisson process (`--mean-interarrival`), one per slot;
- after that, a new session starts whenever a slot frees up, and a slot frees up when its session *would*
  end if every LLM call took no time: its start plus its think and tool times from the trace (up to the
  turn where it would be clipped). A slot freed while the first N are still starting waits until they have.

The whole schedule is computed before the run from the trace and `--seed` alone, so every policy gets
exactly the same sessions at exactly the same times (`scheduled_at` in `session_start`). Real sessions also
spend time in LLM calls, so they run past their slot's end and `live_sessions` rises above N: to a steady
level while the instances keep up, and without bound when they are overloaded. How far above N it goes is a
direct measure of how much a policy slows sessions down; `plot_results.py` plots it (`live_sessions.png`).
The end-of-run summary prints the maximum. Compare policies over the same window after the first N have
started.

### Warm start: `--warm-start` (with `--slots`)

A plain run starts every session at its first turn, so all sessions are young at once: their contexts are
still small, and they grow together for about a session's lifetime (hours), so the load keeps rising
through any run of reasonable length. A system that has been running for long has sessions of every age
at once. With `--warm-start`, the first N sessions start part-way through their lives instead:

- each one starts at the turn going on at a moment chosen uniformly over its life (its think and tool time,
  up to any turn that would be clipped), so a session is caught in a long turn more often than in a short
  one (`replay.warm_turn`); the turns before it are skipped, and it starts at once (no think time);
- the choice has its own random stream (from `--seed`), so every policy gets the same starting turns, and
  the slot schedule uses the time left from that turn on; sessions that replace them start at turn 0;
- `session_start` records the starting turn as `first_turn`.

Nothing of a warm session's earlier context is cached anywhere, so its first call prefills that whole
context: a burst of prefill and cache misses at the start, which is not what the policies should be judged
on. The run writes a `measurement_start` event once every warm session has finished its first call (or
ended): measure from there. Those first calls are marked `warmup: true` in `calls.jsonl`, so leave them
out too; the rest of a warm session's first turn hits the cache like any running session's and counts as
usual. `plot_results.py` does both: its call CDFs only count calls that started at or after
`measurement_start` and are not warm-up (its turn CDF leaves out a warm session's first turn, which
includes that call), and its plots over time mark it. Spreading the first N starts with
`--mean-interarrival` (e.g. 5 s) keeps the prefill burst manageable.

    ... --slots 10 --warm-start --mean-interarrival 5 --duration 900 --seed 0

## Per-request queue and prefill times: `VLLM_TRACE=1`

`calls.jsonl` has when each call was sent and when its first token came back; what happened in between
(waiting in vLLM's queue, then the prefill) is not visible from the client. With `VLLM_TRACE=1` set for both
`launch_vllm.sh` and `run_experiment.sh`, vLLM records it for every request:

    export VLLM_TRACE=1
    ./launch_vllm.sh <UUID> 8100
    ./run_experiment.sh results/run1 <UUID>:8100 -- ...

`launch_vllm.sh` starts vLLM with `--otlp-traces-endpoint http://127.0.0.1:<PORT+20000>/v1/traces` (OpenTelemetry,
built into vLLM); `run_experiment.sh` runs `replay/trace_collector.py` there for the run, which writes
`traces_<PORT>.jsonl`, one line per finished request: `request_id` (as in `calls.jsonl`, to join on),
`arrival`, `queue_s` (from entering vLLM's queue until first scheduled: includes waiting for KV room and for
cached KV to load from the CPU tier or pool), `prefill_s` (first scheduled to first token), `prefill_start`
(Unix seconds, the same clock as the other files), `ttft_s`, `decode_s`, `e2e_s` and token counts. vLLM sends
the traces every 5 s, so the collector only receives them while `run_experiment.sh` runs; requests aborted at
the end of a run may have none. vLLM's stats logging must be on (the default; not `--disable-log-stats`).
If that port is taken, set `VLLM_TRACE_PORT_OFFSET` (default 20000) to another value, the same for both
scripts (and relaunch vLLM); `cleanup.sh` also stops collectors left running.

Overhead: one span per finished request, built in vLLM's API server process and sent in batches from a
background thread; nothing runs on the GPU or in the scheduler. Expect it to be lost in the noise (tens of
microseconds of CPU per request). Do not add `--collect-detailed-traces`, which times every model step.

## A fixed list of sessions: `--sessions FILE`

`--sessions FILE` runs exactly the sessions listed in FILE, in the listed order, and no others: they
arrive as the Poisson process of `--mean-interarrival` (seeded by `--seed`), and when the list runs out,
no more sessions start (nothing is reused); the run ends when they have all finished or at `--duration`.
One session per line: its ID and, optionally, the turn it starts at (default 0, its first turn). Blank
lines and lines starting with `#` are ignored:

    # SESSION_ID START_TURN
    3f2a9c... 4
    77b0e1... 0
    c41d08...

A session with a start turn above 0 starts part-way through its life, like a `--warm-start` session: its
first call is marked `warmup`, and the run writes `measurement_start` once every such session has finished
its first call. Give start turns to the first sessions of the list (as
`sample_sessions.py --warm K` does): a late one would hold back `measurement_start` until it arrives.

The run is refused, naming every problem, unless each listed session can run as given: its ID is in the
trace, it is listed once, `--max-context` does not leave it out, its start turn is one of its turns, and
that turn fits in the model's `max_model_len` (after `--token-scale`). A session that fits from its start
turn but not later is still stopped at the turn that does not fit (`session_clipped`), as always. A copy
of the list is kept with the results (`sessions.txt`).

The list only replaces the shuffled trace as the source of sessions: they still arrive as the Poisson process
of `--mean-interarrival`, or by `--slots` (with `--warm-start`), in the listed order. `--warm-start` chooses
the first N sessions' start turns itself, so with it the list must leave every start turn at 0
(`sample_sessions.py` without `--warm`; otherwise the run is refused).

`replay/sample_sessions.py` writes such a list: n sessions in a random order (seeded), each one able to
run as listed when replay.py is run with the same `--max-context` and `--token-scale`:

    python3 replay/sample_sessions.py --trace data/traces.jsonl -n 40 --out sessions.txt \
        --max-model-len 220000 [--max-context N] [--token-scale F] [--warm K] [--seed 0]
    ./run_experiment.sh results/one <UUID>:8100 -- --trace data/traces.jsonl --sessions sessions.txt \
        --mean-interarrival 30 --duration 1800

`--max-model-len` is the model's `max_model_len` (default `--max-context`, else no limit). With `--warm K`,
the first K sessions get start turns chosen as `--warm-start` does.

Several runs in a row need no restart of vLLM between them (only to change its settings): each run sends
its own token IDs (`--token-salt`), so nothing cached by an earlier run is ever hit. The vLLM counters in
`gpu_<PORT>.csv` (preemptions, prefix-cache queries and hits) keep counting across runs: take differences
within a run. `kv_pool.db` also keeps the earlier runs' entries.

With one instance (`--url` once, or one `DEVICE_UUID:PORT` for `run_experiment.sh`), only `--policy round_robin`
(the default) runs: every other policy could only make the same choice. A shared KV pool is not needed.

## Power caps, per location

Each location can be given a time-varying power cap. It changes nothing in the system (no policy acts on
it); it is logged, and its compliance measured. Either from a file, per location a list of `[duration_s,
cap_w]` steps (the last cap holds after them; a location left out has no cap):

    {"A": [[600, 500], [600, 300]], "C": [[600, 250], [600, 400]]}      # --power-caps caps.json

or random (`--power-cap-random`): per location, steps lasting `--power-cap-step-seconds MIN MAX` (default
600 900 s), each with a cap of `--power-cap-base` (default 250 W, always available) plus a flexible headroom
drawn from `--power-cap-flex MIN MAX` (default 0 200 W; a curtailment takes it away), from a random stream
of their own (seeded by `--seed`: the same caps for every policy). Without `--topology`, each instance is its
own location, named after its port (`examples/caps_200_400.json`). `config.json` has the schedules
(`power_cap_schedules`), and a `power_cap` event (`location`, `cap_w`) marks when each step begins.

**Compliance** is the aggregate mean power of all the location's GPUs over a window (default 60 s):

    python3 replay/cap_compliance.py results/run1 [--window 60]

For each window (consecutive from the run's start, the clock of the cap steps) and location: each card's
mean power over its samples in the window (`gpu_<PORT>.csv`), summed over the location's cards; compliant
if that is at most the cap (a window that straddles two cap steps is held to the lower one). It writes
`cap_compliance.csv` (also marking windows before `measurement_start`) and prints, per location, the share
of windows within the cap and the largest excess. MIG slices report their whole card's power (NVML cannot
measure a slice): slices of one card at the same location count that card once (`run_experiment.sh` saves
`nvidia_smi_L.txt`, which says which slices share a card), and work on the card's other slices (someone
else's, too) counts. `plot_results.py` draws each location's power against its cap (`power_<run>.png`).

## Modeling decisions

- Only Claude Code sessions are used, because they have per-call token usage. Sessions whose id starts with
  `agent-` are skipped: they are subagent transcripts (e.g. warm-up calls), not user sessions.
- One LLM call = one original API response (`response_id`). Prompt length = input + cache-creation + cache-read tokens.
- Prompts are random token IDs. Each agent keeps one growing token sequence (previous prompt + the tokens
  vLLM actually generated + new tokens), so prefix-cache reuse resembles a real harness. If the original
  context shrank (e.g. compaction), only the originally cached prefix is reused. The IDs come from a random
  stream per session seeded by `--seed`, the session's place in the run and `--token-salt`: a new random
  salt each run (saved as `token_salt` in `config.json`), so runs back to back on the same server never hit
  an earlier run's KV, even for the same sessions; only the `--system-prompt` prefix is shared, as on any
  server that has been running. Arrivals, start turns and lengths do not depend on the salt. Give a run's
  `token_salt` to send exactly its tokens again.
- Output length is forced with `min_tokens = max_tokens = n` and `ignore_eos`.
- Tool idle time = last tool result − end of the LLM response; parallel tools overlap.
- Subagents are treated like any other tool call: spawning one is idle time, until its result came back in
  the original session; the subagent's own LLM calls are not sent to vLLM. (Traces built by an older
  prepare_trace.py, which replayed subagents and left their time out of the tool idle time, are refused:
  rebuild traces.jsonl.)
- Think time = next user prompt − end of the previous turn.
- A session stops (logged as `session_clipped`) at the first turn whose largest call would exceed `max_model_len`.

## Shared KV pool (KV sharing, step 1)

Requires vLLM 0.34 (uses its `OffloadingConnector` with `TieringOffloadingSpec`). Setting `KV_POOL_BYTES`
makes `launch_vllm.sh` add a secondary tier that copies every offloaded KV chunk into a pool in `/dev/shm`,
and loads chunks back from it when neither the GPU nor the instance's own CPU tier has them:

    GPU <-> instance CPU tier (vLLM, KV_CPU_BYTES) <-> shared pool (kvshare/shared_pool_tier.py, KV_POOL_BYTES)

Instances started with the same `KV_POOL_NAME` share one pool file, but not its room: like the GPU and
CPU tiers, the pool is split statically. Each instance ("site") gets `KV_POOL_BYTES` of its own (values
may differ per instance; the file holds their sum), as if each site had its own host memory:
- a site holds the chunks it stored, computed itself or received over the emulated network, and they
  count against its own room only;
- a site that runs out of room evicts its own least-recently-used chunks (never ones it is reading or
  still writing), and can never take room from, or evict the chunks of, another site;
- receiving a chunk takes room at the receiver, as a real copy would. A chunk held by several sites is
  kept once in the file (the copies are identical) but counts at each of them, and stays until the last
  site drops it.
So a busy instance can't grow into a quiet one's share. In `continuous` mode every chunk is pushed to the
other sites, so a busy site's stream does fill the receivers' room (as replication would in reality).

Chunk size and layout are taken from the running model, never assumed, and an instance whose layout
differs from the pool's refuses to start. All sizes are in bytes and must fit in `/dev/shm` together;
nothing is assumed about the GPU or host memory. `cleanup.sh` deletes the pool unless `KEEP_KV_POOL=1`;
an instance restarted on a kept pool must keep its `KV_POOL_BYTES` (or use another `KV_SITE`). The run's
`kv_pool.db` has the per-site `holdings`, every `transfers` and every `evictions` (which site dropped which
chunk, when).

**Unlimited pool (`KV_POOL_BYTES=unlimited`, every instance).** An index-only pool that emulates
infinite room: it keeps the full bookkeeping (which site holds which chunk, the emulated transfers and
their timing, hits, misses, waits) but no KV bytes, so nothing is ever evicted and it needs no host
memory. A load from the pool fills the GPU blocks with zeros instead of the real KV, at the same moment
the real copy would have finished. So hit rates, transfers, waits, TTFT and throughput are as with an
infinitely large pool, but the tokens generated after a pool load are not the real ones (the client
only uses token counts, so the replay is unaffected; the output text is meaningless). The GPU and CPU
tiers are untouched: they hold and serve real KV as before, and `KV_CPU_BYTES` must still be set (each
load is staged through it). Every instance on the pool must be unlimited (mixing is refused), and
`KV_POOL_VERIFY=1` is refused (there are no bytes to check). Test:

    KV_CPU_BYTES=$((4 * 2**30)) MODEL=Qwen/Qwen3-4B ./tests/test_kv_unlimited.sh <UUID_A> 8100 <UUID_B> 8101

Test of the split (busy A floods its room while quiet B holds a prompt; A must never take B's room, and B's
prompt must still be served from B's copy). Keep `KV_POOL_BYTES` small here, a few prompts' worth:

    KV_CPU_BYTES=$((4 * 2**30)) KV_POOL_BYTES=$((2 * 2**30)) MODEL=Qwen/Qwen3-4B \
        ./tests/test_kv_capacity.sh <UUID_A> 8100 <UUID_B> 8101

Test (stops/starts vLLM itself; checks that a fresh instance loads the KV from the pool and generates
identical output):

    KV_CPU_BYTES=$((4 * 2**30)) KV_POOL_BYTES=$((16 * 2**30)) MODEL=Qwen/Qwen3-4B ./tests/test_kv_pool.sh <UUID> 8100

`KV_POOL_VERIFY=1` records a CRC32 checksum of every chunk stored and checks it on every load (a failing
chunk is logged as `KV pool checksum mismatch` and recomputed instead of loaded). It costs CPU time, so it
is meant for testing. `python3 kvshare/kv_pool.py verify <pool name>` checks every chunk of a pool offline,
the pool's bookkeeping (no site over its room, every used slot held by a site, ...), and prints how full
each site is.

Two instances sharing one pool (step 2): KV computed on one is loaded by the other, live and under
concurrent load, and must reproduce the reference output exactly:

    KV_CPU_BYTES=... KV_POOL_BYTES=... MODEL=... ./tests/test_kv_share.sh <UUID_A> 8100 <UUID_B> 8101

**Emulated disks (`KV_DISK=1`, every instance).** The unlimited pool above is an infinite tier
that costs nothing to read, so an instance whose CPU tier overflows gets its own KV back for free. With
`KV_DISK=1`, each instance instead keeps its pool holdings on its own emulated disk of `KV_POOL_BYTES`
(e.g. `1e12` for 1 TB), evicting its least recently used chunks when full (a later request for them is
recomputed). Like the unlimited pool it is index-only: no KV bytes are kept, loads return zeros, and it
needs no host memory. vLLM's own CPU tier (`KV_CPU_BYTES`) is unchanged and real: vLLM looks there
first, and asks the disk only on a miss. Timing, with NVMe defaults:

- `KV_DISK_READ_BW` (default `4e9` bytes/s), `KV_DISK_WRITE_BW` (`2e9`), `KV_DISK_LATENCY` (`1e-4` s per operation).
- Every chunk an instance stores is written to its disk, and every chunk it receives over the network is
  written there once it arrives. Every load from the pool is a read from the instance's disk: the request
  waits (RETRY) until the read is done. So the data path is network -> disk -> CPU tier -> GPU.
- Each disk does one operation at a time (reads and writes share it), in the order they are booked. A
  write of a chunk still on the network is done no earlier than its arrival plus its write time, without
  holding up the operations booked after it.
- Sending a chunk to another instance does not wait for the sender's disk (it sends from memory).
- `kv_pool.db` logs every operation in `disk_ops` (site, read or write, when booked, started and done);
  waits for disk reads are included in `waits` and in `migration_end`'s `kv_wait_s`.

    KV_POOL_BYTES=1e12 KV_DISK=1 KV_CPU_BYTES=$((52 * 2**30)) KV_TRANSFER_MODE=continuous \
        KV_LINK_BANDWIDTH=1e9 KV_LINK_LATENCY=0.05 ./launch_vllm.sh <UUID> 8100

Test: `./tests/test_kv_disk.sh <UUID_A> 8100 <UUID_B> 8101` (uses a small CPU tier and a slow disk so
the effects show up quickly).

## Emulated network between instances (KV sharing, step 3)

Each instance is a "site" (default name `instance-<PORT>`). A site can use a chunk it does not hold only
after receiving it (into its own room, see above) over an emulated link (one per direction) that sends one
chunk at a time: it departs when the link is free, takes chunk bytes / bandwidth, and arrives `latency`
later. Until then the lookup answers "retry later": vLLM holds that request and keeps serving others.

    KV_TRANSFER_MODE=instant      no network delay (default; steps 1-2): a chunk is received as soon as a
                                  request at another site needs it (still a copy: it takes room there)
    KV_TRANSFER_MODE=continuous   every stored chunk is sent to every other site right away
    KV_TRANSFER_MODE=on_demand    a chunk is sent when a request at another site needs it
A chunk is sent by the site that stored it, or, if that site has evicted it, by another site holding it.
    KV_LINK_BANDWIDTH=<bytes/s>   KV_LINK_LATENCY=<s>   KV_LINKS='{"instance-8100->instance-8101": {...}}'
These variables give every link the same mode. For a mode per link, links without emulated delay
(`physical`) and virtual sites, use a topology file and launch_cluster.sh (see "Topologies").

Copying a chunk into the pool is an artifact of the emulation (a real site would send it straight from
host memory), so it overlaps the emulated transfer: a transfer can start as soon as vLLM hands the chunk
to the pool tier, and the chunk is usable at max(network arrival, written to the pool). In continuous
mode, streams start at that handover. `transfers.ready_at` records when each chunk was written, so
`ready_at - visible_at > 0` is copy time the network could not hide. vLLM's own GPU -> CPU copy before the
handover is not hidden (a real source site pays it too).

A request waits for chunks whose store is still in progress (handed over, not yet written) instead of
recomputing them, in every mode; a store not written within 30 s (`store_timeout`) counts as missing.
Chunks still in vLLM's own GPU -> CPU copy, before the handover, are not known to the pool yet, so a
lookup in that window still misses them.

All instances sharing a pool must use the same settings (checked at startup). A site that computes a
chunk itself has it without a transfer. In continuous mode, a site that joins later does not receive
chunks stored before it joined. A request can opt out of loading (and so of waiting), recomputing
instead, with `"kv_transfer_params": {"max_load_tokens": 0}`.

The pool's index records every transfer (`transfers`: chunk, src, dst, trigger = request id or
"stream", departure and arrival) and each request's wait (`waits`: first lookup that had to wait,
arrival of the last chunk it waited for, number of chunks). Every load from the pool is timed too
(`loads`: when vLLM handed it to the pool tier, when the copy pool -> CPU tier started and ended, and when
the tier reported it done to vLLM, which then copies it CPU -> GPU). Requests are found by their vLLM id,
which contains the client's `X-Request-Id`. A moved call's timeline is then: sent (`calls.jsonl`
`start_time`) -> done waiting (`waits.wait_until`) -> load handed over (`loads.submitted_at`) -> copied
(`loads.copied_at`) -> reported (`loads.reported_at`) -> first token (`start_time + ttft_s`); a gap before
`submitted_at` is vLLM holding the request back, e.g. for room in its CPU tier or GPU cache.

Tests:

    apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py -v          # no GPU, seconds
    KV_CPU_BYTES=... KV_POOL_BYTES=... MODEL=... ./tests/test_kv_network.sh <UUID_A> 8100 <UUID_B> 8101

## Topologies: locations, links and virtual locations

A topology file groups the node's GPUs into locations and says how every two of them are connected
(`replay/topology.py` has the format; `examples/topology.json`):

```json
{"transfer_mode": "on_demand",
 "locations": {
    "A": {"gpus": [{"id": "MIG-aaaa", "port": 8100}, {"id": "MIG-bbbb", "port": 8101}],
          "link": {"type": "physical"}},
    "B": {"gpus": []},
    "C": {"gpus": [{"id": "MIG-cccc", "port": 8102}]}},
 "wan": {"bandwidth": 1.25e9, "latency": 0.03},
 "wan_overrides": {"A->C": {"bandwidth": 6e8, "latency": 0.08},
                   "A->B": {"bandwidth": 1.25e9, "latency": 0.03, "mode": "continuous"}},
 "disk": {"read_bandwidth": 4e9, "write_bandwidth": 2e9, "latency": 1e-4}}
```

    python3 replay/topology.py show examples/topology.json   # every site and link
    KV_POOL_BYTES=... KV_CPU_BYTES=... ./launch_cluster.sh examples/topology.json
    ./run_experiment.sh results/topo --topology examples/topology.json -- <replay.py args>

Every GPU is one vLLM instance and one site of the shared pool, named `<location>/<port>`; all of them run on
this node (the pool lives in `/dev/shm`). `launch_cluster.sh` starts them all at once with the same settings
(`SIF`, `MODEL`, `VLLM_ARGS`, `KV_POOL_BYTES`, `KV_CPU_BYTES`, ...; each its own `KV_SITE`, and the whole network
as `KV_NETWORK`). The links, one per direction between every two sites:

- two GPUs at the same location: the location's `link` (default `{"type": "physical"}`);
- between locations: `wan_overrides["X->Y"]` for that direction, otherwise `wan`;
- each link may set its own `mode` (`continuous`: every chunk is streamed over it as it is stored;
  `on_demand`: sent when a request at the other end looks it up); otherwise `transfer_mode` (default
  `on_demand`).

**Virtual locations** (no GPUs, like B): a policy can move sessions there (`state.leave`, or by naming the
location from `route_turn`/`route_call`), never place them. A session told to leave starts copying the context
of its last finished call there at once, in the background (pre-copy), while it finishes what it is doing;
at its next routing point (next call with `--migrate call`, next turn with `--migrate turn`; at once if idle)
the rest of its KV is sent and the client sends it no more requests: its later calls count as running at
the virtual location. The KV goes there exactly as to a real location: over the topology's link, queued one
chunk at a time, and only the chunks not there yet (pre-copied, streamed over a continuous link, or shared
with other sessions, e.g. the system prompt). In the pool, the virtual location has no room limit, no disk,
and keeps no bytes (only when each chunk arrived: `virtual_holdings`); nothing is ever sent from it.
`virtual_move` records when the session was told (`told_at`), the pre-copy (`precopy_at`, `chunks_precopied`),
the rest sent at leaving (`sent_at`, `chunks_sent`, `chunks_already_there`, `chunks_missing`: not in the pool
any more) and `kv_arrived_at`, when its last chunk is there (`transfer_s` from `sent_at`, `total_s` from
`told_at`; negative if it was all there already). The transfers are in `kv_pool.db` (`transfers`, trigger
`leave-s<session>`). `replay/policies/power_drain.py` moves sessions there to meet power caps.

### How accurate are the transfer times?

What is real and what is emulated, for a chunk going from the GPU of site X to the GPU of site Y:

| step | |
|---|---|
| GPU -> host memory at X (vLLM's CPU tier) | real copy (PCIe, or the MIG slice's share of it) |
| host memory -> shared pool | real copy, overlapped with the wire below (a real sender sends from host memory) |
| the wire X -> Y | `physical` link: nothing added, the pool copy *is* the path. Emulated link: chunk bytes / bandwidth, one chunk at a time per direction, + latency |
| disk at Y (with `disk`) | emulated: written as it arrives, read on each load, one operation at a time |
| shared pool -> host memory at Y -> GPU | real copies |

So a `physical` link is the real path between two processes on this node, through host memory: use it for
GPUs that really share a host, whatever locations they are in. An emulated link stands for a network
between two hosts' memories; the GPU <-> host copies at both ends are real and come on top, as they would
in a real deployment with host-staged transfers. To set emulated links and disks from measurements of
this node, `replay/calibrate.py` times each real path per chunk (median over many copies):

    apptainer exec --nv "$SIF" python3 replay/calibrate.py --device-uuid MIG-aaaa --device-uuid MIG-bbbb \
        --disk-dir /scratch/$USER --pool kvpool --out data/calibration.json

`host_to_pool`/`pool_to_host` (what a `physical` link costs per chunk), `gpu_to_host`/`host_to_gpu` per device,
`disk_write`/`disk_read` (with O_DIRECT; `suggested_topology_disk` is ready to paste as the topology's
`disk`), and `gpu_to_gpu` between whole GPUs that can reach each other directly (NVLink or PCIe peer to peer).

Limits, so they are not mistaken for measurements:

- **Direct GPU-to-GPU paths are not used.** The pool always goes through host memory. An `nvlink` link in a
  topology is an emulated link (its `type` is only a label): its time is chunk / bandwidth + latency between
  the two hosts' memories, *plus* the real GPU -> host and host -> GPU copies, so it is slower than a real
  NVLink transfer (which would skip both) by about two PCIe copies per chunk (`gpu_to_host` + `host_to_gpu`
  from calibrate.py). Using a real NVLink path would need a GPU-to-GPU transfer in vLLM (its NIXL-based
  connector), not this pool.
- **MIG slices cannot reach each other directly at all** (no peer access between MIG instances), so
  between slices the real path is the host one, which `physical` measures exactly.
- Any locations may share a card or node: what is emulated is decided by the topology alone, and the real
  copies are those of the node, whatever locations the GPUs are in. Real copies compete for the node's
  PCIe and memory bandwidth like any real traffic; the emulated wires do not compete with each other except
  on the same directed link.
- Emulated disks keep no bytes (index-only pool, as with `KV_DISK=1`); their timing comes from the settings,
  which calibrate.py can measure.

## Routing sessions across instances (step 4)

With several instances (several `--url`s, or a `--topology`), one `replay/replay.py` client spreads
sessions over them. The policy places each new session (its first turn). By default that is all: every
session stays where it was placed. Migration has to be asked for: with `--migrate turn`, a policy that can
migrate picks the instance again at the start of every later turn, for that whole turn (all its LLM
calls); with `--migrate call`, also before every later call within a turn (the session may move between any
two calls). A turn's context is the prompt length of its first call (`context_tokens` in `turn_start`):
the session state the turn starts from.

    --policy round_robin    new sessions round robin over the instances (default). Never migrates
                            (--migrate is refused)
    --policy least_loaded   new sessions, and with --migrate every routing point: the instance with the
                            fewest active sessions (ties: stay put; a new session: the lowest index)

### Writing a policy

A policy is one file in `replay/policies/`: a subclass of `Router` with a `name` (its `--policy` value),
registered with `@register`. Every file there is imported at start-up, so it shows up in `--policy` (and its
options in `--help`) as soon as the file is there. `replay/policies/__init__.py` documents everything a
decision sees; in short:

```python
from policies import Router, register

@register
class Coolest(Router):
    name = "coolest"                                    # --policy coolest

    def route_session(self, session, state):            # required: a new session -> a worker index
        return min(state.workers, key=lambda w: (w.power_w[-1] or 0, w.index)).index

    def route_turn(self, session, turn, state):         # optional (asked with --migrate turn|call)
        loc = state.locations[session.location]
        if loc.cap_w and loc.power_w[-1] and loc.power_w[-1] > loc.cap_w and state.virtual:
            return state.virtual[0]                     # leave for a virtual location, for good
        return session.worker                           # the default: stay

    def route_call(self, session, call, state):         # optional (asked with --migrate call)
        return session.worker

    @classmethod
    def add_arguments(cls, parser):                     # optional: the policy's own options
        parser.add_argument("--coolest-margin", type=float, default=0.0)
```

- `route_session(session, state)` must return a worker index; `route_turn(session, turn, state)` and
  `route_call(session, call, state)` a worker index or a virtual location's name, and default to the
  session's current worker. They are asked only as `--migrate` allows (`turn`: route_turn; `call`: both), so
  without `--migrate` every policy only places. A policy that overrides neither never migrates.
- `session`: index, session_id, worker, location, status (`think` between turns, `llm_waiting`, `llm_decoding`,
  `tool`), turn and `turn_arrived_at`, call, `context_tokens`, `assigned_at` and `assignments`, `started_at`, ...
  `turn`: its index, `context_tokens`, `arrived_at`; `call`: its turn, index, `prompt_tokens`, `arrived_at`.
- `state`: `now`, `workers` (each: its `sessions`, `active_sessions`, `calls_in_flight`, `waiting_calls`,
  `active_context_tokens`, `power_w` over the last 3 complete `--power-window` windows (default 60 s; oldest
  first), `metrics`: the latest gpu_<PORT>.csv row), `locations` (each: `workers`, `virtual`, `power_w` summed
  over its cards, `cap_w` now), `sessions`, `virtual`. Power needs the samplers, i.e. `run_experiment.sh`;
  without them it is `None`.
- `state.leave(session, location)` (any decision, needs `--migrate`) tells a session to leave for a virtual
  location: its KV starts copying there at once in the background, and it leaves at its next routing point
  (next call with `--migrate call`, next turn with `--migrate turn`; at once if idle), sending only the rest.
  `replay/policies/power_drain.py` uses it.
- `self.args` has every command-line argument, `self.rng` a random stream seeded by `--seed`.
- `tests/test_policies.py` shows the state at work; `tests/test_replay_routing.py` runs a custom policy end to end.

A session is *active* on an instance from the moment one of its turns is routed there until that turn's
last call and tool time are done: while its calls run, wait in vLLM's queue, wait for their KV, or wait on
tool calls (it will decode again soon). Sessions between turns (think time) are not active. Each
`session_start` and `turn_start` records what the router saw just before placing the turn, per instance:
`calls_in_flight`, `active_sessions` and `active_context_tokens` (the sum of its active sessions'
contexts). Only what the router can see as it happens: it is never told that a session has ended, and a
session waiting for its user's next turn counts nowhere. At a routing point within a turn, the session
itself is not counted while the policy decides. With `--migrate call`, each moved call is marked `moved`,
gets its own `migration_end` (with `turn` and `call`), and with `--on-move recompute` opts out of loading;
`turn_end`'s instance is then the instance of the turn's last call.

Sessions are never placed on a virtual location (see "Topologies"); policies move them there.

A turn on another instance than the session's previous turn "moves" the session (`moved_from` in its
`turn_start` event, `moved` on the turn's first call). With `--on-move wait` that first call loads the
session's KV from the shared pool (over the emulated link: it may wait); with `--on-move recompute` it
computes it instead (`max_load_tokens: 0`). The turn's later calls find the KV on their instance. Each call is sent with an
`X-Request-Id` (`request_id` in calls.jsonl) that is part of vLLM's request id, so it can be joined with the
pool's `transfers` (trigger) and `waits` (req_id) in the run's `kv_pool.db`.

Each move also gets a `migration_end` event whose `time` is when the session's KV became usable on the new
instance (`from_instance`, `to_instance`, `request_id` of the moved call):
- `kv: "loaded"` (`--on-move wait` with a pool): the end of the moved call's wait for the pool/network, read
  from the pool's `waits` table (`--kv-pool-db`, default `/dev/shm/$KV_POOL_NAME.db`), with `kv_wait_s` and
  `chunks_waited`; or the call's send time (`kv_wait_s` 0) if it did not have to wait.
- `kv: "recomputed"` (`--on-move recompute`, or no pool): the moved call's first token, i.e. prefill done.
- `time` is null if the moved call failed.
The client looks this up in the background (vLLM writes the wait record when the call finishes), so it
never delays the session; the event can therefore come a moment after the turn's next events.

Sessions arrive in a shuffled order, each at most once. The run ends at `--duration`, or as soon as every
session has started and finished. If the trace runs out before `--duration`, no more sessions start, and
that is reported on screen and in `events.jsonl` (`sessions_exhausted`, `run_end`). Runs start empty, so
leave out a warm-up period when analyzing.

Test (no GPU, a few minutes): `apptainer exec "$SIF" python3 tests/test_replay_routing.py`

`--system-prompt FILE` tokenizes the file with the served model and puts it at the start of every agent's
context (lengths stay as recorded), so sessions share that prefix, in the GPU cache and in the pool.
