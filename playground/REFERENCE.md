# Quick reference

All settings, config files and command-line arguments in one place. README.md explains what they mean in depth.
Run everything from the project root. Python scripts run inside the image: `apptainer exec "$SIF" python3 ...`
(add `--nv` for anything that touches a GPU).

## Example runs

```bash
export SIF=$HOME/vllm.sif MODEL=Qwen/Qwen3.8-27B MAX_MODEL_LEN=131072 HF_HOME=$HOME/.cache/huggingface

# 1. Data (once)
python3 traces/prepare_trace.py --data-dir data --out data/traces.jsonl
apptainer exec "$SIF" python3 traces/fetch_openhands_prompt.py --out data/openhands_system_prompt.txt
apptainer exec "$SIF" python3 replay/sample_sessions.py --trace data/traces.jsonl -n 30 --warm 10 \
    --max-context 131072 --out data/sessions.txt

# 2a. One instance, no pool
./launch_vllm.sh MIG-aaaa 8100
./run_experiment.sh results/single MIG-aaaa:8100 -- --trace data/traces.jsonl \
    --mean-interarrival 30 --duration 3600 --slots 8 --warm-start --system-prompt data/openhands_system_prompt.txt

# 2b. Two instances sharing a pool, least_loaded with migration at turn starts
export KV_POOL_BYTES=$((64 * 2**30)) KV_CPU_BYTES=$((64 * 2**30)) KV_TRANSFER_MODE=on_demand \
       KV_LINK_BANDWIDTH=1.25e9 KV_LINK_LATENCY=0.03
./launch_vllm.sh MIG-aaaa 8100 && ./launch_vllm.sh MIG-bbbb 8101
./run_experiment.sh results/ll MIG-aaaa:8100 MIG-bbbb:8101 -- --trace data/traces.jsonl \
    --mean-interarrival 30 --duration 3600 --policy least_loaded --migrate turn --on-move wait

# 2c. A topology: locations, per-link settings, a virtual location, per-location caps, draining to it
export KV_POOL_BYTES=$((64 * 2**30)) KV_CPU_BYTES=$((64 * 2**30))
./launch_cluster.sh examples/topology.json
VLLM_TRACE=1 ./run_experiment.sh results/topo --topology examples/topology.json -- --trace data/traces.jsonl \
    --sessions data/sessions.txt --mean-interarrival 30 --duration 3600 --policy power_drain --migrate call \
    --power-caps examples/caps_per_location.json
#    (VLLM_TRACE=1 must also be set when launching, for per-request traces)

# 3. Analysis
python3 replay/cap_compliance.py results/topo --window 60
python3 plot_results.py results/ll results/topo --out plots --bin 30

# 4. Stop everything before the next launch
./cleanup.sh
```

## Environment variables

### launch_vllm.sh / launch_cluster.sh (vLLM instances)

| Variable | Default | Meaning |
|---|---|---|
| `SIF` | `$HOME/vllm.sif` | the vLLM Apptainer image (all scripts) |
| `MODEL` | `Qwen/Qwen3.8-27B` | Hugging Face model id |
| `MAX_MODEL_LEN` | model's own | `--max-model-len` |
| `HF_HOME` | unset | mounted read-only, so the cached model is visible inside the container |
| `HF_HUB_OFFLINE` | `1` | `0` to allow downloading the model |
| `VLLM_ARGS` | unset | extra `vllm serve` flags, word-split (e.g. `'--max-num-seqs 256'`; JSON without spaces) |
| `VLLM_TRACE` | `0` | `1`: per-request traces (set for launch *and* run_experiment.sh) |
| `VLLM_TRACE_PORT_OFFSET` | `20000` | trace port = instance port + this (same for both scripts) |

Shared KV pool (off unless `KV_POOL_BYTES` is set; launch_cluster.sh requires it if the topology has more than one site):

| Variable | Default | Meaning |
|---|---|---|
| `KV_POOL_BYTES` | unset | **required for a pool**: this instance's room in the pool (bytes), or `unlimited` (index-only, no bytes kept) |
| `KV_CPU_BYTES` | — | **required with a pool**: size of vLLM's own CPU tier (bytes) |
| `KV_POOL_NAME` | `kvpool` | pool name (`/dev/shm/<name>.db/.data`); also read by run_experiment.sh, cleanup.sh, replay.py |
| `KV_SITE` | `instance-<PORT>` | this instance's site name (launch_cluster.sh sets `<location>/<port>`) |
| `KV_POOL_VERIFY` | `0` | `1`: checksum every chunk (testing) |
| `KV_NETWORK` | unset | whole network as JSON (set by launch_cluster.sh from the topology); replaces everything below, so setting any of those too is refused (with a topology, the disk goes in its `"disk"` entry) |
| `KV_TRANSFER_MODE` | `instant` | `instant` \| `on_demand` \| `continuous`, the same for every link |
| `KV_LINK_BANDWIDTH` | — | bytes/s per direction (required unless `instant`) |
| `KV_LINK_LATENCY` | `0` | seconds per chunk |
| `KV_LINKS` | `{}` | per-direction overrides, `{"instance-8100->instance-8101": {"bandwidth": 1e8, "latency": 0.1}}` |
| `KV_DISK` | `0` | `1`: emulated disk per instance of size `KV_POOL_BYTES` (index-only pool: no bytes in `/dev/shm`). Without a disk (or `unlimited`), the pool keeps real bytes and needs `KV_POOL_BYTES` per instance free in `/dev/shm` |
| `KV_DISK_READ_BW` / `KV_DISK_WRITE_BW` / `KV_DISK_LATENCY` | `4e9` / `2e9` / `1e-4` | disk timing |

### run_experiment.sh

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLE_INTERVAL` | `1.0` | seconds between GPU/vLLM samples |
| `IDLE_SECONDS` | `30` | idle-power baseline before and after the replay |
| `VLLM_TRACE`, `VLLM_TRACE_PORT_OFFSET`, `KV_POOL_NAME`, `SIF` | as above | |

### cleanup.sh

| Variable | Default | Meaning |
|---|---|---|
| `STOP_TIMEOUT` | `30` | seconds before SIGKILL |
| `GPU_IDLE_MIB` | `500` | memory (MiB) above which a device counts as still busy |
| `GPU_UUIDS` | from `logs/vllm_*.device` | devices to check |
| `KEEP_KV_POOL` | `0` | `1`: keep the pool files in `/dev/shm` |

### tests/run_tests.sbatch

`TESTS` (default `unit routing pool share network capacity unlimited disk topology`), `POOL_BYTES` (8 GiB),
`CAPACITY_POOL_BYTES` (2 GiB), plus `SIF`, `MODEL`, `KV_CPU_BYTES` (4 GiB) and the launch variables.
GPU test scripts (`tests/test_kv_*.sh`) also read: `PROMPT_TOKENS`, `OUT`, and `WAN_BANDWIDTH`/`WAN_LATENCY`
(topology test) or `KV_LINK_BANDWIDTH`/`KV_LINK_LATENCY` (network/unlimited tests).

## Config files

### Topology (`--topology`, `launch_cluster.sh`; example `examples/topology.json`)

```json
{"transfer_mode": "on_demand",
 "locations": {"A": {"gpus": [{"id": "MIG-aaaa", "port": 8100}, {"id": "MIG-bbbb", "port": 8101}],
                     "link": {"type": "physical"}},
               "B": {"gpus": []},
               "C": {"gpus": [{"id": "MIG-cccc", "port": 8102}]}},
 "wan": {"bandwidth": 1.25e9, "latency": 0.03},
 "wan_overrides": {"A->B": {"bandwidth": 1.25e9, "latency": 0.03, "mode": "continuous"},
                   "A->C": {"bandwidth": 6e8, "latency": 0.08}},
 "disk": {"read_bandwidth": 4e9, "write_bandwidth": 2e9, "latency": 1e-4}}
```

| Key | Required | Meaning |
|---|---|---|
| `locations` | **yes** | name → location. Names: no `/`, no `->`. At least one GPU overall |
| `locations.X.gpus` | no (default `[]`) | list of `{"id": GPU-/MIG- UUID, "port": int}`; ids and ports unique. Empty = **virtual** location |
| `locations.X.link` | no (default `{"type": "physical"}`) | link between two GPUs of this location |
| `wan` | **yes if >1 location** | default link between locations |
| `wan_overrides` | no | `"X->Y"` → link for that one direction, replacing `wan` entirely (give all its fields) |
| `transfer_mode` | no (default `on_demand`) | mode of every link that sets none |
| `disk` | no | every GPU site's emulated disk (pool becomes index-only); size = `KV_POOL_BYTES` |

A **link** is either `{"type": "physical"}` (no emulated delay: the real host-memory path; no bandwidth/latency
allowed) or `{"bandwidth": bytes/s (required, > 0), "latency": s (default 0), "type": any label}`.
Either kind may set `"mode": "continuous" | "on_demand"`. Sites are `<location>/<port>` for GPUs and
`<location>` for virtual locations. Check a file: `python3 replay/topology.py show FILE`.

### Power caps (`--power-caps`; examples `examples/caps_per_location.json`, `examples/caps_200_400.json`)

```json
{"A": [[600, 500], [600, 300]], "C": [[900, 250]]}
```
Location → list of `[duration_s, cap_w]` steps from the run's start; the last cap holds afterwards. Locations
left out have no cap. Without `--topology`, the locations are the instances' ports (`"8100"`).

### Policies (`replay/policies/*.py`)

Not a config file but code: every `.py` file in `replay/policies/` is imported at start-up. A policy is a
subclass of `policies.Router` decorated with `@register`:

| Member | Required | Meaning |
|---|---|---|
| `name` | **yes** | the `--policy` value (letters, digits, `_`, `-`; unique) |
| `route_session(self, session, state)` | **yes** | a new session → worker index |
| `route_turn(self, session, turn, state)` | no (default: stay) | each later turn (with `--migrate turn\|call`) → worker index or virtual location name |
| `route_call(self, session, call, state)` | no (default: stay) | each later call in a turn (with `--migrate call`) → same |
| `add_arguments(cls, parser)` (classmethod) | no | the policy's own command-line options |

`self.args`: all arguments; `self.rng`: seeded random stream; `state.leave(session, location)`: send a session to a
virtual location, its KV copying there from now on (needs `--migrate`).

Built-in: `round_robin`, `least_loaded`, `power_drain` (needs `--migrate call` and power caps; options
`--drain-to LOCATION`, `--drain-idle-w W`, `--drain-order power|largest|smallest`: which GPUs go first, the
highest current draw (default) or the most / least context held by their sessions; see its docstring). Everything `session`, `turn`, `call` and `state`
hold is listed in `replay/policies/__init__.py` and README.md ("Writing a policy").

### Session list (`--sessions`; made by `replay/sample_sessions.py`)

One session per line: `<session_id> [start_turn]` (start turn default 0; above 0 = warm-started). Blank lines and
`#` comments ignored. Refused unless every session exists, is listed once, fits `--max-context`, and its start
turn exists and fits `max_model_len`.

### Trace (`--trace`; made by `traces/prepare_trace.py`)

JSONL, one session per line: `session_id`, `turns: [{think_time, max_context, calls: [{prompt_tokens,
cache_read, output_tokens, tool_idle}]}]`.

## Command-line arguments

### `./launch_vllm.sh DEVICE_UUID PORT`
One instance; waits until ready. Log `logs/vllm_<PORT>.log`. Stop with `./cleanup.sh`.

### `./launch_cluster.sh TOPOLOGY`
Every GPU of the topology, at once, sharing one pool with the topology's links.

### `./run_experiment.sh OUT_DIR (--topology FILE | UUID:PORT ...) -- <replay.py args>`
Samplers per instance, idle baselines, the replay, then copies of `kv_pool.db`, `vllm_<PORT>.log`,
`topology.json`, `nvidia_smi_L.txt` into `OUT_DIR`. It passes `--url`s (or `--topology`) and `--out-dir` itself.

### `replay/replay.py`

| Argument | Default | Meaning |
|---|---|---|
| `--topology FILE` | — | instances = the topology's GPUs (**one of** `--topology` / `--url`) |
| `--url URL` (repeat) | — | one instance each, each its own location named by its port |
| `--trace FILE` | **required** | traces.jsonl |
| `--out-dir DIR` | **required** | results folder |
| `--mean-interarrival S` | **required** | mean seconds between session starts (Poisson) |
| `--duration S` | **required** | time limit (ends earlier if every session finished) |
| `--seed N` | `0` | arrivals, session order, start turns |
| `--token-salt S` | random per run | changes the token IDs only; reuse a run's salt to resend its exact tokens |
| `--slots N` | — | bounded load: N sessions, each replaced when its trace-only lifetime ends |
| `--warm-start` | off | with `--slots`: first N sessions start mid-life (measure from `measurement_start`) |
| `--sessions FILE` | — | exactly these sessions, in order, instead of the shuffled trace; arrivals as usual (Poisson, or `--slots`). With `--warm-start`, every start turn in the list must be 0 |
| `--token-scale F` | `1.0` | multiply all token counts |
| `--max-context N` | — | only sessions whose every call fits in N tokens |
| `--system-prompt FILE` | — | shared prefix of every agent's context |
| `--policy NAME` | `round_robin` | any policy in `replay/policies/`: `round_robin`, `least_loaded`, or your own; one instance (no virtual location): only round_robin |
| `--migrate` | off (placement only) | `turn`: ask the policy's `route_turn` at every later turn; `call`: also its `route_call` between calls. Refused for policies that override neither |
| `--power-window S` | `60` | window of the power means policies see (last 3 complete windows) |
| *policy options* | | each policy's own (`add_arguments`), listed under its name in `--help` |
| `--on-move` | `wait` | moved session's KV: `wait` (load from pool) \| `recompute` |
| `--kv-pool-db PATH` | `/dev/shm/$KV_POOL_NAME.db` | the pool's index (migration_end times, moves to virtual locations) |
| `--power-caps FILE` | — | per-location caps (see above) |
| `--power-cap-random` | off | random per-location caps instead |
| `--power-cap-base W` | `250` | random caps: always-available part |
| `--power-cap-flex MIN MAX` | `0 200` | random caps: headroom drawn per step |
| `--power-cap-step-seconds MIN MAX` | `600 900` | random caps: step durations |

### Other scripts

| Command | Arguments |
|---|---|
| `traces/prepare_trace.py` | `--data-dir DIR` (**required**), `--out FILE` (default `traces.jsonl`) |
| `traces/fetch_openhands_prompt.py` | `--out FILE` (default `data/openhands_system_prompt.txt`) |
| `replay/sample_sessions.py` | `--trace` **req**, `-n N` **req**, `--out` **req**, `--seed` (0), `--max-context`, `--token-scale` (1), `--max-model-len` (default `--max-context`), `--warm K` (0: first K start mid-life) |
| `replay/skewed_sessions.py` | `--trace` **req**, `-n N` **req**, `--out` **req**, `--gpus` (2), `--large-gpus` (1), `--size time_mean\|peak\|call_mean` (time_mean), `--fraction` (0.2), `--seed` (0), `--max-context`, `--token-scale`, `--max-model-len`, `--warm K`: a list for `--sessions` + `--policy round_robin` where the first `--large-gpus` GPUs get only large sessions |
| `replay/topology.py` | `instances` \| `virtual` \| `network` \| `show` + `FILE` |
| `replay/cap_compliance.py` | `OUT_DIR`, `--window S` (60) → `cap_compliance.csv` |
| `replay/calibrate.py` | `--device-uuid UUID` (repeat), `--chunk-bytes N` or `--pool NAME` (default 2 MiB), `--disk-dir DIR`, `--repeats N` (50), `--out FILE` |
| `replay/gpu_sampler.py` | `--device-uuid`, `--vllm-url`, `--interval` (1.0), `--out`, `--watch-pid`; or `--print-memory UUID...` (run_experiment.sh starts it) |
| `replay/trace_collector.py` | `--port` **req**, `--out` **req**, `--watch-pid` (run_experiment.sh starts it with `VLLM_TRACE=1`) |
| `plot_results.py` | `FOLDER...`, `--out DIR` (`plots`), `--bin S` (10) |
| `kvshare/kv_pool.py` | `verify NAME`: check a pool's bookkeeping and checksums |

## Tests

```bash
# no GPU (inside the image)
for t in test_kv_pool_unit test_policies test_skewed_sessions test_replay_routing test_topology test_slots test_sessions test_tracing; do
    apptainer exec "$SIF" python3 tests/$t.py || echo "FAILED: $t"
done
# GPU, two devices (each script's header lists its settings)
KV_CPU_BYTES=$((4 * 2**30)) KV_POOL_BYTES=$((8 * 2**30)) ./tests/test_kv_topology.sh <UUID_A> 8100 <UUID_C> 8101
# everything as one Slurm job (edit its #SBATCH lines first)
sbatch tests/run_tests.sbatch
```
