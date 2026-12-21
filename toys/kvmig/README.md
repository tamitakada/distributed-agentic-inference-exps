# kvmig: is the KV cache the only state that has to move?

This tool replays a real multi-agent Claude Code session from SWE-chat on two inference nodes. It measures two things:

1. **Inference.** It measures what moving a subset of agents from node A to node B costs, compared with keeping every agent on A. This is done with B's prefix cache warm (kept up to date) and with it cold.
2. **Other state.** It runs the session's tool calls again in an isolated sandbox. It records every file and process access at the OS level and works out which state one agent changed and another agent later relied on. That is the state a design that splits the sandbox would have to sync.

The claim being tested is about a centralised architecture. The harness and a single sandbox stay on node A, and nodes only serve inference. In that setup the only thing that crosses to node B is inference requests and responses, plus the KV cache copied ahead of time. Part 2 measures the alternative, where each node gets its own sandbox, so the counterargument gets a number.

## Layout

```
kvmig/trace.py      parse Claude Code JSONL (both layouts: inline sidechains or agent-*.jsonl files)
kvmig/workload.py   token-level workload (usage- or text-based) with --scale; windows; exact-prefix construction
kvmig/estimators.py adapter: assembles the inputs of subagent_output.py from parsed transcripts
kvmig/subagent_output.py  subagent output-token estimator (geo_agents_harness method, integrated unchanged; needs ctok)
kvmig/profile.py    agent tree, token counts, tool usage, timing, KV fit at a scale
kvmig/replay.py     run conditions C0, C0B, C1, C1c, C2, C3 against node A and node B
kvmig/analyze.py    paired overheads, bootstrap CIs, TOST equivalence, cache checks, figure
kvmig/deploy.py     physical deployment: model mapping, one vLLM server per (model, node) per GPU; plan/launch/check/stop
kvmig/sandbox.py    re-run tool calls in an Apptainer instance and record state access
kvmig/sandbox_runner/tool_runner.py   runs inside the container (strace + snapshot diffs)
kvmig/deps.py       cross-agent / cross-node dependency graph vs KV bytes
cluster/            serve_vllm.sh, sandbox.def, make_model.py, netprobe.py (RTT / bandwidth / vLLM-over-link)
tests/run_tests.sh  end-to-end test on a synthetic session with mock vLLM servers (no GPU)
```

## Input formats

`--trace` takes every JSONL that belongs to the session. Both layouts SWE-chat contains are handled:
- **Claude Code ≤ ~2.1.6x:** subagent messages are embedded in the main transcript as `progress` events (`data.type == "agent_progress"`, `data.agentId`, `parentToolUseID` = the spawning Task). Pass the main file alone.
- **Claude Code ≥ ~2.1.2xx:** one file per subagent, named `<agentId>__<toolu_id>.jsonl`. The tool_use id in the name links it to its spawn. Pass the main file plus all of these.

Messages with `model == "<synthetic>"` (written by the client, not the API) count as context, not as calls. Compaction summaries restart an agent's context.

## How the replay stays faithful

- **Context sizes come from recorded usage** (`--tokens usage`, the default). Call j's prompt has exactly `input + cache_creation + cache_read` tokens from the recording (times `--scale`). The transcript text undercounts what Claude saw, because per-turn system reminders and hook output aren't stored: in the samples the visible text works out to 1.5–2.6 chars per recorded token, against Claude's ~3–4. Between calls the context grows by the recorded difference. The first part of that growth is the previous call's output, so a shadow prefill of prompt + output is an exact prefix of the next prompt. A drop in size (compaction) restarts the context after the system prefix. `--tokens text` instead tokenises the transcript text (`--tokenizer` = an HF tokenizer dir).
- **Outputs are fixed.** Each call generates exactly its output length (`ignore_eos`, `min_tokens`). Every condition sees identical token sequences, so only placement and cache state differ.
- **Subagent output lengths are estimated** with `kvmig/subagent_output.py` (integrated unchanged, needs `pip install ctok` and Python ≥ 3.12). The recorded `output_tokens` for subagents are streaming snapshots (often 1–9). The estimate comes from (a) the next call's prompt growth, minus its new content counted with `ctok`, minus a per-piece wrapper overhead; or (b) a `ctok` count of the visible output. It never goes below the recorded count. The wrapper overhead is fitted once per session on main-agent tool-loop steps whose counts are final; `[estimator] wrapper overhead ...` is printed at start-up. `kvmig/estimators.py` builds the inputs: visible output (text + thinking + tool_use JSON), next-call growth, new content pieces (each tool_result / user text block / standalone image), image count, and `None` pieces when a block can't be counted (e.g. `tool_reference`). Checked on the sample sessions' main-agent calls, whose counts are final: median error 0%, interquartile range −2% to +11% (in-sample, since the overhead is fitted on the same steps). `profile` reports how many calls used each source. `--output-estimator mod:fn` swaps in another function (protocol in `estimators.py`), and `--estimate-output all` applies it to main too.
- **System prefix and sharing.** An agent's system prefix = first call's input − its visible text. A subagent shares its first-call `cache_read` tokens with main, but only when it runs on the same model, since provider caches are per model. Agents with the same (model, subagent type) share their private system prompt.
- **Requests are token IDs** (random-weight models make token identity irrelevant; only counts and sharing matter). `tests/test_prefix_property.py` checks the prefix property in both modes.
- **Timing.** Recorded tool time between calls (`--tool-time recorded`, `--time-scale`, `--max-tool-wait`). Recent Claude Code runs subagents **asynchronously** ("Async agent launched"), with the parent continuing in parallel. A call waits for a subagent only if, in the recording, that subagent finished between the parent's previous call and this one. That covers blocking spawns and completion notifications. Human think time is skipped (`--human-time recorded` to keep it).
- **Windows.** Sessions run for hours with thousands of calls. `--window main:S:E` (or `spawns[:PAD]`, `spawn:N[:PAD]`) replays a range of main's calls plus every subagent spawned inside it. Contexts keep their full history. Each agent's context at the window start is prefilled, untimed, on the node where it lives (and on B too, in warm conditions).
- **Splitting by model.** `--move model:claude-sonnet-4-6` moves every agent served by that model to B. That's your "n agents on model A, n' on model B" split. The other options are `subagents`, `type:<T>`, `first:<n>`, or explicit ids.
- **Isolation between runs.** Each run starts with its own random block, and the harness calls `/reset_prefix_cache` (needs `VLLM_SERVER_DEV_MODE=1`, set by `serve_vllm.sh`).
- **Cache checks.** The harness keeps its own model of what each node should have cached. Any call that got *fewer* cached tokens than predicted is flagged as possible eviction.

## The sample sessions

| session | layout | agents | models | notes |
|---|---|---|---|---|
| `261278d3` | embedded | main + 65 | Opus main; Sonnet/Haiku subagents | **recommended**: fan-outs of 4–5 parallel subagents at main calls #109/#114/#139; `--window main:105:155` = 17 agents, 174 calls, 1.6 min of tool time |
| `94aabe90` | embedded | main + 27 | Opus main; mostly Haiku | also usable for a model split |
| `73687eb1` | separate files | main + 9 | all Sonnet 5 | contexts up to ~967k tokens, 4.4k main calls; async reviewers; no model split possible |
| `2a84a5a3` | embedded | main + 27 | internal names | odd usage (0.16 chars/token), subagents with no calls: skip |

For `261278d3 --window main:105:155` on one 16 GB A16 GPU: a Qwen2.5-1.5B-shaped model (28 KB/token KV, ~3.1 GB weights) holds the whole window at `--scale 1.0` (8.5 GB peak resident, 9.8 GB budget). A 0.5B shape (12 KB/token) leaves plenty of room. Check with `profile --gpu-gb 16`.

## Physical deployment: every model on its own GPU

Main and subagents all run on real vLLM servers in Apptainer. **Each distinct recorded model gets its own server on its own GPU** on every node where it runs. An agent's calls always go to its model's server on the node where the agent is currently placed. Agents that share a model share that model's server, just as they shared the model in the recording. Moving an agent means moving it to its model's server on node B, so B needs a GPU for every model whose agents move there, and A needs one per model.

**Model mapping.** You choose which replay model stands in for each recorded model. Patterns are globs, and the most specific one wins:
```bash
python3 -m kvmig deploy plan --trace S.jsonl --window main:105:155 --move model:claude-sonnet-4-6 \
    --map 'claude-sonnet-*=Qwen/Qwen3-4B' --map 'claude-opus-*=Qwen/Qwen3-14B-AWQ@cfg/qwen3-14b.json' \
    --host-a <nodeA> --host-b <nodeB> --scale 0.2 --out deploy.json
```
or `--map-file mapping.json`:
```json
{"claude-sonnet-*":  {"model": "Qwen/Qwen3-4B", "extra_args": "--quantization fp8", "weight_bits": 8},
 "claude-opus-*":    {"model": "Qwen/Qwen3-14B-AWQ", "config": "cfg/qwen3-14b.json",
                      "extra_args": "--quantization awq", "weight_bits": 4, "gpu_util": 0.92},
 "claude-haiku-*":   "Qwen/Qwen2.5-1.5B"}
```
`MODEL@config.json` (or `"config"`) gives the architecture used for sizing when the model isn't a local directory. `extra_args` go straight to `vllm serve`, and `weight_bits` sizes quantised weights. Two recorded models that map to the same weights still get separate servers and GPUs. `plan` prints, for each model, the server and GPU it gets, its weight and KV memory against a 16 GB GPU, and the largest `--scale` at which every model fits. One scale applies to all models, because token counts must shrink uniformly. With A16s (16 GB, Ampere) a 14B model needs 4-bit weights. Check that your vLLM version supports the quantisation method you choose on sm_86.

**Launch** (on each node, e.g. `srun -w <node> ...` or ssh), **check**, **stop**:
```bash
VLLM_SIF=vllm.sif python3 -m kvmig deploy launch --config deploy.json --node A   # one server per model, CUDA_VISIBLE_DEVICES pinned
VLLM_SIF=vllm.sif python3 -m kvmig deploy launch --config deploy.json --node B
python3 -m kvmig deploy check --config deploy.json      # all up; no two models on one GPU (index and UUID)
python3 -m kvmig deploy stop  --config deploy.json --node A
```
A config that puts two models on the same GPU, or on the same endpoint, is rejected. `launch` records each GPU's UUID from `nvidia-smi`, and `check` refuses duplicates. Under Slurm, GPU indices are relative to the GPUs the job was allocated.

**Controls under this layout.** C0B (everything on B) needs every model on B (`plan --b-all`); otherwise the replay skips it and says why. Without it, take the cost of node B itself from `netprobe.py` (remote vs local vLLM request time), and use the "unmoved agents" row as the load control.

## Conditions

| | placement | B's cache |
|---|---|---|
| C0 | all agents on A | n/a (baseline) |
| C0B | all agents on B | n/a (A/A control: hardware and network offset) |
| C1 | moved agents on B from the start | pre-warmed with the shared prefix |
| C1c | same as C1 | cold |
| **C2** | moved agents on A until their call k, then on B | **pre-warm + shadow prefill of every call they make on A** |
| C3 | same as C2 | cold |

The moved agents are set by `--move subagents | type:Explore | first:1 | id1,id2`, and k by `--migrate-at 1 | frac:0.5`. Shadow prefills run in the background during tool time. If one hasn't finished by an agent's first call on B, the wait is recorded as `barrier_wait`. That is the cost of the "always up to date" assumption when it isn't met for free. The shadows' own work on B (GPU time, tokens) is reported separately as the warming cost.

## Running it on the cluster

**0. Inputs.** You need:
- the session's transcript(s) from SWE-chat: `transcripts/<session_id>.jsonl`, plus any subagent files;
- a clone of its repository;
- the commit the session started from.

**1. Images and model** (once):
```bash
apptainer pull vllm.sif docker://vllm/vllm-openai:<version>
apptainer build --fakeroot sandbox.sif cluster/sandbox.def      # see notes in the .def if fakeroot is blocked
# a real small model works as is (outputs are replayed); make_model.py builds custom shapes:
apptainer exec vllm.sif python3 cluster/make_model.py --base Qwen/Qwen2.5-1.5B --layers 14 --out models/mini
```

**2. Measure the link and choose a scale that fits** (one 16 GB GPU per node):
```bash
python3 cluster/netprobe.py server                                    # node B
python3 cluster/netprobe.py client --host <nodeB> --vllm-url http://<nodeB>:<port> \
    --vllm-local http://localhost:<port> --kv-bytes-per-token 147456 --out net.json   # node A (after step 3)
python3 -m kvmig profile --trace S.jsonl --window main:105:155 --model-config models/mini --gpu-gb 16
```

**3. Plan and launch the deployment** (one server per model per GPU; see the section above):
```bash
python3 -m kvmig deploy plan --trace S.jsonl --window main:105:155 --move model:claude-sonnet-4-6 \
    --map-file mapping.json --host-a <nodeA> --host-b <nodeB> --scale 0.2 --out deploy.json
VLLM_SIF=vllm.sif python3 -m kvmig deploy launch --config deploy.json --node A    # on node A
VLLM_SIF=vllm.sif python3 -m kvmig deploy launch --config deploy.json --node B    # on node B
python3 -m kvmig deploy check --config deploy.json
```

**4. Run the tools again and analyse dependencies** (CPU only, on node A). Nothing outside `--workdir` is written: the repo is mounted read-only and all writes go into `sbx_work/overlay.img`.
```bash
python3 -m kvmig sandbox --trace S.jsonl --repo /path/clone --commit <sha> \
    --image sandbox.sif --workdir sbx_work --out events.jsonl          # add --limit 50 for a first smoke test
python3 -m kvmig deps --events events.jsonl --trace S.jsonl agent-*.jsonl --tokenizer models/mini \
    --model-config models/mini --scale 0.1 --kv-ref-config <production-size config.json> --out deps
```
If `apptainer overlay create` or `--overlay` is refused (unprivileged overlays need fuse2fs), add `--writable-tmpfs`. Re-run commands get **no network** (`--net --network none`): recorded sessions call paid APIs and may push. If your Apptainer refuses that flag unprivileged, ask before using `--allow-network`. The user's home path (e.g. `/Users/sa`) is recreated inside the container and tracked as state.

**5. Replay** from node A, where the centralised harness and sandbox live, so A is local and B is remote:
```bash
python3 -m kvmig replay --trace S.jsonl --window main:105:155 --move model:claude-sonnet-4-6 \
    --scale 0.2 --deployment deploy.json --conditions C0,C0B,C1,C2,C3 --reps 30 --migrate-at 1 --out runs/w105
python3 -m kvmig analyze --run-dir runs/w105 --delta-ms 2
```
The client side (profile, plan, replay, deps, analyze) runs from the venv: `numpy httpx pandas matplotlib ctok` on Python ≥ 3.12. Rows in `requests.jsonl` record the `endpoint` (model@node) and `gpu` of every request.

## Outputs

- `overhead.csv` and `overhead.png`: paired TTFT and makespan differences against C0, and against C0B for the offset caused by node B itself. Each comes with a 90% bootstrap CI and an equivalence verdict for ±δ.
- `cache_integrity.csv`, `warming_cost.csv`, `traffic.csv` (bytes between the harness and each node per run).
- `deps_summary.json` and `deps_edges.csv`: cross-agent and cross-node dependencies by kind (content, directory listing, metadata, process) and by path class (workspace, git, tmp, home, build-cache), with delta-sync and full-copy bytes and rate per minute. Also: eager-replication bytes, write-write conflicts, the bytes of messages passed between agents through the harness, and KV bytes of the moved agents for comparison.
- Output fidelity: every re-run tool output is compared with the recorded one (exact / close / diverged). Diverged outputs are kept with both versions for inspection.

## Reading the results

- **Moving agents also takes load off A.** In C0 every agent queues on A's GPU. After a split, B serves the moved agents, so their TTFT can *drop*. Compare with the "unmoved agents" row, and say in the write-up that the result combines migration cost and load relief.
- **`migration-point TTFT + barrier wait`** is the number to cite for C2. It includes any time spent waiting for B's copy to catch up. With compressed tool time (`--time-scale` < 1) the background copies can fall behind and queue on B. Use `--time-scale 1` for the headline numbers.
- `C0B − C0` is the cost of B itself: network round trip plus hardware differences. It isn't migration cost.

## Known limits (say these in the write-up)

- **The user's machine.** Files outside the repo (`~/.claude`, `.env`, other checkouts) and network-dependent commands can't be reproduced. Their outputs show up as diverged in the fidelity report.
- **Starting state.** Uncommitted files on the user's machine at the start of the session aren't in the repo, and tools that need the network or the user's toolchain may behave differently. The fidelity report shows where this happened.
- **Tool order.** Tool calls are re-run one at a time in recorded timestamp order. Real parallel tool calls could interleave in less than a second.
- **Background processes.** `run_in_background` commands aren't traced by `strace`. Their existence and output are recorded, but their file reads aren't.
- **Hidden prefix and output lengths.** The system-prefix split uses a chars-per-token estimate (`--chars-per-token`, default 3.5). Context *totals* are exact, from usage. Subagent output lengths are only as good as your estimator.
- **Stand-in models.** Each recorded model is replaced by the replay model you map it to. Their relative sizes (e.g. 14B vs 4B) set the compute ratio. Absolute speed is the A16's, not Anthropic's.
- **Warming method.** Shadow prefill recomputes the KV on B rather than transferring it. On the request path that's the same as a KV copy. Off the request path it costs GPU time on B instead of network bandwidth. Both are reported.
