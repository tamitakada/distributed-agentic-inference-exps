#!/usr/bin/env python3
"""
Minimal prefill/decode energy benchmark for vLLM on ONE NVIDIA GPU.

Energy comes from NVML's hardware energy counter (Volta+), read before/after
each measured block. Every config is repeated until it has run for at least
--min-time seconds, so short runs still get a usable counter delta.

Experiment 1 (prefill):  energy of a prefill-only call (max_tokens=1) vs prompt length.
Experiment 2 (decode):   fixed total context tokens T, split into N = T / L requests of
                         length L. Decode energy = E(max_tokens=1+K) - E(max_tokens=1).

Prompts are random token IDs and prefix caching is OFF, so nothing is reused.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import pynvml
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


# ----------------------------------------------------------------------------- NVML
def nvml_handle(index_override):
    pynvml.nvmlInit()
    if index_override is not None:
        return pynvml.nvmlDeviceGetHandleByIndex(index_override)
    # NVML ignores CUDA_VISIBLE_DEVICES, so map the GPU Slurm gave us by hand.
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if vis.startswith(("GPU-", "MIG-")):
        return pynvml.nvmlDeviceGetHandleByUUID(vis)
    if pynvml.nvmlDeviceGetCount() == 1:  # cgroup-constrained node: only our GPU is visible
        return pynvml.nvmlDeviceGetHandleByIndex(0)
    return pynvml.nvmlDeviceGetHandleByIndex(int(vis))


def energy_j(h):
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0  # mJ -> J


def measure(h, fn, min_time, min_reps):
    """Warm up once, then repeat fn until min_time and min_reps are both met.
    Returns (energy_J_per_call, seconds_per_call, reps)."""
    fn()
    reps, e0, t0 = 0, energy_j(h), time.perf_counter()
    while reps < min_reps or time.perf_counter() - t0 < min_time:
        fn()
        reps += 1
    dt = time.perf_counter() - t0
    de = energy_j(h) - e0
    return de / reps, dt / reps, reps


def idle_power(h, secs):
    e0, t0 = energy_j(h), time.perf_counter()
    time.sleep(secs)
    return (energy_j(h) - e0) / (time.perf_counter() - t0)


# ----------------------------------------------------------------------------- helpers
class CsvLog:
    def __init__(self, path):
        self.path, self.f, self.w = path, None, None

    def write(self, row):
        if self.w is None:
            self.f = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            self.w.writeheader()
        self.w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        self.f.flush()  # keep partial results if the job times out
        print(row, flush=True)


def make_prompts(rng, vocab, n, length):
    lo, hi = 100, max(vocab - 100, 101)
    return [TokensPrompt(prompt_token_ids=rng.integers(lo, hi, size=length).tolist()) for _ in range(n)]


def runner(llm, prompts, max_tokens):
    sp = SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True,
                        temperature=0.0, detokenize=False)

    def fn():
        outs = llm.generate(prompts, sp, use_tqdm=False)
        assert all(len(o.outputs[0].token_ids) == max_tokens for o in outs)

    return fn


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--experiments", default="prefill,decode")
    # prefill
    p.add_argument("--prefill-lens", type=ints, default=ints("128,256,512,1024,2048,4096,8192"))
    p.add_argument("--prefill-batch", type=int, default=1, help="requests per prefill call")
    # decode
    p.add_argument("--decode-total-tokens", type=int, default=8192, help="T = N * L, held constant")
    p.add_argument("--decode-ctx-lens", type=ints, default=ints("16,32,64,128,256,512,1024,2048,4096,8192"))
    p.add_argument("--decode-steps", type=int, default=64, help="K decode steps to measure")
    # measurement
    p.add_argument("--min-time", type=float, default=5.0, help="min measured seconds per config")
    p.add_argument("--min-reps", type=int, default=3)
    p.add_argument("--idle-secs", type=float, default=10.0)
    p.add_argument("--cooldown", type=float, default=2.0, help="sleep between configs")
    p.add_argument("--nvml-index", type=int, default=None, help="override NVML GPU index")
    # engine
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    exps = set(a.experiments.split(","))
    os.makedirs(a.out, exist_ok=True)
    T, K = a.decode_total_tokens, a.decode_steps
    dec_lens = [L for L in a.decode_ctx_lens if T // L >= 1]

    # Size the scheduler so each prefill (and the whole decode batch) fits in ONE step:
    # no chunked prefill splitting, and no request queuing.
    max_prefill = max(a.prefill_batch * max(a.prefill_lens), T)
    max_len = max(max(a.prefill_lens), max(dec_lens) + K + 1) + 16
    max_seqs = max(a.prefill_batch, max(T // L for L in dec_lens))

    h = nvml_handle(a.nvml_index)
    llm = LLM(model=a.model, dtype=a.dtype, seed=a.seed,
              gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=False,
              max_model_len=max_len,
              max_num_batched_tokens=max_prefill,
              max_num_seqs=max_seqs,
              enforce_eager=a.enforce_eager)
    vocab = llm.get_tokenizer().vocab_size
    rng = np.random.default_rng(a.seed)

    time.sleep(a.cooldown)
    p_idle = idle_power(h, a.idle_secs)
    import vllm
    meta = dict(args=vars(a), idle_power_W=p_idle, vllm=vllm.__version__,
                gpu=pynvml.nvmlDeviceGetName(h),
                power_limit_W=pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
                driver=pynvml.nvmlSystemGetDriverVersion(),
                engine=dict(max_model_len=max_len, max_num_batched_tokens=max_prefill, max_num_seqs=max_seqs))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2, default=str)
    print(f"idle power: {p_idle:.1f} W", flush=True)

    # ---- Experiment 1: prefill vs prompt length
    if "prefill" in exps:
        log = CsvLog(os.path.join(a.out, "prefill.csv"))
        for L in a.prefill_lens:
            time.sleep(a.cooldown)
            prompts = make_prompts(rng, vocab, a.prefill_batch, L)
            e, t, reps = measure(h, runner(llm, prompts, 1), a.min_time, a.min_reps)
            ntok = a.prefill_batch * L
            log.write(dict(prompt_len=L, batch=a.prefill_batch, prefill_tokens=ntok, reps=reps,
                           time_s=t, energy_J=e, avg_power_W=e / t,
                           energy_dyn_J=e - p_idle * t, J_per_token=e / ntok))

    # ---- Experiment 2: decode vs batch composition at fixed total context tokens
    if "decode" in exps:
        log = CsvLog(os.path.join(a.out, "decode.csv"))
        for L in dec_lens:
            N = T // L
            prompts = make_prompts(rng, vocab, N, L)
            time.sleep(a.cooldown)
            e1, t1, r1 = measure(h, runner(llm, prompts, 1), a.min_time, a.min_reps)
            time.sleep(a.cooldown)
            eK, tK, rK = measure(h, runner(llm, prompts, 1 + K), a.min_time, a.min_reps)
            ed, td = eK - e1, tK - t1
            log.write(dict(ctx_len=L, num_reqs=N, total_ctx_tokens=N * L, decode_steps=K,
                           reps_prefill=r1, reps_full=rK,
                           prefill_time_s=t1, prefill_energy_J=e1,
                           full_time_s=tK, full_energy_J=eK,
                           decode_time_s=td, decode_energy_J=ed,
                           decode_avg_power_W=ed / td if td > 0 else float("nan"),
                           decode_energy_dyn_J=ed - p_idle * td,
                           J_per_step=ed / K, J_per_output_token=ed / (K * N),
                           ms_per_step=1000 * td / K))


if __name__ == "__main__":
    main()
