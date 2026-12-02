"""Sample GPU power/energy/utilization and vLLM's scheduler state for one instance, at a fixed interval.

Usage:
    python3 replay/gpu_sampler.py --device-uuid GPU-xxxx --vllm-url http://127.0.0.1:8100 --interval 1.0 --out gpu.csv

--device-uuid is a GPU-... or MIG-... UUID from `nvidia-smi -L`. Writes CSV rows until killed, or,
with --watch-pid PID, until that process has ended (e.g. the script that started the sampler).

    python3 replay/gpu_sampler.py --print-memory <UUID> [<UUID> ...]
prints the memory in use (MiB) on each device (for a MIG slice, the slice's own) and exits.

GPU columns (from NVML). For a MIG slice these describe the whole card (NVML cannot measure one slice),
and gpu_util_pct is usually empty (NVML does not report it in MIG mode).
vLLM columns (from the server's /metrics endpoint; empty if it cannot be reached):
  kv_cache_usage_pct     share of the KV cache in use
  requests_running       requests currently being processed
  requests_waiting       requests queued, waiting to be scheduled
  preemptions_total      requests preempted so far (cumulative; diff consecutive rows for a rate)
  prefix_cache_queries_total / prefix_cache_hits_total
                         prompt tokens looked up in / found in the prefix cache (cumulative)
"""
import argparse
import csv
import os
import sys
import time
import urllib.request

import pynvml as nv

# CSV column -> vLLM metric name (counters get a _total suffix in the Prometheus output)
VLLM_METRICS = {
    "kv_cache_usage_pct": "vllm:kv_cache_usage_perc",
    "requests_running": "vllm:num_requests_running",
    "requests_waiting": "vllm:num_requests_waiting",
    "preemptions_total": "vllm:num_preemptions_total",
    "prefix_cache_queries_total": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits_total": "vllm:prefix_cache_hits_total",
}
COLUMNS = ["time", "power_w", "energy_j", "gpu_util_pct", "sm_clock_mhz", "temp_c"] + list(VLLM_METRICS)


def as_str(value):
    return value.decode() if isinstance(value, bytes) else value


def find_card(uuid):
    """Return the NVML handle of the physical GPU: the GPU itself, or the card a MIG slice belongs to."""
    return find_device(uuid)[0]


def find_device(uuid):
    """Return (card handle, device handle): the same handle for a GPU, the card and the slice for MIG."""
    if not uuid.startswith("MIG-"):
        gpu = nv.nvmlDeviceGetHandleByUUID(uuid)
        return gpu, gpu
    for i in range(nv.nvmlDeviceGetCount()):
        gpu = nv.nvmlDeviceGetHandleByIndex(i)
        for j in range(nv.nvmlDeviceGetMaxMigDeviceCount(gpu)):
            try:
                mig = nv.nvmlDeviceGetMigDeviceHandleByIndex(gpu, j)
            except nv.NVMLError:
                continue
            if as_str(nv.nvmlDeviceGetUUID(mig)) == uuid:
                return gpu, mig
    raise SystemExit(f"MIG device {uuid} not found (check `nvidia-smi -L`)")


def try_read(fn):
    try:
        return fn()
    except nv.NVMLError:   # e.g. NOT_SUPPORTED in MIG mode
        return None


def read_vllm_metrics(url):
    """Scrape vLLM's Prometheus /metrics; returns {column: value}, empty values if unreachable."""
    values = dict.fromkeys(VLLM_METRICS)
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=0.5) as resp:
            text = resp.read().decode()
    except OSError:
        return values
    wanted = {name: column for column, name in VLLM_METRICS.items()}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        if name in wanted:   # sum over label sets (e.g. one per engine)
            value = float(line.rsplit("}", 1)[-1].split()[0] if "{" in line else line.split()[1])
            column = wanted[name]
            values[column] = (values[column] or 0) + value
    if values["kv_cache_usage_pct"] is not None:
        values["kv_cache_usage_pct"] *= 100   # vLLM reports a fraction
    return values


def is_alive(pid):
    try:
        os.kill(pid, 0)   # signal 0: only checks that the process exists
    except ProcessLookupError:
        return False
    except PermissionError:   # exists, owned by someone else
        return True
    return True


def sample(card, vllm_url):
    return [time.time(),
            nv.nvmlDeviceGetPowerUsage(card) / 1000,                # mW -> W
            nv.nvmlDeviceGetTotalEnergyConsumption(card) / 1000,    # mJ since driver load -> J
            try_read(lambda: nv.nvmlDeviceGetUtilizationRates(card).gpu),
            try_read(lambda: nv.nvmlDeviceGetClockInfo(card, nv.NVML_CLOCK_SM)),
            try_read(lambda: nv.nvmlDeviceGetTemperature(card, nv.NVML_TEMPERATURE_GPU)),
            ] + list(read_vllm_metrics(vllm_url).values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-uuid", help="GPU-... or MIG-... UUID from `nvidia-smi -L`")
    p.add_argument("--vllm-url", help="base URL of the vLLM instance on that device")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    p.add_argument("--out")
    p.add_argument("--print-memory", nargs="+", metavar="UUID", help="print MiB in use per device and exit")
    p.add_argument("--watch-pid", type=int, help="stop sampling once this process has ended")
    args = p.parse_args()

    nv.nvmlInit()
    if args.print_memory:
        for uuid in args.print_memory:
            print(uuid, nv.nvmlDeviceGetMemoryInfo(find_device(uuid)[1]).used // 2**20)
        return
    if not (args.device_uuid and args.vllm_url and args.out):
        p.error("--device-uuid, --vllm-url and --out are required for sampling")
    card = find_card(args.device_uuid)
    watch = args.watch_pid
    if watch is not None and not is_alive(watch):   # e.g. not visible from inside a container
        print(f"gpu_sampler: process {watch} is not visible here; sampling until killed", file=sys.stderr)
        watch = None
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        next_time = time.time()
        while watch is None or is_alive(watch):
            writer.writerow(sample(card, args.vllm_url))
            f.flush()
            next_time += args.interval          # fixed schedule, so sampling does not drift
            time.sleep(max(0.0, next_time - time.time()))


if __name__ == "__main__":
    main()
