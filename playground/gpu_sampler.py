"""Sample power, energy, memory and utilization of the GPU (or MIG slice) one vLLM instance runs on.

Usage:
    python3 gpu_sampler.py --device-uuid GPU-xxxx --interval 1.0 --out gpu.csv   # whole GPU
    python3 gpu_sampler.py --device-uuid MIG-xxxx --interval 1.0 --out gpu.csv   # MIG slice

Writes CSV rows until killed. Get UUIDs from `nvidia-smi -L`.
  - Whole GPU: every column describes that GPU.
  - MIG slice: memory is the slice's own. Power/energy/clock/temperature are for the whole card
    (NVML cannot measure one slice), and utilization is usually empty (NVML does not report it in MIG mode).
"""
import argparse
import csv
import time

import pynvml as nv

COLUMNS = ["time", "power_w", "energy_j", "mem_used_gib", "mem_total_gib",
           "gpu_util_pct", "sm_clock_mhz", "temp_c"]


def as_str(value):
    return value.decode() if isinstance(value, bytes) else value


def find_device(uuid):
    """Return (card handle, memory handle). They are the same handle unless uuid is a MIG slice."""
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


def sample(card, memory_device):
    mem = nv.nvmlDeviceGetMemoryInfo(memory_device)
    return [time.time(),
            nv.nvmlDeviceGetPowerUsage(card) / 1000,                # mW -> W
            nv.nvmlDeviceGetTotalEnergyConsumption(card) / 1000,    # mJ since driver load -> J
            mem.used / 2**30,
            mem.total / 2**30,
            try_read(lambda: nv.nvmlDeviceGetUtilizationRates(card).gpu),
            try_read(lambda: nv.nvmlDeviceGetClockInfo(card, nv.NVML_CLOCK_SM)),
            try_read(lambda: nv.nvmlDeviceGetTemperature(card, nv.NVML_TEMPERATURE_GPU))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-uuid", required=True, help="GPU-... or MIG-... UUID from `nvidia-smi -L`")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    nv.nvmlInit()
    card, memory_device = find_device(args.device_uuid)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        next_time = time.time()
        while True:
            writer.writerow(sample(card, memory_device))
            f.flush()
            next_time += args.interval          # fixed schedule, so sampling does not drift
            time.sleep(max(0.0, next_time - time.time()))


if __name__ == "__main__":
    main()
