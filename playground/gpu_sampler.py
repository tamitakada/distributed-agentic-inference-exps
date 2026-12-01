"""Sample power, energy and memory of the card that holds one MIG slice, at a fixed interval.

Usage:
    python3 gpu_sampler.py --mig-uuid MIG-xxxx --interval 1.0 --out gpu.csv

Writes CSV rows until killed. Power/energy are for the whole card (NVML cannot measure a single
MIG slice); this assumes the card's other slice is idle. Memory is for the MIG slice itself.
Compute utilization is not reported by NVML in MIG mode, so that column is usually empty.
"""
import argparse
import csv
import time

import pynvml as nv

COLUMNS = ["time", "power_w", "energy_j", "mig_mem_used_gib", "mig_mem_total_gib",
           "gpu_util_pct", "sm_clock_mhz", "temp_c"]


def as_str(value):
    return value.decode() if isinstance(value, bytes) else value


def find_mig(mig_uuid):
    """Return (parent GPU handle, MIG handle) for the given MIG UUID."""
    for i in range(nv.nvmlDeviceGetCount()):
        gpu = nv.nvmlDeviceGetHandleByIndex(i)
        for j in range(nv.nvmlDeviceGetMaxMigDeviceCount(gpu)):
            try:
                mig = nv.nvmlDeviceGetMigDeviceHandleByIndex(gpu, j)
            except nv.NVMLError:
                continue
            if as_str(nv.nvmlDeviceGetUUID(mig)) == mig_uuid:
                return gpu, mig
    raise SystemExit(f"MIG device {mig_uuid} not found (check `nvidia-smi -L`)")


def try_read(fn):
    try:
        return fn()
    except nv.NVMLError:   # e.g. NOT_SUPPORTED in MIG mode
        return None


def sample(gpu, mig):
    mem = nv.nvmlDeviceGetMemoryInfo(mig)
    util = try_read(lambda: nv.nvmlDeviceGetUtilizationRates(gpu).gpu)
    return [time.time(),
            nv.nvmlDeviceGetPowerUsage(gpu) / 1000,                # mW -> W
            nv.nvmlDeviceGetTotalEnergyConsumption(gpu) / 1000,    # mJ since driver load -> J
            mem.used / 2**30,
            mem.total / 2**30,
            util,
            try_read(lambda: nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM)),
            try_read(lambda: nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mig-uuid", required=True)
    p.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    nv.nvmlInit()
    gpu, mig = find_mig(args.mig_uuid)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        next_time = time.time()
        while True:
            writer.writerow(sample(gpu, mig))
            f.flush()
            next_time += args.interval          # fixed schedule, so sampling does not drift
            time.sleep(max(0.0, next_time - time.time()))


if __name__ == "__main__":
    main()
