"""Measure this node's real transfer paths, chunk by chunk, to set (or check) the emulated ones.

    apptainer exec --nv "$SIF" python3 replay/calibrate.py --device-uuid MIG-aaaa [--device-uuid MIG-bbbb ...] \
        [--disk-dir /path/on/the/disk] [--chunk-bytes N | --pool kvpool] [--out calibration.json]

Measured, each as a median over --repeats copies of one chunk (--chunk-bytes; or the slot size of an
existing pool, --pool):
  gpu_to_host / host_to_gpu   per device: one chunk between its memory and pinned host memory, as vLLM's
                              CPU tier copies it (with a MIG slice: the slice's share of the card's PCIe link)
  host_to_pool / pool_to_host one chunk between ordinary host memory and a memory-mapped file in /dev/shm,
                              as the pool tier copies it (the real part of every transfer through the pool)
  gpu_to_gpu                  per pair of whole GPUs that can reach each other directly (NVLink or PCIe peer
                              to peer): one chunk device to device. MIG slices never can; the pool does not use
                              this path (it goes through host memory), so use it to set an emulated link's
                              bandwidth (e.g. a location's "nvlink" link)
  disk_write / disk_read      with --disk-dir: one chunk written (and synced) to / read from a file there,
                              bypassing the page cache where the file system allows (O_DIRECT); one operation at
                              a time, as the emulated disk does. Gives the topology's "disk" settings
Every measurement: bytes/s and seconds per chunk. The GPU parts need PyTorch with CUDA (the vLLM image);
without it they are skipped. Run it on an idle node: other jobs' traffic lowers the numbers.
"""
import argparse
import json
import mmap
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np


def timed(fn, repeats, sync=lambda: None):
    """Median seconds of fn() over `repeats` runs (after one warm-up run)."""
    fn()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def result(nbytes, seconds):
    return {"bytes_per_s": nbytes / seconds, "seconds_per_chunk": seconds}


def host_pool(nbytes, repeats):
    """host memory <-> a memory-mapped /dev/shm file, as kv_pool.py and the tier copy chunks."""
    with tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="calibrate_") as f:
        f.truncate(nbytes)
        slot = np.frombuffer(mmap.mmap(f.fileno(), nbytes), dtype=np.uint8)
        host = np.random.default_rng(0).integers(0, 255, nbytes, dtype=np.uint8)
        out = np.empty_like(host)
        return {"host_to_pool": result(nbytes, timed(lambda: slot.__setitem__(slice(None), host), repeats)),
                "pool_to_host": result(nbytes, timed(lambda: out.__setitem__(slice(None), slot), repeats))}


def disk(directory, nbytes, repeats):
    """One chunk at a time to / from a file in `directory` (O_DIRECT if possible, else synced writes and
    evicted reads)."""
    path = os.path.join(directory, f"calibrate_{os.getpid()}.bin")
    buf = mmap.mmap(-1, nbytes)   # page-aligned, as O_DIRECT needs
    buf.write(np.random.default_rng(1).integers(0, 255, nbytes, dtype=np.uint8).tobytes())
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_DIRECT", 0)
    try:
        try:
            fd = os.open(path, flags, 0o600)
            os.pwrite(fd, buf, 0)
            direct = True
        except OSError:   # the file system does not support O_DIRECT
            fd, direct = os.open(path, os.O_RDWR | os.O_CREAT, 0o600), False

        def write():
            os.pwrite(fd, buf, 0)
            os.fsync(fd)

        def read():
            if not direct:
                os.posix_fadvise(fd, 0, nbytes, os.POSIX_FADV_DONTNEED)
            os.preadv(fd, [buf], 0)

        measured = {"disk_write": result(nbytes, timed(write, repeats)),
                    "disk_read": result(nbytes, timed(read, repeats)), "disk_direct_io": direct}
        os.close(fd)
        return measured
    finally:
        if os.path.exists(path):
            os.remove(path)


def gpu(nbytes, repeats):
    """Run in a process that sees one or more devices: host <-> each device, device <-> device."""
    import torch
    sync = torch.cuda.synchronize
    host = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    measured = {"devices": {}, "gpu_to_gpu": {}}
    for d in range(torch.cuda.device_count()):
        dev = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{d}")
        measured["devices"][torch.cuda.get_device_name(d) + f" (cuda:{d})"] = {
            "gpu_to_host": result(nbytes, timed(lambda: host.copy_(dev, non_blocking=True), repeats, sync)),
            "host_to_gpu": result(nbytes, timed(lambda: dev.copy_(host, non_blocking=True), repeats, sync))}
        for e in range(torch.cuda.device_count()):
            if e != d and torch.cuda.can_device_access_peer(d, e):
                other = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{e}")
                measured["gpu_to_gpu"][f"cuda:{d}->cuda:{e}"] = result(
                    nbytes, timed(lambda: other.copy_(dev, non_blocking=True), repeats, sync))
    return measured


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-uuid", action="append", default=[],
                   help="GPU-... or MIG-... UUID to measure (repeat; each MIG slice is measured in its own process, "
                        "as CUDA shows a process one slice; whole GPUs are measured together, also peer to peer)")
    p.add_argument("--chunk-bytes", type=int, help="bytes per chunk (default: the pool's slot size, else 2 MiB)")
    p.add_argument("--pool", help="name of an existing pool in /dev/shm, to take its chunk size")
    p.add_argument("--disk-dir", help="a directory on the disk to measure (a file is written there and removed)")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--out", help="write the results here (JSON) as well as printing them")
    p.add_argument("--gpu-only", action="store_true", help=argparse.SUPPRESS)   # (the per-device child process)
    args = p.parse_args()

    nbytes = args.chunk_bytes
    if nbytes is None and args.pool:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
        from kv_pool import KVPool
        nbytes = KVPool(args.pool, layout=None).slot_bytes
    nbytes = nbytes or 2 * 2**20
    if args.gpu_only:
        print(json.dumps(gpu(nbytes, args.repeats)))
        return

    measured = {"chunk_bytes": nbytes, "repeats": args.repeats, **host_pool(nbytes, args.repeats)}
    if args.disk_dir:
        measured.update(disk(args.disk_dir, nbytes, args.repeats))
    whole = [u for u in args.device_uuid if not u.startswith("MIG-")]
    groups = [[u] for u in args.device_uuid if u.startswith("MIG-")] + ([whole] if whole else [])
    measured["gpus"] = {}
    for uuids in groups:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuids)}
        run = subprocess.run([sys.executable, __file__, "--gpu-only", "--chunk-bytes", str(nbytes),
                              "--repeats", str(args.repeats)], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            print(f"skipped {uuids}: {run.stderr.strip().splitlines()[-1] if run.stderr.strip() else 'failed'}")
            continue
        measured["gpus"][",".join(uuids)] = json.loads(run.stdout)
    if args.disk_dir:
        measured["suggested_topology_disk"] = {"read_bandwidth": round(measured["disk_read"]["bytes_per_s"], -6),
                                               "write_bandwidth": round(measured["disk_write"]["bytes_per_s"], -6),
                                               "latency": 0.0}   # (the measured time per chunk includes it)
    text = json.dumps(measured, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
