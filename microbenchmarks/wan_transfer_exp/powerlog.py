#!/usr/bin/env python3
import glob, time, sys
zones = sorted(glob.glob("/sys/class/powercap/intel-rapl:[0-9]"))
out = open(sys.argv[1], "w")
out.write("t," + ",".join(z.split("/")[-1] for z in zones) + "\n")
while True:
    vals = [open(z + "/energy_uj").read().strip() for z in zones]
    out.write(f"{time.time():.4f}," + ",".join(vals) + "\n"); out.flush()
    time.sleep(0.02)
