"""Power-cap compliance per location, from a run's results.

    python3 replay/cap_compliance.py results/run1 [--window 60]

A location's power over a window is the aggregate mean power of its GPUs: for each card, the mean of its
power samples (gpu_<PORT>.csv) taken in the window, summed over the location's cards. MIG slices report
their whole card's power (NVML cannot measure a slice), so slices of one card at the same location count
that card once (which slices share a card: nvidia_smi_L.txt, written by run_experiment.sh), and a card
whose other slices run someone else's work counts that work too. Windows of --window seconds follow each
other from the run's start (config.json start_time, the clock of the caps' steps), so with cap steps
lasting a multiple of the window, no window straddles two caps; one that does is held to the lower cap.
A window counts only if every card of the location has samples in it.

Writes OUT_DIR/cap_compliance.csv (location, window_start_s, window_end_s, measuring: false before the
run's measurement_start event, cards, power_w, cap_w (empty: no cap), excess_w, compliant) and prints,
per location, the share of measured windows within the cap and the largest excess.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics


def cards_of(out_dir, instances):
    """{port: card} for each instance: a MIG slice's parent GPU (from nvidia_smi_L.txt), else its own id
    (else its port, when the run did not record GPU ids)."""
    parent, card = {}, None
    try:
        with open(os.path.join(out_dir, "nvidia_smi_L.txt")) as f:
            for line in f:
                uuid = re.search(r"UUID: ([^)\s]+)", line)
                if uuid and line.startswith("GPU"):
                    card = uuid.group(1)
                elif uuid and card:
                    parent[uuid.group(1)] = card
    except FileNotFoundError:
        pass
    ports = {}
    for i in instances:
        port = int(i["url"].rsplit(":", 1)[1])
        ports[port] = parent.get(i.get("gpu"), i.get("gpu") or str(port))
    return ports


def samples(path):
    """(time, W) of a gpu_sampler.py CSV; none if the file is missing."""
    if not os.path.exists(path):
        print(f"no {path}: its card has no power samples")
        return []
    with open(path) as f:
        return [(float(r["time"]), float(r["power_w"])) for r in csv.DictReader(f) if r.get("power_w")]


def lowest_cap(schedule, start, end):
    """The lowest cap in force at any moment of [start, end) (seconds since the run's start)."""
    if not schedule:
        return None
    caps = [cap for (t, cap), nxt in zip(schedule, schedule[1:] + [(math.inf, None)]) if t < end and nxt[0] > start]
    return min(caps) if caps else None


def compliance(out_dir, window=60.0):
    with open(os.path.join(out_dir, "config.json")) as f:
        config = json.load(f)
    start, schedules = config["start_time"], config.get("power_cap_schedules") or {}
    measuring_from = start
    with open(os.path.join(out_dir, "events.jsonl")) as f:
        for line in f:
            event = json.loads(line)
            if event["event"] == "measurement_start":
                measuring_from = event["time"]
    card_of = cards_of(out_dir, config["instances"])
    by_location = {}   # location -> {card: [(time, W)]}
    for i in config["instances"]:
        port = int(i["url"].rsplit(":", 1)[1])
        cards = by_location.setdefault(i["location"], {})
        cards.setdefault(card_of[port], []).extend(samples(os.path.join(out_dir, f"gpu_{port}.csv")))
    rows = []
    for location, cards in sorted(by_location.items()):
        last = min(max((t for t, _ in s), default=start) for s in cards.values())
        for k in range(int((last - start) // window)):
            t0, t1 = start + k * window, start + (k + 1) * window
            means = [[w for t, w in s if t0 <= t < t1] for s in cards.values()]
            if not all(means):
                continue
            power = sum(statistics.mean(m) for m in means)
            cap = lowest_cap([tuple(step) for step in schedules.get(location, [])], k * window, (k + 1) * window)
            rows.append({"location": location, "window_start_s": k * window, "window_end_s": (k + 1) * window,
                         "measuring": t0 >= measuring_from, "cards": len(cards), "power_w": round(power, 1),
                         "cap_w": cap, "excess_w": None if cap is None else round(power - cap, 1),
                         "compliant": None if cap is None else power <= cap})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--window", type=float, default=60.0, help="seconds per window (default 60)")
    args = p.parse_args()
    rows = compliance(args.out_dir, args.window)
    path = os.path.join(args.out_dir, "cap_compliance.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["location", "window_start_s", "window_end_s", "measuring", "cards",
                                               "power_w", "cap_w", "excess_w", "compliant"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} windows of {args.window:g} s")
    for location in sorted({r["location"] for r in rows}):
        measured = [r for r in rows if r["location"] == location and r["measuring"]]
        capped = [r for r in measured if r["cap_w"] is not None]
        line = f"  {location}: {len(measured)} measured windows, mean {statistics.mean(r['power_w'] for r in measured):.0f} W" \
            if measured else f"  {location}: no measured windows"
        if capped:
            within = sum(r["compliant"] for r in capped)
            line += (f"; within the cap in {within} of {len(capped)} ({100 * within / len(capped):.0f}%), "
                     f"largest excess {max(r['excess_w'] for r in capped):+.0f} W")
        print(line)


if __name__ == "__main__":
    main()
