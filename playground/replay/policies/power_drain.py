"""power_drain: meet each location's power cap by draining GPUs to a virtual location.

Placement: new sessions round robin over the GPUs that are not drained (if every GPU is drained: over all).

Draining. At every decision (with --migrate call: every new session, turn and call), for each location
with a cap: if each of its last 3 power windows (--power-window, the location's summed mean power) was
above the cap, it picks GPUs to return to idle. Projected power = the current draw (latest sample) of
each GPU still in use + the idle draw of each GPU already drained; going through the GPUs in use in
--drain-order, each one drained saves (its current draw - its idle draw), until the projection is at most
the cap (if draining all of them is not enough, all are drained). --drain-order:
  power     (default) the highest current draw first
  largest   the GPU whose sessions hold the most context first (the sum of context_tokens of every session
            assigned to it, between turns too: the KV it holds, and so what has to move)
  smallest  the GPU whose sessions hold the least context first
(ties: the higher current draw, then the lower index). Every session on a drained
GPU is told at once to leave for the virtual location --drain-to (state.leave): its KV starts copying
there right away, in the background, while it finishes the call or tool time it is in; then it leaves for
good, at its next call (at once if it is idle), and only the chunks its last call added are left to send.
virtual_move events record the pre-copy and the final send. Nothing is placed or moved onto a drained GPU.

Returning. A drained GPU comes back into use once the location's last 3 windows leave room for it: each
window + (the GPU's draw when it was drained - its idle draw) at most the cap now. One GPU at a time, the
one needing the least room first.

After every drain or return at a location, it waits until all 3 windows it looks at began after that
change (3 x --power-window), so that it judges the location as it now is.

Idle draw of each GPU: the median of its power samples before the run started (run_experiment.sh's idle
baseline, IDLE_SECONDS; the median, so the replay's two start-up probe requests to the first GPU cannot
raise it), or --drain-idle-w for every GPU.

Every GPU counts as its own card: with power caps, the policy refuses to start if two GPUs are slices of
one physical card (NVML reports a whole card's power for each slice; nvidia_smi_L.txt from
run_experiment.sh says which slices share a card). It also needs --migrate call, power caps
(--power-caps or --power-cap-random), and a --topology with a virtual location.

Its decisions are logged to <out-dir>/power_drain.jsonl (drain / return: time, location, windows, cap,
each GPU's current and idle draw, the GPUs chosen, the projection; drains also the order and each GPU's
context held).

    ./run_experiment.sh results/drain --topology topology.json -- --trace data/traces.jsonl \\
        --mean-interarrival 30 --duration 3600 --policy power_drain --migrate call --power-caps caps.json
"""
import csv
import json
import math
import os
import statistics
import sys
import time

from policies import Router, register

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import topology  # noqa: E402
from cap_compliance import cards_of  # noqa: E402


@register
class PowerDrain(Router):
    name = "power_drain"

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument("--drain-to", metavar="LOCATION",
                            help="power_drain: the virtual location drained sessions leave for (default: the "
                                 "topology's only virtual location)")
        parser.add_argument("--drain-idle-w", type=float, metavar="W",
                            help="power_drain: idle draw of every GPU, instead of the measured idle baseline")
        parser.add_argument("--drain-order", choices=["power", "largest", "smallest"], default="power",
                            help="power_drain: which GPUs to drain first: the highest current draw (default), or "
                                 "the most / least context held by their sessions")

    def __init__(self, args):
        super().__init__(args)
        topo = getattr(args, "topo", None)
        problems = []
        if not (getattr(args, "power_caps", None) or getattr(args, "power_cap_random", False)):
            problems.append("power caps (--power-caps or --power-cap-random)")
        if getattr(args, "migrate", None) != "call":
            problems.append("--migrate call (drained sessions move at their next call)")
        virtual = topology.virtual_locations(topo) if topo else []
        if not virtual:
            problems.append("a --topology with a virtual location (one without GPUs)")
        if problems:
            raise SystemExit(f"--policy power_drain needs {', and '.join(problems)}")
        self.drain_to = args.drain_to or (virtual[0] if len(virtual) == 1 else None)
        if self.drain_to not in virtual:
            raise SystemExit(f"--policy power_drain: give --drain-to, one of the virtual locations {virtual}")
        instances = topology.instances(topo)
        self.check_cards(instances)
        self.drained = {}       # worker index -> its draw (W) when drained
        self.changed = {}       # location -> time of its last drain or return
        self.placed = 0
        self.log_path = os.path.join(args.out_dir, "power_drain.jsonl") if getattr(args, "out_dir", None) else None
        self.idle = self.idle_draws(instances)   # worker index -> idle draw (W)

    def check_cards(self, instances):
        """Refuse to start if two GPUs are slices of one physical card (or if that cannot be told)."""
        out_dir = getattr(self.args, "out_dir", None)
        listing = out_dir and os.path.exists(os.path.join(out_dir, "nvidia_smi_L.txt"))
        if any(i["gpu"].startswith("MIG-") for i in instances) and not listing:
            raise SystemExit("--policy power_drain: these GPUs are MIG slices, but there is no nvidia_smi_L.txt in "
                             "the results folder to tell whether they share a card (run_experiment.sh writes it)")
        cards = cards_of(out_dir, instances) if listing else {i["port"]: i["gpu"] for i in instances}
        shared = {}
        for i in instances:
            shared.setdefault(cards[i["port"]], []).append(i["gpu"])
        shared = {card: gpus for card, gpus in shared.items() if len(gpus) > 1}
        if shared:
            raise SystemExit("power caps need every GPU on its own physical card (a MIG slice reports its whole "
                             f"card's power), but these share one: {shared}")

    # ---- decisions ----

    def route_session(self, session, state):
        self.update(state)
        n = len(state.workers)
        free = [i for i in range(n) if i not in self.drained] or list(range(n))
        worker = min(free, key=lambda i: (i - self.placed) % n)   # the next one in round-robin order
        self.placed = worker + 1
        return worker

    def route_turn(self, session, turn, state):
        self.update(state)   # (if this drains the session's own GPU, it leaves now instead of at its next point)
        return self.drain_to if session.worker in self.drained else session.worker

    def route_call(self, session, call, state):
        self.update(state)
        return self.drain_to if session.worker in self.drained else session.worker

    # ---- draining and returning ----

    def update(self, state):
        """Drain or return GPUs at every location whose last 3 windows call for it."""
        current = math.floor((state.now - state.start) / state.window_s)
        oldest = state.start + (current - 3) * state.window_s   # start of the oldest of the 3 windows
        for location in state.locations.values():
            cap, windows = location.cap_w, location.power_w
            if location.virtual or cap is None or None in windows or oldest < self.changed.get(location.name, -math.inf):
                continue
            if all(w > cap for w in windows):
                self.drain(location, cap, windows, state)
            else:
                self.give_back(location, cap, windows, state)

    def drain(self, location, cap, windows, state):
        in_use = [w for w in location.workers if w.index not in self.drained]
        draws = {w.index: w.metrics.get("power_w") for w in in_use}
        if not in_use or None in draws.values():
            return
        projected = sum(draws.values()) + sum(self.idle[w.index] for w in location.workers if w.index in self.drained)
        held = {w.index: sum(s.context_tokens for s in w.sessions.values()) for w in in_use}
        order = getattr(self.args, "drain_order", "power")
        first = {"power": lambda w: 0, "largest": lambda w: -held[w.index], "smallest": lambda w: held[w.index]}[order]
        chosen = []
        for w in sorted(in_use, key=lambda w: (first(w), -draws[w.index], w.index)):
            if projected <= cap:
                break
            chosen.append(w.index)
            projected -= draws[w.index] - self.idle[w.index]
        for index in chosen:
            self.drained[index] = draws[index]
            for session in list(state.workers[index].sessions.values()):
                state.leave(session, self.drain_to)   # (its KV starts copying now)
        self.changed[location.name] = state.now
        self.log("drain", location, cap, windows, state, chosen, projected, draws, held)

    def give_back(self, location, cap, windows, state):
        waiting = [w for w in location.workers if w.index in self.drained]
        room = cap - max(windows)
        fits = [w for w in waiting if self.drained[w.index] - self.idle[w.index] <= room]
        if not fits:
            return
        back = min(fits, key=lambda w: (self.drained[w.index] - self.idle[w.index], w.index))
        draw = self.drained.pop(back.index)
        self.changed[location.name] = state.now
        self.log("return", location, cap, windows, state, [back.index], max(windows) + draw - self.idle[back.index],
                 {back.index: draw})

    def idle_draws(self, instances):
        """Each worker's idle draw: --drain-idle-w, else the median of its samples so far (the policy starts with
        the run: these are run_experiment.sh's idle baseline)."""
        idle, now = {}, time.time()
        for index, gpu in enumerate(instances):
            if self.args.drain_idle_w is not None:
                idle[index] = self.args.drain_idle_w
                continue
            path = os.path.join(self.args.out_dir, f"gpu_{gpu['port']}.csv")
            before = []
            if os.path.exists(path):
                with open(path) as f:
                    before = [float(r["power_w"]) for r in csv.DictReader(f) if r.get("power_w") and float(r["time"]) < now]
            if not before:
                raise SystemExit(f"--policy power_drain: no idle samples of GPU {index} (port {gpu['port']}) before the "
                                 f"run started in {path}; give --drain-idle-w, or run with IDLE_SECONDS > 0")
            idle[index] = statistics.median(before)
        self.log_entry({"event": "idle", "time": now, "idle_w": idle,
                        "source": "--drain-idle-w" if self.args.drain_idle_w is not None else "baseline"})
        return idle

    def log(self, event, location, cap, windows, state, chosen, projected, draws, held=None):
        self.log_entry({"event": event, "time": state.now, "location": location.name, "cap_w": cap,
                        **({"order": getattr(self.args, "drain_order", "power"), "context_tokens": held} if held else {}),
                        "windows_w": [round(w, 1) for w in windows], "current_w": draws,
                        "idle_w": {w.index: round(self.idle[w.index], 1) for w in location.workers},
                        "workers": chosen, "projected_w": round(projected, 1), "drained": sorted(self.drained),
                        "drain_to": self.drain_to})

    def log_entry(self, entry):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
