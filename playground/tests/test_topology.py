"""Tests of topologies, per-location power-cap compliance, the cluster scripts and the calibration (no GPU,
no vLLM):

    python3 tests/test_topology.py -v

- replay/topology.py: validation, site names, the link of every direction (location links, wan, overrides,
  per-link modes, physical links), virtual locations, and that the pool accepts the result;
- replay/cap_compliance.py on a made-up run: a location's power is the sum over its cards of each card's
  mean in the window (two MIG slices of one card counted once), the lowest cap in force, measuring windows;
- launch_cluster.sh and run_experiment.sh --topology with a stand-in `apptainer` (runs topology.py, records
  everything else): every GPU launched with its site and the same network; the replay gets --topology, a
  sampler per GPU, and the topology is kept with the results;
- replay/calibrate.py: host <-> pool copies and disk timings come out positive and consistent.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "replay"))
sys.path.insert(0, os.path.join(ROOT, "kvshare"))
import topology  # noqa: E402
from cap_compliance import compliance  # noqa: E402
from kv_pool import network_config  # noqa: E402

TOPO = {"transfer_mode": "on_demand",
        "locations": {"A": {"gpus": [{"id": "MIG-a1", "port": 8100}, {"id": "MIG-a2", "port": 8101}],
                            "link": {"type": "nvlink", "bandwidth": 4.5e11, "latency": 1e-5}},
                      "B": {"gpus": []},
                      "C": {"gpus": [{"id": "GPU-c", "port": 8102}]}},
        "wan": {"bandwidth": 1.25e9, "latency": 0.03},
        "wan_overrides": {"A->C": {"type": "physical"}, "C->B": {"bandwidth": 6e8, "latency": 0.08, "mode": "continuous"}}}


def write(path, data):
    with open(path, "w") as f:
        json.dump(data, f)
    return path


class TopologyTests(unittest.TestCase):
    def test_sites_and_instances(self):
        self.assertEqual([(g["site"], g["gpu"], g["url"]) for g in topology.instances(TOPO)],
                         [("A/8100", "MIG-a1", "http://127.0.0.1:8100"), ("A/8101", "MIG-a2", "http://127.0.0.1:8101"),
                          ("C/8102", "GPU-c", "http://127.0.0.1:8102")])
        self.assertEqual(topology.virtual_locations(TOPO), ["B"])

    def test_every_direction_gets_its_link(self):
        net = network_config(**topology.network(TOPO))   # (as the pool tier reads it)
        links = net["links"]
        self.assertEqual(set(links), {f"{a}->{b}" for a in ("A/8100", "A/8101", "C/8102")
                                      for b in ("A/8100", "A/8101", "C/8102", "B") if a != b})   # nothing from B
        self.assertEqual(links["A/8100->A/8101"], {"mode": "on_demand", "bandwidth": 4.5e11, "latency": 1e-5, "type": "nvlink"})
        self.assertEqual(links["A/8101->C/8102"], {"mode": "on_demand", "bandwidth": None, "latency": 0.0, "type": "physical"})
        self.assertEqual(links["C/8102->A/8100"], {"mode": "on_demand", "bandwidth": 1.25e9, "latency": 0.03})   # wan
        self.assertEqual(links["C/8102->B"], {"mode": "continuous", "bandwidth": 6e8, "latency": 0.08})
        self.assertEqual(links["A/8100->B"], {"mode": "on_demand", "bandwidth": 1.25e9, "latency": 0.03})
        self.assertEqual(net["virtual"], ["B"])

    def test_defaults(self):
        topo = {"locations": {"A": {"gpus": [{"id": "g1", "port": 1}, {"id": "g2", "port": 2}]}}}   # one location: no wan
        self.assertEqual(network_config(**topology.network(topology.validate(topo)))["links"]["A/1->A/2"],
                         {"mode": "on_demand", "bandwidth": None, "latency": 0.0, "type": "physical"})
        topo = {**TOPO, "transfer_mode": "continuous"}
        self.assertEqual(network_config(**topology.network(topo))["links"]["C/8102->A/8100"]["mode"], "continuous")

    def test_bad_topologies_are_refused(self):
        gpus = [{"id": "g", "port": 1}]
        for bad, message in [
                ({"locations": {"A": {"gpus": []}}}, "no location has a GPU"),
                ({"locations": {"A": {"gpus": gpus}, "B": {"gpus": []}}}, "wan"),
                ({"locations": {"A": {"gpus": gpus + [{"id": "h", "port": 1}]}}}, "own id"),
                ({"locations": {"A/x": {"gpus": gpus}}}, "location name"),
                ({"locations": {"A": {"gpus": gpus}, "B": {"gpus": []}}, "wan": {"bandwidth": 1},
                  "wan_overrides": {"A->Z": {}}}, "wan_overrides"),
                ({"locations": {"A": {"gpus": gpus}, "B": {"gpus": []}}, "wan": {"latency": 1}}, "bandwidth"),
                ({"locations": {"A": {"gpus": gpus, "link": {"type": "physical", "bandwidth": 5}}}}, "physical"),
                ({"locations": {"A": {"gpus": gpus}}, "transfer_mode": "pigeon"}, "transfer mode"),
                ({"locations": {"A": {"gpus": gpus}}, "extra": 1}, "unknown keys")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                topology.validate(bad)
        path = write(os.path.join(tempfile.mkdtemp(), "t.json"), {"locations": {}})
        with self.assertRaises(SystemExit):
            topology.load(path)

    def test_command_line(self):
        path = write(os.path.join(tempfile.mkdtemp(), "t.json"), TOPO)
        run = lambda what: subprocess.run([sys.executable, os.path.join(ROOT, "replay", "topology.py"), what, path],  # noqa: E731
                                          capture_output=True, text=True, check=True).stdout
        self.assertEqual(run("instances").split("\n")[:3], ["MIG-a1 8100 A/8100", "MIG-a2 8101 A/8101", "GPU-c 8102 C/8102"])
        self.assertEqual(run("virtual"), "B\n")
        self.assertEqual(json.loads(run("network")), topology.network(TOPO))
        self.assertIn("link C/8102->B: continuous, 0.6 GB/s, latency 80 ms", run("show"))


class ComplianceTests(unittest.TestCase):
    """A made-up run: A has two MIG slices of one card (ports 8100, 8101) and a whole GPU (8103); C one GPU."""

    def run_dir(self):
        out = tempfile.mkdtemp()
        start = 1000.0
        instances = [{"location": "A", "gpu": "MIG-a1", "url": "http://127.0.0.1:8100"},
                     {"location": "A", "gpu": "MIG-a2", "url": "http://127.0.0.1:8101"},
                     {"location": "A", "gpu": "GPU-x", "url": "http://127.0.0.1:8103"},
                     {"location": "C", "gpu": "GPU-c", "url": "http://127.0.0.1:8102"}]
        write(os.path.join(out, "config.json"), {"start_time": start, "instances": instances,
                                                 "power_cap_schedules": {"A": [[0, 500], [90, 300]]}})
        with open(os.path.join(out, "events.jsonl"), "w") as f:
            f.write(json.dumps({"event": "measurement_start", "time": start + 60}) + "\n")
        with open(os.path.join(out, "nvidia_smi_L.txt"), "w") as f:
            f.write("GPU 0: NVIDIA RTX PRO 6000 (UUID: GPU-card0)\n"
                    "  MIG 3g.48gb     Device  0: (UUID: MIG-a1)\n  MIG 3g.48gb     Device  1: (UUID: MIG-a2)\n"
                    "GPU 1: NVIDIA RTX PRO 6000 (UUID: GPU-x)\nGPU 2: NVIDIA GH200 (UUID: GPU-c)\n")
        power = {8100: lambda t: 200 if t < 60 else 300, 8101: lambda t: 200 if t < 60 else 300,   # (the same card)
                 8103: lambda t: 100, 8102: lambda t: 50 + t}
        for port, watts in power.items():
            with open(os.path.join(out, f"gpu_{port}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time", "power_w"])
                for t in range(0, 185, 1 if port != 8101 else 2):
                    w.writerow([start + t + 0.5, watts(t)])
        return out

    def test_aggregate_per_location(self):
        rows = compliance(self.run_dir(), window=60)
        a = [(r["window_start_s"], r["power_w"], r["cap_w"], r["compliant"], r["measuring"], r["cards"])
             for r in rows if r["location"] == "A"]
        # card0 (both slices) + GPU-x; window 60-120 straddles the cap step at 90 s: held to the lower cap
        self.assertEqual(a, [(0, 300.0, 500.0, True, False, 2), (60, 400.0, 300.0, False, True, 2),
                             (120, 400.0, 300.0, False, True, 2)])
        c = [(r["window_start_s"], r["power_w"], r["cap_w"], r["compliant"]) for r in rows if r["location"] == "C"]
        self.assertEqual(c, [(0, 79.5, None, None), (60, 139.5, None, None), (120, 199.5, None, None)])   # mean of 50+t

    def test_command_line_writes_the_csv(self):
        out = self.run_dir()
        result = subprocess.run([sys.executable, os.path.join(ROOT, "replay", "cap_compliance.py"), out, "--window", "30"],
                                capture_output=True, text=True, check=True)
        self.assertIn("A: 4 measured windows", result.stdout)
        with open(os.path.join(out, "cap_compliance.csv")) as f:
            self.assertEqual(len(list(csv.DictReader(f))), 12)   # 6 windows x 2 locations


FAKE_APPTAINER = r'''#!/usr/bin/env bash
# Stand-in for apptainer: runs topology.py (and other plain python3 scripts of the project) for real, records
# every other command (vllm serve, the samplers, the replay) and exits.
args=("$@"); i=0
while [ "${args[$i]}" != x.sif ]; do i=$((i + 1)); done
cmd=("${args[@]:$((i + 1))}")
if [ "${cmd[0]}" = python3 ] && [[ "${cmd[1]}" == */topology.py ]]; then exec "${cmd[@]}"; fi
printf "%s\0" "$@" > "$RECORD_DIR/$(date +%s%N)-$$"
'''


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.work, "bin"))
        os.makedirs(os.path.join(self.work, "records"))
        fake = os.path.join(self.work, "bin", "apptainer")
        with open(fake, "w") as f:
            f.write(FAKE_APPTAINER)
        os.chmod(fake, 0o755)
        self.topology = write(os.path.join(self.work, "topology.json"), TOPO)
        clean = {k: v for k, v in os.environ.items()   # (without the caller's launch settings: VLLM_TRACE, KV_*, ...)
                 if not k.startswith(("VLLM_", "KV_", "HF_")) and k not in ("MODEL", "MAX_MODEL_LEN", "SIF")}
        self.env = {**clean, "PATH": f"{self.work}/bin:{os.environ['PATH']}", "RECORD_DIR": f"{self.work}/records",
                    "SIF": "x.sif", "KV_POOL_BYTES": "1000000", "KV_CPU_BYTES": "1000000", "IDLE_SECONDS": "0"}

    def records(self):
        found = []
        for name in sorted(os.listdir(os.path.join(self.work, "records"))):
            with open(os.path.join(self.work, "records", name)) as f:
                found.append(f.read().split("\0")[:-1])
        return found

    def test_launch_cluster_starts_every_gpu_with_its_site(self):
        result = subprocess.run(["bash", os.path.join(ROOT, "launch_cluster.sh"), self.topology], cwd=self.work,
                                env=self.env, capture_output=True, text=True, timeout=120)
        self.assertIn("link C/8102->B: continuous", result.stdout)   # (it shows the topology first)
        serves = [r for r in self.records() if "serve" in r]
        launched = {}
        for args in serves:
            config = json.loads(args[args.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]
            tier = config["secondary_tiers"][0]
            device = next(a.split("=", 1)[1] for a in args if a.startswith("CUDA_VISIBLE_DEVICES="))
            launched[args[args.index("--port") + 1]] = (device, tier["site"], tier["network"])
            self.assertNotIn("transfer_mode", tier)
        self.assertEqual({p: (d, s) for p, (d, s, _) in launched.items()},
                         {"8100": ("MIG-a1", "A/8100"), "8101": ("MIG-a2", "A/8101"), "8102": ("GPU-c", "C/8102")})
        self.assertTrue(all(n == topology.network(TOPO) for _, _, n in launched.values()), "the same network everywhere")
        self.assertNotEqual(result.returncode, 0)   # (the stand-in vLLM exits at once: reported as a failed start)
        self.assertIn("failed to start", result.stdout)

    def test_launch_cluster_needs_a_pool_for_several_sites(self):
        env = {k: v for k, v in self.env.items() if k != "KV_POOL_BYTES"}
        result = subprocess.run(["bash", os.path.join(ROOT, "launch_cluster.sh"), self.topology], cwd=self.work,
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("4 sites: set KV_POOL_BYTES", result.stdout)
        self.assertFalse([r for r in self.records() if "serve" in r])

    def test_settings_a_topology_would_ignore_are_refused(self):
        for setting in [{"KV_DISK": "1"}, {"KV_TRANSFER_MODE": "continuous"}, {"KV_LINK_BANDWIDTH": "1e9"}]:
            result = subprocess.run(["bash", os.path.join(ROOT, "launch_cluster.sh"), self.topology], cwd=self.work,
                                    env={**self.env, **setting}, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f"{next(iter(setting))} is set, but the topology sets the whole network", result.stdout)
        self.assertFalse([r for r in self.records() if "serve" in r])
        for env in [{"KV_NETWORK": "{}", "KV_DISK": "1"}, {"KV_DISK": "yes"}]:   # launch_vllm.sh alone too
            result = subprocess.run(["bash", os.path.join(ROOT, "launch_vllm.sh"), "GPU-x", "8100"], cwd=self.work,
                                    env={**self.env, **env}, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("KV_DISK", result.stdout)
        self.assertFalse([r for r in self.records() if "serve" in r])

    def test_a_disk_in_the_topology_reaches_every_instance(self):
        path = write(os.path.join(self.work, "disk.json"), {**TOPO, "disk": {"read_bandwidth": 4e9, "write_bandwidth": 2e9,
                                                                           "latency": 1e-4}})
        subprocess.run(["bash", os.path.join(ROOT, "launch_cluster.sh"), path], cwd=self.work, env=self.env,
                       capture_output=True, text=True, timeout=120)
        tiers = [json.loads(r[r.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]["secondary_tiers"][0]
                 for r in self.records() if "serve" in r]
        self.assertEqual(len(tiers), 3)
        self.assertTrue(all(t["network"]["disk"] == {"read_bandwidth": 4e9, "write_bandwidth": 2e9, "latency": 1e-4}
                            for t in tiers))

    def test_run_experiment_with_a_topology(self):
        out = os.path.join(self.work, "results")
        subprocess.run(["bash", os.path.join(ROOT, "run_experiment.sh"), out, "--topology", self.topology, "--",
                        "--trace", "t.jsonl", "--duration", "5"], cwd=self.work, env=self.env, capture_output=True,
                       text=True, timeout=120)
        records = self.records()
        replay = [r for r in records if any(a.endswith("replay.py") for a in r)]
        self.assertEqual(len(replay), 1)
        args = replay[0]
        self.assertEqual(args[args.index("--topology") + 1], self.topology)
        self.assertNotIn("--url", args)
        self.assertEqual(args[args.index("--trace") + 1], "t.jsonl")
        samplers = [r for r in records if any(a.endswith("gpu_sampler.py") for a in r)]
        self.assertEqual(sorted((r[r.index("--device-uuid") + 1], r[r.index("--out") + 1].rsplit("/", 1)[1]) for r in samplers),
                         [("GPU-c", "gpu_8102.csv"), ("MIG-a1", "gpu_8100.csv"), ("MIG-a2", "gpu_8101.csv")])
        with open(os.path.join(out, "topology.json")) as f:
            self.assertEqual(json.load(f), TOPO)
        self.assertTrue(os.path.exists(os.path.join(out, "nvidia_smi_L.txt")))


class CalibrateTests(unittest.TestCase):
    def test_host_pool_and_disk(self):
        out = os.path.join(tempfile.mkdtemp(), "calibration.json")
        disk = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
        try:
            result = subprocess.run([sys.executable, os.path.join(ROOT, "replay", "calibrate.py"), "--chunk-bytes",
                                     str(2**20), "--repeats", "3", "--disk-dir", disk, "--out", out],
                                    capture_output=True, text=True, timeout=120)
        finally:
            os.rmdir(disk)   # (empty: the measurement file is removed)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(out) as f:
            measured = json.load(f)
        for what in ["host_to_pool", "pool_to_host", "disk_write", "disk_read"]:
            m = measured[what]
            self.assertGreater(m["bytes_per_s"], 0)
            self.assertAlmostEqual(m["bytes_per_s"] * m["seconds_per_chunk"], 2**20, delta=1)
        self.assertEqual(measured["suggested_topology_disk"]["read_bandwidth"], round(measured["disk_read"]["bytes_per_s"], -6))


if __name__ == "__main__":
    unittest.main()
