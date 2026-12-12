"""Topology of an experiment: locations, the GPUs (vLLM instances) at each, and the links between them.

A topology file (JSON):
    {"transfer_mode": "on_demand",                       # default mode of every link (default: on_demand)
     "locations": {
        "A": {"gpus": [{"id": "MIG-aaaa", "port": 8100}, {"id": "MIG-bbbb", "port": 8101}],
              "link": {"type": "nvlink", "bandwidth": 4.5e11, "latency": 1e-5}},
        "B": {"gpus": []},                                # virtual: no GPUs
        "C": {"gpus": [{"id": "MIG-cccc", "port": 8102}]}},
     "wan": {"bandwidth": 1.25e9, "latency": 0.03},
     "wan_overrides": {"A->C": {"bandwidth": 6e8, "latency": 0.08, "mode": "continuous"}},
     "disk": {"read_bandwidth": 4e9, "write_bandwidth": 2e9, "latency": 1e-4}}   # optional, every GPU's site

Every GPU is one vLLM instance (on this node: the shared KV pool lives in /dev/shm), and one site of the
pool, named "<location>/<port>". A location without GPUs is virtual: a site named after the location,
to which sessions can be moved but never placed (see kvshare/kv_pool.py, virtual sites).
Links, one per direction between every two sites:
  - two GPUs at the same location: the location's "link" (default {"type": "physical"});
  - between locations: "wan_overrides" for that direction ("A->C"), else "wan" (needed with more than
    one location).
A link is {"type": "physical"}: no emulated delay, the real path between the two instances on this node
(GPU -> host memory -> shared pool -> host memory -> GPU, all real copies), or an emulated one,
{"bandwidth": bytes/s, "latency": s, "type": any label, e.g. "nvlink"}: the chunk leaves the sender's
host memory, is on the emulated wire for bytes / bandwidth (one chunk at a time per direction), and
arrives `latency` later; the copies from GPU to host memory at the sender and from host memory to GPU
at the receiver are real and come on top (so an emulated link stands for a network between two hosts'
memories; see the README on accuracy). Each link may set its own "mode" (continuous | on_demand),
otherwise "transfer_mode". This works whatever physical GPUs the locations get, including GPUs (or MIG
slices) of one card or one node mapped to different locations: what is emulated is decided by the
topology alone, and the real copies are those of the node.

Command line (used by launch_cluster.sh and run_experiment.sh):
    python3 replay/topology.py instances FILE   one line per GPU: "<id> <port> <site>"
    python3 replay/topology.py virtual FILE     one line per virtual location
    python3 replay/topology.py network FILE     the pool's network settings (JSON, for KV_NETWORK)
    python3 replay/topology.py show FILE        every site and the link between every two of them
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvshare"))
from kv_pool import link_settings  # noqa: E402  (validates link specs the way the pool will)

PHYSICAL = {"type": "physical"}


def load(path):
    """The topology in `path`, validated (SystemExit naming the problem otherwise)."""
    with open(path) as f:
        topo = json.load(f)
    try:
        return validate(topo)
    except ValueError as e:
        raise SystemExit(f"{path}: {e}")


def validate(topo):
    unknown = set(topo) - {"transfer_mode", "locations", "wan", "wan_overrides", "disk"}
    if unknown or not topo.get("locations"):
        raise ValueError(f"needs \"locations\"; unknown keys: {sorted(unknown)}")
    ids, ports = set(), set()
    for name, loc in topo["locations"].items():
        if not name or "/" in name or "->" in name:
            raise ValueError(f"location name {name!r}: must be non-empty, without '/' or '->'")
        for gpu in loc.get("gpus", []):
            if gpu.get("id") in ids or gpu.get("port") in ports or not isinstance(gpu.get("port"), int):
                raise ValueError(f"location {name}: every GPU needs its own id and an integer port: {gpu}")
            ids.add(gpu["id"])
            ports.add(gpu["port"])
    if not ids:
        raise ValueError("no location has a GPU")
    if len(topo["locations"]) > 1 and "wan" not in topo:
        raise ValueError("several locations need a \"wan\" link between them")
    for pair in topo.get("wan_overrides", {}):
        a, _, b = pair.partition("->")
        if a not in topo["locations"] or b not in topo["locations"] or a == b:
            raise ValueError(f"wan_overrides: {pair!r} is not 'X->Y' between two different locations")
    for a in topo["locations"]:   # every link, as the pool will read it
        for b in topo["locations"]:
            link_settings(f"{a}->{b}", link(topo, a, b))
    return topo


def instances(topo):
    """The GPUs, in file order: [{"location", "gpu", "port", "site", "url"}]."""
    return [{"location": name, "gpu": gpu["id"], "port": gpu["port"], "site": f"{name}/{gpu['port']}",
             "url": f"http://127.0.0.1:{gpu['port']}"}
            for name, loc in topo["locations"].items() for gpu in loc.get("gpus", [])]


def virtual_locations(topo):
    return [name for name, loc in topo["locations"].items() if not loc.get("gpus")]


def link(topo, a, b):
    """The link spec from location a to location b (the same location: its own link)."""
    spec = topo["locations"][a].get("link", PHYSICAL) if a == b else \
        topo.get("wan_overrides", {}).get(f"{a}->{b}", topo.get("wan", PHYSICAL))
    return {"mode": topo.get("transfer_mode", "on_demand"), **spec}


def network(topo):
    """Arguments of kv_pool.network_config: a link for every direction from a GPU's site to every other
    site (GPU or virtual), and the virtual sites."""
    gpus = instances(topo)
    sites = [(g["site"], g["location"]) for g in gpus] + [(v, v) for v in virtual_locations(topo)]
    links = {f"{src}->{dst}": link(topo, a, b) for src, a in ((g["site"], g["location"]) for g in gpus)
             for dst, b in sites if dst != src}
    return {"mode": "instant",   # the default link: never used, as every pair is listed
            "links": links, "virtual": virtual_locations(topo), "disk": topo.get("disk")}


def main(argv):
    if len(argv) != 3 or argv[1] not in ("instances", "virtual", "network", "show"):
        raise SystemExit(__doc__)
    topo = load(argv[2])
    if argv[1] == "instances":
        for g in instances(topo):
            print(g["gpu"], g["port"], g["site"])
    elif argv[1] == "virtual":
        for v in virtual_locations(topo):
            print(v)
    elif argv[1] == "network":
        print(json.dumps(network(topo), separators=(",", ":")))
    else:
        for g in instances(topo):
            print(f"site {g['site']}: GPU {g['gpu']} at location {g['location']}")
        for v in virtual_locations(topo):
            print(f"site {v}: virtual location (no GPU)")
        for name, spec in network(topo)["links"].items():
            settings = link_settings(name, spec)
            delay = "no emulated delay (real path)" if settings["bandwidth"] is None else \
                f"{settings['bandwidth'] / 1e9:g} GB/s, latency {settings['latency'] * 1e3:g} ms"
            print(f"link {name}: {settings['mode']}, {delay}" + (f" ({spec['type']})" if spec.get("type") else ""))


if __name__ == "__main__":
    main(sys.argv)
