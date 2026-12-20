import sys

CMDS = {
    "profile": "kvmig.profile",
    "replay": "kvmig.replay",
    "sandbox": "kvmig.sandbox",
    "deps": "kvmig.deps",
    "analyze": "kvmig.analyze",
    "deploy": "kvmig.deploy",
}

if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
    print("usage: python -m kvmig {" + ",".join(CMDS) + "} ...")
    sys.exit(1)
import importlib

importlib.import_module(CMDS[sys.argv[1]]).main(sys.argv[2:])
