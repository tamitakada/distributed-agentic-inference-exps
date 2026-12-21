"""Re-execute a session's tool calls in an isolated sandbox and record every state access.

Backend `apptainer` (default, for the cluster):
  * repo clone bound READ-ONLY at /kvmig_src; the runner bound read-only;
  * all writes land in an overlay image file inside --workdir (or a writable tmpfs);
  * --containall: no host $HOME, /tmp or cwd is shared; nothing on your filesystem is modified
    apart from the overlay image and the output files you name.
  * one persistent `apptainer instance` for the whole session, so background processes,
    files and git state persist between tool calls exactly as in the real (centralised) sandbox.
  * the repo is cloned inside the container at the session's ORIGINAL cwd path, so absolute
    paths in the recorded tool inputs work unchanged.
Backend `local` (tests only): runs the runner directly on the host inside a temp dir, rewriting
the session cwd to that dir.

Output: one JSON line per tool call (events.jsonl), consumed by `kvmig deps`.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from .trace import SPAWN_TOOLS, parse_session

RUNNER_DIR = Path(__file__).parent / "sandbox_runner"
SANDBOX_TOOLS = {"Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "LS", "Bash", "BashOutput", "KillShell"}
HARNESS_TOOLS = SPAWN_TOOLS | {"TodoWrite", "TodoRead", "ExitPlanMode", "EnterPlanMode", "SlashCommand", "Skill",
                               "TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "ListAgents", "ScheduleWakeup",
                               "ToolSearch", "AskUserQuestion", "SendMessage"}
EXTERNAL_TOOLS = {"WebFetch", "WebSearch"}
PROCESS_TOOLS = {"BashOutput", "KillShell", "TaskOutput", "TaskStop", "Monitor"}   # background-process state


def category(tool: str) -> str:
    if tool in SANDBOX_TOOLS or tool in PROCESS_TOOLS:
        return "sandbox"
    if tool in HARNESS_TOOLS:
        return "harness"
    if tool in EXTERNAL_TOOLS or tool.startswith("mcp__"):
        return "external"
    return "unsupported"


CWD = [""]


def normalize(s: str) -> str:
    if CWD[0]:
        s = s.replace(CWD[0].rstrip("/") + "/", "")
    s = re.sub(r"<system-reminder>.*?</system-reminder>", "", s, flags=re.S)
    s = re.sub(r"^<tool_result>|</tool_result>$", "", s)
    s = re.sub(r"(?m)^\s*\d+[\u2192\t]", "", s)
    return "\n".join(l.rstrip() for l in s.strip().splitlines())


def similarity(a: str, b: str) -> float:
    a, b = normalize(a)[:20000], normalize(b)[:20000]
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if len(a) + len(b) < 40000 else \
        difflib.SequenceMatcher(None, a, b).quick_ratio()


def infer_home(cwd: str) -> str:
    """The original user's home (e.g. /Users/sa from /Users/sa/rh.1), recreated in the sandbox so
    that ~ and absolute home paths in recorded commands resolve and are tracked."""
    p = Path(cwd).parts
    if len(p) >= 3 and p[1] in ("Users", "home"):
        return str(Path(*p[:3]))
    return "/kvmig_home"


class Apptainer:
    def __init__(self, a, cwd):
        self.a, self.cwd = a, cwd
        self.name = f"kvmig_{uuid.uuid4().hex[:8]}"
        self.work = Path(a.workdir).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.home = a.home or infer_home(cwd)
        self.roots = sorted({cwd, "/tmp", self.home})

    def start(self):
        flags = ["--containall", "--no-home"]
        if not self.a.allow_network:
            flags += ["--net", "--network", "none"]   # recorded commands may call paid APIs, push, etc.
        if self.a.writable_tmpfs:
            flags.append("--writable-tmpfs")
        else:
            ovl = self.work / "overlay.img"
            if not ovl.exists():
                subprocess.run(["apptainer", "overlay", "create", "--size", str(self.a.overlay_mb), str(ovl)],
                               check=True)
            flags += ["--overlay", str(ovl)]
        flags += ["--bind", f"{Path(self.a.repo).resolve()}:/kvmig_src:ro",
                  "--bind", f"{RUNNER_DIR.resolve()}:/kvmig_runner:ro"]
        subprocess.run(["apptainer", "instance", "start", *flags, self.a.image, self.name], check=True)

    def call(self, mode, spec):
        cmd = ["apptainer", "exec", f"instance://{self.name}", "env", "KVMIG_STATE=/kvmig_state",
               "python3", "/kvmig_runner/tool_runner.py", mode]
        r = subprocess.run(cmd, input=json.dumps(spec), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"runner {mode} failed: {r.stderr[-2000:]}")
        return json.loads(r.stdout)

    def map_in(self, x):
        return x

    def map_out(self, x):
        return x

    def stop(self):
        subprocess.run(["apptainer", "instance", "stop", self.name], capture_output=True)


class Local:
    """Test backend: no isolation beyond a temp dir. Do not use for real sessions."""

    def __init__(self, a, cwd):
        self.a, self.orig = a, cwd.rstrip("/")
        self.tmp = Path(tempfile.mkdtemp(prefix="kvlocal_"))
        self.cwd = str(self.tmp / "ws")
        self.orig_home = a.home or infer_home(cwd)
        self.home = str(self.tmp / "home")
        self.state = str(self.tmp / "state")
        self.roots = [self.cwd, self.home]

    def start(self):
        pass

    def call(self, mode, spec):
        env = dict(os.environ, KVMIG_STATE=self.state)
        r = subprocess.run([sys.executable, str(RUNNER_DIR / "tool_runner.py"), mode], input=json.dumps(spec),
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"runner {mode} failed: {r.stderr[-2000:]}")
        return json.loads(r.stdout)

    def map_in(self, x):
        if isinstance(x, str):
            return x.replace(self.orig, self.cwd).replace(self.orig_home, self.home)
        if isinstance(x, dict):
            return {k: self.map_in(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.map_in(v) for v in x]
        return x

    def map_out(self, x):
        if isinstance(x, str):
            return x.replace(self.cwd, self.orig).replace(self.home, self.orig_home)
        if isinstance(x, dict):
            return {k: self.map_out(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.map_out(v) for v in x]
        return x

    def stop(self):
        if not self.a.keep:
            shutil.rmtree(self.tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kvmig sandbox")
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--repo", required=True, help="local clone of the session's repository (mounted read-only)")
    ap.add_argument("--commit", help="commit to check out before replaying (session start state)")
    ap.add_argument("--image", default="sandbox.sif")
    ap.add_argument("--backend", default="apptainer", choices=["apptainer", "local"])
    ap.add_argument("--workdir", default="./sbx_work", help="holds the overlay image")
    ap.add_argument("--overlay-mb", type=int, default=4096)
    ap.add_argument("--writable-tmpfs", action="store_true", help="use instead of an overlay image")
    ap.add_argument("--max-tool-seconds", type=float, default=600)
    ap.add_argument("--no-strace", action="store_true")
    ap.add_argument("--no-persist-cwd", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the sandbox (local backend)")
    ap.add_argument("--home", help="original user home to recreate (default: inferred from cwd, e.g. /Users/sa)")
    ap.add_argument("--allow-network", action="store_true",
                    help="let re-executed commands reach the network (off by default: they may call real APIs)")
    ap.add_argument("--limit", type=int, help="only the first N tool calls (smoke test)")
    ap.add_argument("--out", required=True, help="events.jsonl")
    a = ap.parse_args(argv)

    sess = parse_session(a.trace)
    if not sess.cwd:
        raise SystemExit("session has no cwd field")
    uses = []
    for aid, A in sess.agents.items():
        for c in A.calls:
            for tu in c.tool_uses:
                uses.append((tu.ts or 0, len(uses), aid, tu))
    uses.sort(key=lambda x: (x[0], x[1]))
    if a.limit:
        uses = uses[:a.limit]

    CWD[0] = sess.cwd
    sb = (Apptainer if a.backend == "apptainer" else Local)(a, sess.cwd)
    sb.start()
    bg_ids: dict[str, str] = {}
    agent_cwd: dict[str, str] = {}
    n_exec = 0
    try:
        info = sb.call("init", {"cwd": sb.cwd, "src": "/kvmig_src" if a.backend == "apptainer" else
                                str(Path(a.repo).resolve()), "commit": a.commit, "roots": sb.roots,
                                "home": sb.home})
        print(f"sandbox ready: {info}")
        if not info.get("strace") and not a.no_strace:
            print("WARNING: strace not found in the image: reads by Bash commands will NOT be observed")
        with open(a.out, "w") as out:
            out.write(json.dumps({"type": "meta", "session": sess.session_id, "cwd": sess.cwd,
                                  "backend": a.backend, "commit": a.commit, "init": info,
                                  "home": getattr(sb, "orig_home", sb.home), "network": a.allow_network}) + "\n")
            for seq, (ts, _, aid, tu) in enumerate(uses):
                res_item = sess.tool_results.get(tu.tool_use_id)
                rec = res_item.text if res_item else ""
                ev = {"type": "tool", "seq": seq, "agent": aid, "tool_use_id": tu.tool_use_id, "tool": tu.tool_name,
                      "category": category(tu.tool_name), "ts": ts, "ts_result": res_item.ts if res_item else None,
                      "input_bytes": len(json.dumps(tu.tool_input or {})), "recorded_output_bytes": len(rec)}
                if tu.tool_name in SPAWN_TOOLS:
                    ev["child"] = sess.spawned_by.get(tu.tool_use_id)
                if ev["category"] != "sandbox":
                    ev["executed"] = False
                    out.write(json.dumps(ev) + "\n")
                    continue
                tool, inp = tu.tool_name, dict(tu.tool_input or {})
                if tool in PROCESS_TOOLS:
                    ref = (inp.get("bash_id") or inp.get("shell_id") or inp.get("task_id") or inp.get("id") or "")
                    src = bg_ids.get(ref)
                    if src is None:
                        # refers to a background *agent* (or unknown id): harness state, not sandbox state
                        ev.update(category="harness", executed=False, note="references non-shell task")
                        out.write(json.dumps(ev) + "\n")
                        continue
                    if tool in ("KillShell", "TaskStop"):
                        tool, inp = "Bash", {"command": f"pkill -f 'kvmig_bg/{src}' ; true"}
                    else:
                        tool, inp = "Bash", {"command": f"cat /tmp/kvmig_bg/{src}.log 2>/dev/null"}
                    ev["process_read_of"] = src
                spec = {"tool": tool, "input": sb.map_in(inp), "seq": seq, "tool_use_id": tu.tool_use_id,
                        "cwd": agent_cwd.get(aid, sb.cwd), "roots": sb.roots, "home": sb.home,
                        "max_seconds": a.max_tool_seconds, "no_strace": a.no_strace}
                if tool == "Bash" and not a.no_persist_cwd:
                    spec["cwd_file"] = f"/tmp/kvmig_cwd_{seq}"
                r = sb.map_out(sb.call("measure", spec))
                n_exec += 1
                if r.get("new_cwd"):
                    agent_cwd[aid] = sb.map_in(r["new_cwd"])
                if tu.tool_name == "Bash" and (tu.tool_input or {}).get("run_in_background"):
                    ev["bg_launch"] = True
                    m = re.search(r"ID:\s*(\S+)", rec)
                    if m:
                        bg_ids[m.group(1)] = tu.tool_use_id
                sim = similarity(r["output"], rec) if rec else None
                ev.update(executed=True, exit=r["exit"], duration=r["duration"], traced=r["traced"],
                          accesses=r["accesses"], writes=r["writes"], new_procs=r["new_procs"],
                          output_bytes=len(r["output"]), similarity=sim,
                          match=None if sim is None else ("exact" if sim >= 0.999 else
                                                          "close" if sim >= 0.9 else "diverged"),
                          rec_duration=(res_item.ts - ts) if (res_item and res_item.ts and ts) else None)
                if a.backend == "local" or sim is not None and sim < 0.9:
                    ev["output_head"] = r["output"][:400]
                    ev["recorded_head"] = normalize(rec)[:400]
                out.write(json.dumps(ev) + "\n")
                print(f"[{seq:4d}] {aid[:14]:<14} {tu.tool_name:<10} exit={r['exit']:<3} "
                      f"reads={sum(1 for x in r['accesses'] if x['cat'] in ('read', 'exec', 'dirlist')):<3} "
                      f"writes={len(r['writes']):<3} match={ev['match']}")
    finally:
        sb.stop()
    print(f"executed {n_exec} of {len(uses)} tool calls -> {a.out}")


if __name__ == "__main__":
    main()
