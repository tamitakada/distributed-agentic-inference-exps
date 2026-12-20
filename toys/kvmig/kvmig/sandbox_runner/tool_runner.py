#!/usr/bin/env python3
"""Runs INSIDE the sandbox container (stdlib only).

  tool_runner.py init     <spec.json on stdin>   clone repo, set up state store
  tool_runner.py measure  <spec.json on stdin>   execute one tool call and measure state access
  tool_runner.py exec     <spec path> <out path> (internal) the traced tool execution itself

Measurement per tool call
  reads   : strace -f -y of the tool process tree; successful opens of files under the tracked
            roots (read / exec / dirlist), plus metadata probes (stat/access/failed open).
  writes  : snapshot diff of the tracked roots before/after (create / modify / delete / mkdir /
            rmdir), with full size and a delta size (bytes of the changed region) computed
            against a content store of previous file versions.
  procs   : processes alive in the sandbox after the call that were not there before.
"""
import fnmatch
import glob as globmod
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

STATE = os.environ.get("KVMIG_STATE", "/tmp/kvmig_state")
STORE = os.path.join(STATE, "store")
EXCLUDE = (STATE, "/tmp/kvmig_strace_", "/tmp/kvmig_cwd_", "/tmp/kvmig_bg", "/proc", "/sys", "/dev")
MAX_STORE = 2 * 1024 * 1024
BASH_TRUNC = 30000


# ----------------------------------------------------------------------------- snapshots
def _excluded(p):
    return any(p == e or p.startswith(e) for e in EXCLUDE)


def snapshot(roots):
    files, dirs = {}, set()
    for r in roots:
        if not os.path.isdir(r):
            continue
        for dp, dns, fns in os.walk(r, followlinks=False):
            if _excluded(dp):
                dns[:] = []
                continue
            dirs.add(dp)
            dns[:] = [d for d in dns if not _excluded(os.path.join(dp, d))]
            for fn in fns:
                p = os.path.join(dp, fn)
                if _excluded(p):
                    continue
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                files[p] = (st.st_size, st.st_mtime_ns, st.st_ino)
    return files, dirs


def _store_path(p):
    return os.path.join(STORE, hashlib.sha1(p.encode()).hexdigest())


def store_put(p):
    try:
        if os.path.islink(p) or os.path.getsize(p) > MAX_STORE:
            return
        shutil.copyfile(p, _store_path(p))
    except OSError:
        pass


def store_get(p):
    try:
        with open(_store_path(p), "rb") as f:
            return f.read()
    except OSError:
        return None


def delta_bytes(old, new):
    """Size of the single changed region between two byte strings (what a range patch ships)."""
    n = min(len(old), len(new))
    i = 0
    while i < n and old[i] == new[i]:
        i += 1
    j = 0
    while j < n - i and old[len(old) - 1 - j] == new[len(new) - 1 - j]:
        j += 1
    return len(new) - i - j


def diff(before, after):
    (fb, db), (fa, da) = before, after
    ops = []
    for p, meta in fa.items():
        if p not in fb:
            store_put(p)
            ops.append({"path": p, "op": "create", "size": meta[0], "delta": meta[0]})
        elif fb[p] != meta:
            new = None
            try:
                if not os.path.islink(p) and meta[0] <= MAX_STORE:
                    with open(p, "rb") as f:
                        new = f.read()
            except OSError:
                pass
            old = store_get(p)
            d = delta_bytes(old, new) if (old is not None and new is not None) else meta[0]
            store_put(p)
            ops.append({"path": p, "op": "modify", "size": meta[0], "delta": d,
                        "old_size": fb[p][0], "touched_only": d == 0 and fb[p][0] == meta[0]})
    for p, meta in fb.items():
        if p not in fa:
            ops.append({"path": p, "op": "delete", "size": 0, "delta": 0, "old_size": meta[0]})
            try:
                os.remove(_store_path(p))
            except OSError:
                pass
    for d in da - db:
        ops.append({"path": d, "op": "mkdir", "size": 0, "delta": 0})
    for d in db - da:
        ops.append({"path": d, "op": "rmdir", "size": 0, "delta": 0})
    return ops


def procs():
    out = {}
    me = {os.getpid(), os.getppid()}
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
            if cmd and "tool_runner.py" not in cmd and "strace" not in cmd.split(" ")[0]:
                out[int(pid)] = cmd
        except OSError:
            pass
    return out


# ----------------------------------------------------------------------------- strace parsing
LINE = re.compile(r"^(\d+)\s+(.*)$")
CALL = re.compile(r"^(\w+)\((.*)\)\s+=\s+(-?\d+|\?)(.*)$")
FDPATH = re.compile(r"^(-?\d+)<(.*)>$")
STR = re.compile(r'"((?:[^"\\]|\\.)*)"')
FILE_CALLS = {"open", "openat", "openat2", "creat", "stat", "lstat", "newfstatat", "fstatat64", "statx",
              "access", "faccessat", "faccessat2", "readlink", "readlinkat", "execve", "execveat"}


def _unescape(s):
    try:
        return s.encode("latin-1").decode("unicode_escape").encode("latin-1").decode("utf-8", "replace")
    except Exception:
        return s


def parse_strace(path, cwd0):
    unfinished, cwd = {}, {}
    acc = []   # (path, cat)
    try:
        f = open(path, errors="replace")
    except OSError:
        return acc
    for raw in f:
        m = LINE.match(raw.rstrip("\n"))
        if not m:
            continue
        pid, rest = int(m.group(1)), m.group(2)
        if rest.endswith("<unfinished ...>"):
            unfinished[pid] = rest[: -len("<unfinished ...>")].rstrip()
            continue
        if rest.startswith("<... "):
            head = unfinished.pop(pid, None)
            if head is None:
                continue
            rest = head + rest[rest.index("resumed>") + len("resumed>"):]
        c = CALL.match(rest)
        if not c:
            continue
        name, args, ret, tail = c.group(1), c.group(2), c.group(3), c.group(4)
        pcwd = cwd.get(pid, cwd0)
        if name in ("clone", "clone3", "fork", "vfork") and ret.isdigit():
            cwd[int(ret)] = pcwd
            continue
        if name == "chdir" and ret == "0":
            s = STR.search(args)
            if s:
                cwd[pid] = os.path.normpath(os.path.join(pcwd, _unescape(s.group(1))))
            continue
        if name == "fchdir" and ret == "0":
            fm = re.match(r"\d+<(.*)>", args)
            if fm:
                cwd[pid] = fm.group(1)
            continue
        if name not in FILE_CALLS:
            continue
        ok = ret != "?" and not ret.startswith("-")
        # resolved path: successful opens print "= fd</abs/path>" with -y
        rp = None
        if name in ("open", "openat", "openat2", "creat") and ok:
            fm = re.match(r"<(.*)>", tail.strip())
            if fm:
                rp = fm.group(1)
        if rp is None:
            s = STR.search(args)
            if not s:
                continue
            p = _unescape(s.group(1))
            base = pcwd
            first = args.split(",", 1)[0].strip()
            dm = FDPATH.match(first)
            if dm and name in ("openat", "openat2", "newfstatat", "fstatat64", "statx", "faccessat",
                               "faccessat2", "readlinkat", "execveat"):
                base = dm.group(2)
            rp = os.path.normpath(os.path.join(base, p))
        if name in ("open", "openat", "openat2", "creat"):
            flags = args
            if not ok:
                cat = "probe"
            elif "O_DIRECTORY" in flags:
                cat = "dirlist"
            elif re.search(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", flags):
                cat = "write_open"
            else:
                cat = "read"
        elif name.startswith("execve"):
            cat = "exec" if ok else "probe"
        else:
            cat = "meta" if ok else "probe"
        acc.append((rp, cat))
    f.close()
    return acc


# ----------------------------------------------------------------------------- tool implementations
def _num(text, offset=None, limit=None):
    lines = text.splitlines()
    start = max(0, (offset or 1) - 1)
    end = start + (limit or 2000)
    return "".join(f"{i + 1:6d}\u2192{l[:2000]}\n" for i, l in enumerate(lines[start:end], start))


def _rg_args(inp):
    a = ["rg", "--no-heading", "--color", "never"]
    mode = inp.get("output_mode", "files_with_matches")
    if mode == "files_with_matches":
        a.append("-l")
    elif mode == "count":
        a.append("-c")
    else:
        if inp.get("-n"):
            a.append("-n")
        for k in ("-A", "-B", "-C"):
            if inp.get(k) is not None:
                a += [k, str(inp[k])]
    if inp.get("-i"):
        a.append("-i")
    if inp.get("multiline"):
        a += ["-U", "--multiline-dotall"]
    if inp.get("glob"):
        a += ["--glob", inp["glob"]]
    if inp.get("type"):
        a += ["--type", inp["type"]]
    a += ["-e", inp["pattern"], inp.get("path") or "."]
    return a


def run_tool(spec):
    """Return (output_text, exit_code). Mirrors Claude Code tool semantics closely enough to
    reproduce state access; output text is compared against the recorded result for fidelity."""
    t, inp, cwd = spec["tool"], spec["input"], spec["cwd"]
    os.chdir(cwd if os.path.isdir(cwd) else "/")
    env = dict(os.environ, HOME=spec.get("home", "/kvmig_home"), PWD=cwd)
    try:
        if t == "Read":
            p = inp["file_path"]
            with open(p, "rb") as f:
                data = f.read()
            if p.endswith((".png", ".jpg", ".jpeg", ".gif", ".pdf")):
                return f"[binary {len(data)} bytes]", 0
            return _num(data.decode("utf-8", "replace"), inp.get("offset"), inp.get("limit")), 0
        if t == "Write":
            p = inp["file_path"]
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            existed = os.path.exists(p)
            with open(p, "w") as f:
                f.write(inp.get("content", ""))
            return (f"The file {p} has been updated." if existed else f"File created successfully at: {p}"), 0
        if t in ("Edit", "MultiEdit"):
            p = inp["file_path"]
            with open(p) as f:
                s = f.read()
            edits = inp.get("edits") or [inp]
            for e in edits:
                old, new = e.get("old_string", ""), e.get("new_string", "")
                if old == "" and not s:
                    s = new
                    continue
                if old not in s:
                    return "String to replace not found in file.", 1
                s = s.replace(old, new) if e.get("replace_all") else s.replace(old, new, 1)
            with open(p, "w") as f:
                f.write(s)
            return f"The file {p} has been updated.", 0
        if t == "Glob":
            base = inp.get("path") or cwd
            hits = globmod.glob(os.path.join(base, inp["pattern"]), recursive=True)
            hits = [h for h in hits if os.path.isfile(h)]
            hits.sort(key=lambda h: os.path.getmtime(h), reverse=True)
            return "\n".join(hits[:100]) if hits else "No files found", 0
        if t == "Grep":
            if shutil.which("rg"):
                r = subprocess.run(_rg_args(inp), cwd=cwd, capture_output=True, text=True, env=env)
                out = r.stdout.strip()
            else:
                rx = re.compile(inp["pattern"], re.I if inp.get("-i") else 0)
                out_l = []
                for dp, _, fns in os.walk(inp.get("path") or cwd):
                    if "/.git" in dp:
                        continue
                    for fn in fns:
                        if inp.get("glob") and not fnmatch.fnmatch(fn, inp["glob"]):
                            continue
                        fp = os.path.join(dp, fn)
                        try:
                            with open(fp, errors="ignore") as f:
                                if rx.search(f.read()):
                                    out_l.append(fp)
                        except OSError:
                            pass
                out = "\n".join(out_l)
            if inp.get("head_limit"):
                out = "\n".join(out.splitlines()[: int(inp["head_limit"])])
            if inp.get("output_mode", "files_with_matches") == "files_with_matches" and out:
                n = len(out.splitlines())
                out = f"Found {n} file{'s' if n != 1 else ''}\n" + out
            return (out or "No matches found"), 0
        if t == "LS":
            p = inp["path"]
            ign = inp.get("ignore") or []
            names = sorted(n for n in os.listdir(p) if not any(fnmatch.fnmatch(n, g) for g in ign))
            return "\n".join(f"- {n}{'/' if os.path.isdir(os.path.join(p, n)) else ''}" for n in names), 0
        if t == "Bash":
            cmd = inp["command"]
            tmo = min(float(inp.get("timeout") or 120000) / 1000.0, float(spec.get("max_seconds", 600)))
            cwd_file = spec.get("cwd_file")
            wrapped = cmd if not cwd_file else f'{{ {cmd}\n}}; __rc=$?; pwd > "{cwd_file}"; exit $__rc'
            try:
                r = subprocess.run(["bash", "-c", wrapped], cwd=cwd, capture_output=True, text=True,
                                   env=env, timeout=tmo, errors="replace")
                out = (r.stdout + (("\n" + r.stderr) if r.stderr else "")).strip()
                return out[:BASH_TRUNC], r.returncode
            except subprocess.TimeoutExpired as e:
                return f"Command timed out after {tmo}s", 124
        return f"[unsupported tool {t}]", 2
    except Exception as e:  # tool errors are legitimate outcomes (e.g. reading a missing file)
        return f"Error: {type(e).__name__}: {e}", 1


# ----------------------------------------------------------------------------- entry points
def cmd_init(spec):
    os.makedirs(STORE, exist_ok=True)
    os.makedirs(spec.get("home", "/kvmig_home"), exist_ok=True)
    os.makedirs(spec["cwd"], exist_ok=True) if not spec.get("src") else None
    os.makedirs("/tmp/kvmig_bg", exist_ok=True)
    cwd = spec["cwd"]
    if spec.get("src") and not os.path.exists(os.path.join(cwd, ".git")):
        os.makedirs(os.path.dirname(cwd), exist_ok=True)
        subprocess.run(["git", "-c", "safe.directory=*", "clone", "-q", "--no-hardlinks", spec["src"], cwd],
                       check=True)
        if spec.get("commit"):
            subprocess.run(["git", "-c", "safe.directory=*", "-C", cwd, "checkout", "-q", spec["commit"]],
                           check=True)
    files, _ = snapshot(spec["roots"])
    for p in files:
        store_put(p)
    json.dump({"ok": True, "files": len(files), "strace": bool(shutil.which("strace")),
               "rg": bool(shutil.which("rg"))}, sys.stdout)


def cmd_measure(spec):
    roots = spec["roots"]
    seq = spec.get("seq", 0)
    before = snapshot(roots)
    p0 = procs()
    spec_path = os.path.join(STATE, f"spec_{seq}.json")
    out_path = os.path.join(STATE, f"out_{seq}.json")
    trace_path = f"/tmp/kvmig_strace_{seq}"
    with open(spec_path, "w") as f:
        json.dump(spec, f)
    t0 = time.time()
    bg = spec["tool"] == "Bash" and spec["input"].get("run_in_background")
    traced = bool(shutil.which("strace")) and not spec.get("no_strace") and not bg
    if bg:
        log = f"/tmp/kvmig_bg/{spec['tool_use_id']}.log"
        env = dict(os.environ, HOME=spec.get("home", "/kvmig_home"))
        subprocess.Popen(["bash", "-c", spec["input"]["command"]], cwd=spec["cwd"], stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True, env=env)
        time.sleep(1.0)
        res = {"output": f"Command running in background with ID: {spec['tool_use_id']}", "exit": 0}
    else:
        inner = [sys.executable, os.path.abspath(__file__), "exec", spec_path, out_path]
        if traced:
            inner = ["strace", "-f", "-qq", "-y", "-e", "trace=%file,%process,chdir,fchdir", "-o", trace_path,
                     "--"] + inner
        subprocess.run(inner, capture_output=True)
        try:
            with open(out_path) as f:
                res = json.load(f)
        except (OSError, ValueError):
            res = {"output": "[runner failed]", "exit": -1}
    dur = time.time() - t0
    new_cwd = None
    if spec.get("cwd_file") and os.path.exists(spec["cwd_file"]):
        with open(spec["cwd_file"]) as f:
            new_cwd = f.read().strip() or None
        os.remove(spec["cwd_file"])
    after = snapshot(roots)
    writes = diff(before, after)
    accesses = []
    if traced:
        seen = set()
        for path, cat in parse_strace(trace_path, spec["cwd"]):
            if _excluded(path) or not any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots):
                continue
            if (path, cat) in seen:
                continue
            seen.add((path, cat))
            size = before[0].get(path, after[0].get(path, (0,)))[0]
            accesses.append({"path": path, "cat": cat, "size": size})
        try:
            os.remove(trace_path)
        except OSError:
            pass
    p1 = procs()
    new_procs = [{"pid": p, "cmd": c[:200]} for p, c in p1.items() if p not in p0]
    for p in (spec_path, out_path):
        try:
            os.remove(p)
        except OSError:
            pass
    json.dump({"output": res["output"], "exit": res["exit"], "duration": dur, "traced": traced, "new_cwd": new_cwd,
               "accesses": accesses, "writes": writes, "new_procs": new_procs}, sys.stdout)


def cmd_exec(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    out, code = run_tool(spec)
    with open(out_path, "w") as f:
        json.dump({"output": out, "exit": code}, f)


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    mode = sys.argv[1]
    if mode == "exec":
        cmd_exec(sys.argv[2], sys.argv[3])
    else:
        spec = json.load(sys.stdin)
        os.makedirs(STORE, exist_ok=True)
        {"init": cmd_init, "measure": cmd_measure}[mode](spec)
