"""Build a small synthetic Claude Code session (old inline-sidechain layout) plus the git repo it
operates on. Only used to test the pipeline before the real SWE-chat session is plugged in.

Story: main agent reads README, spawns two subagents in parallel (Explore greps/reads cli.py;
general-purpose writes util/helpers.py and runs it), then main reads helpers.py (a cross-agent
dependency on sub2's write), edits cli.py and runs it.
"""
import json
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixture")
out.mkdir(parents=True, exist_ok=True)
CWD = "/Users/dev/toyproj"

# ---------------------------------------------------------------- repo
repo = out / "repo"
if not repo.exists():
    (repo / "src").mkdir(parents=True)
    (repo / "README.md").write_text("# toyproj\nA toy CLI.\n")
    (repo / "src" / "cli.py").write_text(
        "import argparse\n\n\ndef main():\n    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--name', default='world')\n    a = p.parse_args()\n"
        "    print(f'hello {a.name}')\n\n\nif __name__ == '__main__':\n    main()\n")
    g = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(g[:3] + ["init", "-q"], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "init"], check=True)

# ---------------------------------------------------------------- transcript
t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
lines, last = [], {}
mcount = [0]


def ts(sec):
    return (t0 + timedelta(seconds=sec)).isoformat().replace("+00:00", "Z")


MODEL = {"main": "claude-sonnet-4", "A": "claude-haiku-4", "B": "claude-haiku-4"}


def emit(agent, typ, content, sec, usage=None, mid=None, side=False, extra=None):
    u = str(uuid.uuid4())
    d = {"parentUuid": last.get(agent), "isSidechain": side, "cwd": CWD, "sessionId": "fixture-session",
         "version": "1.0.0", "type": typ, "uuid": u, "timestamp": ts(sec)}
    if typ == "assistant":
        d["message"] = {"id": mid, "role": "assistant", "model": MODEL[agent], "content": content,
                        "usage": usage}
    else:
        d["message"] = {"role": "user", "content": content}
    if extra:
        d.update(extra)
    lines.append(d)
    last[agent] = u
    return u


def usage(total_in, cached, out_tok):
    return {"input_tokens": 3, "cache_creation_input_tokens": max(0, total_in - cached - 3),
            "cache_read_input_tokens": cached, "output_tokens": out_tok}


def tu(name, inp):
    return {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": inp}


def tr(tool, content):
    return [{"type": "tool_result", "tool_use_id": tool["id"], "content": content}]


def call(agent, sec, blocks, total_in, cached, out_tok, side=False):
    mcount[0] += 1
    mid = f"msg_{mcount[0]:03d}"
    for i, b in enumerate(blocks):   # Claude Code writes one line per content block
        last = i == len(blocks) - 1
        emit(agent, "assistant", [b], sec + 0.2 * i, usage(total_in, cached, out_tok), mid, side)
        if last:   # final line carries the stop_reason (main agent: final usage)
            lines[-1]["message"]["stop_reason"] = "tool_use" if b.get("type") == "tool_use" else "end_turn"


README = "# toyproj\nA toy CLI.\n"
CLI = (repo / "src" / "cli.py").read_text()
numbered = lambda s: "".join(f"{i + 1:6d}\u2192{l}\n" for i, l in enumerate(s.splitlines()))

emit("main", "user", "Add a --shout flag to the CLI, put string helpers in util/helpers.py.", 0)
r1 = tu("Read", {"file_path": f"{CWD}/README.md"})
call("main", 3, [{"type": "thinking", "thinking": "Let me look around first."},
                 {"type": "text", "text": "I'll start by reading the README."}, r1], 14000, 0, 120)
emit("main", "user", tr(r1, numbered(README)), 3.8)

p_a = "Find where CLI arguments are parsed in this repo and report the file and function."
p_b = "Create util/helpers.py with a function shout(s) returning s.upper() + '!', and check it imports."
ta = tu("Task", {"description": "find arg parsing", "prompt": p_a, "subagent_type": "Explore"})
tb = tu("Task", {"description": "write helpers", "prompt": p_b, "subagent_type": "general-purpose"})
call("main", 7, [{"type": "text", "text": "I'll split this into two parallel subtasks."}, ta, tb], 14300, 14000, 260)

# subagent A (Explore)
emit("A", "user", p_a, 8, side=True)
g1 = tu("Grep", {"pattern": "argparse", "path": CWD, "output_mode": "files_with_matches"})
call("A", 10, [g1], 9000, 4000, 60, side=True)
emit("A", "user", tr(g1, "Found 1 file\nsrc/cli.py"), 10.5, side=True)
ra = tu("Read", {"file_path": f"{CWD}/src/cli.py"})
call("A", 12, [ra], 9100, 9000, 50, side=True)
emit("A", "user", tr(ra, numbered(CLI)), 12.4, side=True)
call("A", 16, [{"type": "text", "text": "Arguments are parsed in src/cli.py, function main()."}], 9400, 9100, 80,
     side=True)

# subagent B (general-purpose)
emit("B", "user", p_b, 8.1, side=True)
helpers = "def shout(s: str) -> str:\n    return s.upper() + '!'\n"
w = tu("Write", {"file_path": f"{CWD}/util/helpers.py", "content": helpers})
call("B", 11, [w], 9000, 4000, 90, side=True)
emit("B", "user", tr(w, f"File created successfully at: {CWD}/util/helpers.py"), 11.3, side=True)
b1 = tu("Bash", {"command": "touch util/__init__.py && python3 -c 'from util.helpers import shout; print(shout(\"hi\"))'",
                 "description": "check import"})
call("B", 14, [b1], 9200, 9000, 70, side=True)
emit("B", "user", tr(b1, "HI!"), 15.5, side=True)
call("B", 18, [{"type": "text", "text": "Created util/helpers.py; shout('hi') -> 'HI!'."}], 9300, 9200, 60, side=True)

emit("main", "user", tr(ta, "Arguments are parsed in src/cli.py, function main()."), 16.2)
emit("main", "user", tr(tb, "Created util/helpers.py; shout('hi') -> 'HI!'."), 18.2)
r2 = tu("Read", {"file_path": f"{CWD}/util/helpers.py"})
call("main", 21, [r2], 14700, 14300, 40)
emit("main", "user", tr(r2, numbered(helpers)), 21.3)
new_cli = CLI.replace("import argparse\n", "import argparse\nfrom util.helpers import shout\n").replace(
    "    p.add_argument('--name', default='world')\n",
    "    p.add_argument('--name', default='world')\n    p.add_argument('--shout', action='store_true')\n").replace(
    "    print(f'hello {a.name}')\n", "    msg = f'hello {a.name}'\n    print(shout(msg) if a.shout else msg)\n")
e = tu("Edit", {"file_path": f"{CWD}/src/cli.py", "old_string": CLI, "new_string": new_cli})
call("main", 26, [e], 14900, 14700, 300)
emit("main", "user", tr(e, f"The file {CWD}/src/cli.py has been updated."), 26.2)
b2 = tu("Bash", {"command": "PYTHONPATH=. python3 src/cli.py --shout", "description": "run cli"})
call("main", 29, [b2], 15300, 14900, 50)
emit("main", "user", tr(b2, "HELLO WORLD!"), 29.6)
call("main", 32, [{"type": "text", "text": "Done: --shout flag added."}], 15400, 15300, 30)

with open(out / "session.jsonl", "w") as f:
    for d in lines:
        f.write(json.dumps(d) + "\n")
print(f"wrote {out/'session.jsonl'} ({len(lines)} lines) and repo at {repo}")
