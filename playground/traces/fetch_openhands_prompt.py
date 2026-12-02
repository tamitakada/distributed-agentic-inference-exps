"""Download OpenHands' CodeAct agent system prompt and render it exactly as OpenHands does.

Usage (needs internet, e.g. on a login node; jinja2 is in the vLLM container):
    apptainer exec "$SIF" python3 traces/fetch_openhands_prompt.py --out data/openhands_system_prompt.txt

OpenHands 1.6.0 is the last release that keeps this prompt in a file; later releases assemble it in
code from configurable sections. It is a Jinja2 template that includes one other file and has one
setting, cli_mode. OpenHands renders it with a default jinja2 Environment, cli_mode=False (the
AgentConfig default) and strips surrounding whitespace; this script does the same.
"""
import argparse
import os
import tempfile
import urllib.request

import jinja2

RELEASE = "1.6.0"
BASE = f"https://raw.githubusercontent.com/OpenHands/OpenHands/{RELEASE}/openhands/agenthub/codeact_agent/prompts"
FILES = ["system_prompt.j2", "security_risk_assessment.j2"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/openhands_system_prompt.txt")
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as prompt_dir:
        for name in FILES:
            urllib.request.urlretrieve(f"{BASE}/{name}", os.path.join(prompt_dir, name))
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(prompt_dir))
        prompt = env.get_template("system_prompt.j2").render(cli_mode=False).strip()

    with open(args.out, "w") as f:
        f.write(prompt)
    print(f"wrote OpenHands {RELEASE} system prompt ({len(prompt)} characters) to {args.out}")


if __name__ == "__main__":
    main()
