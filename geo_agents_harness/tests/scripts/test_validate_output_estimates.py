"""Tests for scripts/validate_output_estimates.py against a fake SWE-chat snapshot."""

import importlib.util
import json
import sys
from pathlib import Path

import ctok
import pandas as pd
import pytest

from tests.ingest.helpers import assistant, text, tool_results, tool_use, usage, user_text, write

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validate_output_estimates.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("validate_output_estimates", SCRIPT)
vo = importlib.util.module_from_spec(spec)
sys.modules["validate_output_estimates"] = vo
spec.loader.exec_module(vo)

RESULT = "def handler(request):\n    return render(request, 'index.html')\n" * 6


def main_transcript(steps, overhead=30, output=100):
    """A main agent making ``steps`` tool calls; each next prompt grows by output + result + overhead."""
    result_tokens = ctok.token_count(RESULT, "3.0")
    lines = [user_text(0, "x" * 100)]
    prompt = 12100
    for k in range(steps):
        lines.append(assistant(2 * k + 1, f"m{k}", [tool_use(f"t{k}", command="ls")], usage(0, prompt, 0, output)))
        lines.append(tool_results(2 * k + 2, (f"t{k}", RESULT)))
        prompt += output + result_tokens + overhead

    lines.append(assistant(2 * steps + 1, "end", [text("done")], usage(0, prompt, 0, 10)))
    return lines


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "swe-chat"
    write(root / "transcripts" / "s-exact.jsonl", main_transcript(12))
    write(root / "transcripts" / "s-short.jsonl", main_transcript(1))
    ids = ["s-exact", "s-short", "s-missing"]
    pd.DataFrame([{"session_id": s, "agent": "Claude Code", "repo_id": "r1", "canonical_checkpoint_pk": "cp1",
                   "model": "claude-opus-4-6"} for s in ids]).to_parquet(root / "sessions.parquet")
    pd.DataFrame([{"session_id": s, "transcript_path": f"transcripts/{s}.jsonl"} for s in ids]
                 ).to_parquet(root / "session_logs.parquet")
    pd.DataFrame([{"repo_id": "r1", "url": "https://github.com/o/r1"}]).to_parquet(root / "repositories.parquet")
    pd.DataFrame([{"checkpoint_pk": "cp1", "commit_sha": "abc"}]).to_parquet(root / "commits.parquet")

    ir_dir = tmp_path / "ir"
    ir_dir.mkdir()
    for s in ids:
        (ir_dir / f"{s}.json").write_text("{}")

    return root, ir_dir


def test_exact_overhead_scores_zero_error(snapshot, tmp_path):
    root, ir_dir = snapshot
    out = tmp_path / "validation"
    assert vo.main([str(root), "--ir-dir", str(ir_dir), "--out", str(out), "--workers", "1"]) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps_scored"] == 12
    assert summary["sessions_scored"] == 1
    assert summary["median_abs_pct_error"] == 0.0
    assert summary["share_within"]["10%"] == 1.0
    assert set(summary["skipped"]) == {"s-short", "s-missing"}

    rows = pd.read_csv(out / "steps.csv")
    assert len(rows) == 12
    assert (rows["estimate"] == rows["true_output"]).all()
    assert (rows["overhead"] == 30).all()
    assert (out / "output_estimate_error_cdf.png").stat().st_size > 0


def test_sessions_file_and_in_sample(snapshot, tmp_path):
    root, _ = snapshot
    ids = tmp_path / "ids.txt"
    ids.write_text("s-exact\n")
    out = tmp_path / "validation"
    assert vo.main([str(root), "--sessions", str(ids), "--out", str(out), "--workers", "1", "--in-sample"]) == 0
    assert json.loads((out / "summary.json").read_text())["steps_scored"] == 12
