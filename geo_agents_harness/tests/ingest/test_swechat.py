import csv

import pandas as pd
import pytest

from replay.ingest import IngestConfig, IngestError
from replay.ingest.swechat import SweChatIndex, main
from replay.ir import load

from .helpers import assistant, text, tool_results, tool_use, usage, user_text, write


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "swe-chat"
    write(root / "transcripts" / "s-ok.jsonl", [
        user_text(0, "x" * 100),
        assistant(3, "m1", [tool_use("sp1", "Agent", subagent_type="Explore")], usage(100, 0, 12000, 60)),
        tool_results(9.2, ("sp1", "a" * 500)),
        assistant(12, "m2", [text("done")], usage(0, 12100, 560, 30)),
    ])
    write(root / "transcripts_subagent" / "agent-abc__sp1.jsonl", [
        user_text(3.5, "t" * 90, isSidechain=True),
        assistant(4, "x1", [text("found")], usage(90, 0, 1500, 50), isSidechain=True),
    ])
    write(root / "transcripts" / "s-nousage.jsonl", [user_text(0, "x"), assistant(1, "m1", [text("ok")], {})])

    pd.DataFrame([
        {"session_id": "s-ok", "agent": "Claude Code", "repo_id": "r1", "canonical_checkpoint_pk": "cp1",
         "model": "claude-x"},
        {"session_id": "s-nousage", "agent": "Claude Code", "repo_id": "r1", "canonical_checkpoint_pk": "cp1",
         "model": "claude-x"},
        {"session_id": "s-nofile", "agent": "Claude Code", "repo_id": "r1", "canonical_checkpoint_pk": "cp1",
         "model": "claude-x"},
    ]).to_parquet(root / "sessions.parquet")
    pd.DataFrame([{"session_id": s, "transcript_path": f"transcripts/{s}.jsonl"}
                  for s in ("s-ok", "s-nousage", "s-nofile")]).to_parquet(root / "session_logs.parquet")
    pd.DataFrame([{"repo_id": "r1", "url": "https://github.com/o/r1"}]).to_parquet(root / "repositories.parquet")
    pd.DataFrame([{"checkpoint_pk": "cp1", "commit_sha": "abc123"}]).to_parquet(root / "commits.parquet")
    pd.DataFrame([{"session_id": "s-ok", "tool_use_id": "sp1", "agent_id": "agent-abc",
                   "transcript_path": "transcripts_subagent/agent-abc__sp1.jsonl"}]
                 ).to_parquet(root / "subagent_tasks.parquet")
    return root


def test_index_ingests_session_with_metadata(snapshot):
    s, rep = SweChatIndex(snapshot).ingest("s-ok", IngestConfig(chars_per_token=1.0, min_calibration_steps=0))
    assert s.source == "swe-chat"
    assert set(s.agents) == {"main", "agent-abc"}
    assert s.metadata["repo_url"] == "https://github.com/o/r1"
    assert s.metadata["commits"] == ["abc123"]
    assert s.metadata["claude_code_version"] == "2.1.180"
    assert s.metadata["ingest"]["calls"] == 3


def test_index_errors(snapshot):
    idx = SweChatIndex(snapshot)
    with pytest.raises(IngestError, match="not found"):
        idx.ingest("s-nofile")
    with pytest.raises(IngestError, match="usage"):
        idx.ingest("s-nousage")


def test_cli_writes_sessions_and_report(snapshot, tmp_path):
    out = tmp_path / "ir"
    ids = tmp_path / "ids.txt"
    ids.write_text("s-ok\ns-nousage\ns-nofile\n")
    assert main([str(snapshot), "--sessions", str(ids), "--out", str(out), "--min-calibration-steps", "0"]) == 0
    assert load(out / "s-ok.json").id == "s-ok"
    assert not (out / "s-nousage.json").exists()
    rows = {r["session_id"]: r for r in csv.DictReader(open(out / "ingest_report.csv"))}
    assert rows["s-ok"]["error"] == "" and rows["s-ok"]["calls"] == "3"
    assert "usage" in rows["s-nousage"]["error"] and "not found" in rows["s-nofile"]["error"]
