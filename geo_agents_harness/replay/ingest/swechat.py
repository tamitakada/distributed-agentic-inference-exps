"""Load SWE-chat sessions from a local snapshot of the dataset into IR sessions.

    python -m replay.ingest.swechat data/swe-chat --sessions usable_sessions.txt --out ir/

writes ``ir/{session_id}.json`` for each session that ingests cleanly, and
``ir/ingest_report.csv`` with one row per session (counters, or the error).

Needs pandas + pyarrow (``pip install -e ".[dev]"``).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from ..ir import Session, errors, save, validate
from .claude_code import IngestError, IngestReport, build_session


def _load_table(root: Path, name: str, columns: list[str]):
    import pandas as pd

    files = sorted(
        set(root.rglob(f"{name}.parquet"))
        | set(root.rglob(f"{name}/*.parquet"))
        | set(root.rglob(f"{name}-*.parquet"))
    )
    if not files:
        raise FileNotFoundError(f"no parquet files for table {name!r} under {root}")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df[[c for c in columns if c in df.columns]]


def _present(value: object) -> bool:
    return isinstance(value, str) and bool(value)


class SweChatIndex:
    """Loads the dataset's tables once, then ingests sessions one at a time."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        sessions = _load_table(self.root, "sessions",
                               ["session_id", "agent", "repo_id", "canonical_checkpoint_pk", "model"])
        logs = _load_table(self.root, "session_logs", ["session_id", "transcript_path"])
        repos = _load_table(self.root, "repositories", ["repo_id", "url"])
        commits = _load_table(self.root, "commits", ["checkpoint_pk", "commit_sha"])

        self.meta = {r.session_id: r._asdict() for r in sessions.itertuples(index=False)}
        self.transcript = {r.session_id: r.transcript_path for r in logs.itertuples(index=False)}
        self.repo_url = {r.repo_id: r.url for r in repos.itertuples(index=False)}

        self.commits: dict[str, list[str]] = {}
        for r in commits.itertuples(index=False):
            if _present(r.commit_sha):
                self.commits.setdefault(r.checkpoint_pk, []).append(r.commit_sha)

        # session_id -> {spawn tool_use_id: (subagent transcript path, agent id or None)}
        self.subagents: dict[str, dict[str, tuple[Path, str | None]]] = {}
        # session_id -> every subagent_tasks row's tool_use_id, and those still running when recorded
        self.task_ids: dict[str, set[str]] = {}
        self.in_flight: dict[str, set[str]] = {}
        try:
            tasks = _load_table(self.root, "subagent_tasks",
                                ["session_id", "tool_use_id", "transcript_path", "agent_id", "in_flight"])
        except FileNotFoundError:
            return

        for r in tasks.itertuples(index=False):
            self.task_ids.setdefault(r.session_id, set()).add(r.tool_use_id)
            if getattr(r, "in_flight", None) == True:    # a parquet bool may be numpy.bool_; NaN/None are False
                self.in_flight.setdefault(r.session_id, set()).add(r.tool_use_id)

            path = self._resolve(getattr(r, "transcript_path", None))
            if path is None:
                continue

            agent_id = getattr(r, "agent_id", None)
            self.subagents.setdefault(r.session_id, {})[r.tool_use_id] = (
                path,
                agent_id if _present(agent_id) else None,
            )

    def _resolve(self, rel: object) -> Path | None:
        if not _present(rel):
            return None

        path = self.root / str(rel).lstrip("/")
        return path if path.is_file() else None

    def session_ids(self) -> list[str]:
        return list(self.meta)

    def main_transcript(self, session_id: str) -> Path:
        """Path of a session's raw main transcript."""
        if session_id not in self.meta:
            raise IngestError(f"unknown session {session_id!r}")

        path = self._resolve(self.transcript.get(session_id))
        if path is None:
            path = self._resolve(f"transcripts/{session_id}.jsonl")

        if path is None:
            raise IngestError("raw transcript not found")

        return path

    def ingest(self, session_id: str) -> tuple[Session, IngestReport]:
        main_path = self.main_transcript(session_id)

        meta = self.meta[session_id]
        metadata = {
            "agent": meta.get("agent"),
            "model": meta.get("model"),
            "repo_url": self.repo_url.get(meta.get("repo_id")),
            "commits": self.commits.get(meta.get("canonical_checkpoint_pk"), []),
        }
        return build_session(session_id, main_path, self.subagents.get(session_id, {}),
                             source="swe-chat", metadata=metadata)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest SWE-chat sessions into IR JSON files.")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--sessions", type=Path, help="file with one session id per line (default: all)")
    ap.add_argument("--out", type=Path, default=Path("ir"))
    args = ap.parse_args(argv)

    index = SweChatIndex(args.data_dir)
    ids = args.sessions.read_text().split() if args.sessions else index.session_ids()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    ok = 0
    for sid in ids:
        row: dict = {"session_id": sid}
        try:
            session, report = index.ingest(sid)
            errs = errors(validate(session))
            if errs:
                raise IngestError(f"{len(errs)} validation errors, first: {errs[0].code} {errs[0].message}")

            save(session, args.out / f"{sid}.json")
            row.update(report.as_dict())
            row["skipped_lines"] = ";".join(f"{k}={v}" for k, v in report.skipped_lines.items())
            ok += 1
        except (IngestError, OSError, ValueError) as e:
            row["error"] = str(e)

        rows.append(row)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "session_id", k != "error", k))
    with open(args.out / "ingest_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"ingested {ok} of {len(ids)} sessions into {args.out}/ (see ingest_report.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
