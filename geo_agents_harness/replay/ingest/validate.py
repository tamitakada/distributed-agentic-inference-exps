"""Validation of a session's transcripts, before anything is parsed.

``check_session`` finds every problem that makes a session invalid for replay;
``validate_session`` raises IngestError on the first one. claude_code.py runs
validation first and then parses assuming valid input; scripts/filter_swechat.py
uses the same checks for its funnel.

Checks run in three stages. A later stage only runs when the earlier ones
found nothing, since it relies on what they guarantee.

1. Each transcript on its own:
   parses              every line is a JSON object
   unique_lines        no line repeats an earlier line's uuid (some transcripts
                       re-append earlier history)
   known_types         every line, content block and attachment type is in the
                       lists below, and messages are objects: a new or unhandled
                       format is reported instead of skipped
   timestamps_complete every user/assistant line has a timestamp, and every
                       timestamp parses
   calls_identified    every assistant line has a message.id, and no call's id
                       reappears after another call started (inline records are
                       checked per subagent)
2. The agent tree (main agent, then each subagent that ran):
   has_calls           every agent made at least one API call
   usage_complete      every call's usage has input/cache_read/cache_creation/
                       output tokens (an inline subagent's last call takes the
                       parent tool result's usage)
   outputs_final       every main-agent call has a stop_reason; without one its
                       output count isn't final
   subagents_linked    every spawn that ran has a dedicated transcript or inline
                       records in its parent
3. Timing and estimates:
   timestamps_ordered  no human, join or other gap is negative. A tool or spawn
                       gap may be: Claude Code runs a tool as soon as its tool_use
                       block has streamed, so it can finish before its call does.
   tokenizable         when a subagent call's output must be estimated, its model
                       and the main agent's models map to a ctok tokenizer
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..ir import GapKind
from .output_estimate import needs_estimate, tokenizer_version
from .transcript import (
    IngestError, USAGE_FIELDS, call_times, call_usage, has_stop_reason, inline_records,
    is_background, keep_lines, load, message, new_content, notified_agents, raw_gaps, spawn_outcomes, spawns,
    split_calls, subagent_lines, ts,
)

STAGES = (
    ("parses", "unique_lines", "known_types", "timestamps_complete", "calls_identified"),
    ("has_calls", "usage_complete", "outputs_final", "subagents_linked"),
    ("timestamps_ordered", "tokenizable"),
)
CHECKS = tuple(check for stage in STAGES for check in stage)

# Every type ingest knows how to treat. Lists come from what the SWE-chat
# transcripts contain.
LINE_TYPES = {
    "user", "assistant", "attachment", "system", "progress",
    # Claude Code bookkeeping, never sent to the model:
    "queue-operation", "file-history-snapshot", "file-history-delta", "pr-link", "bridge-session",
    "last-prompt", "atis-latch", "ai-title", "mode",
}
SYSTEM_SUBTYPES = {
    "compact_boundary", "microcompact_boundary", "stop_hook_summary", "turn_duration", "api_error", "local_command",
}
PROGRESS_TYPES = {"agent_progress", "bash_progress", "hook_progress", "mcp_progress", "waiting_for_task"}
ATTACHMENT_TYPES = {
    "hook_success", "hook_system_message", "hook_additional_context", "deferred_tools_delta",
    "agent_listing_delta", "mcp_instructions_delta", "skill_listing", "auto_mode", "total_tokens_reminder",
    "output_style", "diagnostics", "edited_text_file", "queued_command", "file", "compact_file_reference",
    "date_change",
}
USER_BLOCKS = {"text", "tool_result", "image"}
# tool_reference (from ToolSearch) stands for a tool definition the transcript
# doesn't include: content holding one can't be counted with ctok.
TOOL_RESULT_BLOCKS = {"text", "image", "tool_reference"}
ASSISTANT_BLOCKS = {"text", "thinking", "tool_use"}


@dataclass(frozen=True)
class Problem:
    check: str              # one of CHECKS
    message: str


@dataclass
class ValidSession:
    """A session's transcripts after validation: ready to parse."""

    main_lines: list[dict]
    subagents: dict[str, tuple[list[dict], str]]    # spawn tool_use_id -> (lines, agent id)
    skipped: Counter                                 # lines left out (sidechain, synthetic)
    needs_estimates: bool                            # some subagent call's output must be estimated


def validate_session(main: str | Path,
                     subagents: dict[str, tuple[str | Path, str | None]] | None = None) -> ValidSession:
    """The session's transcripts, read and validated. Raises IngestError on the first problem."""
    problems, valid = check_session(main, subagents)
    if problems:
        raise IngestError(f"{problems[0].check}: {problems[0].message}")

    return valid


def check_session(main: str | Path, subagents: dict[str, tuple[str | Path, str | None]] | None = None
                  ) -> tuple[list[Problem], ValidSession | None]:
    """Every problem with the session (stopping after the first stage that has
    any), and the validated session when there are none.

    subagents: spawn tool_use_id -> (dedicated transcript path, agent id or
    None), for subagents with dedicated transcripts. A subagent without an
    agent id is named ``sub-{tool_use_id}``.
    """
    files = {"main": (Path(main), False)}
    for tid, (path, _) in (subagents or {}).items():
        files[tid] = (Path(path), True)

    problems: list[Problem] = []
    skipped = Counter()
    kept: dict[str, list[dict]] = {}
    for key, (path, is_subagent) in files.items():
        loaded = load(path)
        file_problems = _file_problems(loaded, path.name, is_subagent)
        problems += file_problems
        if not file_problems:
            kept[key] = keep_lines(loaded, skipped, is_subagent=is_subagent)
            problems += _line_problems(kept[key], path.name, is_subagent)

    if problems:
        return problems, None

    sub_lines = {
        tid: (kept[tid], agent_id or f"sub-{tid}")
        for tid, (_, agent_id) in (subagents or {}).items()
    }
    _structure(kept["main"], "main", sub_lines, problems)
    if problems:
        return problems, None

    estimated_models: list[str | None] = []
    _timing(kept["main"], "main", sub_lines, problems, estimated_models)
    if estimated_models:
        main_models = [message(out[0]).get("model") for _, out in split_calls(kept["main"], Counter())]
        for model in estimated_models + main_models:
            if tokenizer_version(model) is None:
                problems.append(Problem("tokenizable", f"model {model!r} doesn't identify a Claude version, "
                                                       "so a subagent output estimate can't be counted"))
                break

    if problems:
        return problems, None

    return [], ValidSession(kept["main"], sub_lines, skipped, bool(estimated_models))


# --------------------------------------------------------------------------- stage 1: each transcript

def _file_problems(loaded: list[tuple[int, object]], name: str, is_subagent: bool) -> list[Problem]:
    """parses, unique_lines and known_types for one transcript."""
    problems = []
    seen_uuids = set()
    for number, obj in loaded:
        where = f"{name}: line {number}"
        if not isinstance(obj, dict):
            problems.append(Problem("parses", f"{where} is not a JSON object"))
            continue

        if obj.get("uuid") is not None and obj["uuid"] in seen_uuids:
            problems.append(Problem("unique_lines", f"{where} repeats uuid {obj['uuid']}"))

        seen_uuids.add(obj.get("uuid"))
        problems += [Problem("known_types", text) for text in _type_problems(obj, where)]

    return problems


def _type_problems(line: dict, where: str) -> list[str]:
    """Types in this line (or its blocks) that ingest doesn't handle."""
    kind = line.get("type")
    if kind not in LINE_TYPES:
        return [f"{where}: unknown line type {kind!r}"]

    if kind == "system":
        subtype = line.get("subtype")
        return [] if subtype in SYSTEM_SUBTYPES else [f"{where}: unknown system subtype {subtype!r}"]

    if kind == "progress":
        data = line.get("data") if isinstance(line.get("data"), dict) else {}
        if data.get("type") not in PROGRESS_TYPES:
            return [f"{where}: unknown progress type {data.get('type')!r}"]

        if data.get("type") != "agent_progress":
            return []

        inner = data.get("message")
        if not isinstance(inner, dict):
            return [f"{where}: inline record isn't an object"]

        return _type_problems(inner, f"{where} (inline record)")

    if kind == "attachment":
        attachment = line.get("attachment") if isinstance(line.get("attachment"), dict) else {}
        attachment_type = attachment.get("type")
        return [] if attachment_type in ATTACHMENT_TYPES else [f"{where}: unknown attachment type {attachment_type!r}"]

    if kind not in ("user", "assistant"):
        return []

    if not isinstance(line.get("message", {}), dict):
        return [f"{where}: message isn't an object"]

    content = message(line).get("content")
    if content is None or isinstance(content, str):
        return []

    if not isinstance(content, list):
        return [f"{where}: message content isn't a string or a list"]

    problems = []
    for block in content:
        block_type = block.get("type") if isinstance(block, dict) else None
        if kind == "assistant":
            if block_type not in ASSISTANT_BLOCKS:
                problems.append(f"{where}: unknown assistant content block {block_type!r}")
            continue

        if block_type not in USER_BLOCKS:
            problems.append(f"{where}: unknown user content block {block_type!r}")
            continue

        inner = block.get("content") if block_type == "tool_result" else None
        for item in inner if isinstance(inner, list) else []:
            item_type = item.get("type") if isinstance(item, dict) else None
            if item_type not in TOOL_RESULT_BLOCKS:
                problems.append(f"{where}: unknown tool_result content block {item_type!r}")

    return problems


def _line_problems(lines: list[dict], name: str, is_subagent: bool) -> list[Problem]:
    """timestamps_complete and calls_identified for one transcript's kept lines,
    and for each subagent's inline records in it."""
    problems = _timestamp_problems(lines, name) + _call_id_problems(lines, name)
    record_ids = {line.get("parentToolUseID") for line in lines
                  if line.get("type") == "progress" and line["data"].get("type") == "agent_progress"}
    for tid in sorted(record_ids, key=str):
        records = inline_records(lines, tid)
        where = f"{name} (inline records of {tid})"
        problems += _timestamp_problems(records, where) + _call_id_problems(records, where)

    return problems


def _timestamp_problems(lines: list[dict], where: str) -> list[Problem]:
    problems = []
    for line in lines:
        which = f"{where}: {line.get('type')} line" + (f" {line['uuid']}" if line.get("uuid") else "")
        try:
            missing = ts(line) is None and line.get("type") in ("user", "assistant")
        except ValueError:
            problems.append(Problem("timestamps_complete", f"{which}: timestamp {line['timestamp']!r} doesn't parse"))
            continue

        if missing:
            problems.append(Problem("timestamps_complete", f"{which} has no timestamp"))

    return problems


def _call_id_problems(lines: list[dict], where: str) -> list[Problem]:
    problems = []
    started = set()
    last = None
    for line in lines:
        if line.get("type") != "assistant":
            continue

        call_id = message(line).get("id")
        if not call_id:
            problems.append(Problem("calls_identified", f"{where}: assistant line {line.get('uuid')} has no message.id"))
            continue

        if call_id != last and call_id in started:
            problems.append(Problem("calls_identified", f"{where}: call {call_id} reappears after another call started"))

        started.add(call_id)
        last = call_id

    return problems


# --------------------------------------------------------------------------- stage 2: the agent tree

def _structure(lines: list[dict], agent_id: str, subagents: dict[str, tuple[list[dict], str]],
               problems: list[Problem]) -> None:
    """has_calls, usage_complete, outputs_final and subagents_linked for an agent and its subagents."""
    calls = split_calls(lines, Counter())
    if not calls:
        problems.append(Problem("has_calls", f"agent {agent_id!r}: no API calls"))
        return

    for k, (_, out) in enumerate(calls):
        usage = call_usage(out)
        if not isinstance(usage, dict) or not all(isinstance(usage.get(f), int) for f in USAGE_FIELDS):
            problems.append(Problem("usage_complete", f"call {agent_id}/{k}: usage is missing or incomplete"))

        if agent_id == "main" and not has_stop_reason(out):
            problems.append(Problem("outputs_final", f"call main/{k}: no stop_reason, so its output count isn't final"))

    outcomes = spawn_outcomes(lines)
    for _, spawn in spawns(calls):
        outcome = outcomes.get(spawn["id"], {})
        if outcome.get("errored"):
            continue

        found = subagent_lines(lines, spawn, outcome, subagents)
        if found is None:
            problems.append(Problem("subagents_linked", f"spawn {spawn['id']!r} has no subagent transcript "
                                                        "or inline record"))
            continue

        sub_lines, sub_id, _ = found
        _structure(sub_lines, sub_id, subagents, problems)


# --------------------------------------------------------------------------- stage 3: timing and estimates

def _timing(lines: list[dict], agent_id: str, subagents: dict[str, tuple[list[dict], str]],
            problems: list[Problem], estimated_models: list[str | None], *,
            spawn_call_id: str | None = None, spawn_end: float | None = None,
            final_usage: object = None) -> tuple[str, float | None]:
    """timestamps_ordered for an agent and its subagents; collects the models of
    subagent calls whose output must be estimated. Returns the agent's last call
    (id, end) for its parent's JOIN gap."""
    calls = split_calls(lines, Counter())
    ids = [f"{agent_id}/{k}" for k in range(len(calls))]
    starts, ends = call_times(calls)
    if agent_id != "main":
        for k in range(len(calls)):
            if needs_estimate(k, calls, final_usage):
                estimated_models.append(message(calls[k][1][0]).get("model"))

    outcomes = spawn_outcomes(lines)
    joins: dict[str, tuple[str, float | None]] = {}
    background_done: dict[str, tuple[str, float | None]] = {}
    for k, spawn in spawns(calls):
        outcome = outcomes.get(spawn["id"], {})
        if outcome.get("errored"):
            continue

        sub_lines, sub_id, _ = subagent_lines(lines, spawn, outcome, subagents)
        last = _timing(sub_lines, sub_id, subagents, problems, estimated_models, spawn_call_id=ids[k],
                       spawn_end=ends[k], final_usage=outcome.get("usage"))
        if is_background(spawn, outcome):
            background_done[outcome.get("agent_id") or sub_id] = last
        else:
            joins[spawn["id"]] = last

    for k, (inp, _) in enumerate(calls):
        notified = [background_done[a] for a in notified_agents(inp) if a in background_done]
        gaps = raw_gaps(k, ids, new_content(inp), starts, ends, joins, notified, spawn_call_id, spawn_end)
        for on, kind, start, prev_end in gaps:
            if kind in (GapKind.TOOL, GapKind.SPAWN) or start is None or prev_end is None:
                continue

            if start < prev_end:
                problems.append(Problem("timestamps_ordered", f"{kind.name.lower()} gap of {ids[k]} on {on} is "
                                                              f"negative ({start - prev_end:.3f}s)"))

    return ids[-1], ends[-1]
