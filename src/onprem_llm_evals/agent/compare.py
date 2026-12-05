"""Compare two sets of `agent run` records task by task, offline.

The runs form two sets: split by their tool-call format
(`workload.tools.format.name`), or given explicitly (for example the same
format under two policies). Runs are paired by task (the task text and the
step limit). For each run it prints what the records hold about what
happened: the policy and approver if there was one, the stop reason, the
steps and every tool call with the gate's decision and its outcome, the error
kinds, the tokens, the time, and each ticket the run opened as the
`create_ticket` call wrote it and the tool result confirmed it. It judges
nothing, and it never reads the final answer as evidence that a task was done.

Records written before policies existed have no gate decisions; their calls
show their outcome alone, and their error kinds (such as `denied`) are counted
under their own names.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from onprem_llm_evals import jsonl
from onprem_llm_evals.agent.gate import GATE_OUTCOMES, recorded_feedback
from onprem_llm_evals.agent.loop import (
    ERROR_KINDS, holds_tool_call_text, recorded_on_tool_call_text, recorded_tool_call_text_replies,
)
from onprem_llm_evals.run_record import RUN_FILE, read_run

TASK_SHOWN = 100
TRACE_FILE = "trace.jsonl"
SECONDS = "_seconds"  # added to each loaded record; not part of the run record


def load(runs_dir: Path, run_ids: list[str], since: str | None) -> list[dict[str, Any]]:
    """The agent runs named, plus every agent run whose id sorts at or after `since`."""
    ids = list(run_ids)
    if since is not None:
        ids += sorted(p.parent.name for p in runs_dir.glob(f"*/{RUN_FILE}") if p.parent.name >= since)
    records = []
    for run_id in dict.fromkeys(ids):
        record = read_run(runs_dir / run_id)
        if record.get("command") == "agent run":
            record[SECONDS] = _seconds(runs_dir / run_id / TRACE_FILE)
            records.append(record)
    return records


def _seconds(trace: Path) -> float | None:
    """The length of the run's root span, when the trace is there."""
    if not trace.exists():
        return None
    for span in jsonl.read(trace):
        if span["parent_id"] is None:
            return (span["end_ns"] - span["start_ns"]) / 1e9
    return None


def format_name(record: dict[str, Any]) -> str:
    return record["workload"]["tools"]["format"]["name"]


def task_key(record: dict[str, Any]) -> tuple[str, int]:
    return record["workload"]["task"], record["workload"]["max_steps"]


def tickets(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Each ticket the run opened: the fields the call sent and the id the store gave back."""
    found = []
    for step in record["results"]["steps"]:
        for entry in step["tool_calls"]:
            if entry["name"] != "create_ticket" or entry["outcome"] != "ok":
                continue
            stored = json.loads(entry["result"])
            found.append({"id": stored.get("id"), **json.loads(entry["arguments"])})
    return found


def gate_name(record: dict[str, Any]) -> str | None:
    """The policy file and approver a run used, or None when every call was allowed."""
    gate = record["workload"].get("gate", {})
    if gate.get("name") != "policy":
        return None
    return f"{Path(gate['policy']['path']).stem}/{gate['approver']}"


def feedback_name(record: dict[str, Any]) -> str | None:
    """The version of the text a blocked call returned, or None when every call was allowed."""
    return recorded_feedback(record["workload"].get("gate", {}))


def call_text(entry: dict[str, Any]) -> str:
    """A tool call as `name[gate decision]:outcome`; the decision is left out when nothing was checked."""
    gate = entry.get("gate")
    decided = f"[{gate['outcome']}]" if gate and gate["outcome"] != "allow_all" else ""
    return f"{entry['name'] or '?'}{decided}:{entry['outcome']}"


def _no_call(step: dict[str, Any]) -> str:
    if step["request"].get("error") is not None:
        return "model error"
    return "tool-call text" if holds_tool_call_text(step.get("content")) else "answer"


def _text_note(record: dict[str, Any]) -> str:
    """The run's replies that held tool-call text and what the loop did with them; empty when there were none."""
    replies = recorded_tool_call_text_replies(record["results"])
    mode = recorded_on_tool_call_text(record["workload"])
    return f"  tool-call text {replies} ({mode})" if replies else ""


def describe_run(label: str, record: dict[str, Any], width: int = 8) -> list[str]:
    results = record["results"]
    errors = {kind: n for kind, n in results["errors"].items() if n}
    steps = []
    for step in results["steps"]:
        calls = [call_text(entry) for entry in step["tool_calls"]]
        steps.append(" + ".join(calls) if calls else _no_call(step))
    seconds = record.get(SECONDS)
    waited = results.get("time_ms", {}).get("approval", 0.0) / 1000
    policy = gate_name(record)
    lines = [
        f"  {label:<{width}} {record['run_id']}  {results['stop_reason']:<10} steps {results['steps_taken']}  "
        f"tool calls {results['tool_calls']}  errors {errors or '-'}  "
        f"tokens {results['tokens']['prompt']}/{results['tokens']['completion']}"
        + (f"  {seconds:.1f} s" if seconds is not None else "")
        + (f" (approval {waited:.1f} s)" if waited else "")
        + (f"  policy {policy} feedback {feedback_name(record)}" if policy else "")
        + _text_note(record),
        f"  {'':<{width}} {' | '.join(steps)}",
    ]
    for ticket in tickets(record):
        lines.append(f"  {'':<{width}} ticket {ticket['id']} {ticket.get('severity')} {ticket.get('title')!r}: {ticket.get('body')!r}")
    return lines


def by_format(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The runs split by tool-call format, `native` first."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[format_name(record)].append(record)
    return {name: groups[name] for name in sorted(groups, key=lambda name: (name != "native", name))}


def compare(groups: dict[str, list[dict[str, Any]]]) -> tuple[int, list[str]]:
    """Two labelled sets of runs, side by side per task, then their totals."""
    if len(groups) != 2:
        return 2, [f"error: need exactly two sets of runs, found {sorted(groups) or 'none'}"]
    order = list(groups)
    width = max(8, *(len(label) for label in order))

    tasks: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for label, records in groups.items():
        for record in sorted(records, key=lambda r: r["run_id"]):
            tasks[task_key(record)][label].append(record)

    lines: list[str] = []
    for (task, max_steps), runs in tasks.items():
        shown = task if len(task) <= TASK_SHOWN else task[: TASK_SHOWN - 3] + "..."
        lines.append(f"== {shown}  (step limit {max_steps})")
        for name in order:
            if not runs[name]:
                lines.append(f"  {name:<{width}} no run")
            for record in runs[name]:
                lines.extend(describe_run(name, record, width))
        lines.append("")

    lines.append("== totals")
    lines.append(f"  {'':<18}" + "".join(f"{name:>{width + 4}}" for name in order))
    kinds = _error_kinds(groups)
    totals = {name: _totals(groups[name], kinds) for name in order}
    for row in totals[order[0]]:
        lines.append(f"  {row:<18}" + "".join(f"{totals[name][row]:>{width + 4}}" for name in order))
    return 0, lines


def _default_labels(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[str]:
    """Each set's format when they differ, else each set's policy and approver when they differ, else
    each set's feedback version when it differs, else each set's on-tool-call-text mode when it differs,
    otherwise "first" and "second"."""
    for name in (format_name, lambda r: gate_name(r) or "allow_all", lambda r: feedback_name(r) or "allow_all",
                 lambda r: recorded_on_tool_call_text(r["workload"])):
        values = [sorted({name(r) for r in records}) for records in (first, second)]
        if all(len(v) == 1 for v in values) and values[0] != values[1]:
            return [values[0][0], values[1][0]]
    return ["first", "second"]


def _totals(records: list[dict[str, Any]], kinds: list[str]) -> dict[str, int]:
    stops = Counter(r["results"]["stop_reason"] for r in records)
    errors: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    for record in records:
        errors.update(record["results"]["errors"])
        outcomes.update(record["results"].get("gate_outcomes", {}))
    row = {
        "runs": len(records),
        "answer": stops["answer"], "step_limit": stops["step_limit"], "model_error": stops["model_error"],
        "steps": sum(r["results"]["steps_taken"] for r in records),
        "tool calls": sum(r["results"]["tool_calls"] for r in records),
        "tool-call text": sum(recorded_tool_call_text_replies(r["results"]) for r in records),
        "tickets": sum(len(tickets(r)) for r in records),
        "prompt tokens": sum(r["results"]["tokens"]["prompt"] for r in records),
        "completion tokens": sum(r["results"]["tokens"]["completion"] for r in records),
        "seconds": round(sum(r.get(SECONDS) or 0.0 for r in records)),
        "approval seconds": round(sum(r["results"].get("time_ms", {}).get("approval", 0.0) for r in records) / 1000),
    }
    row.update({kind: errors[kind] for kind in kinds})
    row.update({f"gate {outcome}": outcomes[outcome] for outcome in GATE_OUTCOMES if outcome != "allow_all"})
    return row


def _error_kinds(groups: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Today's error kinds, then any other kind an older record counted, such as `denied`."""
    seen = {kind for records in groups.values() for r in records for kind in r["results"]["errors"]}
    return [*ERROR_KINDS, *sorted(seen - set(ERROR_KINDS))]


def main(runs_dir: Path, run_ids: list[str], since: str | None,
         against: list[str] | None = None, labels: list[str] | None = None) -> int:
    """Without `against`, the runs named split by format; with it, the runs named against those."""
    first = load(runs_dir, run_ids, since)
    if against is None:
        groups = by_format(first)
        if len(groups) != 2:
            print(f"error: need runs of exactly two tool-call formats, found {sorted(groups) or 'none'}; "
                  "give --against to compare two sets of one format", file=sys.stderr)
            return 2
    else:
        second = load(runs_dir, against, None)
        names = labels or _default_labels(first, second)
        groups = {names[0]: first, names[1]: second}
    if labels and against is None:
        groups = dict(zip(labels, groups.values(), strict=True))
    code, lines = compare(groups)
    print("\n".join(lines), file=sys.stderr if code else sys.stdout)
    return code
