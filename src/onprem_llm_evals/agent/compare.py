"""Compare two sets of `agent run` records task by task, offline.

The runs form two sets: split by their tool-call format
(`workload.tools.format.name`), or given explicitly (for example the same
format on two servers). Runs are paired by task (the task text and the step
limit). For each run it prints what the records hold about what happened:
the stop reason, the steps and every tool call with its outcome, the error
kinds, the tokens, the time, and each ticket the run opened as the
`create_ticket` call wrote it and the tool result confirmed it. It judges
nothing, and it never reads the final answer as evidence that a task was done.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from onprem_llm_evals.agent.loop import ERROR_KINDS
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
    for line in trace.read_text().splitlines():
        span = json.loads(line)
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


def describe_run(label: str, record: dict[str, Any], width: int = 8) -> list[str]:
    results = record["results"]
    errors = {kind: n for kind, n in results["errors"].items() if n}
    steps = []
    for step in results["steps"]:
        calls = [f"{entry['name'] or '?'}:{entry['outcome']}" for entry in step["tool_calls"]]
        steps.append(" + ".join(calls) if calls else ("answer" if step["request"].get("error") is None else "model error"))
    seconds = record.get(SECONDS)
    lines = [
        f"  {label:<{width}} {record['run_id']}  {results['stop_reason']:<10} steps {results['steps_taken']}  "
        f"tool calls {results['tool_calls']}  errors {errors or '-'}  "
        f"tokens {results['tokens']['prompt']}/{results['tokens']['completion']}"
        + (f"  {seconds:.1f} s" if seconds is not None else ""),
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
    totals = {name: _totals(groups[name]) for name in order}
    for row in totals[order[0]]:
        lines.append(f"  {row:<18}" + "".join(f"{totals[name][row]:>{width + 4}}" for name in order))
    return 0, lines


def _default_labels(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[str]:
    """Each set's format when they differ, otherwise "first" and "second"."""
    formats = [sorted({format_name(r) for r in records}) for records in (first, second)]
    if all(len(f) == 1 for f in formats) and formats[0] != formats[1]:
        return [formats[0][0], formats[1][0]]
    return ["first", "second"]


def _totals(records: list[dict[str, Any]]) -> dict[str, int]:
    stops = Counter(r["results"]["stop_reason"] for r in records)
    errors = Counter()
    for record in records:
        errors.update(record["results"]["errors"])
    row = {
        "runs": len(records),
        "answer": stops["answer"], "step_limit": stops["step_limit"], "model_error": stops["model_error"],
        "steps": sum(r["results"]["steps_taken"] for r in records),
        "tool calls": sum(r["results"]["tool_calls"] for r in records),
        "tickets": sum(len(tickets(r)) for r in records),
        "prompt tokens": sum(r["results"]["tokens"]["prompt"] for r in records),
        "completion tokens": sum(r["results"]["tokens"]["completion"] for r in records),
        "seconds": round(sum(r.get(SECONDS) or 0.0 for r in records)),
    }
    row.update({kind: errors[kind] for kind in ERROR_KINDS})
    return row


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
