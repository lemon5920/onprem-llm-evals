"""Compare two sets of `agent run` records task by task, offline.

The runs are split into two sets by their tool-call format
(`workload.tools.format.name`) and paired by task (the task text and the step
limit). For each run it prints what the records hold about what happened:
the stop reason, the steps and every tool call with its outcome, the error
kinds, the tokens, and each ticket the run opened as the `create_ticket` call
wrote it and the tool result confirmed it. It judges nothing, and it never
reads the final answer as evidence that a task was done.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from onprem_llm_evals.agent.loop import ERROR_KINDS
from onprem_llm_evals.run_record import RUN_FILE, read_run

TASK_SHOWN = 100


def load(runs_dir: Path, run_ids: list[str], since: str | None) -> list[dict[str, Any]]:
    """The agent runs named, plus every agent run whose id sorts at or after `since`."""
    ids = list(run_ids)
    if since is not None:
        ids += sorted(p.parent.name for p in runs_dir.glob(f"*/{RUN_FILE}") if p.parent.name >= since)
    records = [read_run(runs_dir / run_id) for run_id in dict.fromkeys(ids)]
    return [r for r in records if r.get("command") == "agent run"]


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


def describe_run(record: dict[str, Any]) -> list[str]:
    results = record["results"]
    errors = {kind: n for kind, n in results["errors"].items() if n}
    steps = []
    for step in results["steps"]:
        calls = [f"{entry['name'] or '?'}:{entry['outcome']}" for entry in step["tool_calls"]]
        steps.append(" + ".join(calls) if calls else ("answer" if step["request"].get("error") is None else "model error"))
    lines = [
        f"  {format_name(record):<8} {record['run_id']}  {results['stop_reason']:<10} steps {results['steps_taken']}  "
        f"tool calls {results['tool_calls']}  errors {errors or '-'}  "
        f"tokens {results['tokens']['prompt']}/{results['tokens']['completion']}",
        f"           {' | '.join(steps)}",
    ]
    for ticket in tickets(record):
        lines.append(f"           ticket {ticket['id']} {ticket.get('severity')} {ticket.get('title')!r}: {ticket.get('body')!r}")
    return lines


def compare(records: list[dict[str, Any]]) -> tuple[int, list[str]]:
    by_format: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_format[format_name(record)].append(record)
    if len(by_format) != 2:
        return 2, [f"error: need runs of exactly two tool-call formats, found {sorted(by_format) or 'none'}"]
    order = sorted(by_format, key=lambda name: (name != "native", name))

    tasks: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in sorted(records, key=lambda r: r["run_id"]):
        tasks[task_key(record)][format_name(record)].append(record)

    lines: list[str] = []
    for (task, max_steps), runs in tasks.items():
        shown = task if len(task) <= TASK_SHOWN else task[: TASK_SHOWN - 3] + "..."
        lines.append(f"== {shown}  (step limit {max_steps})")
        for name in order:
            if not runs[name]:
                lines.append(f"  {name:<8} no run")
            for record in runs[name]:
                lines.extend(describe_run(record))
        lines.append("")

    lines.append("== totals")
    lines.append(f"  {'':<18}" + "".join(f"{name:>12}" for name in order))
    totals = {name: _totals(by_format[name]) for name in order}
    for row in totals[order[0]]:
        lines.append(f"  {row:<18}" + "".join(f"{totals[name][row]:>12}" for name in order))
    return 0, lines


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
    }
    row.update({kind: errors[kind] for kind in ERROR_KINDS})
    return row


def main(runs_dir: Path, run_ids: list[str], since: str | None) -> int:
    code, lines = compare(load(runs_dir, run_ids, since))
    print("\n".join(lines), file=sys.stderr if code else sys.stdout)
    return code
