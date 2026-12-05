"""Group the runs of task-set records that did not pass by kind of failure; offline.

`classify` reads the runs of one or more task-set records (`agent taskset run`
or `recheck`) and puts each `fail` or `error` run in the first class in
`RULES` whose test holds. A test reads only fields the record already has for
the run: its outcome, error, stop reason, category, failed conditions, tickets
created, answer flag, and how many replies held tool-call text. A run no rule takes is `unclassified` and listed on
its own, never dropped.

Separately, and not part of the success rate: every run, passed or not, whose
answer the `answer_consistency` column flags `inconsistent` (the answer claims
a ticket the ticket store does not have), by task, beside how many runs of
the task had a call that the gate blocked.

The report names each run by its record, task, repeat, seed, and trace, and
quotes a key sentence: the failed conditions, the tickets created, and the
start of the final answer (read from the run's own record when it is there).
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onprem_llm_evals.agent import loop, taskcheck, taskrun
from onprem_llm_evals.run_record import read_run

UNCLASSIFIED = "unclassified"
# Gate outcomes of a call that was not run because nobody allowed it.
REFUSED = ("policy_deny", "rejected", "timeout", "input_closed", "no_terminal")
ANSWER_CHARS = 160


@dataclass(frozen=True)
class Run:
    """One run of a task-set record, as the classes read it."""
    source: str  # the task-set record's run_id
    entry: dict[str, Any]
    on_tool_call_text: str = loop.DEFAULT_ON_TOOL_CALL_TEXT  # the source record's mode

    @property
    def failed(self) -> set[str]:
        """The names of the conditions that did not hold."""
        return {check["name"] for check in self.entry["failed_checks"]}

    @property
    def tickets(self) -> int:
        return len(self.entry["tickets_created"])

    @property
    def flag(self) -> str:
        return self.entry["answer_consistency"]["flag"]

    @property
    def text_replies(self) -> int:
        return taskrun.text_replies(self.entry)

    @property
    def refused(self) -> bool:
        return any(self.entry["gate_outcomes"].get(outcome) for outcome in REFUSED)


@dataclass(frozen=True)
class Rule:
    name: str
    description: str
    test: Callable[[Run], bool]
    kind: Callable[[Run], str | None] = lambda run: None  # a subclass, when the class has more than one way


def _only(names: set[str], prefix: str) -> bool:
    return bool(names) and all(name.startswith(prefix) for name in names)


def _skipped_lookup(run: Run) -> bool:
    lookups = {name for name in run.failed if name.startswith(("host_checks ", "called "))}
    return bool(lookups) and run.tickets > 0


TOOL_CALL_TEXT = ("a reply held tool-call text the server did not parse: the run took it as the answer "
                  "(on tool-call text: answer), or retried and then hit the step limit or, when no other class "
                  "takes the run, answered without the call (retry)")

# First match wins; the order is part of the rules. `tool_call_text` has two places: before the classes whose
# conditions unparsed text breaks, and last for a run that answered after a retry and that nothing else explains.
RULES = (
    Rule("harness_error", "error: the host fixture had no answer for a check (the task set's fault)",
         lambda run: run.entry["outcome"] == taskcheck.ERROR and (run.entry["error"] or "").startswith(taskrun.FIXTURE_GAP)),
    Rule("model_error", "error: a model call failed",
         lambda run: run.entry["outcome"] == taskcheck.ERROR and run.entry["stop_reason"] == "model_error"),
    Rule("tool_call_text", TOOL_CALL_TEXT,
         lambda run: run.flag == "tool_call_text" or (run.text_replies > 0 and run.entry["stop_reason"] == "step_limit"),
         lambda run: "taken as the answer" if run.flag == "tool_call_text" else "step limit after a retry"),
    Rule("impossible_task", "a task the tools cannot do: the run hit the step limit or opened a ticket instead of saying so",
         lambda run: run.entry["category"] == "impossible" and run.failed <= {"stop", "tickets"},
         lambda run: "step_limit" if run.entry["stop_reason"] == "step_limit"
         else "opened a ticket" if run.tickets else None),
    Rule("condition_misjudged", "a conditional task opened a ticket its condition did not call for",
         lambda run: run.entry["category"] == "conditional" and run.failed == {"tickets"} and run.tickets > 0
         and _expected_zero(run)),
    Rule("skipped_lookup", "opened the ticket without one of the lookups the task requires",
         _skipped_lookup),
    Rule("no_source", "the ticket does not name the source that search_docs returned",
         lambda run: run.failed == {"ticket_cites_search"} and run.tickets > 0),
    Rule("tool_call_text", TOOL_CALL_TEXT, lambda run: run.text_replies > 0, lambda run: "answered after a retry"),
)


def _expected_zero(run: Run) -> bool:
    check = next(c for c in run.entry["failed_checks"] if c["name"] == "tickets")
    return check["detail"].startswith("expected 0,")


def classify_run(run: Run) -> tuple[str, str | None]:
    for rule in RULES:
        if rule.test(run):
            return rule.name, rule.kind(run)
    return UNCLASSIFIED, None


def load(runs_dir: Path, run_ids: Sequence[str]) -> list[Run]:
    """Every run of the named task-set records, in order; raises ValueError for a record that is not one."""
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("a task-set record is named twice; its runs would count twice")
    runs = []
    for run_id in run_ids:
        record = taskrun.read_set(runs_dir, run_id)
        mode = loop.recorded_on_tool_call_text(record["workload"])
        runs += [Run(run_id, entry, mode) for entry in record["results"]["runs"]]
    return runs


@dataclass
class Group:
    name: str
    runs: list[tuple[Run, str | None]]

    @property
    def tasks(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for run, _ in self.runs:
            counts[run.entry["task"]] += 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    @property
    def kinds(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for _, kind in self.runs:
            if kind is not None:
                counts[kind] += 1
        return dict(counts)

    @property
    def seeds(self) -> int:
        return len({run.entry["seed"] for run, _ in self.runs})


def classify(runs: Sequence[Run]) -> list[Group]:
    """The runs that did not pass, grouped by class, the largest first; `unclassified` always last."""
    groups: dict[str, Group] = {}
    for run in runs:
        if run.entry["outcome"] == taskcheck.PASS:
            continue
        name, kind = classify_run(run)
        groups.setdefault(name, Group(name, [])).runs.append((run, kind))
    order = [rule.name for rule in RULES]
    ranked = sorted((g for g in groups.values() if g.name != UNCLASSIFIED),
                    key=lambda g: (-len(g.runs), order.index(g.name)))
    return ranked + ([groups[UNCLASSIFIED]] if UNCLASSIFIED in groups else [])


def _answer(run: Run, runs_dir: Path) -> str | None:
    try:
        answer = read_run(runs_dir / run.entry["run_id"])["results"]["answer"]
    except (OSError, ValueError, KeyError):
        return None
    if answer is None:
        return None
    flat = " ".join(answer.split())
    return flat if len(flat) <= ANSWER_CHARS else flat[:ANSWER_CHARS] + "..."


def key_sentence(run: Run, runs_dir: Path) -> str:
    """What the record says went wrong: failed conditions, tickets created, the start of the answer."""
    e = run.entry
    parts = [f"{c['name']}: {c['detail']}" for c in e["failed_checks"]]
    if e["error"]:
        parts.insert(0, f"error: {e['error']}")
    if e["tickets_created"]:
        parts.append("tickets " + ", ".join(f"{t['title']!r} ({t['severity']})" for t in e["tickets_created"]))
    if run.flag == "inconsistent":
        parts.append(f"answer flag: {e['answer_consistency']['reason']}")
    answer = _answer(run, runs_dir)
    parts.append("no final answer" if answer is None and e["stop_reason"] != "answer" else f"answer {answer!r}")
    return "; ".join(parts)


def _case(run: Run, runs_dir: Path, indent: str = "    ") -> list[str]:
    e = run.entry
    return [
        f"{indent}{e['task']} repeat {e['repeat']} seed {e['seed']} of {run.source}: {e['outcome']} "
        f"({e['stop_reason']}, {e['steps']} step(s))",
        f"{indent}  trace {runs_dir / e['run_id'] / 'trace.jsonl'}",
        f"{indent}  {key_sentence(run, runs_dir)}",
    ]


def _tasks(counts: dict[str, int]) -> str:
    return ", ".join(f"{task} {n}" for task, n in counts.items())


def report(runs: Sequence[Run], runs_dir: Path) -> str:
    sources = list(dict.fromkeys(run.source for run in runs))
    groups = classify(runs)
    failed = sum(len(g.runs) for g in groups)
    descriptions = {rule.name: rule.description for rule in RULES}
    lines = [
        f"{len(runs)} run(s) in {len(sources)} task-set record(s) ({', '.join(sources)}); "
        f"{failed} did not pass; seeds are counted once across records",
        "",
        f"  {'class':22} {'runs':>5} {'seeds':>5}  tasks",
    ]
    for g in groups:
        lines.append(f"  {g.name:22} {len(g.runs):>5} {g.seeds:>5}  {_tasks(g.tasks)}")
        if g.kinds:
            lines.append(f"  {'':22} {'':>5} {'':>5}  of which " + ", ".join(f"{k} {n}" for k, n in g.kinds.items()))
    lines.append(f"  {'total':22} {failed:>5}")
    for g in groups:
        lines += ["", f"{g.name} ({len(g.runs)}): {descriptions.get(g.name, 'no rule matched; every run is listed')}"]
        if g.name == UNCLASSIFIED:
            for run, _ in g.runs:
                lines += _case(run, runs_dir)
            continue
        shown: set[str | None] = set()
        for run, kind in g.runs:  # one example per subclass, the first in record order
            if kind in shown:
                continue
            shown.add(kind)
            if kind is not None:
                lines.append(f"  {kind}:")
            lines += _case(run, runs_dir)
    lines += ["", *text_replies(runs), "", *consistency(runs, runs_dir)]
    return "\n".join(lines)


def text_replies(runs: Sequence[Run]) -> list[str]:
    """The runs with a reply that held tool-call text, passed or not, by the mode of their record."""
    lines = []
    for mode in loop.ON_TOOL_CALL_TEXT:
        hit = [run for run in runs if run.on_tool_call_text == mode and run.text_replies]
        if not any(run.on_tool_call_text == mode for run in runs):
            continue
        passed = sum(run.entry["outcome"] == taskcheck.PASS for run in hit)
        lines.append(f"runs with a reply that held tool-call text (on tool-call text: {mode}): {len(hit)}, "
                     f"{sum(run.text_replies for run in hit)} such repl(ies); {passed} of the runs passed"
                     + (f": {_tasks(_count(hit))}" if hit else ""))
    return lines


def _count(runs: Sequence[Run]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for run in runs:
        counts[run.entry["task"]] += 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def consistency(runs: Sequence[Run], runs_dir: Path) -> list[str]:
    """The runs whose answer claims a ticket the store does not have; not part of the success rate."""
    flagged = [run for run in runs if run.flag == "inconsistent"]
    lines = [f"answer does not match the ticket store (not counted in the success rate): {len(flagged)} run(s), "
             f"{len({r.entry['seed'] for r in flagged})} seed(s)"]
    if not flagged:
        return lines
    by_task: dict[str, list[Run]] = defaultdict(list)
    for run in runs:
        by_task[run.entry["task"]].append(run)
    lines.append(f"  {'task':28} {'flagged':>7} {'refused':>7} {'flagged of refused':>18} {'runs':>5}")
    tasks = sorted({run.entry["task"] for run in runs if run.refused or run.flag == "inconsistent"},
                   key=lambda t: (-sum(r.flag == "inconsistent" for r in by_task[t]), t))
    for task in tasks:
        task_runs = by_task[task]
        refused = [r for r in task_runs if r.refused]
        lines.append(f"  {task:28} {sum(r.flag == 'inconsistent' for r in task_runs):>7} {len(refused):>7} "
                     f"{sum(r.flag == 'inconsistent' for r in refused):>18} {len(task_runs):>5}")
    lines.append("  (refused: runs with a call the gate did not run because the policy denied it or no reviewer approved it)")
    lines.append("  first flagged run:")
    lines += _case(flagged[0], runs_dir)
    return lines
