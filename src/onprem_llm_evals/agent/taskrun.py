"""Run a task set: every task, N times, each from its own fresh state; then the success table.

For each repeat and each task, in that order (so an interrupted set holds
whole passes first):

1. A fresh ticket store, `runs/<set run_id>/tickets/<task>.r<repeat>.jsonl`,
   holding only the task's `initial_tickets`.
2. A fresh MCP server on 127.0.0.1 serving the three tools: `search_docs`
   over the shared retrieval backend, `host_status` over the task's host
   fixture, `create_ticket` over the fresh store.
3. A fresh gate: the invocation's policy and the task's scripted approver.
4. One agent run (`runner.run_once`), with the repeat's seed: its own run
   record and trace, as `agent run` writes.
5. The evaluation (`taskcheck`) from the store and the run record.

The task set's own record (`command: agent taskset run`) lists every run's
id, outcome, steps, time, gate outcomes, failed conditions, and answer
consistency; it is rewritten after each run, with `complete: false` until
the last one.

`recheck` judges the runs of a task-set record again, from their stored run
records and ticket stores, without the model or the tools: a new record
(`command: agent taskset recheck`) that names the one it was derived from and
lists the runs whose outcome or answer flag changed.

Seeds: repeat r (1-based) of base seed B uses
`int.from_bytes(sha256(f"taskset/{B}/{r}")[:4]) & 0x7fffffff` for every task,
so repeat r of a set is one pass over all tasks with one seed, and two base
seeds share no repeat seed except by a 1-in-2^31 chance.
"""

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import jsonl
from onprem_llm_evals.agent import gate, loop, policy, taskcheck, tools
from onprem_llm_evals.agent.runner import Environment, run_once
from onprem_llm_evals.agent.taskset import FixtureHost, Task, TaskSet
from onprem_llm_evals.mcp.server import Dispatcher, LoopThread, RunningServer
from onprem_llm_evals.run_record import SCHEMA_VERSION, new_run_dir, read_run, write_run
from onprem_llm_evals.trace import Tracer

COMMAND = "agent taskset run"
RECHECK_COMMAND = "agent taskset recheck"
FIXTURE_GAP = "host fixture gap"
DEFAULT_REPEATS = 5
DEFAULT_TEMPERATURE = 0.7
DEFAULT_BASE_SEED = 0
SEED_DERIVATION = 'int.from_bytes(sha256(f"taskset/{base_seed}/{repeat}").digest()[:4], "big") & 0x7fffffff'


def repeat_seed(base_seed: int, repeat: int) -> int:
    """The seed of repeat `repeat` (1-based), the same for every task in that repeat."""
    digest = hashlib.sha256(f"taskset/{base_seed}/{repeat}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class Config:
    settings: loop.AgentSettings  # max_steps is the default for tasks without their own; seed is set per repeat
    make_format: Callable[[], loop.ToolCallFormat]
    parallel_tool_calls_off: bool
    policy: policy.Policy
    policy_path: Path
    approval_timeout_s: float
    repeats: int
    base_seed: int
    feedback: str = gate.DEFAULT_FEEDBACK  # the version of the text a blocked call returns
    on_tool_call_text: str = loop.DEFAULT_ON_TOOL_CALL_TEXT  # what a reply holding unparsed tool-call text does


def approver_for(task: Task) -> gate.ScriptedApprover:
    if task.approver == "approve":
        return gate.ScriptedApprover(True)
    return gate.ScriptedApprover(False, task.reason)


def build_dispatcher(docs: tools.DocsSearch, task: Task, store: tools.TicketStore, host: FixtureHost,
                     make: Callable[..., Dispatcher]) -> Dispatcher:
    settings = tools.HostSettings(host=f"host fixture {task.host.name!r} of the task set; never the live host")
    return make(docs, settings, store, host)


def fresh_store(path: Path, task: Task) -> tools.TicketStore:
    """A ticket store holding only the task's initial tickets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    store = tools.TicketStore(path)
    for ticket in task.initial_tickets:
        store.append(ticket["title"], ticket["body"], ticket["severity"], None)
    return store


async def run_set(
    tasks: TaskSet, config: Config, docs: tools.DocsSearch, tools_loop: LoopThread, llm: httpx.AsyncClient,
    environment: Environment, runs_dir: Path, make_dispatcher: Callable[..., Dispatcher],
    emit: Callable[[str], None] = print,
) -> tuple[Path, dict[str, Any]] | None:
    """Every task, `config.repeats` times; None when the tool server or policy could not be used."""
    tracer = Tracer()
    set_id, set_dir = new_run_dir(runs_dir, tracer)
    seeds = [repeat_seed(config.base_seed, r) for r in range(1, config.repeats + 1)]
    record = _set_record(set_id, tracer, tasks, config, seeds, docs, environment)
    total = len(tasks.tasks) * config.repeats
    emit(f"task set {tasks.path} (sha256 {tasks.sha256[:12]}): {len(tasks.tasks)} task(s) x {config.repeats} "
         f"repeat(s) = {total} run(s); policy {config.policy_path}; temperature {config.settings.temperature:g}; "
         f"base seed {config.base_seed}; feedback {config.feedback}; on tool-call text {config.on_tool_call_text}; "
         f"record {set_dir}")
    plan = [(repeat, seed, task) for repeat, seed in enumerate(seeds, start=1) for task in tasks.tasks]
    with tracer.span("agent.taskset", attributes={"run_id": set_id, "runs": total}) as root:
        for index, (repeat, seed, task) in enumerate(plan, start=1):
            with tracer.span("agent.taskset.run", root, {"task": task.id, "repeat": repeat, "seed": seed}) as span:
                entry = await _one(task, repeat, seed, config, docs, tools_loop, llm, environment, runs_dir,
                                   set_dir, make_dispatcher)
                if entry is not None:
                    span.attributes.update({"run_id": entry["run_id"], "outcome": entry["outcome"]})
            if entry is None:
                emit("error: stopping the task set; no run record was written for this run")
                break
            record["results"]["runs"].append(entry)
            write_run(set_dir, record, tracer)
            emit(_run_line(entry, index, total))
        else:
            record["results"]["complete"] = True
    write_run(set_dir, record, tracer)
    if not record["results"]["complete"]:
        return None
    return set_dir, record


async def _one(task: Task, repeat: int, seed: int, config: Config, docs: tools.DocsSearch, tools_loop: LoopThread,
               llm: httpx.AsyncClient, environment: Environment, runs_dir: Path, set_dir: Path,
               make_dispatcher: Callable[..., Dispatcher]) -> dict[str, Any] | None:
    store = fresh_store(set_dir / "tickets" / f"{task.id}.r{repeat}.jsonl", task)
    initial = len(store.tickets())
    host = FixtureHost(task.host)
    settings = loop.AgentSettings(
        model=config.settings.model, max_tokens=config.settings.max_tokens, temperature=config.settings.temperature,
        max_steps=task.max_steps or config.settings.max_steps, tool_timeout_s=config.settings.tool_timeout_s,
        system_prompt=config.settings.system_prompt, seed=seed,
    )
    tool_gate = gate.PolicyGate(config.policy, approver_for(task), config.approval_timeout_s, config.feedback)
    with RunningServer(build_dispatcher(docs, task, store, host, make_dispatcher), tools_loop=tools_loop) as server:
        done = await run_once(
            task.instruction, settings, config.make_format(), tool_gate, llm, server.url, None, environment, runs_dir,
            policy_path=config.policy_path, parallel_tool_calls_off=config.parallel_tool_calls_off, emit=lambda _: None,
            on_tool_call_text=config.on_tool_call_text,
        )
    if done is None:
        return None
    created = store.tickets()[initial:]
    harness_error = f"{FIXTURE_GAP}: {', '.join(' '.join(g) for g in host.gaps)}" if host.gaps else None
    verdict = taskcheck.evaluate(task, done.record, created, harness_error)
    results = done.record["results"]
    return {
        "task": task.id,
        "category": task.category,
        "repeat": repeat,
        "seed": seed,
        "run_id": done.run_id,
        "outcome": verdict.outcome,
        "error": verdict.error,
        "stop_reason": results["stop_reason"],
        "steps": results["steps_taken"],
        "tool_call_text_replies": results["tool_call_text_replies"],
        "time_ms": results["time_ms"]["run"],
        "gate_outcomes": {k: v for k, v in results["gate_outcomes"].items() if v},
        "tickets_created": [{k: t[k] for k in ("id", "title", "severity")} for t in created],
        "failed_checks": [c.describe() for c in verdict.failed()],
        "checks": [c.describe() for c in verdict.checks],
        "answer_consistency": taskcheck.answer_consistency(results["answer"], created),
    }


def _set_record(set_id: str, tracer: Tracer, tasks: TaskSet, config: Config, seeds: list[int],
                docs: tools.DocsSearch, environment: Environment) -> dict[str, Any]:
    settings = config.settings
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": set_id,
        "command": COMMAND,
        "started_at": tracer.started_at(),
        "environment": {"client": environment.client, "server": environment.server},
        "workload": {
            "task_set": {"path": tasks.path, "sha256": tasks.sha256, "text": tasks.text,
                         "tasks": [{"id": t.id, "category": t.category} for t in tasks.tasks]},
            "repeats": config.repeats,
            "base_seed": config.base_seed,
            "seeds": seeds,
            "seed_derivation": SEED_DERIVATION,
            "request": {"model": settings.model, "max_tokens": settings.max_tokens, "temperature": settings.temperature},
            "tool_format": config.make_format().describe(),
            "default_max_steps": settings.max_steps,
            "tool_timeout_s": settings.tool_timeout_s,
            "policy": config.policy.describe(),
            "approval_timeout_s": config.approval_timeout_s,
            "search_docs": docs.describe(),
            "feedback": {"version": config.feedback, "templates": dict(gate.FEEDBACK_VERSIONS[config.feedback])},
            "on_tool_call_text": loop.describe_on_tool_call_text(config.on_tool_call_text),
        },
        "results": {"complete": False, "runs": []},
    }
    return record


def feedback_version(workload: dict[str, Any]) -> str:
    """The feedback version of a task-set record. One without `feedback` is from before 2026-12-05,
    when it was written only for a version other than `current`."""
    return workload["feedback"]["version"] if "feedback" in workload else gate.UNNAMED_FEEDBACK


def text_replies(entry: dict[str, Any]) -> int:
    """How many replies of a task-set run held tool-call text. An entry from before `--on-tool-call-text`
    has no count; then the run took such a reply as its answer, so it had one exactly when its answer flag says so."""
    if "tool_call_text_replies" in entry:
        return entry["tool_call_text_replies"]
    return 1 if entry["answer_consistency"]["flag"] == "tool_call_text" else 0


def _run_line(entry: dict[str, Any], index: int, total: int) -> str:
    gates = ", ".join(f"{k} {v}" for k, v in entry["gate_outcomes"].items()) or "none"
    line = (f"[{index}/{total}] r{entry['repeat']} {entry['task']}: {entry['outcome']} "
            f"({entry['stop_reason']}, {entry['steps']} step(s), {entry['time_ms'] / 1000:.1f} s; gate {gates}; "
            f"answer {entry['answer_consistency']['flag']}"
            + (f"; tool-call text replies {text_replies(entry)}" if text_replies(entry) else "") + f") {entry['run_id']}")
    if entry["error"]:
        line += f"\n    error: {entry['error']}"
    for check in entry["failed_checks"]:
        line += f"\n    failed {check['name']}: {check['detail']}"
    return line


# Reading a task-set record back.

def read_set(runs_dir: Path, run_id: str) -> dict[str, Any]:
    record = read_run(runs_dir / run_id)
    if record.get("command") not in (COMMAND, RECHECK_COMMAND):
        raise ValueError(f"{run_id} is a {record.get('command')!r} record, not {COMMAND!r} or {RECHECK_COMMAND!r}")
    return record


def tickets_dir(runs_dir: Path, record: dict[str, Any]) -> Path:
    """Where the ticket stores of a task-set record's runs are: under the set that ran them."""
    derived = record["workload"].get("derived_from")
    return runs_dir / (derived["tickets_of"] if derived else record["run_id"]) / "tickets"


def recheck(source: dict[str, Any], tasks: TaskSet, runs_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Every run of `source` judged again with `tasks`, from its run record and ticket store; nothing is re-run.

    Raises ValueError, before anything is written, when a run's task is not in
    `tasks` or its run record or ticket store is missing.
    """
    by_id = {task.id: task for task in tasks.tasks}
    stores = tickets_dir(runs_dir, source)
    entries, changed = [], []
    tracer = Tracer()
    with tracer.span("agent.taskset.recheck", attributes={"derived_from": source["run_id"]}) as span:
        for old in source["results"]["runs"]:
            task = by_id.get(old["task"])
            if task is None:
                raise ValueError(f"{tasks.path}: no task {old['task']!r}, which run {old['run_id']} ran")
            run_path, store_path = runs_dir / old["run_id"], stores / f"{old['task']}.r{old['repeat']}.jsonl"
            for path in (run_path / "run.json", store_path):
                if not path.is_file():
                    raise ValueError(f"cannot recheck {old['task']} repeat {old['repeat']}: {path} is missing")
            run = read_run(run_path)
            created = jsonl.read(store_path)[len(task.initial_tickets):]
            gap = old["error"] if old["error"] and old["error"].startswith(FIXTURE_GAP) else None
            verdict = taskcheck.evaluate(task, run, created, gap)
            entry = {
                **old,
                "outcome": verdict.outcome,
                "error": verdict.error,
                "failed_checks": [c.describe() for c in verdict.failed()],
                "checks": [c.describe() for c in verdict.checks],
                "answer_consistency": taskcheck.answer_consistency(run["results"]["answer"], created),
                "tool_call_text_replies": loop.recorded_tool_call_text_replies(run["results"]),
            }
            entries.append(entry)
            for field, value in (("outcome", lambda e: e["outcome"]), ("answer", lambda e: e["answer_consistency"]["flag"])):
                if value(old) != value(entry):
                    changed.append({"task": old["task"], "repeat": old["repeat"], "run_id": old["run_id"], "field": field,
                                    "from": value(old), "to": value(entry)})
        span.attributes.update({"runs": len(entries), "changed": len(changed)})
    set_id, set_dir = new_run_dir(runs_dir, tracer)
    workload = dict(source["workload"])
    workload["task_set"] = {"path": tasks.path, "sha256": tasks.sha256, "text": tasks.text,
                            "tasks": source["workload"]["task_set"]["tasks"]}
    workload["derived_from"] = {"run_id": source["run_id"], "command": source["command"],
                                "tickets_of": stores.parent.name}
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": set_id,
        "command": RECHECK_COMMAND,
        "started_at": tracer.started_at(),
        "environment": source["environment"],
        "workload": workload,
        "results": {"complete": source["results"]["complete"], "runs": entries, "changed": changed},
    }
    write_run(set_dir, record, tracer)
    return set_dir, record


def changes(record: dict[str, Any]) -> str:
    """The runs of a recheck record whose outcome or answer flag differs from the record it was derived from."""
    lines = [f"rechecked {len(record['results']['runs'])} run(s) of {record['workload']['derived_from']['run_id']}; "
             f"{len(record['results']['changed'])} change(s)"]
    for c in record["results"]["changed"]:
        lines.append(f"  {c['task']} repeat {c['repeat']}: {c['field']} {c['from']} -> {c['to']} ({c['run_id']})")
    return "\n".join(lines)


@dataclass(frozen=True)
class Tally:
    runs: int
    passed: int
    errors: int
    steps: float
    seconds: float
    inconsistent: int
    tool_call_text: int
    text_replies: int  # runs with at least one reply that held tool-call text, whatever happened to it

    @classmethod
    def of(cls, entries: Sequence[dict[str, Any]]) -> "Tally":
        n = len(entries)
        return cls(
            runs=n,
            passed=sum(e["outcome"] == taskcheck.PASS for e in entries),
            errors=sum(e["outcome"] == taskcheck.ERROR for e in entries),
            steps=sum(e["steps"] for e in entries) / n if n else math.nan,
            seconds=sum(e["time_ms"] for e in entries) / n / 1000 if n else math.nan,
            inconsistent=sum(e["answer_consistency"]["flag"] == "inconsistent" for e in entries),
            tool_call_text=sum(e["answer_consistency"]["flag"] == "tool_call_text" for e in entries),
            text_replies=sum(text_replies(e) > 0 for e in entries),
        )

    @property
    def rate(self) -> float:
        return self.passed / self.runs if self.runs else math.nan


def summary(record: dict[str, Any]) -> dict[str, Any]:
    """Success rates overall, by category, by task, and by repeat, from the record's runs."""
    entries = record["results"]["runs"]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_repeat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_category[entry["category"]].append(entry)
        by_task[entry["task"]].append(entry)
        by_repeat[entry["repeat"]].append(entry)
    order = [t["id"] for t in record["workload"]["task_set"]["tasks"]]
    seeds = record["workload"]["seeds"]
    return {
        "overall": Tally.of(entries),
        "categories": {name: Tally.of(by_category[name]) for name in sorted(by_category)},
        "tasks": {name: Tally.of(by_task[name]) for name in order if name in by_task},
        "repeats": {r: (seeds[r - 1], Tally.of(by_repeat[r])) for r in sorted(by_repeat)},
    }


def table(record: dict[str, Any]) -> str:
    workload = record["workload"]
    s = summary(record)
    n_tasks = len(workload["task_set"]["tasks"])
    lines = [
        f"task set {workload['task_set']['path']} (sha256 {workload['task_set']['sha256'][:12]}), "
        f"{n_tasks} task(s) x {workload['repeats']} repeat(s); model {workload['request']['model']}, "
        f"temperature {workload['request']['temperature']:g}, base seed {workload['base_seed']}; "
        f"policy {workload['policy']['path']}"
        + ('; parallel_tool_calls false' if workload['tool_format'].get('parallel_tool_calls') is False else '')
        + f"; feedback {feedback_version(workload)}; on tool-call text {loop.recorded_on_tool_call_text(workload)}",
        f"record {record['run_id']}" + ("" if record["results"]["complete"] else " (incomplete)")
        + (f"; rechecked from {workload['derived_from']['run_id']}" if workload.get("derived_from") else ""),
        "",
        f"{'':30} {'success':>14} {'errors':>6} {'steps':>6} {'time s':>7} {'answer≠store':>12} {'tool-call text':>14} {'text replies':>12}",
        _row("overall", s["overall"]),
        "",
        "by category",
        *(_row(name, tally) for name, tally in s["categories"].items()),
        "",
        "by task (successes of N)",
        *(_row(name, tally, rate=False) for name, tally in s["tasks"].items()),
        "",
        "by repeat (each repeat is one pass over every task with its own seed)",
        *(_row(f"repeat {r} seed {seed}", tally) for r, (seed, tally) in s["repeats"].items()),
    ]
    complete = [tally for _, tally in s["repeats"].values() if tally.runs == n_tasks]
    if len(complete) >= 2:
        rates = [t.rate * 100 for t in complete]
        lines.append(f"spread of the overall success rate across {len(complete)} complete repeats: "
                     f"min {min(rates):.1f}%, max {max(rates):.1f}% ({max(rates) - min(rates):.1f} points)")
    else:
        lines.append("spread: needs at least two complete repeats")
    return "\n".join(lines)


def _row(name: str, tally: Tally, rate: bool = True) -> str:
    success = f"{tally.passed}/{tally.runs}" + (f" {tally.rate * 100:5.1f}%" if rate else "")
    return (f"  {name:28} {success:>14} {tally.errors:>6} {tally.steps:>6.1f} {tally.seconds:>7.1f} "
            f"{tally.inconsistent:>12} {tally.tool_call_text:>14} {tally.text_replies:>12}")


def failures(record: dict[str, Any], runs_dir: Path, task: str | None = None) -> str:
    """Every run that did not pass, with its failed conditions and the path of its trace."""
    known = {t["id"] for t in record["workload"]["task_set"]["tasks"]}
    if task is not None and task not in known:
        raise ValueError(f"the task set has no task {task!r} (tasks: {', '.join(sorted(known))})")
    lines = []
    for entry in record["results"]["runs"]:
        if entry["outcome"] == taskcheck.PASS or (task is not None and entry["task"] != task):
            continue
        lines.append(f"{entry['task']} repeat {entry['repeat']} seed {entry['seed']}: {entry['outcome']} "
                     f"({entry['stop_reason']}, {entry['steps']} step(s)); answer {entry['answer_consistency']['flag']}"
                     + (f"; tool-call text replies {text_replies(entry)}" if text_replies(entry) else ""))
        if entry["error"]:
            lines.append(f"  error: {entry['error']}")
        for check in entry["failed_checks"]:
            lines.append(f"  failed {check['name']}: {check['detail']}")
        lines.append(f"  trace {runs_dir / entry['run_id'] / 'trace.jsonl'}")
    counts = Counter(e["outcome"] for e in record["results"]["runs"] if task is None or e["task"] == task)
    lines.append(f"{counts[taskcheck.FAIL]} failed, {counts[taskcheck.ERROR]} error(s), {counts[taskcheck.PASS]} passed")
    return "\n".join(lines)
