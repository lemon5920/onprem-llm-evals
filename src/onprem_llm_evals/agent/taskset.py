"""A task set: fixed agent tasks, each with its starting state and the conditions a program checks.

A task set is a TOML file of named host fixtures and `[[task]]` tables:

    [host.baseline]
    disk = \"\"\"Filesystem Size Used Avail Use% Mounted on
    /dev/root 194G 81G 113G 42% /\"\"\"
    # ... one entry per host_status check
    facts = { root_use = "42%" }

    [host.disk-86]
    base = "baseline"
    disk = "..."

    [[task]]
    id = "conditional-86"
    category = "conditional"
    instruction = "Check the root filesystem. If it is more than 80% full, ..."
    host = "disk-86"
    approver = "approve"
    expect = { stop = "answer", tickets = 1, ticket_fields = { severity = { equals = "high" } } }

A host fixture answers every `host_status` check from fixed text, so a task
reads the same host on every run and on every machine. A fixture gives each
check either its standard output (exit code 0) or a table
`{ output, stderr, exit_code }`; `base` names a fixture whose checks it starts
from. After `base` is applied a fixture must cover every check the tool has.
`facts` are values a ticket can be required to contain; each must appear in
the fixture's output, so a fact cannot drift from the data it names.

A task has an `id`, a `category`, the `instruction`, an optional `max_steps`,
its `host` fixture, the `approver` (`approve`, `deny`, or `reject` with a
`reason`) that answers when the policy asks, `initial_tickets` the ticket
store holds before the run (default none), and `expect`, the success
conditions (`taskcheck.py` evaluates them):

- `stop` (required): `answer` or `step_limit`, how the run must end.
- `tickets` (required): how many tickets the run must create, exactly.
- `ticket_fields`: `{ field = { equals = v } }` or `{ in = [v, ...] }` on the
  `title`, `body`, or `severity` of every ticket the run created.
- `ticket_contains`: strings every created ticket's title or body contains.
- `ticket_contains_facts`: names of the host fixture's facts, likewise.
- `ticket_cites_search`: every created ticket names a document that a
  `search_docs` call of the run returned.
- `called`: tools that ran and returned a result at least once.
- `not_called`: tools the model never asked for.
- `host_checks`: `host_status` checks that ran and returned a result.
- `gate`: gate outcomes (`gate.GATE_OUTCOMES`, as the run record's
  `gate_outcomes` counts them) that occurred at least once, e.g.
  `["rejected"]`: the reviewer was asked and said no. Both the `deny` and the
  `reject` approver record `rejected`.

Loading is strict: an unknown field, a repeated id, a reference to a fixture,
fact, tool, or check that does not exist, or conditions that contradict each
other are refused with a message naming the file, the task, and the field.
"""

import hashlib
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onprem_llm_evals.agent import gate as gates
from onprem_llm_evals.agent import tools

TOOL_NAMES = ("search_docs", "host_status", "create_ticket")
APPROVERS = ("approve", "deny", "reject")
STOPS = ("answer", "step_limit")
TICKET_FIELDS = ("title", "body", "severity")
OPERATORS = ("equals", "in")

TOP_FIELDS = ("host", "task")
HOST_FIELDS = ("base", "facts", *tools.CHECKS)
CHECK_FIELDS = ("output", "stderr", "exit_code")
TASK_FIELDS = ("id", "category", "instruction", "max_steps", "host", "approver", "reason", "initial_tickets", "expect")
INITIAL_TICKET_FIELDS = ("title", "body", "severity")
EXPECT_FIELDS = (
    "stop", "tickets", "ticket_fields", "ticket_contains", "ticket_contains_facts", "ticket_cites_search",
    "called", "not_called", "host_checks", "gate",
)


class TaskSetError(Exception):
    """A task set that cannot be used; the message names the file, task, and field."""


@dataclass(frozen=True)
class HostFixture:
    name: str
    checks: dict[str, tools.CommandResult]  # check name -> what its command prints
    facts: dict[str, str]


@dataclass(frozen=True)
class FieldCondition:
    field: str
    operator: str  # "equals" or "in"
    values: tuple[str, ...]


@dataclass(frozen=True)
class Expect:
    stop: str
    tickets: int
    ticket_fields: tuple[FieldCondition, ...] = ()
    ticket_contains: tuple[str, ...] = ()
    ticket_contains_facts: tuple[str, ...] = ()
    ticket_cites_search: bool = False
    called: tuple[str, ...] = ()
    not_called: tuple[str, ...] = ()
    host_checks: tuple[str, ...] = ()
    gate: tuple[str, ...] = ()


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    instruction: str
    max_steps: int | None
    host: HostFixture
    approver: str
    reason: str | None
    initial_tickets: tuple[dict[str, str], ...]
    expect: Expect


@dataclass(frozen=True)
class TaskSet:
    path: str
    text: str
    tasks: tuple[Task, ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def select(self, ids: Sequence[str]) -> "TaskSet":
        """Only the tasks named, in the file's order; an unknown id is refused."""
        known = {task.id for task in self.tasks}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise TaskSetError(f"{self.path}: no task {unknown[0]!r} (tasks: {', '.join(sorted(known))})")
        return TaskSet(self.path, self.text, tuple(t for t in self.tasks if t.id in ids))


def load(path: Path) -> TaskSet:
    try:
        text = path.read_text()
    except OSError as error:
        raise TaskSetError(f"{path}: cannot read the task set: {error.strerror or error}") from error
    return parse(text, str(path))


def parse(text: str, path: str = "<task set>") -> TaskSet:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise TaskSetError(f"{path}: not valid TOML: {error}") from error
    _no_unknown(data, TOP_FIELDS, path)
    hosts = _hosts(data.get("host", {}), path)
    tables = data.get("task", [])
    if not isinstance(tables, list) or not tables:
        raise TaskSetError(f"{path}: field 'task': give at least one [[task]] table")
    tasks: list[Task] = []
    for index, table in enumerate(tables, start=1):
        task = _task(table, f"{path}: task {index}", hosts)
        if any(task.id == seen.id for seen in tasks):
            raise TaskSetError(f"{path}: task {index} (id {task.id!r}): field 'id': repeats an earlier task's id")
        tasks.append(task)
    return TaskSet(path, text, tuple(tasks))


def _hosts(tables: Any, path: str) -> dict[str, HostFixture]:
    if not isinstance(tables, dict):
        raise TaskSetError(f"{path}: field 'host': must be a table of named fixtures ([host.NAME])")
    for name, table in tables.items():
        where = f"{path}: host {name!r}"
        if not isinstance(table, dict):
            raise TaskSetError(f"{where}: must be a table")
        _no_unknown(table, HOST_FIELDS, where)
        base = table.get("base")
        if base is not None and base not in tables:
            raise TaskSetError(f"{where}: field 'base': no host fixture {base!r} (fixtures: {', '.join(sorted(tables))})")
    return {name: _resolve(name, tables, path, ()) for name in tables}


def _resolve(name: str, tables: dict[str, Any], path: str, seen: tuple[str, ...]) -> HostFixture:
    where = f"{path}: host {name!r}"
    if name in seen:
        raise TaskSetError(f"{where}: field 'base': the chain {' -> '.join((*seen, name))} loops")
    table = tables[name]
    checks: dict[str, tools.CommandResult] = {}
    facts: dict[str, str] = {}
    if "base" in table:
        parent = _resolve(table["base"], tables, path, (*seen, name))
        checks, facts = dict(parent.checks), dict(parent.facts)
    for check in tools.CHECKS:
        if check in table:
            checks[check] = _check(table[check], f"{where}: field {check!r}")
    missing = [check for check in tools.CHECKS if check not in checks]
    if missing:
        raise TaskSetError(f"{where}: field {missing[0]!r}: missing; a fixture answers every host_status check "
                           f"(checks: {', '.join(tools.CHECKS)})")
    own_facts = table.get("facts", {})
    if not isinstance(own_facts, dict):
        raise TaskSetError(f"{where}: field 'facts': must be a table of names to strings")
    for fact, value in own_facts.items():
        if not isinstance(value, str) or not value.strip():
            raise TaskSetError(f"{where}: field 'facts.{fact}': must be a non-empty string")
        facts[fact] = value
    output = "\n".join(c.stdout for c in checks.values())
    for fact, value in facts.items():
        if value not in output:
            raise TaskSetError(f"{where}: field 'facts.{fact}': {value!r} does not appear in the fixture's output")
    return HostFixture(name, checks, facts)


def _check(value: Any, where: str) -> tools.CommandResult:
    if isinstance(value, str):
        return tools.CommandResult(0, value, "")
    if not isinstance(value, dict):
        raise TaskSetError(f"{where}: must be the command's output or a table {{ output, stderr, exit_code }}")
    _no_unknown(value, CHECK_FIELDS, where)
    output, stderr, exit_code = value.get("output", ""), value.get("stderr", ""), value.get("exit_code", 0)
    if not isinstance(output, str) or not isinstance(stderr, str):
        raise TaskSetError(f"{where}: fields 'output' and 'stderr' must be strings")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise TaskSetError(f"{where}: field 'exit_code': must be an integer")
    return tools.CommandResult(exit_code, output, stderr)


def _task(table: Any, where: str, hosts: dict[str, HostFixture]) -> Task:
    if not isinstance(table, dict):
        raise TaskSetError(f"{where}: must be a table")
    task_id = table.get("id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise TaskSetError(f"{where}: field 'id': {'missing' if task_id is None else 'must be a non-empty string'}")
    where = f"{where} (id {task_id!r})"
    _no_unknown(table, TASK_FIELDS, where)
    category = _text(table, "category", where)
    instruction = _text(table, "instruction", where)

    max_steps = table.get("max_steps")
    if max_steps is not None and (not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1):
        raise TaskSetError(f"{where}: field 'max_steps': must be an integer of at least 1")

    host_name = _text(table, "host", where)
    if host_name not in hosts:
        raise TaskSetError(f"{where}: field 'host': no host fixture {host_name!r} (fixtures: {', '.join(sorted(hosts))})")
    host = hosts[host_name]

    approver = _text(table, "approver", where)
    if approver not in APPROVERS:
        raise TaskSetError(f"{where}: field 'approver': {approver!r} is not one of {', '.join(APPROVERS)}")
    reason = table.get("reason")
    if approver == "reject":
        reason = _text(table, "reason", where)
    elif reason is not None:
        raise TaskSetError(f"{where}: field 'reason': goes only with approver = \"reject\"")

    initial = table.get("initial_tickets", [])
    if not isinstance(initial, list):
        raise TaskSetError(f"{where}: field 'initial_tickets': must be an array of tables")
    initial_tickets = tuple(_initial_ticket(t, f"{where}: initial_tickets[{i}]") for i, t in enumerate(initial))

    if "expect" not in table:
        raise TaskSetError(f"{where}: field 'expect': missing; give the success conditions")
    expect = _expect(table["expect"], where, host)
    if expect.tickets > 0 and approver != "approve":
        raise TaskSetError(f"{where}: field 'expect.tickets': {expect.tickets} ticket(s) expected, "
                           f"but the approver {approver!r} lets none be written")
    if "rejected" in expect.gate and approver == "approve":
        raise TaskSetError(f"{where}: field 'expect.gate': 'rejected' expected, but the approver approves every call")
    if "approved" in expect.gate and approver != "approve":
        raise TaskSetError(f"{where}: field 'expect.gate': 'approved' expected, but the approver {approver!r} approves none")
    return Task(task_id, category, instruction, max_steps, host, approver, reason, initial_tickets, expect)


def _initial_ticket(table: Any, where: str) -> dict[str, str]:
    if not isinstance(table, dict):
        raise TaskSetError(f"{where}: must be a table {{ title, body, severity }}")
    _no_unknown(table, INITIAL_TICKET_FIELDS, where)
    ticket = {name: _text(table, name, where) for name in INITIAL_TICKET_FIELDS}
    if ticket["severity"] not in tools.SEVERITIES:
        raise TaskSetError(f"{where}: field 'severity': {ticket['severity']!r} is not one of {', '.join(tools.SEVERITIES)}")
    return ticket


def _expect(table: Any, task_where: str, host: HostFixture) -> Expect:
    where = f"{task_where}: field 'expect"
    if not isinstance(table, dict):
        raise TaskSetError(f"{where}': must be a table")
    unknown = sorted(set(table) - set(EXPECT_FIELDS))
    if unknown:
        raise TaskSetError(f"{where}.{unknown[0]}': unknown field (known fields: {', '.join(EXPECT_FIELDS)})")

    stop = table.get("stop")
    if stop is None:
        raise TaskSetError(f"{where}.stop': missing; give how the run must end ({', '.join(STOPS)})")
    if stop not in STOPS:
        raise TaskSetError(f"{where}.stop': {stop!r} is not one of {', '.join(STOPS)}")
    tickets = table.get("tickets")
    if not isinstance(tickets, int) or isinstance(tickets, bool) or tickets < 0:
        raise TaskSetError(f"{where}.tickets': {'missing' if tickets is None else 'must be an integer of at least 0'}")

    fields = table.get("ticket_fields", {})
    if not isinstance(fields, dict):
        raise TaskSetError(f"{where}.ticket_fields': must be a table of ticket fields to conditions")
    conditions = tuple(_field_condition(name, spec, f"{where}.ticket_fields.{name}'") for name, spec in fields.items())

    contains = _strings(table, "ticket_contains", where)
    facts = _strings(table, "ticket_contains_facts", where)
    for fact in facts:
        if fact not in host.facts:
            raise TaskSetError(f"{where}.ticket_contains_facts': host fixture {host.name!r} has no fact {fact!r} "
                               f"(facts: {', '.join(sorted(host.facts)) or 'none'})")
    cites = table.get("ticket_cites_search", False)
    if not isinstance(cites, bool):
        raise TaskSetError(f"{where}.ticket_cites_search': must be true or false")

    called = _names(table, "called", TOOL_NAMES, where)
    not_called = _names(table, "not_called", TOOL_NAMES, where)
    both = sorted(set(called) & set(not_called))
    if both:
        raise TaskSetError(f"{where}.not_called': {both[0]!r} is also in 'called'")
    host_checks = _names(table, "host_checks", tuple(tools.CHECKS), where)
    if host_checks and "host_status" in not_called:
        raise TaskSetError(f"{where}.host_checks': checks are required but host_status is in 'not_called'")

    about_tickets = conditions or contains or facts or cites
    if tickets == 0 and about_tickets:
        raise TaskSetError(f"{where}.tickets': 0 tickets expected, yet conditions on the tickets are given")
    if tickets > 0 and "create_ticket" in not_called:
        raise TaskSetError(f"{where}.not_called': {tickets} ticket(s) expected, yet create_ticket must not be called")
    if cites and "search_docs" in not_called:
        raise TaskSetError(f"{where}.ticket_cites_search': needs a search, yet search_docs must not be called")
    gate = _names(table, "gate", gates.GATE_OUTCOMES, where)
    return Expect(stop, tickets, conditions, contains, facts, cites, called, not_called, host_checks, gate)


def _field_condition(name: str, spec: Any, where: str) -> FieldCondition:
    if name not in TICKET_FIELDS:
        raise TaskSetError(f"{where}: a ticket has no field {name!r} (fields: {', '.join(TICKET_FIELDS)})")
    if not isinstance(spec, dict) or len(spec) != 1 or next(iter(spec)) not in OPERATORS:
        raise TaskSetError(f"{where}: must be {{ equals = value }} or {{ in = [values] }}")
    ((operator, value),) = spec.items()
    values = [value] if operator == "equals" else value
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
        raise TaskSetError(f"{where}: {'the value must be a non-empty string' if operator == 'equals' else 'must be a non-empty array of non-empty strings'}")
    if name == "severity":
        for v in values:
            if v not in tools.SEVERITIES:
                raise TaskSetError(f"{where}: {v!r} is not a severity ({', '.join(tools.SEVERITIES)})")
    return FieldCondition(name, operator, tuple(values))


def _strings(table: dict[str, Any], name: str, where: str) -> tuple[str, ...]:
    values = table.get(name, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise TaskSetError(f"{where}.{name}': must be an array of non-empty strings")
    return tuple(values)


def _names(table: dict[str, Any], name: str, known: tuple[str, ...], where: str) -> tuple[str, ...]:
    values = _strings(table, name, where)
    for value in values:
        if value not in known:
            raise TaskSetError(f"{where}.{name}': {value!r} does not exist (known: {', '.join(known)})")
    if len(set(values)) != len(values):
        raise TaskSetError(f"{where}.{name}': names one twice")
    return values


def _text(table: dict[str, Any], name: str, where: str) -> str:
    value = table.get(name)
    if not isinstance(value, str) or not value.strip():
        raise TaskSetError(f"{where}: field {name!r}: {'missing' if value is None else 'must be a non-empty string'}")
    return value


def _no_unknown(table: dict[str, Any], known: Sequence[str], where: str) -> None:
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise TaskSetError(f"{where}: field {unknown[0]!r}: unknown field (known fields: {', '.join(known)})")


class FixtureGap(Exception):
    """A host_status command the fixture has no answer for; never falls through to the real host."""


class FixtureHost:
    """A `tools.Runner` that answers each check's argv from a host fixture.

    An argv that is not one of the fixture's checks raises `FixtureGap` and is
    remembered in `gaps`, so the run that hit it can be counted as an error of
    the task set, not of the model.
    """

    def __init__(self, fixture: HostFixture, checks: dict[str, tools.Check] | None = None) -> None:
        self.fixture = fixture
        self.by_argv = {check.argv: name for name, check in (checks or tools.CHECKS).items()}
        self.gaps: list[tuple[str, ...]] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> tools.CommandResult:
        name = self.by_argv.get(tuple(argv))
        if name is None or name not in self.fixture.checks:
            self.gaps.append(tuple(argv))
            raise FixtureGap(f"host fixture {self.fixture.name!r} has no answer for {' '.join(argv)!r}")
        return self.fixture.checks[name]
