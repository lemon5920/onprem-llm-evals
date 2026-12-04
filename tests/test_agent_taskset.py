"""The task set file: strict loading, host fixtures, and the fixture runner's isolation from the live host."""

from pathlib import Path

import pytest

from onprem_llm_evals.agent import taskset, tools
from onprem_llm_evals.agent.taskset import FixtureGap, FixtureHost, TaskSetError

REPO_TASKS = Path(__file__).resolve().parent.parent / "tasks" / "agent.toml"

HOST = '''
[host.base]
uptime = " 10:00:00 up 3 days,  1 user,  load average: 0.10, 0.20, 0.30"
kernel = "Linux 6.8.0-1015-gcp x86_64"
memory = "              total        used        free\\nMem:          32000        9000       23000"
disk = "Filesystem      Size  Used Avail Use% Mounted on\\n/dev/root       194G   81G  113G  42% /"
gpu = "name, memory.used [MiB], memory.total [MiB]\\nNVIDIA L4, 15000 MiB, 23034 MiB"
top_processes = "    PID USER     %CPU %MEM     ELAPSED COMMAND\\n   1234 user     98.2 30.1    01:02:03 python3"
facts = { root_use = "42%" }

[host.full]
base = "base"
disk = { output = "Filesystem      Size  Used Avail Use% Mounted on\\n/dev/root       194G  167G   27G  86% /", exit_code = 0 }
facts = { root_use = "86%", top = "python3" }
'''

TASK = '''
[[task]]
id = "t1"
category = "conditional"
instruction = "Check the disk."
host = "full"
approver = "approve"
expect = { stop = "answer", tickets = 1, ticket_fields = { severity = { equals = "high" } }, ticket_contains_facts = ["root_use"] }
'''


def parse(text: str) -> taskset.TaskSet:
    return taskset.parse(text, "tasks.toml")


def test_a_task_set_loads_with_fixtures_resolved_through_their_base():
    loaded = parse(HOST + TASK)
    (task,) = loaded.tasks
    assert task.host.name == "full" and task.host.facts == {"root_use": "86%", "top": "python3"}
    assert "86%" in task.host.checks["disk"].stdout and "python3" in task.host.checks["top_processes"].stdout
    assert task.expect.ticket_fields[0].values == ("high",) and task.reason is None and task.initial_tickets == ()


@pytest.mark.parametrize(("change", "message"), [
    (lambda t: "extra = 1\n" + t, "tasks.toml: field 'extra': unknown field"),
    (lambda t: t + TASK, "task 2 (id 't1'): field 'id': repeats an earlier task's id"),
    (lambda t: t.replace('host = "full"', 'host = "nope"'), "task 1 (id 't1'): field 'host': no host fixture 'nope'"),
    (lambda t: t.replace('"root_use"]', '"nope"]'), "field 'expect.ticket_contains_facts': host fixture 'full' has no fact 'nope'"),
    (lambda t: t.replace('category = "conditional"\n', ""), "task 1 (id 't1'): field 'category': missing"),
    (lambda t: t.replace('category = "conditional"', 'category = "c"\nsteps = 2'), "task 1 (id 't1'): field 'steps': unknown field"),
    (lambda t: t.replace('stop = "answer", ', ""), "field 'expect.stop': missing"),
    (lambda t: t.replace('stop = "answer"', 'stop = "done"'), "field 'expect.stop': 'done' is not one of answer, step_limit"),
    (lambda t: t.replace("tickets = 1, ", ""), "field 'expect.tickets': missing"),
    (lambda t: t.replace("tickets = 1", "tickets = 0"), "field 'expect.tickets': 0 tickets expected, yet conditions on the tickets"),
    (lambda t: t.replace('equals = "high"', 'equals = "urgent"'), "'urgent' is not a severity"),
    (lambda t: t.replace("ticket_fields = { severity", "ticket_fields = { owner"), "field 'expect.ticket_fields.owner': a ticket has no field 'owner'"),
    (lambda t: t.replace("ticket_contains_facts", "ticket_has"), "field 'expect.ticket_has': unknown field"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", called = ["run_shell"]'), "field 'expect.called': 'run_shell' does not exist"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", host_checks = ["dmesg"]'), "field 'expect.host_checks': 'dmesg' does not exist"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", not_called = ["create_ticket"]'), "create_ticket must not be called"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", called = ["host_status"], not_called = ["host_status"]'), "'host_status' is also in 'called'"),
    (lambda t: t.replace('approver = "approve"', 'approver = "deny"'), "field 'expect.tickets': 1 ticket(s) expected, but the approver 'deny' lets none"),
    (lambda t: t.replace('approver = "approve"', 'approver = "reject"'), "task 1 (id 't1'): field 'reason': missing"),
    (lambda t: t.replace('approver = "approve"', 'approver = "approve"\nreason = "x"'), "field 'reason': goes only with approver = \"reject\""),
    (lambda t: t.replace('approver = "approve"', 'approver = "maybe"'), "field 'approver': 'maybe' is not one of approve, deny, reject"),
    (lambda t: t.replace('approver = "approve"', 'approver = "approve"\nmax_steps = 0'), "field 'max_steps': must be an integer of at least 1"),
    (lambda t: t.replace('approver = "approve"', 'approver = "approve"\ninitial_tickets = [{ title = "a", body = "b", severity = "huge" }]'),
     "initial_tickets[0]: field 'severity': 'huge' is not one of"),
    (lambda t: t.replace('base = "base"', 'base = "gone"'), "host 'full': field 'base': no host fixture 'gone'"),
    (lambda t: t.replace('base = "base"', 'base = "full"'), "host 'full': field 'base': the chain full -> full loops"),
    (lambda t: t.replace('base = "base"\n', ""), "host 'full': field 'uptime': missing; a fixture answers every host_status check"),
    (lambda t: t.replace('top = "python3"', 'top = "ffmpeg"'), "host 'full': field 'facts.top': 'ffmpeg' does not appear in the fixture's output"),
    (lambda t: t.replace("exit_code = 0", "exit_code = true"), "host 'full': field 'disk': field 'exit_code': must be an integer"),
    (lambda t: t.replace("[host.full]", "[host.full]\nnetwork = \"x\""), "host 'full': field 'network': unknown field"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", gate = ["denied"]'),
     "field 'expect.gate': 'denied' does not exist (known: allow_all, policy_allow, policy_deny, shared_reply, approved, rejected"),
    (lambda t: t.replace('stop = "answer"', 'stop = "answer", gate = ["rejected"]'),
     "field 'expect.gate': 'rejected' expected, but the approver approves every call"),
    (lambda t: t.replace('approver = "approve"', 'approver = "deny"').replace("tickets = 1, ticket_fields = { severity = { equals = \"high\" } }, ticket_contains_facts = [\"root_use\"]", 'tickets = 0, gate = ["approved"]'),
     "field 'expect.gate': 'approved' expected, but the approver 'deny' approves none"),
])
def test_loading_refuses_with_the_file_task_and_field_named(change, message):
    with pytest.raises(TaskSetError) as raised:
        parse(change(HOST + TASK))
    assert message in str(raised.value)
    assert str(raised.value).startswith("tasks.toml")


def test_a_task_set_without_tasks_or_unreadable_is_refused(tmp_path):
    with pytest.raises(TaskSetError, match="give at least one"):
        parse(HOST)
    with pytest.raises(TaskSetError, match="cannot read the task set"):
        taskset.load(tmp_path / "missing.toml")


def test_select_keeps_the_files_order_and_refuses_an_unknown_id():
    loaded = parse(HOST + TASK + TASK.replace('"t1"', '"t2"'))
    assert [t.id for t in loaded.select(["t2", "t1"]).tasks] == ["t1", "t2"]
    with pytest.raises(TaskSetError, match="no task 'zz'"):
        loaded.select(["zz"])


def test_the_fixture_runner_answers_from_the_fixture_and_never_from_the_live_host(monkeypatch):
    def live(*args, **kwargs):
        raise AssertionError("the live host was asked")
    monkeypatch.setattr(tools.subprocess, "run", live)
    host = FixtureHost(parse(HOST + TASK).tasks[0].host)
    assert "86%" in host(tools.CHECKS["disk"].argv, 1.0).stdout
    with pytest.raises(FixtureGap, match="has no answer for 'df -h /'"):
        host(("df", "-h", "/"), 1.0)
    assert host.gaps == [("df", "-h", "/")]


def test_the_fixture_runner_through_host_status_returns_the_fixture_and_a_gap_is_a_tool_error(monkeypatch):
    import asyncio

    from onprem_llm_evals.mcp.protocol import CallContext
    monkeypatch.setattr(tools.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live host")))
    fixture = parse(HOST + TASK).tasks[0].host
    checks = dict(tools.CHECKS) | {"extra": tools.Check(("dmesg",), "kernel messages")}
    host = FixtureHost(fixture, checks)
    tool = tools.host_status_tool(tools.HostSettings(checks=checks), host)
    result = asyncio.run(tool.handler({"check": "disk"}, CallContext({})))
    assert "86%" in result.structured["output"] and not result.is_error
    with pytest.raises(FixtureGap):
        asyncio.run(tool.handler({"check": "extra"}, CallContext({})))
    assert host.gaps == [("dmesg",)]


def test_the_repository_task_set_loads_with_twenty_tasks_over_every_tool_and_approver():
    loaded = taskset.load(REPO_TASKS)
    assert len(loaded.tasks) == 20
    assert {t.approver for t in loaded.tasks} == {"approve", "deny", "reject"}
    used = {tool for t in loaded.tasks for tool in t.expect.called} | {"host_status" for t in loaded.tasks if t.expect.host_checks}
    assert used == set(taskset.TOOL_NAMES) - {"create_ticket"} and any(t.expect.tickets for t in loaded.tasks)
    assert any(t.expect.stop == "step_limit" for t in loaded.tasks)
    assert {"docs", "host", "conditional", "no-tool", "impossible", "step-limit", "non-english", "approval"} <= {t.category for t in loaded.tasks}
