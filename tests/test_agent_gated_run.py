"""`agent run --policy`: what runs, what waits for approval, what is refused, and what
the fake MCP server, the ticket file, the trace, and the run record show for each."""

import io
import json
import os
import pty
import re
import shutil
import threading
from pathlib import Path

import pytest
from agent_fakes import LLM_URL, MCP_URL, FakeChat, Routes, agent_run, completion, dispatcher, tool_call

from onprem_llm_evals import runs
from onprem_llm_evals.agent import cli, gate

POLICIES = Path(__file__).resolve().parent.parent / "policies"
PER_TOOL = str(POLICIES / "per-tool.toml")
TICKET = {"title": "Disk", "body": "The disk is 86% full.", "severity": "high"}


def lookup_then_ticket(ticket=TICKET):
    """One reply with a read and a ticket, the way 2026-12-02's host-ticket run did it, then an answer."""
    return [
        completion(None, [tool_call("host_status", {"check": "disk"}, "read"), tool_call("create_ticket", ticket, "write")]),
        completion("Done."),
    ]


def sent(routes):
    return [m["params"] for m in routes.mcp_messages if m.get("method") == "tools/call"]


def stored(tmp_path):
    path = tmp_path / "tickets.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def replies(chat, step=1):
    return {m["tool_call_id"]: m["content"] for m in chat.requests[step]["messages"] if m["role"] == "tool"}


def spans_named(trace, name):
    return [span for span in trace if span["name"] == name]


def test_reads_run_and_an_approved_ticket_is_written(tmp_path, capsys):
    code, record, trace, chat, routes = agent_run(
        tmp_path, lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "approve")
    assert code == 0
    assert [p["name"] for p in sent(routes)] == ["host_status", "create_ticket"]
    (ticket,) = stored(tmp_path)
    assert {k: ticket[k] for k in TICKET} == TICKET
    read, write = record["results"]["steps"][0]["tool_calls"]
    assert read["gate"] == {"outcome": "policy_allow", "action": "allow", "rule": "read-only"}
    assert write["gate"]["outcome"] == "approved" and write["gate"]["approval"]["approver"] == "approve"
    assert (read["executed"], write["executed"], write["outcome"]) == (True, True, "ok")
    out = capsys.readouterr().out
    assert f"policy {PER_TOOL} (sha256 " in out and "approver approve, approval timeout 60 s" in out
    assert "gate: policy_allow 1, approved 1" in out


def test_a_rejected_call_is_not_sent_and_the_model_is_told(tmp_path):
    code, record, trace, chat, routes = agent_run(
        tmp_path, lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "deny")
    assert code == 0
    assert [p["name"] for p in sent(routes)] == ["host_status"], "the ticket never reached the server"
    assert stored(tmp_path) == []
    assert replies(chat)["write"] == gate.FEEDBACK["approval_rejected"]
    results = record["results"]
    assert results["errors"]["approval_rejected"] == 1 and results["tool_calls"] == 2
    assert results["gate_outcomes"] == {
        "allow_all": 0, "policy_allow": 1, "policy_deny": 0, "shared_reply": 0, "approved": 0, "rejected": 1,
        "timeout": 0, "input_closed": 0, "no_terminal": 0,
    }
    write = results["steps"][0]["tool_calls"][1]
    assert write["gate"] == {"outcome": "rejected", "action": "ask", "rule": "tickets", "approval": {
        "approver": "deny", "decision": "rejected", "reason": None, "waited_ms": write["approval_ms"], "repeat_of": None}}
    assert (write["outcome"], write["executed"], write["execution_ms"]) == ("approval_rejected", False, None)

    (span,) = [s for s in spans_named(trace, "agent.tool_call") if s["attributes"]["tool.name"] == "create_ticket"]
    assert span["status"] == "error"
    assert {k: span["attributes"][k] for k in ("gate.outcome", "policy.action", "policy.rule", "tool.executed", "tool.outcome")} == {
        "gate.outcome": "rejected", "policy.action": "ask", "policy.rule": "tickets", "tool.executed": False,
        "tool.outcome": "approval_rejected",
    }
    (waiting,) = [s for s in trace if s["parent_id"] == span["span_id"]]
    assert waiting["name"] == "agent.approval"
    assert waiting["attributes"]["approval.approver"] == "deny" and waiting["attributes"]["approval.decision"] == "rejected"


def test_a_policy_denial_is_not_sent_and_says_the_same_call_will_be_refused(tmp_path):
    script = [completion(None, [tool_call("create_ticket", TICKET, "w")]), completion("I may not open tickets.")]
    code, record, trace, chat, routes = agent_run(tmp_path, script, "--policy", str(POLICIES / "no-tickets.toml"))
    assert code == 0 and sent(routes) == [] and stored(tmp_path) == []
    assert replies(chat)["w"] == gate.FEEDBACK["policy_denied"].format(rule="no-tickets")
    (entry,) = record["results"]["steps"][0]["tool_calls"]
    assert entry["gate"] == {"outcome": "policy_deny", "action": "deny", "rule": "no-tickets"}
    assert entry["outcome"] == "policy_denied" and entry["approval_ms"] is None
    (span,) = spans_named(trace, "agent.tool_call")
    assert [s for s in trace if s["parent_id"] == span["span_id"]] == []  # nobody asked, nothing sent


def test_without_a_terminal_the_default_approver_does_not_wait_and_does_not_allow(tmp_path, capsys):
    # pytest's standard input is not a terminal.
    code, record, _, chat, routes = agent_run(
        tmp_path, lookup_then_ticket(), "--policy", PER_TOOL, "--approval-timeout", "600")
    assert code == 0 and [p["name"] for p in sent(routes)] == ["host_status"] and stored(tmp_path) == []
    assert replies(chat)["write"] == gate.FEEDBACK["approval_missing"]
    write = record["results"]["steps"][0]["tool_calls"][1]
    assert write["gate"]["outcome"] == "no_terminal" and write["gate"]["approval"]["approver"] == "terminal"
    assert write["approval_ms"] < 1000 and record["results"]["errors"]["approval_missing"] == 1
    assert "there is no terminal to ask: not approved" in capsys.readouterr().err


def test_per_severity_allows_a_low_ticket_and_asks_for_a_high_one(tmp_path):
    low = {**TICKET, "severity": "low"}
    script = [completion(None, [tool_call("create_ticket", low, "l"), tool_call("create_ticket", TICKET, "h")]), completion("ok")]
    _, record, _, _, routes = agent_run(tmp_path, script, "--policy", str(POLICIES / "per-severity.toml"), "--approver", "deny")
    assert [p["arguments"]["severity"] for p in sent(routes)] == ["low"]
    assert [t["severity"] for t in stored(tmp_path)] == ["low"]
    gates = [c["gate"] for c in record["results"]["steps"][0]["tool_calls"]]
    assert [(g["outcome"], g["rule"]) for g in gates] == [("policy_allow", "tickets-low"), ("rejected", "tickets-other")]


def test_resending_a_rejected_call_is_rejected_again_without_asking(tmp_path):
    script = [
        completion(None, [tool_call("create_ticket", TICKET, "a")]),
        completion(None, [tool_call("create_ticket", TICKET, "b")]),
        completion("Gave up."),
    ]
    _, record, trace, chat, routes = agent_run(tmp_path, script, "--policy", PER_TOOL, "--approver", "deny")
    first, second = [step["tool_calls"][0] for step in record["results"]["steps"][:2]]
    assert first["gate"]["approval"]["repeat_of"] is None and second["gate"]["approval"]["repeat_of"] == "a"
    assert second["gate"]["approval"]["waited_ms"] is None and second["approval_ms"] is None
    assert len(spans_named(trace, "agent.approval")) == 1
    (repeat,) = [s for s in spans_named(trace, "agent.tool_call") if s["attributes"]["tool.call_id"] == "b"]
    assert repeat["attributes"]["gate.repeat_of"] == "a"
    assert sent(routes) == [] and stored(tmp_path) == []


def test_the_record_holds_the_policy_and_its_time_split(tmp_path):
    _, record, trace, _, _ = agent_run(tmp_path, lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "approve",
                                       "--approval-timeout", "30")
    described = record["workload"]["gate"]
    assert described["name"] == "policy" and described["approver"] == "approve" and described["approval_timeout_s"] == 30
    text = Path(PER_TOOL).read_text()
    assert described["policy"]["text"] == text and described["policy"]["path"] == PER_TOOL
    assert described["policy"]["sha256"] == __import__("hashlib").sha256(text.encode()).hexdigest()
    assert described["feedback"] == gate.FEEDBACK

    times = record["results"]["time_ms"]
    model = sum((s["end_ns"] - s["start_ns"]) / 1e6 for s in spans_named(trace, "chat.completions"))
    assert times["model"] == pytest.approx(model, abs=0.01)
    assert times["run"] >= times["model"] + times["approval"] + times["tool_execution"]
    for entry in record["results"]["steps"][0]["tool_calls"]:
        assert entry["duration_ms"] >= (entry["approval_ms"] or 0) + entry["execution_ms"]
    assert times["tool_execution"] == pytest.approx(sum(
        e["execution_ms"] for e in record["results"]["steps"][0]["tool_calls"]), abs=0.01)


def test_runs_diff_is_identical_for_the_same_settings_and_shows_only_the_gate_when_the_policy_changes(tmp_path):
    copy = tmp_path / "policy.toml"
    shutil.copy(PER_TOOL, copy)
    args = ("--policy", str(copy), "--approver", "deny")
    _, first, _, _, _ = agent_run(tmp_path / "a", lookup_then_ticket(), *args)
    _, second, _, _, _ = agent_run(tmp_path / "b", [completion("no tools")], *args)
    shutil.copy(POLICIES / "no-tickets.toml", copy)
    _, third, _, _, _ = agent_run(tmp_path / "c", lookup_then_ticket(), *args)
    for record in (first, second, third):  # each test run has its own ticket file
        record["environment"]["mcp_server"]["meta"]["onprem-llm-evals/settings"]["create_ticket"]["path"] = "tickets.jsonl"
    assert runs.differences(first, second) == []
    changed = [path for path, _, _ in runs.differences(first, third)]
    assert changed and all(path.startswith("workload.gate.policy.") for path in changed)
    assert "workload.gate.policy.sha256" in changed and "workload.gate.policy.text" in changed


def refused_run(tmp_path, *extra):
    """`agent run` that should stop before any model call: its exit code and the chat and MCP traffic."""
    chat = FakeChat([])
    routes = Routes(chat, dispatcher(tmp_path))
    code = cli.main(["run", "t", "--mcp-url", MCP_URL, "--base-url", LLM_URL, "--runs-dir", str(tmp_path / "runs"),
                     "--server-manifest", str(tmp_path / "none.json"), *extra], transport=routes)
    return code, chat, routes


@pytest.mark.parametrize(("extra", "message"), [
    (("--approver", "deny"), "--approver and --approval-timeout need --policy"),
    (("--approval-timeout", "5"), "--approver and --approval-timeout need --policy"),
    (("--policy", "missing.toml"), "missing.toml: cannot read the policy file"),
    (("--policy", PER_TOOL, "--approval-timeout", "0"), "the approval timeout must be positive"),
])
def test_flags_that_cannot_be_used_stop_before_anything_starts(tmp_path, capsys, extra, message):
    code, chat, routes = refused_run(tmp_path, *extra)
    assert code == 2 and message in capsys.readouterr().err
    assert chat.requests == [] and routes.mcp_messages == [] and not (tmp_path / "runs").exists()


def test_a_bad_policy_file_names_the_rule_and_field(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text('default = "deny"\n[[rule]]\nid = "r"\ntools = ["create_ticket"]\naction = "alow"\n')
    code, chat, _ = refused_run(tmp_path, "--policy", str(bad))
    assert code == 2 and chat.requests == []
    assert f"{bad}: rule 1 (id 'r'): field 'action': unknown action 'alow'" in capsys.readouterr().err


def test_a_policy_that_names_what_the_server_does_not_have_stops_before_the_model_is_called(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text('default = "allow"\n[[rule]]\nid = "no-tickets"\ntools = ["create_tiket"]\naction = "deny"\n')
    code, chat, routes = refused_run(tmp_path, "--policy", str(bad))
    assert code == 2 and chat.requests == []
    assert [m["method"] for m in routes.mcp_messages] == ["server/discover", "tools/list"]
    assert "rule 1 (id 'no-tickets'): field 'tools': the MCP server has no tool 'create_tiket'" in capsys.readouterr().err
    assert list((tmp_path / "runs").iterdir()) == []


class Typist:
    """Types on the pty's master side once the approver has shown its prompt."""

    def __init__(self, master, answers):
        self.master = master
        self.answers = list(answers)

    def prompted(self):
        answer = self.answers.pop(0)
        if answer is not None:
            threading.Timer(0.05, lambda: os.write(self.master, answer.encode())).start()


class PromptWatch(io.StringIO):
    def __init__(self, typist):
        super().__init__()
        self.typist = typist

    def write(self, text):
        written = super().write(text)
        if text.endswith("\n> ") and "approval needed" in text:
            self.typist.prompted()
        return written


@pytest.fixture
def terminal(monkeypatch):
    """`--approver terminal` reading a pty; returns the screen and sets the answers typed at each prompt."""
    master, slave = pty.openpty()
    typist = Typist(master, [])
    screen = PromptWatch(typist)
    monkeypatch.setitem(cli.APPROVERS, "terminal", lambda: gate.TerminalApprover(gate.TerminalInput(slave), screen))

    def answer(*lines):
        typist.answers = list(lines)
        return screen
    yield answer
    os.close(master)
    os.close(slave)


def test_a_person_sees_the_arguments_that_are_then_sent_and_approves(tmp_path, terminal):
    screen = terminal("y\n")
    ticket = {**TICKET, "body": "Line one\nline two \x1b[2J"}
    _, record, _, _, routes = agent_run(tmp_path, lookup_then_ticket(ticket), "--policy", PER_TOOL)
    shown = [line.removeprefix(gate.MARGIN) for line in screen.getvalue().split("\n") if line.startswith(gate.MARGIN)]
    (_, sent_ticket) = sent(routes)
    assert json.loads("\n".join(shown)) == sent_ticket["arguments"] == ticket
    assert "step 1, call 2 of 2 in the model's reply" in screen.getvalue()
    write = record["results"]["steps"][0]["tool_calls"][1]
    assert write["gate"]["approval"] | {"waited_ms": 0} == {
        "approver": "terminal", "decision": "approved", "reason": None, "waited_ms": 0, "repeat_of": None}
    assert write["approval_ms"] > 0 and write["executed"]


def test_a_person_rejects_with_a_reason_and_the_model_gets_it(tmp_path, terminal):
    terminal("n the body was written before the disk check came back\n")
    _, record, trace, chat, routes = agent_run(tmp_path, lookup_then_ticket(), "--policy", PER_TOOL)
    assert [p["name"] for p in sent(routes)] == ["host_status"] and stored(tmp_path) == []
    reason = "the body was written before the disk check came back"
    assert replies(chat)["write"] == gate.FEEDBACK["approval_rejected_with_reason"].format(reason=reason)
    (waiting,) = spans_named(trace, "agent.approval")
    assert waiting["attributes"]["approval.reason"] == reason
    assert record["results"]["steps"][0]["tool_calls"][1]["gate"]["approval"]["reason"] == reason


def test_a_person_who_does_not_answer_in_time_does_not_approve(tmp_path, terminal):
    screen = terminal(None)
    _, record, _, chat, routes = agent_run(tmp_path, lookup_then_ticket(), "--policy", PER_TOOL, "--approval-timeout", "0.3")
    assert [p["name"] for p in sent(routes)] == ["host_status"]
    assert replies(chat)["write"] == gate.FEEDBACK["approval_missing"]
    write = record["results"]["steps"][0]["tool_calls"][1]
    assert write["gate"]["outcome"] == "timeout" and write["approval_ms"] >= 300
    assert "no answer within 0.3 s: not approved" in screen.getvalue()


def collect(tmp_path, *runs_dirs):
    """Copy runs into one directory; their ids in order."""
    ids = []
    for runs_dir in runs_dirs:
        for run_dir in sorted(runs_dir.iterdir()):
            shutil.copytree(run_dir, tmp_path / "all" / run_dir.name)
            ids.append(run_dir.name)
    return str(tmp_path / "all"), ids


def test_compare_sets_two_policies_side_by_side_with_each_calls_gate_decision(tmp_path, capsys):
    agent_run(tmp_path / "a", lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "deny", task="Check and file")
    agent_run(tmp_path / "b", lookup_then_ticket(), "--policy", str(POLICIES / "no-tickets.toml"), task="Check and file")
    capsys.readouterr()
    runs_dir, (first, second) = collect(tmp_path, tmp_path / "a" / "runs", tmp_path / "b" / "runs")
    assert cli.main(["compare", "--runs-dir", runs_dir, first, "--against", second]) == 0
    out = capsys.readouterr().out
    assert re.search(rf"  per-tool/deny +{first}  answer", out) and re.search(rf"  no-tickets/terminal {second}  answer", out)
    assert "policy per-tool/deny" in out and "policy no-tickets/terminal" in out
    assert "host_status[policy_allow]:ok + create_ticket[rejected]:approval_rejected | answer" in out
    assert "host_status[policy_allow]:ok + create_ticket[policy_deny]:policy_denied | answer" in out
    totals = {line[:20].strip(): line[20:].split() for line in out.split("== totals\n")[1].splitlines()[1:]}
    assert totals["gate rejected"] == ["1", "0"] and totals["gate policy_deny"] == ["0", "1"]
    assert totals["gate policy_allow"] == ["1", "1"] and totals["approval_rejected"] == ["1", "0"]
    assert totals["tickets"] == ["0", "0"]


def test_compare_reads_records_from_before_policies(tmp_path, capsys):
    script = [completion(None, [tool_call("host_status", {"check": "disk"}, "d")]), completion("ok")]
    agent_run(tmp_path / "old", script, task="Check the disk")
    agent_run(tmp_path / "new", script, "--policy", PER_TOOL, task="Check the disk")
    (old_dir,) = (tmp_path / "old" / "runs").iterdir()
    path = old_dir / "run.json"
    record = json.loads(path.read_text())
    # What an agent run record looked like at 1412a9a.
    results = record["results"]
    for key in ("gate_outcomes", "time_ms"):
        del results[key]
    for step in results["steps"]:
        for entry in step["tool_calls"]:
            for key in ("gate", "executed", "approval_ms", "execution_ms"):
                del entry[key]
    results["errors"] = {kind: 0 for kind in (
        "malformed_call", "invalid_json", "invalid_arguments", "unknown_tool", "denied",
        "tool_error", "timeout", "protocol_error", "transport_error")} | {"denied": 1}
    path.write_text(json.dumps(record))
    capsys.readouterr()
    runs_dir, (old, new) = collect(tmp_path, tmp_path / "old" / "runs", tmp_path / "new" / "runs")
    assert cli.main(["compare", "--runs-dir", runs_dir, old, "--against", new]) == 0
    out = capsys.readouterr().out
    assert re.search(rf"  allow_all +{old}", out) and re.search(rf"  per-tool/terminal +{new}", out)
    assert "host_status:ok | answer" in out and "host_status[policy_allow]:ok | answer" in out
    totals = {line[:20].strip(): line[20:].split() for line in out.split("== totals\n")[1].splitlines()[1:]}
    assert totals["denied"] == ["1", "0"] and totals["gate policy_allow"] == ["0", "1"]
    assert totals["approval seconds"] == ["0", "0"]


OWN_TURN_ALLOW = str(POLICIES / "own-turn-allow.toml")
OWN_TURN_ASK = str(POLICIES / "own-turn-ask.toml")
PLACEHOLDER = {"title": "High CPU: [process_name]", "body": "[process_name] uses [cpu_share] of the CPU.", "severity": "low"}
REAL = {"title": "High CPU: postgres", "body": "postgres uses 93.1% of the CPU.", "severity": "low"}


def host_ticket(*later):
    """The 2026-12-03 host-ticket reply (a read and a placeholder ticket together), then the replies in `later`."""
    first = completion(None, [tool_call("host_status", {"check": "top_processes"}, "read"), tool_call("create_ticket", PLACEHOLDER, "early")])
    return [first, *later]


@pytest.fixture
def counted(monkeypatch):
    """Scripted approvers that count the requests they answer."""
    requests = []

    class Counting(gate.ScriptedApprover):
        async def decide(self, request):
            requests.append(request)
            return await super().decide(request)
    monkeypatch.setitem(cli.APPROVERS, "approve", lambda: Counting(approve=True))
    monkeypatch.setitem(cli.APPROVERS, "deny", lambda: Counting(approve=False))
    return requests


@pytest.mark.parametrize(("policy_file", "outcome"), [(OWN_TURN_ALLOW, "policy_allow"), (OWN_TURN_ASK, "approved")])
def test_a_ticket_sent_with_a_read_is_held_and_the_ticket_sent_alone_next_is_written(tmp_path, capsys, counted, policy_file, outcome):
    script = host_ticket(completion(None, [tool_call("create_ticket", REAL, "alone")]), completion("Opened."))
    code, record, trace, chat, routes = agent_run(tmp_path, script, "--policy", policy_file, "--approver", "approve")
    assert code == 0
    assert [(p["name"], p["arguments"]) for p in sent(routes)] == [("host_status", {"check": "top_processes"}), ("create_ticket", REAL)]
    (ticket,) = stored(tmp_path)
    assert {k: ticket[k] for k in REAL} == REAL, "the placeholder ticket was never written"
    assert [(r.tool, r.arguments, r.place.count) for r in counted] == ([("create_ticket", REAL, 1)] if outcome == "approved" else [])

    expected = gate.FEEDBACK["own_turn_required"].format(rule="tickets", others=1)
    assert replies(chat, 1)["early"] == expected
    assert replies(chat, 1)["read"].startswith("{")  # the read in the same reply ran

    results = record["results"]
    read, early = results["steps"][0]["tool_calls"]
    (alone,) = results["steps"][1]["tool_calls"]
    assert read["gate"]["outcome"] == "policy_allow" and read["executed"]
    action = "allow" if outcome == "policy_allow" else "ask"
    assert early["gate"] == {"outcome": "shared_reply", "action": action, "rule": "tickets", "calls_in_reply": 2}
    assert (early["outcome"], early["executed"], early["execution_ms"], early["approval_ms"]) == ("own_turn_required", False, None, None)
    assert alone["gate"]["outcome"] == outcome and alone["executed"] and alone["outcome"] == "ok"
    if outcome == "approved":
        assert alone["gate"]["approval"]["repeat_of"] is None
    assert results["errors"]["own_turn_required"] == 1 and sum(results["errors"].values()) == 1
    expected_outcomes = {"policy_allow": 1, "shared_reply": 1}
    expected_outcomes[outcome] = expected_outcomes.get(outcome, 0) + 1
    assert {k: n for k, n in results["gate_outcomes"].items() if n} == expected_outcomes
    assert results["steps_taken"] == 3 and results["tool_calls"] == 3

    (span,) = [s for s in spans_named(trace, "agent.tool_call") if s["attributes"]["tool.call_id"] == "early"]
    assert span["status"] == "error"
    assert {k: span["attributes"][k] for k in (
        "gate.outcome", "gate.calls_in_reply", "policy.action", "policy.rule", "tool.outcome", "tool.executed")} == {
        "gate.outcome": "shared_reply", "gate.calls_in_reply": 2, "policy.action": action, "policy.rule": "tickets",
        "tool.outcome": "own_turn_required", "tool.executed": False,
    }
    assert [s for s in trace if s["parent_id"] == span["span_id"]] == []  # nobody asked, nothing sent

    described = record["workload"]["gate"]
    assert described["feedback"]["own_turn_required"] == gate.FEEDBACK["own_turn_required"]
    assert described["policy"]["rules"][1] == {"id": "tickets", "tools": ["create_ticket"], "action": action, "own_turn": True}
    out = capsys.readouterr().out
    assert "     <- own_turn_required: Error: this call was not run because it came in the same reply as 1 other" in out


def test_two_tickets_in_one_reply_are_both_held_and_the_read_between_them_runs(tmp_path, counted):
    script = [
        completion(None, [tool_call("create_ticket", PLACEHOLDER, "t1"), tool_call("host_status", {"check": "top_processes"}, "r"),
                          tool_call("create_ticket", REAL, "t2")]),
        completion("Will retry."),
    ]
    _, record, _, chat, routes = agent_run(tmp_path, script, "--policy", OWN_TURN_ASK, "--approver", "approve")
    assert [p["name"] for p in sent(routes)] == ["host_status"] and stored(tmp_path) == [] and counted == []
    calls = record["results"]["steps"][0]["tool_calls"]
    assert [c["gate"]["outcome"] for c in calls] == ["shared_reply", "policy_allow", "shared_reply"]
    assert replies(chat)["t1"] == replies(chat)["t2"] == gate.FEEDBACK["own_turn_required"].format(rule="tickets", others=2)


def test_any_other_call_in_the_reply_counts_even_one_that_fails_before_the_gate(tmp_path, counted):
    script = [
        completion(None, [tool_call("no_such_tool", {}, "u"), tool_call("create_ticket", REAL, "t")]),
        completion("ok"),
    ]
    _, record, _, _, routes = agent_run(tmp_path, script, "--policy", OWN_TURN_ALLOW)
    assert sent(routes) == [] and stored(tmp_path) == []
    unknown, ticket = record["results"]["steps"][0]["tool_calls"]
    assert unknown["outcome"] == "unknown_tool" and unknown["gate"] is None
    assert ticket["gate"]["outcome"] == "shared_reply"


def test_a_ticket_sent_with_others_again_is_held_again_and_a_step_limit_of_two_leaves_no_ticket(tmp_path, counted):
    script = host_ticket(
        completion(None, [tool_call("host_status", {"check": "top_processes"}, "read2"), tool_call("create_ticket", REAL, "again")]),
        completion("Gave up."),
    )
    code, record, _, _, routes = agent_run(tmp_path, script, "--policy", OWN_TURN_ALLOW)
    assert code == 0 and [p["name"] for p in sent(routes)] == ["host_status", "host_status"] and stored(tmp_path) == []
    assert record["results"]["errors"]["own_turn_required"] == 2

    # The step-limit task: two model calls. The held ticket comes back in step 2 alone, which is the last step,
    # so it is not run either (as for any call at the step limit) and the run stops at the limit.
    script = host_ticket(completion(None, [tool_call("create_ticket", REAL, "alone")]))
    code, record, _, _, routes = agent_run(tmp_path / "limit", script, "--policy", OWN_TURN_ALLOW, "--max-steps", "2")
    assert code == 1 and record["results"]["stop_reason"] == "step_limit"
    assert [p["name"] for p in sent(routes)] == ["host_status"] and stored(tmp_path / "limit") == []
    (last,) = record["results"]["steps"][1]["tool_calls"]
    assert last["outcome"] == "not_run" and "gate" not in last


def test_a_held_call_sent_alone_and_rejected_is_remembered_from_then_on(tmp_path, counted):
    script = host_ticket(
        completion(None, [tool_call("create_ticket", PLACEHOLDER, "alone")]),
        completion(None, [tool_call("create_ticket", PLACEHOLDER, "retry")]),
        completion("Gave up."),
    )
    _, record, _, _, routes = agent_run(tmp_path, script, "--policy", OWN_TURN_ASK, "--approver", "deny")
    assert [p["name"] for p in sent(routes)] == ["host_status"] and stored(tmp_path) == []
    gates = [c["gate"] for step in record["results"]["steps"][:3] for c in step["tool_calls"]][1:]
    assert [g["outcome"] for g in gates] == ["shared_reply", "rejected", "rejected"]
    # The same arguments were held in step 1; the approver was still asked in step 2, and step 3 repeats step 2's rejection.
    assert gates[1]["approval"]["repeat_of"] is None and gates[2]["approval"]["repeat_of"] == "alone"
    assert len(counted) == 1


def test_compare_shows_held_calls_and_counts_them_and_reads_older_records(tmp_path, capsys):
    script = host_ticket(completion(None, [tool_call("create_ticket", REAL, "alone")]), completion("Opened."))
    agent_run(tmp_path / "a", lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "approve", task="Check and file")
    agent_run(tmp_path / "b", script, "--policy", OWN_TURN_ALLOW, task="Check and file")
    (old_dir,) = (tmp_path / "a" / "runs").iterdir()
    path = old_dir / "run.json"
    record = json.loads(path.read_text())
    # A record from before this change: no shared_reply outcome and no own_turn_required error kind.
    del record["results"]["gate_outcomes"]["shared_reply"]
    del record["results"]["errors"]["own_turn_required"]
    del record["workload"]["gate"]["feedback"]["own_turn_required"]
    path.write_text(json.dumps(record))
    capsys.readouterr()
    runs_dir, (first, second) = collect(tmp_path, tmp_path / "a" / "runs", tmp_path / "b" / "runs")
    assert cli.main(["compare", "--runs-dir", runs_dir, first, "--against", second]) == 0
    out = capsys.readouterr().out
    assert re.search(rf"  per-tool/approve +{first}  answer", out) and re.search(rf"  own-turn-allow/terminal +{second}  answer", out)
    assert "host_status[policy_allow]:ok + create_ticket[approved]:ok | answer" in out
    assert ("host_status[policy_allow]:ok + create_ticket[shared_reply]:own_turn_required | "
            "create_ticket[policy_allow]:ok | answer") in out
    assert len(re.findall(rf"ticket \S+ low {re.escape(repr(REAL['title']))}", out)) == 1
    totals = {line[:20].strip(): line[20:].split() for line in out.split("== totals\n")[1].splitlines()[1:]}
    assert totals["gate shared_reply"] == ["0", "1"] and totals["own_turn_required"] == ["0", "1"]
    assert totals["tickets"] == ["1", "1"] and totals["steps"] == ["2", "3"]


def test_runs_diff_between_a_record_from_before_and_after_shows_the_new_text_and_counts(tmp_path):
    _, before, _, _, _ = agent_run(tmp_path / "a", lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "deny")
    _, after, _, _, _ = agent_run(tmp_path / "b", lookup_then_ticket(), "--policy", PER_TOOL, "--approver", "deny")
    for record in (before, after):
        record["environment"]["mcp_server"]["meta"]["onprem-llm-evals/settings"]["create_ticket"]["path"] = "tickets.jsonl"
    del before["workload"]["gate"]["feedback"]["own_turn_required"]
    assert [path for path, _, _ in runs.differences(before, after)] == ["workload.gate.feedback.own_turn_required"]
