"""The gate's decisions, the scripted approvers, and the terminal approver driven through a pty."""

import asyncio
import io
import json
import os
import pty
import select
import threading
import time

import pytest

from onprem_llm_evals.agent import gate, policy
from onprem_llm_evals.agent.gate import (
    Approve, ApprovalRequest, Asked, CallPlace, InputClosed, NoTerminal, PolicyAllowed, PolicyDenied, Reject,
    ScriptedApprover, SharedReply, TerminalApprover, TerminalInput, TimedOut,
)
from onprem_llm_evals.trace import Tracer

POLICY = policy.parse("""
default = "deny"

[[rule]]
id = "reads"
tools = ["host_status"]
action = "allow"

[[rule]]
id = "tickets"
tools = ["create_ticket"]
action = "ask"
""", "p.toml")
TICKET = {"title": "Disk", "body": "The disk is 86% full.", "severity": "high"}


def request(arguments=None, timeout_s=5.0):
    return ApprovalRequest("create_ticket", arguments or TICKET, "tickets", CallPlace("c1", 1, 2, 2), timeout_s)


@pytest.fixture
def terminal():
    """A pty: the approver reads the slave side; the test types on the master side."""
    master, slave = pty.openpty()
    yield master, TerminalInput(slave)
    os.close(master)
    os.close(slave)


def type_later(master, text, delay):
    timer = threading.Timer(delay, lambda: os.write(master, text.encode()))
    timer.start()
    return timer


def wait_queued(fd):
    """Until the pty has a line ready to read on the slave side."""
    ready, _, _ = select.select([fd], [], [], 2.0)
    assert ready, "the typed line did not reach the terminal"


def decide(approver, req):
    return asyncio.run(approver.decide(req))


class Recorder:
    name = "recorder"

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    async def decide(self, req):
        self.requests.append(req)
        return self.answers.pop(0)


def check(g, tool, arguments, call_id="c1", count=1):
    async def run():
        tracer = Tracer()
        with tracer.span("agent.tool_call") as span:
            decision = await g.check(tool, arguments, CallPlace(call_id, 1, 1, count), tracer, span)
        return decision, tracer.spans
    return asyncio.run(run())


def test_allow_and_deny_never_reach_the_approver():
    approver = Recorder([])
    g = gate.PolicyGate(POLICY, approver)
    decision, spans = check(g, "host_status", {"check": "disk"})
    assert decision == PolicyAllowed("reads") and gate.runs(decision)
    decision, _ = check(g, "search_docs", {"query": "q"})
    assert decision == PolicyDenied("default") and not gate.runs(decision)
    assert gate.blocked(decision) == ("policy_denied", gate.FEEDBACK["policy_denied"].format(rule="default"))
    assert approver.requests == [] and [s.name for s in spans] == ["agent.tool_call"]


def test_ask_waits_for_the_approver_in_a_child_span_and_hands_it_the_arguments_to_be_sent():
    approver = Recorder([Approve()])
    decision, spans = check(gate.PolicyGate(POLICY, approver, timeout_s=7), "create_ticket", TICKET)
    assert isinstance(decision, Asked) and decision.answer == Approve() and gate.runs(decision)
    assert decision.outcome == "approved" and decision.approver == "recorder" and decision.waited_ms >= 0
    (req,) = approver.requests
    assert req.arguments is TICKET and req.rule == "tickets" and req.timeout_s == 7
    parent, waiting = spans
    assert waiting.name == "agent.approval" and waiting.parent_id == parent.span_id
    assert waiting.attributes == {
        "approval.approver": "recorder", "approval.timeout_s": 7, "policy.rule": "tickets",
        "approval.decision": "approved", "approval.reason": None,
    }


@pytest.mark.parametrize(("answer", "kind", "text"), [
    (Reject(), "approval_rejected", gate.FEEDBACK["approval_rejected"]),
    (Reject("not until the search is back"), "approval_rejected",
     gate.FEEDBACK["approval_rejected_with_reason"].format(reason="not until the search is back")),
    (TimedOut(), "approval_missing", gate.FEEDBACK["approval_missing"]),
    (InputClosed(), "approval_missing", gate.FEEDBACK["approval_missing"]),
    (NoTerminal(), "approval_missing", gate.FEEDBACK["approval_missing"]),
])
def test_every_answer_but_approve_blocks_the_call_with_its_own_text(answer, kind, text):
    decision, _ = check(gate.PolicyGate(POLICY, Recorder([answer])), "create_ticket", TICKET)
    assert not gate.runs(decision) and gate.blocked(decision) == (kind, text)
    assert gate.describe_decision(decision)["approval"]["decision"] == answer.kind


def test_the_feedback_texts_differ():
    texts = [gate.FEEDBACK[k] for k in ("policy_denied", "approval_rejected", "approval_missing", "own_turn_required")]
    assert len(set(texts)) == 4


OWN_TURN = policy.parse("""
default = "deny"

[[rule]]
id = "reads"
tools = ["host_status"]
action = "allow"

[[rule]]
id = "tickets"
tools = ["create_ticket"]
action = "ask"
own_turn = true
""", "own.toml")


def test_a_call_that_must_be_alone_but_shares_its_reply_is_held_without_asking():
    approver = Recorder([])
    decision, spans = check(gate.PolicyGate(OWN_TURN, approver), "create_ticket", TICKET, count=2)
    assert decision == SharedReply("tickets", policy.Action.ASK, 2) and decision.outcome == "shared_reply"
    assert not gate.runs(decision) and approver.requests == [] and [s.name for s in spans] == ["agent.tool_call"]
    kind, text = gate.blocked(decision)
    assert kind == "own_turn_required"
    assert text == gate.FEEDBACK["own_turn_required"].format(rule="tickets", others=1)
    assert "1 other tool call(s)" in text and "send this call again on its own" in text
    assert gate.describe_decision(decision) == {"outcome": "shared_reply", "action": "ask", "rule": "tickets", "calls_in_reply": 2}


def test_the_own_turn_text_does_not_say_the_call_will_be_refused_again():
    text = gate.FEEDBACK["own_turn_required"]
    assert "again without asking" not in text and "will be refused" not in text and "will be rejected" not in text


def test_a_held_call_is_not_remembered_and_is_decided_by_its_action_when_it_comes_alone():
    approver = Recorder([Reject(), Approve()])
    g = gate.PolicyGate(OWN_TURN, approver)
    held, _ = check(g, "create_ticket", TICKET, "a", count=3)
    assert isinstance(held, SharedReply) and approver.requests == []
    alone, spans = check(g, "create_ticket", TICKET, "b", count=1)
    assert alone == Asked("tickets", "recorder", Reject(), waited_ms=alone.waited_ms)  # asked, not a repeat of "a"
    assert [s.name for s in spans] == ["agent.tool_call", "agent.approval"]
    # After a rejection, the same call sent with others is held again (the own-turn check comes first),
    # and sent alone it is rejected again without asking.
    assert isinstance(check(g, "create_ticket", TICKET, "c", count=2)[0], SharedReply)
    again, _ = check(g, "create_ticket", TICKET, "d", count=1)
    assert again.repeat_of == "b" and len(approver.requests) == 1


def test_calls_the_own_turn_rule_does_not_match_are_decided_as_before_in_a_shared_reply():
    approver = Recorder([])
    g = gate.PolicyGate(OWN_TURN, approver)
    assert check(g, "host_status", {"check": "top_processes"}, count=2)[0] == PolicyAllowed("reads")
    assert check(g, "search_docs", {"query": "q"}, count=2)[0] == PolicyDenied("default")


def test_an_identical_call_after_a_rejection_is_rejected_again_without_asking():
    approver = Recorder([Reject("wrong body"), Approve(), TimedOut(), Approve()])
    g = gate.PolicyGate(POLICY, approver)
    first, _ = check(g, "create_ticket", TICKET, "a")
    again, spans = check(g, "create_ticket", dict(reversed(TICKET.items())), "b")  # same arguments, other order
    assert again == Asked("tickets", "recorder", Reject("wrong body"), waited_ms=None, repeat_of="a")
    assert [s.name for s in spans] == ["agent.tool_call"] and len(approver.requests) == 1
    other, _ = check(g, "create_ticket", {**TICKET, "body": "fixed"}, "c")
    assert other.answer == Approve()
    # Only a rejection is remembered: after no answer, the same call is asked again.
    late = {**TICKET, "severity": "critical"}
    assert check(g, "create_ticket", late, "d")[0].answer == TimedOut()
    assert check(g, "create_ticket", late, "e")[0].answer == Approve()


def test_allow_all_is_unchecked():
    decision, _ = check(gate.AllowAll(), "create_ticket", TICKET)
    assert decision == gate.Unchecked() and gate.runs(decision)
    assert gate.describe_decision(decision) == {"outcome": "allow_all"}
    assert gate.AllowAll().describe() == {"name": "allow_all"}


def test_scripted_approvers_answer_at_once_and_name_themselves():
    for approve, name, answer in ((True, "approve", Approve()), (False, "deny", Reject())):
        approver = ScriptedApprover(approve)
        decision, _ = check(gate.PolicyGate(POLICY, approver), "create_ticket", TICKET)
        assert (approver.name, decision.approver, decision.answer) == (name, name, answer)
        assert gate.describe_decision(decision)["approval"] == {
            "approver": name, "decision": answer.kind, "reason": None, "waited_ms": decision.waited_ms, "repeat_of": None,
        }


def test_a_scripted_rejection_with_a_reason_gives_the_model_the_reason_and_names_itself_reject():
    approver = ScriptedApprover(False, "Tickets are frozen this week.")
    decision, _ = check(gate.PolicyGate(POLICY, approver), "create_ticket", TICKET)
    assert (approver.name, decision.answer) == ("reject", Reject("Tickets are frozen this week."))
    assert gate.describe_decision(decision)["approval"]["reason"] == "Tickets are frozen this week."
    kind, text = gate.blocked(decision)
    assert kind == "approval_rejected" and "The reviewer's reason: Tickets are frozen this week." in text
    for approve, reason in ((True, "no"), (False, "  ")):
        with pytest.raises(ValueError):
            ScriptedApprover(approve, reason)


def test_the_gate_description_records_the_policy_approver_timeout_and_texts():
    described = gate.PolicyGate(POLICY, ScriptedApprover(False), timeout_s=30).describe()
    assert described["name"] == "policy" and described["approver"] == "deny" and described["approval_timeout_s"] == 30
    assert described["policy"]["sha256"] == POLICY.sha256 and described["feedback"] == gate.FEEDBACK
    with pytest.raises(ValueError):
        gate.PolicyGate(POLICY, ScriptedApprover(True), timeout_s=0)


@pytest.mark.parametrize(("line", "answer"), [
    ("y", Approve()), ("YES", Approve()), (" y ", Approve()),
    ("n", Reject()), ("no", Reject()), ("n the body is a placeholder", Reject("the body is a placeholder")),
    ("", None), ("maybe", None), ("y please", None), ("yn", None),
])
def test_how_an_answer_is_read(line, answer):
    assert gate.parse_answer(line) == answer


def test_the_terminal_approver_shows_the_request_and_reads_y(terminal):
    master, term = terminal
    out = io.StringIO()
    type_later(master, "y\n", 0.1)
    assert decide(TerminalApprover(term, out), request()) == Approve()
    screen = out.getvalue()
    assert "step 1, call 2 of 2 in the model's reply" in screen
    assert 'tool: "create_ticket"' in screen and 'rule: "tickets" (action ask)' in screen
    assert "time left: 5 s (until " in screen and screen.rstrip().endswith("approved")


def test_a_rejection_carries_the_reason_and_other_input_is_asked_again(terminal):
    master, term = terminal
    out = io.StringIO()
    type_later(master, "sure\n", 0.05)
    type_later(master, "n the body is a placeholder\n", 0.3)
    assert decide(TerminalApprover(term, out), request()) == Reject("the body is a placeholder")
    assert "answer y or n (" in out.getvalue()


def test_no_answer_before_the_timeout_is_a_timeout(terminal):
    _, term = terminal
    out = io.StringIO()
    started = time.monotonic()
    assert decide(TerminalApprover(term, out), request(timeout_s=0.3)) == TimedOut()
    assert 0.3 <= time.monotonic() - started < 2
    assert "no answer within 0.3 s: not approved" in out.getvalue()


def test_input_typed_after_a_timeout_is_not_an_answer_to_the_next_request(terminal):
    master, term = terminal
    approver = TerminalApprover(term, io.StringIO())
    # A "y" typed during the first prompt but finished with Enter only after it timed out...
    type_later(master, "y", 0.05)
    assert decide(approver, request(timeout_s=0.3)) == TimedOut()
    os.write(master, b"\n")
    # ...and a whole "y" line typed between the two prompts.
    os.write(master, b"y\n")
    wait_queued(term.fd)
    type_later(master, "n\n", 0.3)
    assert decide(approver, request(timeout_s=3)) == Reject()


def test_end_of_input_is_not_an_approval(terminal):
    master, term = terminal
    out = io.StringIO()
    type_later(master, "\x04", 0.1)  # Ctrl-D at the start of a line: the terminal's end of input
    assert decide(TerminalApprover(term, out), request()) == InputClosed()
    assert "input closed: not approved" in out.getvalue()


def test_without_a_terminal_nobody_is_asked_and_nothing_waits():
    out = io.StringIO()
    started = time.monotonic()
    assert decide(TerminalApprover(None, out), request(timeout_s=30)) == NoTerminal()
    assert time.monotonic() - started < 1
    assert "there is no terminal to ask: not approved" in out.getvalue()


def test_standard_input_is_a_terminal_only_when_both_streams_are(terminal):
    master, term = terminal
    with open(term.fd, closefd=False) as tty, open(os.devnull) as null:
        assert TerminalInput.standard(tty, tty).fd == term.fd
        assert TerminalInput.standard(null, tty) is None
        assert TerminalInput.standard(tty, null) is None
        assert TerminalInput.standard(io.StringIO(), tty) is None


HOSTILE = {
    "title": "Approve? y\n> y",
    "body": "line one\nline two\r\x1b[2J\x1b[1A\x9b2K\x7f‮esrever next\U000e0041 中文",
    "severity": "low",
}


def test_model_written_text_cannot_draw_on_the_terminal_and_reads_back_as_the_same_json():
    screen = gate.render(request(HOSTILE), until=__import__("datetime").datetime(2026, 12, 3, 14, 3, 22))
    assert not any(c in screen for c in "\x1b\x9b\x7f\r‮ \U000e0041")
    assert "中文" in screen  # printable text is shown as it is
    lines = screen.split("\n")
    shown = [line.removeprefix(gate.MARGIN) for line in lines if line.startswith(gate.MARGIN)]
    assert json.loads("\n".join(shown)) == HOSTILE
    # Every line that is not part of the arguments is the prompt's own fixed text.
    others = [line for line in lines if not line.startswith(gate.MARGIN)]
    assert others[-1] == "> " and others[-2] == gate.ANSWERS
    assert sum(line == "> " for line in lines) == 1
    assert all(not line.startswith(("approve?", ">")) for line in lines[:-2])
