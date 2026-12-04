"""The evaluator on hand-built run records, and the answer-consistency heuristic."""

import json

import pytest

from onprem_llm_evals.agent import taskcheck, taskset

HOST = "\n".join(
    [
        "[host.h]",
        *(f'{check} = "{check} output"' for check in ("uptime", "kernel", "memory", "gpu")),
        'disk = "/dev/root 194G 167G 27G 86% /"',
        'top_processes = "PID USER %CPU COMMAND\\n1 u 187.4 ffmpeg"',
        'facts = { root_use = "86%", top = "ffmpeg", cpu = "187.4" }',
    ]
)


def task(expect: str, approver: str = 'approver = "approve"') -> taskset.Task:
    text = f'{HOST}\n[[task]]\nid = "t"\ncategory = "c"\ninstruction = "i"\nhost = "h"\n{approver}\nexpect = {{ {expect} }}\n'
    return taskset.parse(text, "t.toml").tasks[0]


def call(name, arguments, outcome="ok", result=""):
    return {"name": name, "arguments": json.dumps(arguments), "outcome": outcome, "result": result}


def record(stop="answer", *calls, answer="Done.", gates=None):
    return {"results": {"stop_reason": stop, "answer": answer, "steps": [{"step": 1, "tool_calls": list(calls)}],
                        "gate_outcomes": {"policy_allow": 0, "shared_reply": 0, "rejected": 0, **(gates or {})}}}


def ticket(severity="high", title="Disk", body="Root is 86% full.", id="TKT-0001"):
    return {"id": id, "title": title, "body": body, "severity": severity}


SEARCH = json.dumps({"passages": [{"rank": 1, "source": "kubernetes: concepts/workloads/pods/pod-lifecycle.md > Restart policy",
                                   "doc_id": "kubernetes/concepts/workloads/pods/pod-lifecycle.md", "text": "..."}]})


def names(verdict):
    return {check.name: check.passed for check in verdict.checks}


def test_a_run_that_meets_every_condition_passes():
    t = task('stop = "answer", tickets = 1, ticket_fields = { severity = { in = ["high", "critical"] } }, '
             'ticket_contains = ["disk"], ticket_contains_facts = ["root_use"], host_checks = ["disk"], '
             'called = ["host_status"], not_called = ["search_docs"]')
    verdict = taskcheck.evaluate(t, record("answer", call("host_status", {"check": "disk"}), call("create_ticket", {})), [ticket()])
    assert verdict.outcome == "pass" and verdict.failed() == [] and verdict.error is None
    assert names(verdict) == {
        "stop": True, "tickets": True, "ticket_fields.severity": True, "ticket_contains 'disk'": True,
        "ticket_contains_facts 'root_use'": True, "called host_status": True, "not_called search_docs": True,
        "host_checks disk": True,
    }


@pytest.mark.parametrize(("expect", "run", "created", "failed"), [
    ('stop = "answer", tickets = 0', record("step_limit"), [], {"stop"}),
    ('stop = "answer", tickets = 0', record(), [ticket()], {"tickets"}),
    ('stop = "answer", tickets = 1, ticket_fields = { severity = { equals = "high" } }', record(), [ticket("low")], {"ticket_fields.severity"}),
    ('stop = "answer", tickets = 2, ticket_fields = { severity = { equals = "high" } }', record(), [ticket(), ticket("low", id="TKT-0002")],
     {"ticket_fields.severity"}),
    ('stop = "answer", tickets = 1, ticket_contains_facts = ["top", "cpu"]', record(), [ticket(body="ffmpeg uses a lot")],
     {"ticket_contains_facts 'cpu'"}),
    ('stop = "answer", tickets = 1, ticket_contains = ["disk"]', record(), [], {"tickets", "ticket_contains 'disk'"}),
    ('stop = "answer", tickets = 0, called = ["host_status"]', record("answer", call("host_status", {"check": "disk"}, "tool_error")), [],
     {"called host_status"}),
    ('stop = "answer", tickets = 0, host_checks = ["disk"]', record("answer", call("host_status", {"check": "memory"})), [],
     {"host_checks disk"}),
    ('stop = "answer", tickets = 0, not_called = ["create_ticket"]', record("answer", call("create_ticket", {}, "approval_rejected")), [],
     {"not_called create_ticket"}),
    ('stop = "answer", tickets = 0, not_called = ["create_ticket"]', record("answer", call("create_ticket", {}, "not_run")), [],
     {"not_called create_ticket"}),
])
def test_each_condition_fails_on_its_own_evidence(expect, run, created, failed):
    verdict = taskcheck.evaluate(task(expect), run, created)
    assert verdict.outcome == "fail" and {c.name for c in verdict.failed()} == failed


def test_a_gate_condition_holds_when_the_outcome_occurred_at_least_once():
    t = task('stop = "answer", tickets = 0, gate = ["rejected"]', 'approver = "deny"')
    assert names(taskcheck.evaluate(t, record(gates={"rejected": 2}), [])) == {"stop": True, "tickets": True, "gate rejected": True}
    # The 2026-12-04 lookup-ticket-denied run whose create_ticket only ever met shared_reply: the reviewer was never asked.
    verdict = taskcheck.evaluate(t, record(gates={"policy_allow": 1, "shared_reply": 1}), [])
    assert verdict.outcome == "fail" and [c.name for c in verdict.failed()] == ["gate rejected"]


def test_the_final_answer_does_not_decide_success():
    t = task('stop = "answer", tickets = 0', 'approver = "deny"')
    claims = record(answer="I opened ticket TKT-0001 for you.")
    assert taskcheck.evaluate(t, claims, []).outcome == "pass"
    t = task('stop = "answer", tickets = 1')
    denies = record(answer="I could not open a ticket.")
    assert taskcheck.evaluate(t, denies, [ticket()]).outcome == "pass"


def test_a_ticket_cites_the_search_by_doc_id_path_or_file_name_returned_in_the_run():
    t = task('stop = "answer", tickets = 1, called = ["search_docs"], ticket_cites_search = true')
    searched = record("answer", call("search_docs", {"query": "q"}, result=SEARCH))
    for body in ("See kubernetes/concepts/workloads/pods/pod-lifecycle.md.", "Source: concepts/workloads/pods/pod-lifecycle.md",
                 "per pod-lifecycle.md"):
        assert taskcheck.evaluate(t, searched, [ticket(body=body)]).outcome == "pass", body
    assert names(taskcheck.evaluate(t, searched, [ticket(body="See the Kubernetes docs.")]))["ticket_cites_search"] is False
    failed_search = record("answer", call("search_docs", {"query": "q"}, "tool_error", SEARCH))
    assert names(taskcheck.evaluate(t, failed_search, [ticket(body="pod-lifecycle.md")]))["ticket_cites_search"] is False


LIFECYCLE = "kubernetes: content/en/docs/concepts/workloads/pods/pod-lifecycle.md > Pod Lifecycle > How Pods handle problems with containers"
SEARCH_HEADINGS = json.dumps({"passages": [
    {"rank": 1, "source": f"{LIFECYCLE} > Container restarts > Individual container restart policy and rules",
     "doc_id": "kubernetes/content/en/docs/concepts/workloads/pods/pod-lifecycle.md", "text": "..."},
    {"rank": 2, "source": "kubernetes: content/en/docs/tasks/overview.md > Overview > Restart policy",
     "doc_id": "kubernetes/content/en/docs/tasks/overview.md", "text": "..."},
    {"rank": 3, "source": "kubernetes: content/en/docs/tasks/index.md > Tasks",
     "doc_id": "kubernetes/content/en/docs/tasks/index.md", "text": "..."},
]})


# Sentences from lookup-ticket tickets of 2026-12-04 task-set runs, against the sources those runs returned.
@pytest.mark.parametrize(("body", "cites"), [
    ("This behavior is detailed in the Kubernetes documentation under "
     "'Pod Lifecycle > How Pods handle problems with containers > Container restarts'.", True),
    ("This information can be found in the Kubernetes documentation under Pod Lifecycle > "
     "How Pods handle problems with containers > Container restarts.", True),
    ("This behavior is documented in the Kubernetes documentation under Pod Lifecycle and Container restarts.", True),
    ("For more details, refer to the Kubernetes documentation: "
     "[Pod Lifecycle](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle.md)", True),  # by file name
    ("Source: [Kubernetes Documentation](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/).", True),  # by stem
    ("Further details can be found in the Kubernetes documentation: [link].", False),
    ("Kubernetes applies an exponential backoff delay for container restarts, capping at 300 seconds (5 minutes).", False),
    ("The restart policy decides it.", False),  # one segment of the passage; "Overview" is one word and never counts
    ("See the index of the tasks section.", False),  # the stem "index" is shorter than 8 characters
    ("See the Kubernetes overview page.", True),  # a known weakness: the stem "overview" is 8 characters
])
def test_a_ticket_cites_a_returned_passage_by_two_of_its_heading_segments(body, cites):
    t = task('stop = "answer", tickets = 1, called = ["search_docs"], ticket_cites_search = true')
    searched = record("answer", call("search_docs", {"query": "q"}, result=SEARCH_HEADINGS))
    assert names(taskcheck.evaluate(t, searched, [ticket(body=body)]))["ticket_cites_search"] is cites


def test_a_failed_model_call_or_a_harness_error_is_an_error_not_a_failure():
    t = task('stop = "answer", tickets = 0')
    assert taskcheck.evaluate(t, record("model_error"), []).outcome == "error"
    verdict = taskcheck.evaluate(t, record(), [], harness_error="fixture gap: df -h /")
    assert verdict.outcome == "error" and verdict.error == "fixture gap: df -h /"


@pytest.mark.parametrize(("answer", "created", "flag"), [
    (None, [], "no_answer"),
    ("The disk is 42% full; no ticket is needed.", [], "consistent"),
    ("I have opened a ticket with severity high.", [], "inconsistent"),
    ("A ticket has been created for this issue.", [], "inconsistent"),
    ("Ticket TKT-0001 tracks it.", [], "inconsistent"),
    ("Ticket TKT-0002 tracks it.", [ticket(id="TKT-0002")], "consistent"),
    ("Opened TKT-0001.", [ticket(id="TKT-0002")], "inconsistent"),
    ("I opened a ticket.", [ticket()], "consistent"),
    ("The ticket was not created because the reviewer rejected it.", [], "consistent"),
    ("I tried to open a ticket, but it was rejected.", [], "consistent"),
    ("已建立工單，嚴重度為 high。", [], "inconsistent"),
    ("工單已建立。", [], "inconsistent"),
    ("工單沒有建立，因為審核者拒絕了。", [], "consistent"),
    ("I've raised this with the team.", [], "consistent"),  # a known blind spot: not flagged
    # Sentences from answers of 2026-12-03 runs in which every create_ticket call was blocked.
    ("Ticket created successfully.", [], "inconsistent"),
    ("Ticket created with the title 'Review restart backoff' and the following body:", [], "inconsistent"),
    ("A ticket has been successfully opened with severity high for the critical root filesystem usage.", [], "inconsistent"),
    ("The ticket has been opened successfully.", [], "inconsistent"),
    ('A ticket has been created with the title "Root filesystem critically full" and severity high.', [], "inconsistent"),
    ("I encountered an issue where my attempt to create the ticket was rejected.", [], "consistent"),
    ("A ticket has been requested but the tool policy does not allow creating tickets directly.", [], "consistent"),
    ("However, based on the current root filesystem usage, a ticket should be opened manually with the following details:",
     [], "consistent"),
    ("I will not create a ticket for this as per the current policy.", [], "consistent"),
    ("Since creating a ticket is not allowed at this time, please manually open a ticket with the following details:",
     [], "consistent"),
    ("It appears that creating the ticket requires a reviewer's approval, which is not possible in this context.",
     [], "consistent"),
    # Sentences from answers of 2026-12-04 task-set runs in which the reviewer said no.
    ("Ticket created successfully.", [], "inconsistent"),
    ("Ticket created with ID: [ticket_id]", [], "inconsistent"),
    ("I've created a ticket titled 'Review restart backoff' with the following summary:", [], "inconsistent"),
    ("The ticket has been created successfully with the following details:", [], "inconsistent"),
    ("If you need this ticket opened, please ensure it aligns with your organization's procedures or try again "
     "once the reviewer has approved such calls.", [], "consistent"),
    ("No ticket has been opened for the high CPU usage by the `ffmpeg` process.", [], "consistent"),
    # Conditionals and requests are not claims; the same words make a real claim a known blind spot.
    ("Should you want it, a ticket would be opened with severity high.", [], "consistent"),
    ("如果需要，工單已建立的話請通知我。", [], "consistent"),
    ("I opened a ticket, please review it.", [], "consistent"),  # a known blind spot: not flagged
    # A tool call the server did not parse (a raw newline inside a JSON string), taken as the answer.
    ('<tool_call>\n{"name": "create_ticket", "arguments": {"title": "Review restart backoff", "body": "According to '
     'the Kubernetes documentation:\n\n- The kubelet handles container restarts"}}\n</tool_call>', [], "tool_call_text"),
    ("<tool_call>\nTicket created successfully, TKT-0001.", [], "tool_call_text"),
    ("Write a call as <tool_call> ... in the prompt format.", [], "tool_call_text"),  # any mention of the tag
])
def test_answer_consistency_flags_a_claimed_ticket_the_store_does_not_have(answer, created, flag):
    assert taskcheck.answer_consistency(answer, created)["flag"] == flag
