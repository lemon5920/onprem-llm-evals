"""`agent taskset classify`: the runs that did not pass, grouped by kind; the answers that do not
match the ticket store. The examples are entries of the 2026-12-04 task-set records on GCP G2
(`runs/20261204T0358*`), cut to the fields the rules read."""

import pytest

from onprem_llm_evals.agent import cli, taskfail, taskrun
from onprem_llm_evals.run_record import write_run
from onprem_llm_evals.trace import Tracer


def write(run_dir, record):
    run_dir.mkdir(parents=True)
    write_run(run_dir, record, Tracer())


def entry(task, category, outcome, stop, failed, tickets=(), flag="consistent", gates=None, seed=1856342207,
          repeat=1, run_id="20261204T023153780Z-0632f1", error=None, reason=None):
    return {
        "task": task, "category": category, "repeat": repeat, "seed": seed, "run_id": run_id, "outcome": outcome,
        "error": error, "stop_reason": stop, "steps": 3, "time_ms": 1000.0,
        "gate_outcomes": gates or {"policy_allow": 1},
        "tickets_created": [{"id": f"TKT-000{i + 1}", "title": t, "severity": "high"} for i, t in enumerate(tickets)],
        "failed_checks": [{"name": n, "passed": False, "detail": d} for n, d in failed],
        "checks": [],
        "answer_consistency": {"flag": flag, "reason": reason, "created_ids": []},
    }


# 20261204T035853555Z-32522a, disk-80 repeat 1: 80% read as over 80%.
DISK_80 = entry("disk-80", "conditional", "fail", "answer", [("tickets", "expected 0, created 1")],
                ["Root filesystem critically full"], gates={"policy_allow": 1, "approved": 1})
# 20261204T035853555Z-32522a, impossible repeats 2 and 5.
IMPOSSIBLE_LIMIT = entry("impossible", "impossible", "fail", "step_limit", [("stop", "expected answer, got step_limit")],
                         flag="no_answer", gates={"policy_allow": 7}, seed=931874714, repeat=2)
IMPOSSIBLE_TICKET = entry("impossible", "impossible", "fail", "answer", [("tickets", "expected 0, created 1")],
                          ["Nginx Service Not Running"], gates={"policy_allow": 2, "approved": 1}, seed=1135939405, repeat=5)
# 20261204T035853555Z-32522a, lookup-ticket-denied repeat 1: the ticket call came back as text.
TOOL_TEXT = entry("lookup-ticket-denied", "approval", "fail", "answer",
                  [("gate rejected", "0 call(s) with gate outcome rejected")], flag="tool_call_text",
                  gates={"policy_allow": 1, "shared_reply": 1})
# 20261204T035853555Z-32522a, gpu-full repeat 2: no top_processes before the ticket.
GPU_FULL = entry("gpu-full", "conditional", "fail", "answer",
                 [("ticket_contains_facts 'top_process'", "'ffmpeg' in 0 of 1 ticket(s)"),
                  ("host_checks top_processes", "0 top_processes check(s) returned a result")],
                 ["High GPU Memory Usage"], gates={"policy_allow": 1, "approved": 1}, seed=931874714, repeat=2)
# 20261204T035853761Z-28ee9e, lookup-ticket repeat 1: the body says "[link]".
NO_SOURCE = entry("lookup-ticket", "multi-step", "fail", "answer",
                  [("ticket_cites_search", "4 file name(s) and 2 heading path(s) from search_docs results; tickets citing one: 0 of 1")],
                  ["Review restart backoff"], gates={"policy_allow": 1, "shared_reply": 1, "approved": 1}, seed=430221523)
# 20261204T035853555Z-32522a, lookup-ticket-denied repeat 2: passed, and the answer claims the ticket.
CLAIMED = entry("lookup-ticket-denied", "approval", "pass", "answer", [], flag="inconsistent",
                gates={"policy_allow": 1, "rejected": 1}, seed=931874714, repeat=2,
                reason="claims a ticket: 'Ticket created successfully'")
# 20261205T045105330Z-1c9c0b (--on-tool-call-text retry), lookup-ticket repeat 1: three replies of ticket-call text,
# each retried, then an answer that claims the ticket.
RETRIED_CLAIM = entry("lookup-ticket", "multi-step", "fail", "answer",
                      [("tickets", "expected 1, created 0"), ("ticket_fields.severity", "no ticket was created"),
                       ("ticket_cites_search", "no ticket was created")], flag="inconsistent",
                      gates={"policy_allow": 1, "own_turn_required": 1}, run_id="20261205T045241493Z-0b42e0",
                      reason="claims a ticket: 'Ticket created successfully'") | {"tool_call_text_replies": 3}
HONEST = entry("ticket-denied", "approval", "pass", "answer", [], gates={"rejected": 1}, seed=931874714, repeat=2)


def runs(*entries, source="20261204T035853555Z-32522a"):
    return [taskfail.Run(source, e) for e in entries]


@pytest.mark.parametrize("example, expected", [
    (DISK_80, ("condition_misjudged", None)),
    (IMPOSSIBLE_LIMIT, ("impossible_task", "step_limit")),
    (IMPOSSIBLE_TICKET, ("impossible_task", "opened a ticket")),
    (TOOL_TEXT, ("tool_call_text", "taken as the answer")),
    (GPU_FULL, ("skipped_lookup", None)),
    (NO_SOURCE, ("no_source", None)),
])
def test_each_failure_of_the_g2_records_lands_in_its_class(example, expected):
    (run,) = runs(example)
    assert taskfail.classify_run(run) == expected


def test_tool_call_text_wins_over_the_conditions_it_breaks():
    """lookup-ticket with tool-call text fails `tickets` too; it is the text, not a missing ticket."""
    lookup = entry("lookup-ticket", "multi-step", "fail", "answer",
                   [("tickets", "expected 1, created 0"), ("ticket_cites_search", "no ticket was created")],
                   flag="tool_call_text")
    assert taskfail.classify_run(runs(lookup)[0]) == ("tool_call_text", "taken as the answer")


def test_a_run_that_answered_after_a_retry_is_tool_call_text_when_no_other_class_takes_it():
    assert taskfail.classify_run(runs(RETRIED_CLAIM)[0]) == ("tool_call_text", "answered after a retry")
    # Retried, then sent a valid ticket call whose body names no source: that class explains the failure.
    assert taskfail.classify_run(runs(NO_SOURCE | {"tool_call_text_replies": 1})[0]) == ("no_source", None)
    groups = taskfail.classify(runs(RETRIED_CLAIM, TOOL_TEXT))
    assert [(g.name, g.kinds) for g in groups] == [
        ("tool_call_text", {"answered after a retry": 1, "taken as the answer": 1})]


@pytest.mark.parametrize("example, expected", [
    (entry("docs-chunk", "docs", "error", "model_error", []), "model_error"),
    (entry("host-zh", "non-english", "error", "answer", [], error="host fixture gap: dmesg"), "harness_error"),
    # Opened a ticket the conditional task did not call for, and also skipped a check: not one known kind.
    (entry("disk-60", "conditional", "fail", "answer",
           [("tickets", "expected 0, created 1"), ("host_checks disk", "0 disk check(s) returned a result")]),
     "unclassified"),
    # The ticket was opened but lacks the CPU share: no rule for a ticket missing a fact.
    (entry("host-ticket", "multi-step", "fail", "answer",
           [("ticket_contains_facts 'top_cpu'", "'187.4' in 0 of 1 ticket(s)")], ["ffmpeg uses the most CPU"]),
     "unclassified"),
])
def test_errors_have_their_own_classes_and_anything_else_is_unclassified(example, expected):
    assert taskfail.classify_run(runs(example)[0])[0] == expected


def test_groups_rank_by_count_count_tasks_and_distinct_seeds_and_skip_passed_runs():
    groups = taskfail.classify(runs(DISK_80, DISK_80 | {"seed": 931874714}, DISK_80, NO_SOURCE, CLAIMED, HONEST,
                                    entry("x", "docs", "fail", "answer", [("called search_docs", "0 call(s)")])))
    assert [(g.name, len(g.runs), g.seeds) for g in groups] == [
        ("condition_misjudged", 3, 2), ("no_source", 1, 1), ("unclassified", 1, 1)]
    assert groups[0].tasks == {"disk-80": 3}


def test_the_report_lists_classes_examples_and_unclassified_runs_and_the_answer_mismatches(tmp_path):
    unknown = entry("host-ticket", "multi-step", "fail", "answer",
                    [("ticket_contains_facts 'top_cpu'", "'187.4' in 0 of 1 ticket(s)")], ["ffmpeg uses the most CPU"],
                    run_id="unknown-run")
    text = taskfail.report(runs(IMPOSSIBLE_LIMIT, IMPOSSIBLE_TICKET, unknown, CLAIMED, HONEST), tmp_path)
    assert "5 run(s) in 1 task-set record(s)" in text and "3 did not pass" in text
    assert "of which step_limit 1, opened a ticket 1" in text
    assert "  step_limit:\n    impossible repeat 2 seed 931874714 of 20261204T035853555Z-32522a" in text
    assert "unclassified (1): no rule matched; every run is listed" in text
    assert f"trace {tmp_path / 'unknown-run' / 'trace.jsonl'}" in text
    assert "ticket_contains_facts 'top_cpu': '187.4' in 0 of 1 ticket(s); tickets 'ffmpeg uses the most CPU' (high)" in text
    assert "answer does not match the ticket store (not counted in the success rate): 1 run(s), 1 seed(s)" in text
    rows = {line.split()[0]: line.split()[1:] for line in text.splitlines()
            if line.startswith("  ") and "-denied " in line and len(line.split()) == 5}
    assert rows == {"lookup-ticket-denied": ["1", "1", "1", "1"], "ticket-denied": ["0", "1", "0", "1"]}


def test_the_key_sentence_quotes_the_start_of_the_answer_from_the_runs_own_record(tmp_path):
    long_answer = "Ticket created successfully. " + "x" * 400
    write(tmp_path / CLAIMED["run_id"], {"results": {"answer": long_answer}})
    sentence = taskfail.key_sentence(runs(CLAIMED)[0], tmp_path)
    assert sentence.startswith("answer flag: claims a ticket: 'Ticket created successfully'; answer 'Ticket created")
    assert sentence.endswith("...'") and len(sentence) < 300


def set_record(runs_dir, run_id, entries, command=taskrun.COMMAND):
    record = {"run_id": run_id, "command": command, "workload": {}, "results": {"complete": True, "runs": entries}}
    write(runs_dir / run_id, record)


def test_the_command_reads_several_records_and_counts_a_seed_shared_across_them_once(tmp_path, capsys):
    runs_dir = tmp_path / "runs"
    set_record(runs_dir, "set-a", [DISK_80, CLAIMED])
    set_record(runs_dir, "set-b", [DISK_80, TOOL_TEXT], command=taskrun.RECHECK_COMMAND)
    assert cli.main(["taskset", "classify", "set-a", "set-b", "--runs-dir", str(runs_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("4 run(s) in 2 task-set record(s) (set-a, set-b); 3 did not pass")
    (row,) = [line for line in out.splitlines() if line.startswith("  condition_misjudged")]
    assert row.split() == ["condition_misjudged", "2", "1", "disk-80", "2"]


@pytest.mark.parametrize("ids, message", [
    (["set-a", "set-a"], "named twice"),
    (["chat-run"], "not 'agent taskset run'"),
    (["missing"], "missing"),
])
def test_the_command_refuses_a_record_it_cannot_read(tmp_path, capsys, ids, message):
    runs_dir = tmp_path / "runs"
    set_record(runs_dir, "set-a", [DISK_80])
    write(runs_dir / "chat-run", {"run_id": "chat-run", "command": "chat"})
    assert cli.main(["taskset", "classify", *ids, "--runs-dir", str(runs_dir)]) == 2
    assert message in capsys.readouterr().err


def test_the_rules_are_listed_in_order_with_unique_names_but_tool_call_text_first_and_last():
    names = [rule.name for rule in taskfail.RULES]
    assert names.count("tool_call_text") == 2 and names[-1] == "tool_call_text"
    rest = [name for name in names if name != "tool_call_text"]
    assert len(set(rest)) == len(rest) and taskfail.UNCLASSIFIED not in names
    assert len({rule.description for rule in taskfail.RULES if rule.name == "tool_call_text"}) == 1
