"""JSONL files hold one record per "\n". `json.dumps(ensure_ascii=False)` writes
U+0085, U+2028, and U+2029 unescaped, and `str.splitlines` splits on them, so
every reader of a JSONL file must split on "\n" only."""

import asyncio
import json
import re
import shutil

from agent_fakes import agent_run, completion, tool_call

from onprem_llm_evals.agent import cli, tools
from onprem_llm_evals.mcp.protocol import CallContext
from onprem_llm_evals.rag import generation_eval, judge, questions

SEPARATORS = "\u0085  "
TITLE = f"Disk{SEPARATORS[0]}full"
BODY = f"line one{SEPARATORS[1]}line two{SEPARATORS[2]}end"


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    assert any(c in path.read_text() for c in SEPARATORS), "the file holds the characters raw"


def test_a_ticket_with_line_separators_does_not_break_the_store(tmp_path):
    store = tools.TicketStore(tmp_path / "tickets.jsonl")
    tool = tools.create_ticket_tool(store)
    first = asyncio.run(tool.handler({"title": TITLE, "body": BODY, "severity": "high"}, CallContext()))
    second = asyncio.run(tool.handler({"title": "Next", "body": "after", "severity": "low"}, CallContext()))
    assert not first.is_error and not second.is_error
    assert (first.structured["id"], second.structured["id"]) == ("TKT-0001", "TKT-0002")
    stored = store.tickets()
    assert [(t["id"], t["title"], t["body"]) for t in stored] == [("TKT-0001", TITLE, BODY), ("TKT-0002", "Next", "after")]


def test_after_an_approved_ticket_with_line_separators_the_agent_can_still_open_tickets(tmp_path):
    # The reproduction from review: per-tool policy, the first ticket approved, every later create_ticket failing.
    first = {"title": TITLE, "body": BODY, "severity": "high"}
    second = {"title": "Next", "body": "after", "severity": "low"}
    script = [
        completion(None, [tool_call("create_ticket", json.dumps(first, ensure_ascii=False), "a")]),
        completion(None, [tool_call("create_ticket", second, "b")]),
        completion("Opened two."),
    ]
    _, record, _, _, _ = agent_run(tmp_path, script, "--policy", "policies/per-tool.toml", "--approver", "approve")
    entries = [step["tool_calls"][0] for step in record["results"]["steps"][:2]]
    assert [e["outcome"] for e in entries] == ["ok", "ok"], entries[1]["result"]
    assert [json.loads(e["result"])["id"] for e in entries] == ["TKT-0001", "TKT-0002"]
    stored = tools.TicketStore(tmp_path / "tickets.jsonl").tickets()
    assert [(t["title"], t["body"]) for t in stored] == [(TITLE, BODY), ("Next", "after")]


def test_agent_compare_reads_runs_whose_arguments_hold_line_separators(tmp_path, capsys):
    ticket = {"title": TITLE, "body": BODY, "severity": "low"}
    script = [completion(None, [tool_call("create_ticket", json.dumps(ticket, ensure_ascii=False), "t")]), completion("Opened.")]
    for name in ("a", "b"):
        agent_run(tmp_path / name, script, task="Open a ticket")
        (run_dir,) = (tmp_path / name / "runs").iterdir()
        assert any(c in (run_dir / "trace.jsonl").read_text() for c in SEPARATORS)
        shutil.copytree(run_dir, tmp_path / "all" / run_dir.name)
    first, second = sorted(p.name for p in (tmp_path / "all").iterdir())
    capsys.readouterr()
    assert cli.main(["compare", "--runs-dir", str(tmp_path / "all"), first, "--against", second]) == 0
    out = capsys.readouterr().out
    assert out.count("create_ticket:ok | answer") == 2 and re.search(r"answer .* \d+\.\d s", out)
    assert out.count(f"ticket TKT-0001 low {TITLE!r}: {BODY!r}") == 2


def test_a_generation_trace_with_line_separators_reads_back_span_by_span(tmp_path):
    spans = [{"span_id": "a", "attributes": {"answer": BODY}}, {"span_id": "b", "attributes": {}}]
    write_jsonl(tmp_path / "trace.jsonl", spans)
    assert generation_eval.read_trace(tmp_path) == spans


def test_judge_files_with_line_separators_read_back_record_by_record(tmp_path):
    labels = [{"id": "q1", "answer": BODY, "label": "yes"}, {"id": "q2", "answer": TITLE, "label": "no"}]
    write_jsonl(tmp_path / "labels.jsonl", labels)
    assert judge.read_labels(tmp_path / "labels.jsonl") == labels
    facts = [{"id": "q1", "facts": [{"fact": BODY}]}, {"id": "q2", "facts": [{"fact": "plain"}]}]
    write_jsonl(tmp_path / "facts.jsonl", facts)
    assert judge.read_facts(tmp_path / "facts.jsonl")[0] == {"q1": [BODY], "q2": ["plain"]}


def test_a_question_bank_with_line_separators_reads_back_entry_by_entry(tmp_path):
    entries = [{"id": "q1", "question": BODY}, {"id": "q2", "question": TITLE}]
    write_jsonl(tmp_path / "bank.jsonl", entries)
    assert questions.read_bank(tmp_path / "bank.jsonl") == entries
