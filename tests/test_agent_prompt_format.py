"""`agent run --tool-format prompt` against the scripted chat endpoint: tools in
the system message, calls parsed from the model's text, results as user messages."""

import json
import shutil

import pytest
from agent_fakes import FakeDocs, FakeHost, agent_run, completion, tool_call

from onprem_llm_evals import runs
from onprem_llm_evals.agent import cli, loop
from onprem_llm_evals.agent.prompt_format import INSTRUCTIONS, parse_calls


def call(name, arguments):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": arguments})}\n</tool_call>'


def prompt_run(tmp_path, script, *extra, **kwargs):
    return agent_run(tmp_path, script, "--tool-format", "prompt", *extra, **kwargs)


def test_a_direct_answer_sends_no_tools_and_states_them_in_the_system_message(tmp_path, capsys):
    code, record, _, chat, _ = prompt_run(tmp_path, [completion("The disk is fine.")])
    assert code == 0 and "Answer:\nThe disk is fine." in capsys.readouterr().out
    (sent,) = chat.requests
    assert "tools" not in sent and "tool_choice" not in sent
    system = sent["messages"][0]["content"]
    assert system.startswith(loop.SYSTEM_PROMPT + "\n\n# Tools\n")
    lines = [json.loads(line) for line in system.splitlines() if line.startswith('{"name": "') and '"parameters"' in line]
    assert [t["name"] for t in lines] == ["search_docs", "host_status", "create_ticket"]
    assert lines[1]["parameters"]["properties"]["check"]["enum"][0] == "uptime"
    assert "between <tool_call> and </tool_call>" in system

    workload = record["workload"]
    assert workload["system_prompt"]["text"] == loop.SYSTEM_PROMPT  # the base; the tool part is the format's
    assert workload["tools"]["format"]["name"] == "prompt" and workload["tools"]["format"]["instructions"] == INSTRUCTIONS
    assert record["results"]["messages"][0]["content"] == system
    assert (record["results"]["stop_reason"], record["results"]["answer"]) == ("answer", "The disk is fine.")


def test_one_call_runs_and_its_result_comes_back_as_a_user_message(tmp_path, capsys):
    docs = FakeDocs()
    reply = call("search_docs", {"query": "pod", "k": 1})
    code, record, _, chat, _ = prompt_run(tmp_path, [completion(reply), completion("A Pod is passage 1.")], docs=docs)
    assert code == 0 and docs.queries == [("pod", None, 1)]
    assert '  -> search_docs {"query": "pod", "k": 1}' in capsys.readouterr().out
    messages = chat.requests[1]["messages"]
    assert messages[2] == {"role": "assistant", "content": reply}
    assert messages[3]["role"] == "user" and messages[3]["content"].startswith('<tool_response name="search_docs">\n')
    assert messages[3]["content"].endswith("\n</tool_response>")
    passages = json.loads(messages[3]["content"].split("\n", 1)[1].rsplit("\n", 1)[0])["passages"]
    assert passages[0]["doc_id"] == "kubernetes/doc1.md"
    (entry,) = record["results"]["steps"][0]["tool_calls"]
    assert (entry["id"], entry["name"], entry["outcome"]) == ("call-1-0", "search_docs", "ok")


def test_several_calls_in_one_reply_run_in_order_and_their_results_share_one_message(tmp_path):
    host = FakeHost()
    reply = call("host_status", {"check": "disk"}) + "\n" + call("create_ticket", {"title": "Disk", "body": "df", "severity": "low"})
    code, record, _, chat, routes = prompt_run(tmp_path, [completion(reply), completion("Opened TKT-0001.")], host=host)
    assert code == 0 and host.calls[0][0] == ("df", "-h")
    assert [m["params"]["name"] for m in routes.mcp_messages if m.get("method") == "tools/call"] == ["host_status", "create_ticket"]
    (ticket,) = [json.loads(line) for line in (tmp_path / "tickets.jsonl").read_text().splitlines()]
    assert ticket["run_id"] == record["run_id"]
    messages = chat.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    blocks = messages[3]["content"]
    assert blocks.index('<tool_response name="host_status">') < blocks.index('<tool_response name="create_ticket">')
    assert record["results"]["tool_calls"] == 2


def test_text_around_a_call_is_kept_but_is_not_the_answer(tmp_path):
    reply = "Let me check the disk.\n" + call("host_status", {"check": "disk"}) + "\nI will report back."
    code, record, _, chat, _ = prompt_run(tmp_path, [completion(reply), completion("It is 40% full.")])
    assert code == 0 and record["results"]["answer"] == "It is 40% full."
    assert chat.requests[1]["messages"][2]["content"] == reply
    assert record["results"]["steps"][0]["content"] == reply and record["results"]["steps"][0]["tool_calls"][0]["outcome"] == "ok"


def test_malformed_json_inside_the_tags_is_an_error_for_the_model_not_an_answer(tmp_path, capsys):
    reply = 'Checking.\n<tool_call>\n{"name": "host_status", "arguments": {"check": "disk"}\n</tool_call>'
    code, record, _, chat, _ = prompt_run(tmp_path, [completion(reply), completion("Sorry, it is 40% full.")])
    out = capsys.readouterr().out
    assert code == 0 and "  -> (malformed call) " in out and "     <- malformed_call: Error: the text between" in out
    results = record["results"]
    assert results["errors"]["malformed_call"] == 1 and results["tool_calls"] == 1
    (entry,) = results["steps"][0]["tool_calls"]
    assert (entry["name"], entry["outcome"]) == ("", "malformed_call")
    feedback = chat.requests[1]["messages"][3]
    assert feedback["role"] == "user" and "is not valid JSON" in feedback["content"]
    assert '<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>' in feedback["content"]


def test_an_unknown_tool_is_refused_as_in_the_native_format(tmp_path):
    reply = call("restart_service", {"name": "nginx"})
    code, record, _, chat, routes = prompt_run(tmp_path, [completion(reply), completion("I cannot do that.")])
    assert code == 0 and record["results"]["errors"]["unknown_tool"] == 1
    assert not [m for m in routes.mcp_messages if m.get("method") == "tools/call"]
    assert "there is no tool named 'restart_service'" in chat.requests[1]["messages"][3]["content"]


def test_a_call_cut_off_at_max_tokens_is_not_run_and_the_model_is_told_why(tmp_path):
    reply = 'Opening it.\n<tool_call>\n{"name": "create_ticket", "arguments": {"title": "Disk", "body": "The disk is'
    script = [completion(reply, finish_reason="length"), completion("I could not finish the ticket.")]
    code, record, _, chat, _ = prompt_run(tmp_path, script)
    assert code == 0 and not (tmp_path / "tickets.jsonl").exists()
    assert record["results"]["errors"]["malformed_call"] == 1
    assert "reached max_tokens before </tool_call>" in chat.requests[1]["messages"][3]["content"]


def test_the_step_limit_leaves_parsed_calls_unrun(tmp_path, capsys):
    host = FakeHost()
    script = [completion(call("host_status", {"check": "uptime"})) for _ in range(2)]
    code, record, _, _, _ = prompt_run(tmp_path, script, "--max-steps", "2", host=host)
    assert code == 1 and len(host.calls) == 1
    assert '  -> host_status {"check": "uptime"} (not run)' in capsys.readouterr().out
    results = record["results"]
    assert results["stop_reason"] == "step_limit" and results["tool_calls"] == 1
    assert results["steps"][-1]["tool_calls"] == [
        {"id": "call-2-0", "name": "host_status", "arguments": '{"check": "uptime"}', "outcome": "not_run"},
    ]


def test_runs_diff_between_the_two_formats_shows_only_the_format(tmp_path):
    _, native, _, _, _ = agent_run(tmp_path / "a", [completion(None, [tool_call("host_status", {"check": "disk"}, "d")]), completion("ok")])
    _, prompt, _, _, _ = prompt_run(tmp_path / "b", [completion(call("host_status", {"check": "disk"})), completion("ok")])
    for record in (native, prompt):  # each test run has its own ticket file
        record["environment"]["mcp_server"]["meta"]["onprem-llm-evals/settings"]["create_ticket"]["path"] = "tickets.jsonl"
    paths = [path for path, _, _ in runs.differences(native, prompt)]
    assert paths and all(path.startswith("workload.tools.format.") for path in paths)


@pytest.mark.parametrize(("text", "expected"), [
    ("no call here", []),
    ('<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>', [("a", '{"x": 1}', None)]),
    ('<tool_call>{"name": "a"}</tool_call>', [("a", "{}", None)]),
    ('<tool_call>{"name": "a", "arguments": "{\\"x\\": 1}"}</tool_call>', [("a", None, '"arguments" must be a JSON object')]),
    ('<tool_call>{"name": "a", "arguments": {}, "id": 1}</tool_call>', [("a", None, "keys other than")]),
    ('<tool_call>{"arguments": {}}</tool_call>', [("", None, "no tool name")]),
    ('<tool_call>[1]</tool_call>', [("", None, "must be a JSON object, not list")]),
    ("done </tool_call>", [("", None, "has no <tool_call> before it")]),
    ('<tool_call>{"name": "a"}<tool_call>{"name": "b"}</tool_call>', [("", None, "is not closed"), ("b", "{}", None)]),
    ('<tool_call>{"name": "a"}', [("", None, "is not closed")]),
])
def test_how_a_reply_is_read(text, expected):
    calls = parse_calls(text, 1, stopped_at_length=False)
    assert [c.id for c in calls] == [f"call-1-{i}" for i in range(len(expected))]
    for got, (name, arguments, problem) in zip(calls, expected, strict=True):
        assert got.name == name
        if problem is None:
            assert (got.arguments, got.problem) == (arguments, None)
        else:
            assert problem in got.problem


def test_compare_pairs_the_two_formats_by_task_and_shows_what_each_run_did(tmp_path, capsys):
    ticket = {"title": "Disk", "body": "The disk is 86% full.", "severity": "high"}
    agent_run(tmp_path / "a", [completion(None, [tool_call("create_ticket", ticket, "t")]), completion("Opened.")], task="Open a ticket")
    prompt_run(tmp_path / "b", [completion(call("create_ticket", {**ticket, "body": "[placeholder]"})), completion("Opened.")], task="Open a ticket")
    prompt_run(tmp_path / "c", [completion("<tool_call>{oops</tool_call>"), completion("Done.")], task="Check the disk")
    capsys.readouterr()
    runs_dir = tmp_path / "all"
    for run_dir in sorted(tmp_path.glob("*/runs/*")):
        shutil.copytree(run_dir, runs_dir / run_dir.name)

    assert cli.main(["compare", "--runs-dir", str(runs_dir), "--since", "0"]) == 0
    out = capsys.readouterr().out
    first, second, totals = out.split("\n\n")
    assert first.startswith("== Open a ticket  (step limit 8)")
    native_line, prompt_line = [line for line in first.splitlines() if line.startswith("  native") or line.startswith("  prompt")]
    assert "answer" in native_line and "tool calls 1  errors -  tokens 200/20" in native_line
    assert "ticket TKT-0001 high 'Disk': 'The disk is 86% full.'" in first
    assert "ticket TKT-0001 high 'Disk': '[placeholder]'" in first  # what was written, not what the answer said
    assert "  native   no run" in second and "?:malformed_call | answer" in second
    assert "errors {'malformed_call': 1}" in second
    rows = {line.split()[0]: line.split()[-2:] for line in totals.splitlines()[2:] if line.strip()}
    assert rows["runs"] == ["1", "2"] and rows["tickets"] == ["1", "1"] and rows["malformed_call"] == ["0", "1"]


def test_compare_needs_exactly_two_formats(tmp_path, capsys):
    agent_run(tmp_path, [completion("yes")])
    assert cli.main(["compare", "--runs-dir", str(tmp_path / "runs"), "--since", "0"]) == 2
    assert "exactly two tool-call formats, found ['native']" in capsys.readouterr().err


def test_compare_can_set_two_explicit_sets_of_one_format_side_by_side(tmp_path, capsys):
    ids = []
    for name in ("a", "b"):
        prompt_run(tmp_path / name, [completion(call("host_status", {"check": "disk"})), completion("ok")], task="Check the disk")
        (run_dir,) = (tmp_path / name / "runs").iterdir()
        shutil.copytree(run_dir, tmp_path / "all" / run_dir.name)
        ids.append(run_dir.name)
    capsys.readouterr()
    runs_dir = str(tmp_path / "all")
    assert cli.main(["compare", "--runs-dir", runs_dir, ids[0]]) == 2
    assert "give --against" in capsys.readouterr().err
    assert cli.main(["compare", "--runs-dir", runs_dir, ids[0], "--against", ids[1], "--labels", "flags-on", "flags-off"]) == 0
    out = capsys.readouterr().out
    assert f"  flags-on  {ids[0]}  answer" in out and f"  flags-off {ids[1]}  answer" in out
    assert out.count("host_status:ok | answer") == 2 and " s\n" in out  # each run's time from its trace
    header = [line for line in out.splitlines() if "flags-on" in line and "flags-off" in line]
    assert header and "seconds" in out
    assert cli.main(["compare", "--runs-dir", runs_dir, ids[0], "--against", ids[1]]) == 0
    assert "  first    " in capsys.readouterr().out
