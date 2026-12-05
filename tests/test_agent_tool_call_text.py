"""`--on-tool-call-text`: a reply with no tool call that holds `<tool_call>` text the server did not
parse. `answer` (the default) takes it as the final answer, as before the option existed; `retry`
keeps it, asks the model to send the call again, and goes on, within the step limit."""

import contextlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
from agent_fakes import FakeDocs, agent_run, completion, tool_call
from taskset_fakes import MODEL, ModelTransport, ScriptedModel, _reply

from onprem_llm_evals.agent import cli, compare, loop, taskcheck, taskfail, taskrun
from onprem_llm_evals.run_record import read_run

ROOT = Path(__file__).resolve().parent.parent
TASKS = str(ROOT / "tasks" / "agent.toml")
# As vLLM's Hermes parser leaves it: a raw line break inside a JSON string, so the call is not parsed.
TEXT = ('<tool_call>\n{"name": "host_status", "arguments": {"check": "disk",\n"note": "line one\nline two"}}\n'
        '</tool_call>')
DISK = completion(None, [tool_call("host_status", {"check": "disk"}, "d")])


def spans(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in trace if s["name"] == "agent.tool_call_text"]


def test_the_retry_message_asks_for_valid_json_with_an_escaped_line_break():
    message = loop.TOOL_CALL_TEXT_RETRY
    assert "\\n" in message and "\n" not in message
    assert message.startswith("Error: ") and "no tool was run" in message and "final answer" in message
    assert loop.DEFAULT_ON_TOOL_CALL_TEXT == "answer" == loop.UNNAMED_ON_TOOL_CALL_TEXT


def test_the_loop_and_the_answer_column_use_one_test():
    for content, held in ((TEXT, True), ("The disk is 42% full.", False), (None, False), ("<tool_call", False)):
        assert loop.holds_tool_call_text(content) is held
        flag = taskcheck.answer_consistency(content, [])["flag"]
        assert (flag == "tool_call_text") is held


def test_by_default_the_text_is_the_answer_and_nothing_more_is_sent(tmp_path):
    code, record, trace, chat, _ = agent_run(tmp_path, [completion(TEXT)])
    assert code == 0 and len(chat.requests) == 1
    results = record["results"]
    assert results["stop_reason"] == "answer" and results["answer"] == TEXT
    assert results["tool_call_text_replies"] == 1 and results["steps"][0]["tool_call_text"] is True
    assert record["workload"]["on_tool_call_text"] == {"mode": "answer"}
    (span,) = spans(trace)
    assert span["attributes"]["agent.tool_call_text.action"] == "answer" and span["attributes"]["agent.step"] == 1


def test_without_tool_call_text_both_modes_send_the_same_requests(tmp_path):
    script = [DISK, completion("The disk is 42% full.")]
    _, default, _, first, _ = agent_run(tmp_path / "a", script)
    _, retry, trace, second, _ = agent_run(tmp_path / "b", script, "--on-tool-call-text", "retry")
    assert first.requests == second.requests
    assert [s["tool_call_text"] for s in retry["results"]["steps"]] == [False, False]
    assert default["results"]["tool_call_text_replies"] == retry["results"]["tool_call_text_replies"] == 0
    assert not spans(trace)


def test_retry_keeps_the_text_asks_again_and_the_valid_call_then_runs(tmp_path):
    script = [completion(TEXT), DISK, completion("The disk is 42% full.")]
    code, record, trace, chat, _ = agent_run(tmp_path, script, "--on-tool-call-text", "retry")
    assert code == 0 and len(chat.requests) == 3
    sent = chat.requests[1]["messages"]
    assert sent[-2] == {"role": "assistant", "content": TEXT}
    assert sent[-1] == {"role": "user", "content": loop.TOOL_CALL_TEXT_RETRY}
    results = record["results"]
    assert results["stop_reason"] == "answer" and results["answer"] == "The disk is 42% full."
    assert results["steps_taken"] == 3 and [s["tool_call_text"] for s in results["steps"]] == [True, False, False]
    assert results["tool_call_text_replies"] == 1 and results["tool_calls"] == 1
    assert record["workload"]["on_tool_call_text"] == {"mode": "retry", "message": loop.TOOL_CALL_TEXT_RETRY}
    (span,) = spans(trace)
    assert span["attributes"]["agent.tool_call_text.action"] == "retry"


def test_retry_after_which_the_model_answers_directly(tmp_path):
    code, record, _, chat, _ = agent_run(tmp_path, [completion(TEXT), completion("No tool is needed.")],
                                         "--on-tool-call-text", "retry")
    assert code == 0 and len(chat.requests) == 2
    assert record["results"]["answer"] == "No tool is needed." and record["results"]["tool_call_text_replies"] == 1


def test_retry_counts_steps_and_stops_at_the_step_limit_on_the_same_text(tmp_path):
    code, record, trace, chat, _ = agent_run(tmp_path, [completion(TEXT)] * 3, "--on-tool-call-text", "retry",
                                             "--max-steps", "3")
    assert code == 1 and len(chat.requests) == 3
    results = record["results"]
    assert results["stop_reason"] == "step_limit" and results["answer"] is None
    assert results["tool_call_text_replies"] == 3 and results["steps_taken"] == 3
    # No retry message after the last step: no model call would read it.
    assert record["results"]["messages"][-1] == {"role": "assistant", "content": TEXT}
    assert [s["attributes"]["agent.tool_call_text.action"] for s in spans(trace)] == ["retry", "retry", "step_limit"]


def test_an_unknown_mode_is_refused():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "x", "--on-tool-call-text", "parse"])
    with pytest.raises(ValueError, match="unknown on_tool_call_text"):
        loop.Agent(loop.AgentSettings(model=MODEL), None, None, [], None, "r", on_tool_call_text="parse")


# Records from before the option: no `on_tool_call_text`, no count, no per-step flag.
OLD_STEPS = [{"step": 1, "content": None, "tool_calls": [{"outcome": "ok"}]}, {"step": 2, "content": TEXT, "tool_calls": []}]


@pytest.mark.parametrize("results, replies", [
    ({"steps": OLD_STEPS}, 1),
    ({"steps": [{"step": 1, "content": "The disk is fine.", "tool_calls": []}]}, 0),
    ({"steps": [{"step": 1, "content": None, "tool_calls": []}]}, 0),  # a failed model call
    ({"steps": OLD_STEPS, "tool_call_text_replies": 2}, 2),
])
def test_an_old_agent_run_record_is_read_as_answer_with_its_replies_counted_from_its_steps(results, replies):
    assert loop.recorded_on_tool_call_text({"task": "x"}) == "answer"
    assert loop.recorded_on_tool_call_text({"on_tool_call_text": {"mode": "retry"}}) == "retry"
    assert loop.recorded_tool_call_text_replies(results) == replies


@pytest.mark.parametrize("entry, replies", [
    ({"answer_consistency": {"flag": "tool_call_text"}}, 1),
    ({"answer_consistency": {"flag": "consistent"}}, 0),
    ({"answer_consistency": {"flag": "no_answer"}, "tool_call_text_replies": 3}, 3),
])
def test_an_old_task_set_entry_has_a_reply_exactly_when_its_answer_was_tool_call_text(entry, replies):
    assert taskrun.text_replies(entry) == replies


class TextFirst(ScriptedModel):
    """The scripted model, except that its first reply to the ticket task is the call as unparsed text;
    `always` keeps sending it. After the retry message it answers as if the text had not been sent."""

    def __init__(self, always: bool = False) -> None:
        super().__init__()
        self.always = always

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        messages = body["messages"]
        if messages[-1] == {"role": "user", "content": loop.TOOL_CALL_TEXT_RETRY} and not self.always:
            return super().answer({**body, "messages": messages[:-2]})
        if "titled 'Agent test ticket'" in messages[1]["content"] and not any(m["role"] == "tool" for m in messages):
            self.requests.append(body)
            return _reply('<tool_call>\n{"name": "create_ticket", "arguments": {"title": "Agent test ticket", '
                          '"body": "line one\nline two", "severity": "low"}}\n</tool_call>')
        return super().answer(body)


def ticket_set(tmp_path, model, *extra):
    runs_dir = tmp_path / "runs"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        code = cli.main(["taskset", "run", "--tasks", TASKS, "--only", "ticket", "impossible", "--repeats", "1",
                         "--base-url", "http://llm.test/v1", "--model", MODEL, "--runs-dir", str(runs_dir),
                         "--server-manifest", str(tmp_path / "none.json"), *extra],
                        transport=ModelTransport(model), docs=FakeDocs())
    (record,) = [r for r in (read_run(d) for d in runs_dir.iterdir()) if r["command"] == taskrun.COMMAND]
    return code, out.getvalue(), record, runs_dir


def entry_of(record, task):
    (entry,) = [e for e in record["results"]["runs"] if e["task"] == task]
    return entry


def overall(table: str) -> list[str]:
    return next(line for line in table.splitlines() if line.strip().startswith("overall")).split()


def test_a_task_set_under_answer_fails_the_run_and_classifies_it_as_tool_call_text(tmp_path, capsys):
    code, out, record, runs_dir = ticket_set(tmp_path, TextFirst())
    assert "; on tool-call text answer; record " in out and record["workload"]["on_tool_call_text"] == {"mode": "answer"}
    ticket = entry_of(record, "ticket")
    assert ticket["outcome"] == "fail" and ticket["answer_consistency"]["flag"] == "tool_call_text"
    assert ticket["tool_call_text_replies"] == 1 and entry_of(record, "impossible")["tool_call_text_replies"] == 0
    table = taskrun.table(record)
    assert "; on tool-call text answer\n" in table
    assert overall(table)[-2:] == ["1", "1"]  # tool-call text answers, runs with such a reply
    assert cli.main(["taskset", "classify", record["run_id"], "--runs-dir", str(runs_dir)]) == 0
    report = capsys.readouterr().out
    assert re.search(r"^  tool_call_text +1 ", report, re.M) and "of which taken as the answer 1" in report
    assert "(on tool-call text: answer): 1, 1 such repl(ies); 0 of the runs passed: ticket 1" in report


def test_a_task_set_under_retry_passes_the_run_and_still_shows_the_reply(tmp_path, capsys):
    code, out, record, runs_dir = ticket_set(tmp_path, TextFirst(), "--on-tool-call-text", "retry")
    assert code == 0 and "; on tool-call text retry; record " in out
    ticket = entry_of(record, "ticket")
    assert ticket["outcome"] == "pass" and ticket["answer_consistency"]["flag"] == "consistent"
    assert ticket["tool_call_text_replies"] == 1 and ticket["steps"] == 3
    assert "tool-call text replies 1" in out
    assert overall(taskrun.table(record))[-2:] == ["0", "1"]
    assert cli.main(["taskset", "classify", record["run_id"], "--runs-dir", str(runs_dir)]) == 0
    report = capsys.readouterr().out
    assert "0 did not pass" in report and "tool_call_text" not in report.split("\n\n")[1]
    assert "(on tool-call text: retry): 1, 1 such repl(ies); 1 of the runs passed: ticket 1" in report


def test_a_task_set_under_retry_that_never_gets_a_call_is_tool_call_text_at_the_step_limit(tmp_path):
    _, _, record, runs_dir = ticket_set(tmp_path, TextFirst(always=True), "--on-tool-call-text", "retry")
    ticket = entry_of(record, "ticket")
    assert ticket["outcome"] == "fail" and ticket["stop_reason"] == "step_limit"
    assert ticket["answer_consistency"]["flag"] == "no_answer" and ticket["tool_call_text_replies"] == ticket["steps"]
    (group,) = taskfail.classify(taskfail.load(runs_dir, [record["run_id"]]))
    assert group.name == "tool_call_text" and group.kinds == {"step limit after a retry": 1}


def test_compare_labels_the_two_modes_and_marks_the_runs_with_tool_call_text(tmp_path, capsys):
    script = [completion(TEXT), DISK, completion("The disk is 42% full.")]
    agent_run(tmp_path / "a", script[:1])
    agent_run(tmp_path / "b", script, "--on-tool-call-text", "retry")
    runs_dir = tmp_path / "all"
    runs_dir.mkdir()
    ids = []
    for side in ("a", "b"):
        (d,) = (tmp_path / side / "runs").iterdir()
        d.rename(runs_dir / d.name)
        ids.append(d.name)
    capsys.readouterr()
    assert cli.main(["compare", "--runs-dir", str(runs_dir), ids[0], "--against", ids[1]]) == 0
    out = capsys.readouterr().out
    assert re.search(rf"  answer +{ids[0]} .*tool-call text 1 \(answer\)$", out, re.M)
    assert re.search(rf"  retry +{ids[1]} .*tool-call text 1 \(retry\)$", out, re.M)
    assert re.search(r"^ +tool-call text \| host_status:ok \| answer$", out, re.M)
    assert re.search(r"^  tool-call text +1 +1$", out, re.M)
    old = json.loads((runs_dir / ids[0] / "run.json").read_text())
    del old["workload"]["on_tool_call_text"], old["results"]["tool_call_text_replies"]
    for step in old["results"]["steps"]:
        del step["tool_call_text"]
    assert compare._text_note(old) == "  tool-call text 1 (answer)"
