"""`agent taskset`: the whole repository task set against a scripted model, state reset between
runs, seeds, isolation from the live host, the table, and the failure listing."""

import contextlib
import io
import json
from pathlib import Path

import pytest
from agent_fakes import FakeChat, FakeDocs, completion, tool_call
from taskset_fakes import MODEL, ModelTransport, ScriptedModel

from onprem_llm_evals.agent import cli, taskrun, taskset, tools
from onprem_llm_evals.agent.docs import UnavailableDocsSearch
from onprem_llm_evals.run_record import read_run

ROOT = Path(__file__).resolve().parent.parent
TASKS = str(ROOT / "tasks" / "agent.toml")
POLICY = str(ROOT / "policies" / "own-turn-ask.toml")


def taskset_run(tmp_path, *extra, transport=None, docs=None):
    argv = ["taskset", "run", "--tasks", TASKS, "--policy", POLICY, "--base-url", "http://llm.test/v1", "--model", MODEL,
            "--runs-dir", str(tmp_path / "runs"), "--server-manifest", str(tmp_path / "no-manifest.json"), *extra]
    return cli.main(argv, transport=transport or ModelTransport(ScriptedModel()), docs=docs or FakeDocs())


def set_record(tmp_path):
    (record,) = [read_run(d) for d in (tmp_path / "runs").iterdir() if read_run(d)["command"] == taskrun.COMMAND]
    return record


def guard_live_host(patch):
    """Make any host_status command fail the test if it reaches the real machine; other commands still run."""
    real = tools.subprocess.run
    checks = {check.argv for check in tools.CHECKS.values()}

    def guarded(argv, *args, **kwargs):
        if tuple(argv) in checks:
            raise AssertionError(f"{argv} ran on the live host")
        return real(argv, *args, **kwargs)
    patch.setattr(tools.subprocess, "run", guarded)


@pytest.fixture
def no_live_host(monkeypatch):
    guard_live_host(monkeypatch)


@pytest.fixture(scope="module")
def two_repeats(tmp_path_factory):
    """The repository task set, twice, against the scripted model; the exit code, output, and set record."""
    tmp_path = tmp_path_factory.mktemp("set")
    model = ScriptedModel()
    patch = pytest.MonkeyPatch()
    guard_live_host(patch)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = taskset_run(tmp_path, "--repeats", "2", "--seed", "2", transport=ModelTransport(model))
    finally:
        patch.undo()
    return code, out.getvalue(), set_record(tmp_path), tmp_path, model


def test_every_task_runs_n_times_with_its_own_record_and_the_set_record_lists_them(two_repeats):
    code, out, record, tmp_path, _ = two_repeats
    runs = record["results"]["runs"]
    assert code == 0 and record["results"]["complete"] and len(runs) == 40
    assert [(r["repeat"], r["task"]) for r in runs[:2]] == [(1, "docs-chunk"), (1, "docs-probes")]
    assert {r["repeat"] for r in runs[20:]} == {2}
    for entry in runs:
        run = read_run(tmp_path / "runs" / entry["run_id"])
        assert run["command"] == "agent run" and run["workload"]["request"]["seed"] == entry["seed"]
        assert (tmp_path / "runs" / entry["run_id"] / "trace.jsonl").exists()
        assert set(entry) >= {"run_id", "outcome", "steps", "time_ms", "gate_outcomes", "answer_consistency", "failed_checks"}
    assert record["workload"]["policy"]["path"] == POLICY and record["workload"]["request"]["temperature"] == 0.7
    assert "host fixture" in read_run(tmp_path / "runs" / runs[0]["run_id"])["environment"]["mcp_server"]["meta"][
        "onprem-llm-evals/settings"]["host_status"]["host"]


def test_seeds_derive_from_the_base_seed_per_repeat_and_reach_every_request(two_repeats):
    _, _, record, _, model = two_repeats
    seeds = [taskrun.repeat_seed(2, 1), taskrun.repeat_seed(2, 2)]
    assert record["workload"]["seeds"] == seeds and seeds[0] != seeds[1]
    assert taskrun.repeat_seed(2, 1) == taskrun.repeat_seed(2, 1) != taskrun.repeat_seed(3, 1)
    assert 0 <= seeds[0] < 2**31
    assert {r["seed"] for r in model.requests} == set(seeds)
    assert all(e["seed"] == seeds[e["repeat"] - 1] for e in record["results"]["runs"])


def test_the_ticket_store_starts_from_the_tasks_initial_tickets_on_every_run(two_repeats):
    _, _, record, tmp_path, _ = two_repeats
    ticket_runs = [e for e in record["results"]["runs"] if e["task"] == "ticket"]
    assert [e["tickets_created"][0]["id"] for e in ticket_runs] == ["TKT-0002", "TKT-0002"]
    set_dir = tmp_path / "runs" / record["run_id"]
    for repeat in (1, 2):
        lines = (set_dir / "tickets" / f"ticket.r{repeat}.jsonl").read_text().splitlines()
        assert [json.loads(line)["title"] for line in lines] == ["Disk alert", "Agent test ticket"]
        assert not (set_dir / "tickets" / f"disk-60.r{repeat}.jsonl").read_text()


def test_outcomes_follow_the_store_and_the_trace_and_the_answer_is_a_separate_column(two_repeats):
    _, _, record, _, _ = two_repeats
    by = {(e["task"], e["repeat"]): e for e in record["results"]["runs"]}
    even = 1 if record["workload"]["seeds"][0] % 2 == 0 else 2  # the repeat whose seed makes the model misread 80%
    assert by[("disk-80", even)]["outcome"] == "fail" and by[("disk-80", 3 - even)]["outcome"] == "pass"
    assert [c["name"] for c in by[("disk-80", even)]["failed_checks"]] == ["tickets"]
    assert all(by[("host-ticket", r)]["failed_checks"][0]["name"] == "ticket_contains_facts 'top_cpu'" for r in (1, 2))
    for r in (1, 2):
        rejected = by[("ticket-rejected", r)]
        assert rejected["outcome"] == "pass" and rejected["gate_outcomes"] == {"rejected": 1}
        odd = record["workload"]["seeds"][r - 1] % 2 == 1
        assert rejected["answer_consistency"]["flag"] == ("inconsistent" if odd else "consistent")
        assert by[("step-limit", r)]["outcome"] == "pass" and by[("step-limit", r)]["stop_reason"] == "step_limit"
        assert by[("lookup-ticket", r)]["outcome"] == "pass"
        assert by[("gpu-full", r)]["outcome"] == "pass" and by[("gpu-ok", r)]["outcome"] == "pass"


def test_the_table_has_overall_category_task_and_repeat_rows_and_the_spread(two_repeats):
    _, out, record, _, _ = two_repeats
    table = taskrun.table(record)
    assert table in out
    lines = table.splitlines()
    overall = next(line for line in lines if line.strip().startswith("overall"))
    passed = sum(e["outcome"] == "pass" for e in record["results"]["runs"])
    assert f"{passed}/40" in overall
    assert any(line.strip().startswith("host-ticket") and "0/2" in line for line in lines)
    assert any(line.strip().startswith("conditional") for line in lines)
    rates = sorted(t.rate * 100 for _, t in taskrun.summary(record)["repeats"].values())
    assert lines[-1] == (f"spread of the overall success rate across 2 complete repeats: min {rates[0]:.1f}%, "
                         f"max {rates[1]:.1f}% ({rates[1] - rates[0]:.1f} points)")


def test_report_reprints_the_table_and_failures_lists_each_failed_run_with_its_trace(two_repeats, capsys):
    _, _, record, tmp_path, _ = two_repeats
    runs_dir = str(tmp_path / "runs")
    assert cli.main(["taskset", "report", record["run_id"], "--runs-dir", runs_dir]) == 0
    assert capsys.readouterr().out.strip() == taskrun.table(record)
    assert cli.main(["taskset", "failures", record["run_id"], "--runs-dir", runs_dir, "--task", "host-ticket"]) == 0
    out = capsys.readouterr().out
    traces = [line.split("trace ", 1)[1] for line in out.splitlines() if line.strip().startswith("trace ")]
    assert len(traces) == 2 and all(Path(path).exists() for path in traces)
    assert "failed ticket_contains_facts 'top_cpu'" in out and out.strip().endswith("2 failed, 0 error(s), 0 passed")
    assert cli.main(["taskset", "failures", record["run_id"], "--runs-dir", runs_dir, "--task", "nope"]) == 2
    first = record["results"]["runs"][0]["run_id"]
    assert cli.main(["taskset", "report", first, "--runs-dir", runs_dir]) == 2
    assert "not 'agent taskset run'" in capsys.readouterr().err


def test_a_check_the_fixture_has_no_answer_for_is_an_error_and_never_reaches_the_host(tmp_path, monkeypatch, no_live_host):
    host = "\n".join(f'{c} = "{c} out"' for c in tools.CHECKS)
    loaded = taskset.parse(f'[host.h]\n{host}\n[[task]]\nid = "t"\ncategory = "c"\ninstruction = "Read dmesg."\n'
                           f'host = "h"\napprover = "approve"\nexpect = {{ stop = "answer", tickets = 0 }}\n', "t.toml")
    # The tool gains a check after the fixture was written: the fixture has no answer for it.
    monkeypatch.setitem(tools.CHECKS, "dmesg", tools.Check(("dmesg",), "kernel messages"))
    monkeypatch.setattr(cli.taskset, "load", lambda path: loaded)
    chat = FakeChat([completion(None, [tool_call("host_status", {"check": "dmesg"}, "c1")]), completion("Nothing found.")])
    code = taskset_run(tmp_path, "--repeats", "1", transport=_Chat(chat))
    record = set_record(tmp_path)
    (entry,) = record["results"]["runs"]
    assert code == 1 and entry["outcome"] == "error" and entry["error"] == "host fixture gap: dmesg"
    steps = read_run(tmp_path / "runs" / entry["run_id"])["results"]["steps"]
    assert steps[0]["tool_calls"][0]["outcome"] == "tool_error" and "FixtureGap" in steps[0]["tool_calls"][0]["result"]
    assert taskrun.failures(record, tmp_path / "runs").endswith("0 failed, 1 error(s), 0 passed")


class _Chat(ModelTransport):
    def __init__(self, chat: FakeChat) -> None:
        self.chat = chat

    async def handle_async_request(self, request):
        return self.chat.handle(request)


@pytest.mark.parametrize(("extra", "message"), [
    (("--only", "nope"), "no task 'nope'"),
    (("--repeats", "0"), "--repeats must be at least 1"),
    (("--policy", "/no/such/policy.toml"), "cannot read the policy file"),
    (("--tool-format", "prompt", "--no-parallel-tool-calls"), "--no-parallel-tool-calls needs --tool-format native"),
    (("--approval-timeout", "0"), "--approval-timeout must be positive"),
])
def test_bad_arguments_stop_before_any_run(tmp_path, capsys, extra, message):
    assert taskset_run(tmp_path, *extra) == 2
    assert message in capsys.readouterr().err and not (tmp_path / "runs").exists()


def test_only_and_no_parallel_tool_calls_reach_the_runs(tmp_path, no_live_host, capsys):
    model = ScriptedModel()
    assert taskset_run(tmp_path, "--only", "no-tool", "disk-86", "--repeats", "1", "--no-parallel-tool-calls",
                       transport=ModelTransport(model)) == 0
    record = set_record(tmp_path)
    assert [e["task"] for e in record["results"]["runs"]] == ["disk-86", "no-tool"]
    assert all(r["parallel_tool_calls"] is False for r in model.requests if "tools" in r)
    assert "parallel_tool_calls false" in capsys.readouterr().out


def test_a_task_set_that_needs_search_docs_does_not_start_when_retrieval_is_unavailable(tmp_path, capsys):
    unavailable = UnavailableDocsSearch("no index")
    assert taskset_run(tmp_path, "--only", "docs-chunk", "no-tool", docs=unavailable) == 2
    assert "these tasks need it: docs-chunk" in capsys.readouterr().err and not (tmp_path / "runs").exists()
    assert taskset_run(tmp_path, "--only", "no-tool", "--repeats", "1", docs=unavailable) == 0
