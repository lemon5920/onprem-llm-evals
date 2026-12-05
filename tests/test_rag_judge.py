"""The LLM judge: strict parsing, outcomes, the labelled set, calibration, and a
run against a fake judge server. No server, network, or model."""

import json
from pathlib import Path

import httpx
import pytest

from onprem_llm_evals.rag import cli, judge, prompt

JUDGE_MODEL = "org/judge"
ABSTAIN = prompt.ABSTENTION["en"]


@pytest.mark.parametrize(("text", "expected"), [
    ("VERDICT: STATED\nREASON: It says so.", ("stated", "It says so.")),
    ("\n  VERDICT: NOT_STATED  \n\nREASON: Silent on it.\n", ("not_stated", "Silent on it.")),
    ("VERDICT: CONTRADICTED\nREASON: Names another function.", ("contradicted", "Names another function.")),
    ("VERDICT: stated\nREASON: lower case", (None, None)),
    ("**VERDICT: STATED**\nREASON: markdown", (None, None)),
    ("VERDICT: STATED", (None, None)),
    ("VERDICT: STATED\nREASON: a\nextra line", (None, None)),
    ("VERDICT: MOSTLY\nREASON: hedged", (None, None)),
    ("REASON: swapped\nVERDICT: STATED", (None, None)),
    ("VERDICT: STATED\nREASON:", (None, None)),
])
def test_only_the_exact_two_line_reply_parses(text, expected):
    assert judge.parse(text) == expected


def generated(qid, answer, hit=True, error=None, language="en", variant_of=None):
    return {
        "id": qid, "corpus": "c", "language": language, "variant_of": variant_of, "question": f"q {qid}",
        "trace_id": f"t-{qid}", "answer": answer, "error": error, "finish_reason": "stop",
        "gold_in_passages": {"direct": hit, "all": hit},
        # The gold span and the one passage given: inside it for a hit, elsewhere for a miss.
        "answers": [{"doc_id": "c/a.md", "start": 10, "end": 20, "grade": "direct"}],
        "passages": [{"rank": 1, "doc_id": "c/a.md", "start": 0 if hit else 100, "end": 50 if hit else 150}],
    }


@pytest.mark.parametrize(("question", "verdicts", "expected"), [
    (generated("a", "x"), ["stated", "stated"], ("correct", None)),
    (generated("a", "x"), ["stated", "not_stated"], ("wrong", "incomplete")),
    (generated("a", "x"), ["contradicted", "not_stated"], ("wrong", "contradicted")),
    (generated("a", "x"), ["stated", None], ("unjudged", None)),
    (generated("a", f"  {ABSTAIN}\n"), [], ("abstained", None)),
    (generated("a", prompt.ABSTENTION["zh-TW"]), [], ("abstained", None)),
    (generated("a", "", error="boom"), [], ("no_answer", None)),
])
def test_an_answers_outcome_follows_from_its_verdicts(question, verdicts, expected):
    assert judge.outcome(question, verdicts) == expected


def test_kappa_is_one_for_agreement_and_zero_for_chance():
    assert judge.kappa([("stated", "stated"), ("not_stated", "not_stated")]) == 1.0
    # Each side says each class half the time, independently: kappa 0.
    pairs = [("stated", "stated"), ("stated", "not_stated"), ("not_stated", "stated"), ("not_stated", "not_stated")]
    assert judge.kappa(pairs) == 0.0


FACTS = {"a": ["Fact a0.", "Fact a1."], "b": ["Fact b0."]}
ENTRIES = [
    {"id": "a", "language": "en"}, {"id": "b", "language": "en"},
    {"id": "b-zh", "language": "zh-TW", "variant_of": "b"},
]


def label(qid, index, answer, value, language="en", a=None, b=None, resolution="agreed"):
    return {
        "id": qid, "fact_index": index, "fact": FACTS[qid.removesuffix("-zh")][index], "language": language,
        "generation_run": "gen", "answer_sha256": judge.sha256(answer), "answer": answer, "label": value,
        "reason": "r", "labellers": {"A": a or value, "B": b or value}, "resolution": resolution,
    }


def test_a_valid_labelled_set_has_no_problems():
    labels = [label("a", 0, "x", "stated"), label("b-zh", 0, "y", "not_stated", language="zh-TW",
                                                  a="stated", b="not_stated", resolution="third_pass")]
    assert judge.check_labels(labels, FACTS, ENTRIES) == []


def test_each_kind_of_label_problem_is_reported():
    bad = [
        label("a", 0, "x", "stated"),
        label("a", 0, "x", "stated"),  # duplicate
        {**label("a", 1, "x", "stated"), "fact": "Another fact."},
        {**label("a", 0, "x", "stated"), "fact_index": 5},
        {**label("b", 0, "x", "stated"), "answer_sha256": "0" * 64},
        {**label("b", 0, "x", "maybe")},
        label("b", 0, "z", "stated", a="stated", b="not_stated"),  # disagreement marked agreed
        {**label("a", 1, "x", "stated"), "language": "zh-TW"},
        {"id": "a"},
        {**label("a", 0, "x", "stated"), "id": "nope"},
    ]
    problems = "\n".join(judge.check_labels(bad, FACTS, ENTRIES))
    for expected in ("labelled twice", "fact text differs", "has no fact 5", "not the SHA-256",
                     "is not one of", "does not match the two labels", "language 'zh-TW' differs",
                     "keys must be exactly", "nope is not in the bank"):
        assert expected in problems


def judge_record(entries):
    """A judge run record as `judge.judge` writes it, reduced to what calibration reads."""
    questions = []
    for qid, answer, verdicts in entries:
        q = generated(qid, answer)
        facts = [{"fact_index": i, "verdict": v, "malformed": v is None, "error": None, "reason": None}
                 for i, v in enumerate(verdicts)]
        result, wrong = judge.outcome(q, verdicts)
        questions.append({"id": qid, "answer_sha256": judge.sha256(answer), "outcome": result, "wrong": wrong,
                          "facts": facts if result != "abstained" else []})
    return {"run_id": "j", "results": {"questions": questions}}


def test_calibration_scores_only_asked_pairs_against_an_always_stated_baseline():
    record = judge_record([("a", "x", ["stated", None]), ("b", ABSTAIN, [])])
    labels = [label("a", 0, "x", "stated"), label("a", 1, "x", "contradicted"), label("b", 0, ABSTAIN, "not_stated")]

    found = judge.calibration(record, labels)

    assert found["decided_by_code"] == 1 and found["malformed"] == 1
    three = found["three"]
    assert (three["n"], three["agree"]) == (2, 1)
    assert three["recall"]["stated"] == (1, 1) and three["recall"]["contradicted"] == (0, 1)
    assert three["precision"]["stated"] == (1, 1) and three["precision"]["contradicted"] == (0, 0)
    assert found["confusion"]["contradicted"] == [0, 0, 0, 1]
    # Stated or not: the malformed reply still disagrees with "not stated".
    assert (found["binary"]["agree"], found["binary"]["n"]) == (1, 2)
    # Always STATED agrees on the stated pair only, and finds no not_stated fact.
    assert found["three_baseline"]["agree"] == 1
    assert found["binary_baseline"]["recall"]["not_stated"] == (0, 1)
    # The labels make "a" wrong; the judge left it unjudged; always STATED calls it correct.
    assert (found["answers"]["agree"], found["answers"]["n"]) == (0, 1)
    assert found["answers_baseline"]["agree"] == 0


def test_binary_merges_contradicted_into_not_stated():
    assert [judge.binary(v) for v in ("stated", "not_stated", "contradicted", judge.MALFORMED)] == \
        ["stated", "not_stated", "not_stated", judge.MALFORMED]


def test_the_reference_table_needs_every_answer_decided_by_the_labels():
    record = judge_record([("a", "x", ["stated", "stated"]), ("b", ABSTAIN, [])])
    for q in record["results"]["questions"]:
        q.update(corpus="c", language="en", gold_in_passages={"direct": True}, abstention_appended=False)

    partial = judge.reference_report(record, [label("a", 0, "x", "stated")])
    full = judge.reference_report(record, [label("a", 0, "x", "stated"), label("a", 1, "x", "not_stated")])

    assert "decide 1 of 2 answers" in partial[0]
    assert full[-1] == "answers in the same cell as the judge's: 1/2; differ: a"


def test_control_pairs_must_cross_corpora_and_expect_not_stated():
    entries = [{"id": "a", "corpus": "x", "language": "en"}, {"id": "b", "corpus": "y", "language": "en"},
               {"id": "c", "corpus": "x", "language": "en"}]
    facts = {"a": ["Fact a0."], "b": ["Fact b0."], "c": ["Fact c0."]}
    good = {"id": "a", "fact_from": "b", "fact_index": 0, "fact": "Fact b0.", "generation_run": "g",
            "answer_sha256": "0" * 64, "expected": "not_stated"}

    assert judge.check_control([good], facts, entries) == []
    problems = "\n".join(judge.check_control([
        {**good, "fact_from": "c", "fact": "Fact c0."},
        {**good, "id": "b", "fact_from": "a", "fact": "wrong text"},
        {**good, "id": "c", "expected": "stated"},
    ], facts, entries))
    for expected in ("same corpus", "is not a's fact 0", "expected must be not_stated"):
        assert expected in problems


def test_calibration_refuses_a_judge_run_of_other_answers():
    record = judge_record([("a", "x", ["stated", "stated"])])
    with pytest.raises(ValueError, match="not the labelled answer"):
        judge.calibration(record, [label("a", 0, "different", "stated")])


class FakeJudge:
    def __init__(self, replies):
        self.replies = replies
        self.bodies = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": JUDGE_MODEL, "root": JUDGE_MODEL,
                                                       "owned_by": "vllm", "max_model_len": 4096}]})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.33.0"})
        body = json.loads(request.content)
        self.bodies.append(body)
        user = body["messages"][-1]["content"]
        fact = user.split("Fact: ", 1)[1].split("\n", 1)[0]
        events = [
            {"choices": [{"delta": {"content": self.replies[fact]}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 200, "completion_tokens": 12}},
        ]
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())


def write_generation_run(runs: Path, questions: list[dict]) -> str:
    run_id = "20261202T000000000Z-gen000"
    (runs / run_id).mkdir(parents=True)
    record = {
        "run_id": run_id, "command": "rag eval-generation",
        "workload": {"prompt": {"template_sha256": "t" * 64}, "request": {"model": "org/answerer"},
                     "questions": {"path": "bank.jsonl", "sha256": "b" * 64}},
        "results": {"questions": questions},
    }
    (runs / run_id / "run.json").write_text(json.dumps(record))
    return run_id


@pytest.mark.parametrize("pair, message", [
    ({"id": "a", "answer_sha256": "0" * 64, "generation_run": "20261202T162432361Z-acede8"},
     "control a: the generation run's answer is not the one the control names (1 of 1 pairs differ); "),
    ({"id": "zz", "answer_sha256": "0" * 64, "generation_run": "x"}, "control: zz not in generation run"),
])
def test_a_control_file_made_for_another_generation_run_fails_before_any_judge_request(tmp_path, capsys, pair, message):
    facts = tmp_path / "facts.jsonl"
    facts.write_text(json.dumps({"id": "a", "facts": [{"fact": "Fact a0."}]}) + "\n")
    runs = tmp_path / "runs"
    gen = write_generation_run(runs, [generated("a", "Answer a [1].")])
    control = tmp_path / "control.jsonl"
    control.write_text(json.dumps({"fact_from": "b", "fact_index": 0, "fact": "Fact b0.", "expected": "not_stated",
                                   **pair}) + "\n")
    server = FakeJudge({"Fact a0.": "VERDICT: STATED", "Fact b0.": "VERDICT: NOT_STATED"})
    code = cli.main(["eval-judge", gen, "--model", JUDGE_MODEL, "--facts", str(facts), "--runs-dir", str(runs),
                     "--control", str(control), "--server-manifest", str(tmp_path / "none.json")],
                    transport=httpx.MockTransport(server.handle))
    assert code == 2 and server.bodies == []
    assert [d.name for d in runs.iterdir()] == [gen]
    err = capsys.readouterr().err
    assert message in err
    if pair["id"] == "a":
        assert f"made from generation run(s) 20261202T162432361Z-acede8, not {gen}" in err


def test_eval_judge_asks_one_question_per_fact_and_records_outcomes(tmp_path, capsys):
    facts = tmp_path / "facts.jsonl"
    facts.write_text("\n".join(json.dumps({"id": qid, "facts": [{"fact": f} for f in texts]})
                               for qid, texts in FACTS.items()) + "\n")
    runs = tmp_path / "runs"
    gen = write_generation_run(runs, [
        generated("a", "Answer a [1]."),
        generated("b", f"Answer b. {ABSTAIN}", hit=False),
        generated("b-zh", "答案 b。", language="zh-TW", variant_of="b"),
        generated("c-abstain", ABSTAIN),
    ])
    (tmp_path / "facts.jsonl").write_text(
        facts.read_text() + json.dumps({"id": "c-abstain", "facts": [{"fact": "Fact c."}]}) + "\n")
    server = FakeJudge({
        "Fact a0.": "VERDICT: STATED\nREASON: yes",
        "Fact a1.": "VERDICT: CONTRADICTED\nREASON: no",
        "Fact b0.": "Sure! VERDICT: STATED",
        "Fact c.": "VERDICT: STATED\nREASON: never asked",
    })

    control = tmp_path / "control.jsonl"
    control.write_text(json.dumps({
        "id": "a", "fact_from": "c-abstain", "fact_index": 0, "fact": "Fact c.", "generation_run": gen,
        "answer_sha256": judge.sha256("Answer a [1]."), "expected": "not_stated"}) + "\n")
    code = cli.main(["eval-judge", gen, "--model", JUDGE_MODEL, "--facts", str(facts), "--runs-dir", str(runs),
                     "--control", str(control), "--server-manifest", str(tmp_path / "none.json")],
                    transport=httpx.MockTransport(server.handle))

    assert code == 0
    (run_dir,) = [d for d in runs.iterdir() if d.name != gen]
    record = json.loads((run_dir / "run.json").read_text())
    by_id = {q["id"]: q for q in record["results"]["questions"]}
    assert by_id["a"]["outcome"] == "wrong" and by_id["a"]["wrong"] == "contradicted"
    assert by_id["b"]["outcome"] == "unjudged" and by_id["b"]["abstention_appended"]
    assert by_id["b"]["facts"][0]["malformed"] and by_id["b"]["facts"][0]["raw"] == "Sure! VERDICT: STATED"
    assert by_id["b-zh"]["facts"][0]["fact"] == "Fact b0."  # the original's English fact
    assert by_id["c-abstain"]["outcome"] == "abstained" and by_id["c-abstain"]["facts"] == []
    assert len(server.bodies) == 5  # a0, a1, b0, b-zh0, the control pair; never the pure abstention
    (paired,) = record["results"]["control"]
    assert paired["fact_from"] == "c-abstain" and paired["verdict"] == "stated"
    assert all(body["temperature"] == 0.0 for body in server.bodies)
    assert all("passage" not in body["messages"][-1]["content"].lower() for body in server.bodies)
    assert record["workload"]["prompt"]["template_sha256"] == judge.TEMPLATE_SHA256
    assert record["workload"]["generation_run"]["run_id"] == gen
    out = capsys.readouterr().out
    assert "malformed=2" in out  # b and b-zh share the malformed reply
    assert f"run_id={run_dir.name}" in out

    code = cli.main(["eval-judge-report", run_dir.name, "--runs-dir", str(runs), "--against", run_dir.name])
    assert code == 0
    out = capsys.readouterr().out
    assert "verdicts 4/4 identical" in out
    assert "said STATED or CONTRADICTED on 1/1" in out


def test_eval_judge_refuses_a_model_the_server_does_not_serve(tmp_path, capsys):
    facts = tmp_path / "facts.jsonl"
    facts.write_text(json.dumps({"id": "a", "facts": [{"fact": "Fact a0."}]}) + "\n")
    runs = tmp_path / "runs"
    gen = write_generation_run(runs, [generated("a", "x")])
    server = FakeJudge({})

    code = cli.main(["eval-judge", gen, "--model", "other/model", "--facts", str(facts), "--runs-dir", str(runs),
                     "--server-manifest", str(tmp_path / "none.json")],
                    transport=httpx.MockTransport(server.handle))

    assert code == 2 and not server.bodies
    assert "not 'other/model'" in capsys.readouterr().err


def test_eval_judge_sends_1_05_by_default_and_server_sends_none(tmp_path, capsys):
    facts = tmp_path / "facts.jsonl"
    facts.write_text(json.dumps({"id": "a", "facts": [{"fact": "Fact a0."}]}) + "\n")
    runs = tmp_path / "runs"
    gen = write_generation_run(runs, [generated("a", "Answer a [1].")])
    for extra, sent in (((), 1.05), (("--repetition-penalty", "server"), None), (("--repetition-penalty", "1.0"), 1.0)):
        server = FakeJudge({"Fact a0.": "VERDICT: STATED\nREASON: yes"})
        before = set(runs.iterdir())
        code = cli.main(["eval-judge", gen, "--model", JUDGE_MODEL, "--facts", str(facts), "--runs-dir", str(runs),
                         "--server-manifest", str(tmp_path / "none.json"), *extra],
                        transport=httpx.MockTransport(server.handle))
        assert code == 0
        (run_dir,) = set(runs.iterdir()) - before
        request = json.loads((run_dir / "run.json").read_text())["workload"]["request"]
        assert request.get("repetition_penalty") == sent
        assert [body.get("repetition_penalty") for body in server.bodies] == [sent]
        if sent is None:
            assert "repetition_penalty" not in request and "repetition_penalty" not in server.bodies[0]
    capsys.readouterr()


def judged_record(questions, outcomes):
    results = [{**{k: q[k] for k in ("id", "corpus", "language", "gold_in_passages")}, "outcome": o, "wrong": None,
                "abstention_appended": False, "facts": []} for q, o in zip(questions, outcomes)]
    return {"workload": {"request": {"model": JUDGE_MODEL}, "prompt": {"template_sha256": "t" * 64},
                         "generation_run": {"run_id": "gen"}},
            "results": {"questions": results}}


def test_the_loose_table_moves_a_question_whose_passage_holds_an_indirect_span_and_strict_stays():
    near = generated("near", "Answer.", hit=False)
    near["answers"].append({"doc_id": "c/a.md", "start": 110, "end": 120, "grade": "indirect"})
    questions = [generated("a", "Answer."), near, generated("far", "Answer.", hit=False)]
    record = judged_record(questions, ["correct", "correct", "wrong"])
    loose = judge.loose_hits({"results": {"questions": questions}})
    assert loose == {"a": True, "near": True, "far": False}
    lines = judge.attribution_report(record, loose)
    strict_row, loose_row = [line.split() for line in lines if line.startswith("all ")]
    assert strict_row[3:7] == ["1", "0", "1", "1"]  # hit correct, hit wrong, miss wrong, miss correct
    assert loose_row[3:7] == ["2", "0", "1", "0"]
    assert lines[-1] == "loose hits that are not strict hits: 1 (near)"
    # Without the generation run's hits, the report is the strict part alone.
    assert lines[:len(judge.attribution_report(record))] == judge.attribution_report(record)


def test_the_judge_report_says_when_the_generation_run_is_not_there(tmp_path, capsys):
    runs = tmp_path / "runs"
    (runs / "judge").mkdir(parents=True)
    record = {**judged_record([generated("a", "Answer.")], ["correct"]), "run_id": "judge", "command": judge.COMMAND,
              "results": {**judged_record([generated("a", "Answer.")], ["correct"])["results"], "control": []}}
    (runs / "judge" / "run.json").write_text(json.dumps(record))
    assert cli.main(["eval-judge-report", "judge", "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "-- loose hit: generation run gen is not in" in out and "the same, hit = loose" not in out
