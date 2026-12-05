"""`rag eval-generation-compare`: two generation runs of one bank side by side."""

import json

import pytest

from onprem_llm_evals.rag import cli

BANK = {"path": "questions/retrieval.jsonl", "sha256": "b" * 64}


def question(qid, answer, decode_ms, tokens, prompt_tokens=900, start=0):
    return {"id": qid, "answer": answer, "completion_tokens": tokens, "prompt_tokens": prompt_tokens,
            "passages": [{"rank": 1, "doc_id": f"{qid}.md", "start": start, "end": start + 100, "score": 0.5}],
            "durations": {"total_ms": decode_ms + 500.0, "decode_ms": decode_ms}}


def generation(runs, run_id, model, questions, request=None, manifest=None, bank=BANK):
    (runs / run_id).mkdir(parents=True)
    record = {
        "run_id": run_id, "command": "rag eval-generation",
        "environment": {"server": {"manifest": manifest} if manifest else {"manifest": {"unknown": "no manifest"}}},
        "workload": {"questions": bank, "request": {"model": model, "max_tokens": 512, "temperature": 0.0,
                                                    "stream": True, **(request or {})}},
        "results": {"questions": questions},
    }
    (runs / run_id / "run.json").write_text(json.dumps(record))


def judged(runs, run_id, generation_run, outcomes):
    (runs / run_id).mkdir(parents=True)
    record = {"run_id": run_id, "command": "rag eval-judge",
              "workload": {"generation_run": {"run_id": generation_run}},
              "results": {"questions": [{"id": qid, "outcome": o} for qid, o in outcomes.items()]}}
    (runs / run_id / "run.json").write_text(json.dumps(record))


AWQ = {"model": {"id": "Qwen/Qwen2.5-7B-Instruct-AWQ",
                 "snapshot": {"revision": "r", "torch_dtype": "float16",
                              "quantization": {"quant_method": "awq", "bits": 4, "group_size": 128}},
                 "generation_config": {"server_defaults": {"repetition_penalty": 1.05}}}}


@pytest.fixture
def runs(tmp_path):
    runs = tmp_path / "runs"
    generation(runs, "gen-a", "Qwen/Qwen2.5-7B-Instruct",
               [question("q1", "Same.", 4000.0, 81), question("q2", "Long answer.", 6000.0, 121),
                question("q3", "Wrong.", 2000.0, 41)])
    generation(runs, "gen-b", "Qwen/Qwen2.5-7B-Instruct-AWQ",
               [question("q1", "Same.", 1000.0, 81), question("q2", "Other answer.", 2000.0, 101),
                question("q3", "Right.", 1000.0, 41, prompt_tokens=950, start=40)], request={"repetition_penalty": 1.0}, manifest=AWQ)
    judged(runs, "judge-a", "gen-a", {"q1": "correct", "q2": "correct", "q3": "wrong"})
    judged(runs, "judge-b", "gen-b", {"q1": "correct", "q2": "abstained", "q3": "correct"})
    return runs


def test_it_describes_each_run_counts_same_answers_and_times_decode(runs, capsys):
    assert cli.main(["eval-generation-compare", "gen-a", "gen-b", "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "model Qwen/Qwen2.5-7B-Instruct; weights unknown (no server manifest)" in out
    assert "model Qwen/Qwen2.5-7B-Instruct-AWQ; weights awq 4-bit (group size 128), config dtype float16" in out
    assert "request max_tokens=512, temperature=0.0, repetition_penalty=1.0" in out
    assert "server sampling defaults not recorded" in out and "server sampling defaults {'repetition_penalty': 1.05}" in out
    assert "answers word for word the same: 1/3" in out and "differ: q2, q3" in out
    assert "passages (rank, document, start, end) the same: 2/3\n  differ: q3\n" in out
    assert "prompt tokens the same: 2/3\n  differ: q3\n" in out
    assert "judged outcomes" not in out
    rows = {line[:28].strip(): line[28:].split() for line in out.splitlines() if line.startswith(("decode", "completion", "total"))}
    assert rows["decode ms, mean"] == ["4000", "1333"]
    assert rows["decode ms per token, median"] == ["50.0", "20.0"]


def test_with_a_judge_run_of_each_it_shows_how_outcomes_moved(runs, capsys):
    assert cli.main(["eval-generation-compare", "gen-a", "gen-b", "--judge-a", "judge-a", "--judge-b", "judge-b",
                     "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "A: correct 2, wrong 1, abstained 0" in out and "B: correct 2, wrong 0, abstained 1" in out
    assert "questions whose outcome changed: 2" in out
    assert "correct -> abstained: 1 (q2)" in out and "wrong -> correct: 1 (q3)" in out


@pytest.mark.parametrize("argv, message", [
    (["--judge-a", "judge-a"], "for both generation runs, or for neither"),
    (["--judge-a", "judge-b", "--judge-b", "judge-a"], "judged gen-b, not gen-a"),
])
def test_it_refuses_mismatched_judge_runs(runs, capsys, argv, message):
    assert cli.main(["eval-generation-compare", "gen-a", "gen-b", *argv, "--runs-dir", str(runs)]) == 2
    assert message in capsys.readouterr().err


def test_it_refuses_runs_of_different_banks(runs, capsys):
    generation(runs, "gen-c", "m", [], bank={"path": "other.jsonl", "sha256": "c" * 64})
    assert cli.main(["eval-generation-compare", "gen-a", "gen-c", "--runs-dir", str(runs)]) == 2
    assert "different question banks" in capsys.readouterr().err
