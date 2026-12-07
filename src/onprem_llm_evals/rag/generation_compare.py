"""Two generation runs of the same bank side by side; offline.

For runs that differ in one setting (the model's weights, a sampling field):
what each run was (model, weights, request, the server's sampling defaults when
the manifest records them), how many questions had the same passages and the
same prompt token count (the input to the model), how many answers are word
for word the same, the
judged outcomes and how they moved question by question (given a judge run of
each), and the decode time.
"""

import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from onprem_llm_evals.rag import judge
from onprem_llm_evals.rag.generation_eval import read_generation_run, source_label_name
from onprem_llm_evals.server_manifest import describe_weights

# How many differing question ids to print before "and N more".
LISTED = 30


def describe(record: dict[str, Any]) -> list[str]:
    """What one run was: the model and weights, the request as sent, and the server's sampling defaults."""
    request = record["workload"]["request"]
    manifest = record["environment"]["server"].get("manifest", {})
    model = manifest.get("model", {}) if isinstance(manifest, dict) else {}
    weights = describe_weights(model["snapshot"]) if "snapshot" in model else "unknown (no server manifest)"
    sent = {k: v for k, v in request.items() if k not in ("model", "stream", "stream_options")}
    generation = model.get("generation_config")
    defaults = (generation or {}).get("server_defaults") if generation else None
    return [
        f"model {request['model']}; weights {weights}",
        "request " + ", ".join(f"{k}={v}" for k, v in sent.items()),
        f"prompt template {record['workload'].get('prompt', {}).get('template_sha256', 'unrecorded')[:12]}; "
        f"source label {source_label_name(record)}",
        "server sampling defaults " + (
            "not recorded (the server applied its own defaults; manifest without generation_config)"
            if defaults is None else str(defaults)),
    ]


def _mean(values: list[float]) -> str:
    return f"{statistics.mean(values):.0f}" if values else "-"


def _median(values: list[float]) -> str:
    return f"{statistics.median(values):.0f}" if values else "-"


def timing(record: dict[str, Any]) -> dict[str, Any]:
    questions = record["results"]["questions"]
    decode = [q["durations"]["decode_ms"] for q in questions if q.get("durations", {}).get("decode_ms") is not None]
    tokens = [q["completion_tokens"] for q in questions if q.get("completion_tokens")]
    per_token = [q["durations"]["decode_ms"] / (q["completion_tokens"] - 1) for q in questions
                 if q.get("durations", {}).get("decode_ms") is not None and (q.get("completion_tokens") or 0) > 1]
    total = [q["durations"]["total_ms"] for q in questions if q.get("durations", {}).get("total_ms") is not None]
    return {"decode": decode, "tokens": tokens, "per_token": per_token, "total": total}


def _passages(question: dict[str, Any]) -> list[tuple[Any, ...]]:
    """The passages the answer was generated from, as positions; the same positions mean the same text."""
    return [(p["rank"], p["doc_id"], p["start"], p["end"]) for p in question.get("passages") or []]


def _ids(ids: list[str]) -> str:
    shown = ", ".join(ids[:LISTED])
    return shown + (f", and {len(ids) - LISTED} more" if len(ids) > LISTED else "")


def compare(a: dict[str, Any], b: dict[str, Any], outcomes: tuple[dict[str, Any], dict[str, Any]] | None) -> list[str]:
    """The report; `outcomes` is each run's judged questions by id, or None without judge runs."""
    if a["workload"]["questions"]["sha256"] != b["workload"]["questions"]["sha256"]:
        raise ValueError("the two runs answered different question banks")
    first = {q["id"]: q for q in a["results"]["questions"]}
    second = {q["id"]: q for q in b["results"]["questions"]}
    ids = [i for i in first if i in second]
    lines = []
    for name, record in (("A", a), ("B", b)):
        lines.append(f"{name} {record['run_id']}")
        lines += [f"  {line}" for line in describe(record)]
    lines.append("")
    for label, key in (("passages (rank, document, start, end) the same", _passages),
                       ("prompt tokens the same", lambda q: q.get("prompt_tokens"))):
        unlike = [i for i in ids if key(first[i]) != key(second[i])]
        lines.append(f"{label}: {len(ids) - len(unlike)}/{len(ids)}")
        if unlike:
            lines.append(f"  differ: {_ids(unlike)}")
    differ = [i for i in ids if first[i]["answer"] != second[i]["answer"]]
    lines.append(f"answers word for word the same: {len(ids) - len(differ)}/{len(ids)}")
    if differ:
        lines.append(f"  differ: {_ids(differ)}")
    if outcomes is not None:
        lines += ["", f"judged outcomes ({', '.join(judge.OUTCOMES)})"]
        for name, judged in zip(("A", "B"), outcomes):
            counts = Counter(judged[i]["outcome"] for i in ids if i in judged)
            lines.append(f"  {name}: " + ", ".join(f"{o} {counts[o]}" for o in judge.OUTCOMES))
        moved = Counter((outcomes[0][i]["outcome"], outcomes[1][i]["outcome"]) for i in ids
                        if i in outcomes[0] and i in outcomes[1] and outcomes[0][i]["outcome"] != outcomes[1][i]["outcome"])
        lines.append(f"  questions whose outcome changed: {sum(moved.values())}")
        for (was, now), n in sorted(moved.items(), key=lambda item: (-item[1], item[0])):
            changed = [i for i in ids if i in outcomes[0] and i in outcomes[1]
                       and (outcomes[0][i]["outcome"], outcomes[1][i]["outcome"]) == (was, now)]
            lines.append(f"    {was} -> {now}: {n} ({_ids(changed)})")
    lines += ["", f"{'timing per question':28} {'A':>10} {'B':>10}"]
    ta, tb = timing(a), timing(b)
    for label, key, fn in (("decode ms, mean", "decode", _mean), ("decode ms, median", "decode", _median),
                           ("completion tokens, mean", "tokens", _mean),
                           ("decode ms per token, median", "per_token", lambda v: f"{statistics.median(v):.1f}" if v else "-"),
                           ("total ms, mean", "total", _mean)):
        lines.append(f"{label:28} {fn(ta[key]):>10} {fn(tb[key]):>10}")
    return lines


def print_compare(runs_dir: Path, run_a: str, run_b: str, judge_a: str | None, judge_b: str | None) -> int:
    if (judge_a is None) != (judge_b is None):
        raise ValueError("give a judge run for both generation runs, or for neither")
    a, b = read_generation_run(runs_dir, run_a), read_generation_run(runs_dir, run_b)
    outcomes = None
    if judge_a is not None and judge_b is not None:
        outcomes = (judge.outcomes_by_id(runs_dir, judge_a, run_a), judge.outcomes_by_id(runs_dir, judge_b, run_b))
    for line in compare(a, b, outcomes):
        print(line)
    return 0
