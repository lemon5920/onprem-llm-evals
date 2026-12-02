"""Compare retrieval eval runs made on the same question bank.

`rag eval-compare` puts several runs side by side per scope and corpus: strict
recall at each k with MRR, strict recall within each character budget, and
context cost. `rag eval-paired` compares two runs question by question: per
scope and corpus, at one k and one budget, how many English originals both
runs hit, only one hit, or neither, with an exact two-sided sign test on the
discordant questions, and which questions flipped.

`rag eval-agree` compares two runs of the same configuration made on
different machines (or engines) ranking by ranking: how many of the rankings
have the same top 5 and top 10 passages and the same strict rank, and how far
the scores of the passages both rankings hold apart.

All refuse runs whose banks differ (by SHA-256), since a different bank
changes the gold spans each question is scored against.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from onprem_llm_evals.load import percentile
from onprem_llm_evals.rag import score
from onprem_llm_evals.rag.retrieval_eval import (
    ALL,
    SCOPES,
    budget_lines,
    DEFAULT_GOLD,
    budgets,
    context,
    gold_line,
    hit_at_k,
    with_gold,
    metrics,
    originals,
    rank,
    read_eval_run,
    strategy_label,
    table,
    within_budget,
)

OUTCOMES = ("both", "only_a", "only_b", "neither")


class BankMismatch(Exception):
    pass


def read_runs(runs_dir: Path, run_ids: Sequence[str]) -> list[dict[str, Any]]:
    records = [read_eval_run(runs_dir, run_id) for run_id in run_ids]
    banks = {record["workload"]["questions"]["sha256"] for record in records}
    if len(banks) > 1:
        listed = ", ".join(
            f"{record['run_id']}={record['workload']['questions']['sha256'][:12]}" for record in records
        )
        raise BankMismatch(f"the runs were scored against different question banks: {listed}")
    return records


def label(record: dict[str, Any]) -> str:
    return f"{record['workload']['index']['collection']}/{strategy_label(record)}"


def labels(records: list[dict[str, Any]]) -> list[str]:
    """Each run's collection, with the run id's suffix where two runs share one."""
    names = [label(record) for record in records]
    return [
        name if names.count(name) == 1 else f"{name}@{record['run_id'][-6:]}"
        for name, record in zip(names, records)
    ]


def _runs_header(records: list[dict[str, Any]]) -> list[str]:
    rows = [["run", "run_id", "index", "chunker", "depth"]]
    for name, record in zip(labels(records), records):
        index = record["workload"]["index"]
        rows.append([
            name, record["run_id"], index["index_run_id"], index["chunker"]["method"],
            str(record["workload"]["retrieval"]["depth"]),
        ])
    bank = records[0]["workload"]["questions"]
    return [f"bank {bank['path']} sha256={bank['sha256'][:12]}", *table(rows)]


def compare_report(
    records: list[dict[str, Any]], ks: Sequence[int], amounts: Sequence[int], gold: str = DEFAULT_GOLD
) -> list[str]:
    names = labels(records)
    per_run = [with_gold(record["results"]["questions"], gold) for record in records]
    metric_rows = [metrics(results, ks) for results in per_run]
    budget_rows = [budgets(results, amounts) for results in per_run]
    cost_rows = [context(results, ks) for results in per_run]
    corpora = list(dict.fromkeys(q["corpus"] for q in originals(per_run[0]))) + [ALL]
    lines = [*_runs_header(records), gold_line(gold)]
    for scope, scope_text in SCOPES.items():
        lines += ["", f"== scope={scope}: {scope_text}", "-- strict hit at k"]
        rows = [["corpus", "run", "n", *(f"recall@{k}" for k in ks), f"MRR@{score.MRR_CUTOFF}"]]
        for corpus in corpora:
            for name, run_metrics in zip(names, metric_rows):
                row = next(
                    r for r in run_metrics
                    if r["scope"] == scope and r["criterion"] == "strict"
                    and r["dimension"] is None and r["corpus"] == corpus
                )
                rows.append([
                    corpus, name, str(row["n"]),
                    *(f"{r['recall']:.3f} [{r['low']:.2f},{r['high']:.2f}]" for r in row["recall"]),
                    f"{row['mrr']:.3f}",
                ])
        lines += table(rows)
        lines += ["", "-- strict hit within a character budget, then the mean number of passages that fit"]
        ordered, row_labels = [], []
        for corpus in corpora:
            for name, run_budgets in zip(names, budget_rows):
                ordered.append(next(r for r in run_budgets if r["scope"] == scope and r["corpus"] == corpus))
                row_labels.append(name)
        lines += budget_lines(ordered, row_labels)
        lines += ["", "-- context cost of the top-k: mean total characters / mean total tokens"]
        rows = [["corpus", "run", "n", *(f"top-{k}" for k in ks)]]
        for corpus in corpora:
            for name, run_costs in zip(names, cost_rows):
                cost = next(c for c in run_costs if c["scope"] == scope and c["corpus"] == corpus)
                rows.append([
                    corpus, name, str(cost["n"]),
                    *(f"{c['chars']:.0f} / {c['tokens']:.0f}" for c in cost["top_k"]),
                ])
        lines += table(rows)
    return lines


def print_compare(
    runs_dir: Path, run_ids: Sequence[str], ks: Sequence[int] | None, gold: str = DEFAULT_GOLD
) -> int:
    records = read_runs(runs_dir, run_ids)
    depth = min(record["workload"]["retrieval"]["depth"] for record in records)
    ks = sorted(set(ks)) if ks else [k for k in score.KS if k <= depth]
    if any(not 1 <= k <= depth for k in ks):
        raise ValueError(f"k must be between 1 and the runs' smallest depth {depth}")
    for line in compare_report(records, ks, score.BUDGETS, gold):
        print(line)
    return 0


def _outcome(a: bool, b: bool) -> str:
    return "both" if a and b else "only_a" if a else "only_b" if b else "neither"


def paired(
    a: list[dict[str, Any]], b: list[dict[str, Any]], scope: str, k: int, amount: int
) -> dict[str, Any]:
    """Per corpus and in total, the four outcomes, the sign test, and the flips,
    at k and at the budget, over English originals."""
    b_by_id = {q["id"]: q for q in b}
    pairs = [(q, b_by_id[q["id"]]) for q in originals(a)]
    corpora = list(dict.fromkeys(q["corpus"] for q, _ in pairs))
    tests = {
        f"k={k}": lambda q: hit_at_k(q, scope, k),
        f"{amount} chars": lambda q: within_budget(q, scope, amount)[0],
    }
    result: dict[str, Any] = {"scope": scope, "rows": [], "flips": {}}
    for name, test in tests.items():
        outcomes = {qa["id"]: _outcome(test(qa), test(qb)) for qa, qb in pairs}
        for corpus in [*corpora, ALL]:
            members = [qa["id"] for qa, _ in pairs if corpus in (ALL, qa["corpus"])]
            counts = {outcome: sum(1 for i in members if outcomes[i] == outcome) for outcome in OUTCOMES}
            result["rows"].append({
                "test": name, "corpus": corpus, "n": len(members), **counts,
                "p": score.sign_test(counts["only_a"], counts["only_b"]),
            })
        result["flips"][name] = {
            side: [
                (qa, qb) for qa, qb in pairs if outcomes[qa["id"]] == side
            ]
            for side in ("only_a", "only_b")
        }
    return result


def _ranks(question: dict[str, Any], scope: str, amount: int) -> str:
    found = rank(question, scope, "strict")
    _, fit, _ = within_budget(question, scope, amount)
    return f"rank {found if found is not None else '-'}, {fit} fit"


def paired_report(records: list[dict[str, Any]], k: int, amount: int, gold: str = DEFAULT_GOLD) -> list[str]:
    a, b = records
    name_a, name_b = labels(records)
    questions_a, questions_b = (with_gold(r["results"]["questions"], gold) for r in records)
    lines = [*_runs_header(records), gold_line(gold)]
    lines.append(f"A = {name_a}, B = {name_b}; English originals; strict hits; p is the exact two-sided sign test")
    for scope, scope_text in SCOPES.items():
        result = paired(questions_a, questions_b, scope, k, amount)
        lines += ["", f"== scope={scope}: {scope_text}"]
        rows = [["at", "corpus", "n", "both", "only A", "only B", "neither", "p"]]
        for row in result["rows"]:
            rows.append([
                row["test"], row["corpus"], str(row["n"]),
                *(str(row[outcome]) for outcome in OUTCOMES), f"{row['p']:.3f}",
            ])
        lines += table(rows)
        for name, sides in result["flips"].items():
            for side, flipped in sides.items():
                winner = "A" if side == "only_a" else "B"
                lines.append(f"-- {name}, hit only in {winner} ({len(flipped)}):")
                for qa, qb in flipped:
                    lines.append(
                        f"   {qa['id']}  A: {_ranks(qa, scope, amount)}; B: {_ranks(qb, scope, amount)}  "
                        f"{qa['question']}"
                    )
    return lines


def print_paired(runs_dir: Path, run_a: str, run_b: str, k: int, amount: int, gold: str = DEFAULT_GOLD) -> int:
    records = read_runs(runs_dir, [run_a, run_b])
    depth = min(record["workload"]["retrieval"]["depth"] for record in records)
    if not 1 <= k <= depth:
        raise ValueError(f"k must be between 1 and the runs' smallest depth {depth}")
    if amount <= 0:
        raise ValueError(f"the budget must be positive, got {amount}")
    for line in paired_report(records, k, amount, gold):
        print(line)
    return 0


# Rankings agree on a passage when it is the same span of the same document;
# point ids depend on the order the index was written in.
def _key(item: dict[str, Any]) -> tuple[str, int, int]:
    return (item["doc_id"], item["start"], item["end"])


AGREE_TOPS = (5, 10)
# Score differences are taken over the passages both rankings hold in their
# first SCORED_TOP places, the depth that reranking reorders.
SCORED_TOP = 50


def agreement(a: list[dict[str, Any]], b: list[dict[str, Any]], scope: str) -> dict[str, Any]:
    """Per scope: rankings with the same top k (in order, and as a set), the
    same strict rank, and the absolute score differences of shared passages.
    Every question counts, variants included: each is its own ranking."""
    b_by_id = {q["id"]: q for q in b}
    found: dict[str, Any] = {"scope": scope, "n": 0, "same_rank": 0, "differ": [], "diffs": {}}
    for k in AGREE_TOPS:
        found[f"top{k}_order"] = found[f"top{k}_set"] = 0
    for qa in a:
        qb = b_by_id[qa["id"]]
        ra, rb = qa["scopes"][scope]["ranking"], qb["scopes"][scope]["ranking"]
        found["n"] += 1
        for k in AGREE_TOPS:
            ka, kb = [_key(i) for i in ra[:k]], [_key(i) for i in rb[:k]]
            found[f"top{k}_order"] += ka == kb
            found[f"top{k}_set"] += set(ka) == set(kb)
        if [_key(i) for i in ra[:5]] != [_key(i) for i in rb[:5]]:
            found["differ"].append(qa["id"])
        found["same_rank"] += rank(qa, scope, "strict") == rank(qb, scope, "strict")
        b_items = {_key(i): i for i in rb[:SCORED_TOP]}
        for item in ra[:SCORED_TOP]:
            other = b_items.get(_key(item))
            if other is None:
                continue
            for field in ("score", "first_stage_score"):
                if field in item and field in other:
                    found["diffs"].setdefault(field, []).append(abs(item[field] - other[field]))
    return found


def agree_report(records: list[dict[str, Any]], gold: str = DEFAULT_GOLD) -> list[str]:
    a, b = records
    name_a, name_b = (label(record) for record in records)
    if name_a != name_b:
        raise ValueError(f"the runs use different configurations: {name_a} and {name_b}")
    questions_a, questions_b = (with_gold(r["results"]["questions"], gold) for r in records)
    if {q["id"] for q in questions_a} != {q["id"] for q in questions_b}:
        raise ValueError("the runs ranked different questions")
    lines = [*_runs_header(records), gold_line(gold)]
    lines.append(
        f"A = {a['run_id']}, B = {b['run_id']}; every question (variants included) is one ranking per scope; "
        "passages match by doc_id, start, and end"
    )
    rows = [["scope", "rankings", "top5 same order", "top5 same set", "top10 same order", "top10 same set",
             "same strict rank"]]
    results = [agreement(questions_a, questions_b, scope) for scope in SCOPES]
    for found in results:
        rows.append([
            found["scope"], str(found["n"]),
            *(str(found[f"top{k}_{kind}"]) for k in AGREE_TOPS for kind in ("order", "set")),
            str(found["same_rank"]),
        ])
    lines += table(rows)
    lines.append(f"-- |score A - score B| over the passages both rankings hold in their top {SCORED_TOP}")
    rows = [["scope", "score", "pairs", "max", "p50", "p90", "p99"]]
    for found in results:
        for field, diffs in found["diffs"].items():
            rows.append([
                found["scope"], field, str(len(diffs)),
                *(f"{value:.3g}" for value in (max(diffs), *(percentile(diffs, p) for p in (50, 90, 99)))),
            ])
    lines += table(rows)
    for found in results:
        lines.append(f"-- scope={found['scope']}: top 5 differs in order or content ({len(found['differ'])}): "
                     + (" ".join(found["differ"]) or "none"))
    return lines


def print_agree(runs_dir: Path, run_a: str, run_b: str, gold: str = DEFAULT_GOLD) -> int:
    for line in agree_report(read_runs(runs_dir, [run_a, run_b]), gold):
        print(line)
    return 0
