"""Compare two sweeps side by side: metrics per concurrency level, then settings.

The metrics section shows, per concurrency level, each sweep's median over
repeats with its min to max, and the ratio of the medians (B over A). The
settings section diffs the run records of the two sweeps pair by pair, a run
of A against the run of B with the same concurrency and repeat, so a reader
sees whether anything other than the server differs.
"""

import json
import shlex
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from onprem_llm_evals import runs
from onprem_llm_evals.host import describe_accelerator
from onprem_llm_evals.server_manifest import describe_weights
from onprem_llm_evals.run_record import RUN_FILE, read_run
from onprem_llm_evals.sweep import SPREAD_METRICS, swap_growth_mb

MISSING_TEXT = "missing"
NOT_RECORDED = {"unknown": "not recorded"}


class SweepNotFound(Exception):
    pass


def load_sweep(runs_dir: Path, sweep_id: str) -> list[dict[str, Any]]:
    """The sweep's run records, ordered by concurrency, then repeat."""
    records = [
        record
        for path in sorted(runs_dir.glob(f"*/{RUN_FILE}"))
        if (record := read_run(path.parent)).get("sweep", {}).get("id") == sweep_id
    ]
    if not records:
        raise SweepNotFound(f"no runs of sweep {sweep_id} in {runs_dir}")
    return sorted(records, key=_key)


def _key(record: dict[str, Any]) -> tuple[int, int]:
    return record["workload"]["load"]["concurrency"], record["sweep"]["repeat"]


def describe_server(records: list[dict[str, Any]]) -> list[str]:
    """Hardware, engine, backend, weights, and launch command from the embedded manifest."""
    manifests = [r["environment"]["server"]["manifest"] for r in records]
    manifest = manifests[0]
    if "unknown" in manifest:
        return [f"server: unknown ({manifest['unknown']})"]
    engine, backend = manifest["engine"], manifest["backend"]
    launch = manifest["launch"]
    env = " ".join(f"{name}={value}" for name, value in launch.get("env", {}).items())
    command = shlex.join(launch["argv"])
    lines = [
        f"hardware: {describe_accelerator(manifest.get('hardware', NOT_RECORDED))}",
        f"engine: {engine['name']} {engine['version']}  "
        f"backend: {backend['name']} {backend['version']}",
        f"model: {manifest['model']['id']}",
        f"weights: {describe_weights(manifest['model'].get('snapshot', NOT_RECORDED))}",
        f"launch: {env + ' ' if env else ''}{command}",
    ]
    distinct = {json.dumps(m, sort_keys=True) for m in manifests}
    if len(distinct) > 1:
        lines.append(f"warning: runs of this sweep embed {len(distinct)} different manifests")
    return lines


def _client_hardware(records: list[dict[str, Any]]) -> str:
    """The machine the sweep measured from: the server's own host, or a remote one."""
    return describe_accelerator(records[0]["environment"]["client"].get("hardware", NOT_RECORDED))


def _stats(values: list[float]) -> tuple[float, float, float] | None:
    if not values:
        return None
    return statistics.median(values), min(values), max(values)


def _cell(stats: tuple[float, float, float] | None) -> str:
    if stats is None:
        return MISSING_TEXT
    median, low, high = stats
    return f"{median:.1f} [{low:.1f}-{high:.1f}]"


def _ratio(a: tuple[float, float, float] | None, b: tuple[float, float, float] | None) -> str:
    if a is None or b is None or not a[0]:
        return "-"
    return f"{b[0] / a[0]:.2f}"


def _repeats_cell(repeats: list[int], other: list[int]) -> str:
    if not repeats:
        return MISSING_TEXT
    text = ",".join(map(str, repeats))
    missing = sorted(set(other) - set(repeats))
    if missing:
        text += f" (missing {','.join(map(str, missing))})"
    return text


def metrics_table(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[str]:
    by_level_a, by_level_b = _by_level(a), _by_level(b)
    rows = [("CONC", "METRIC", "A", "B", "B/A")]
    for level in sorted(by_level_a.keys() | by_level_b.keys()):
        runs_a, runs_b = by_level_a.get(level, []), by_level_b.get(level, [])
        repeats_a = [r["sweep"]["repeat"] for r in runs_a]
        repeats_b = [r["sweep"]["repeat"] for r in runs_b]
        rows.append(
            (
                str(level),
                "repeats",
                _repeats_cell(repeats_a, repeats_b),
                _repeats_cell(repeats_b, repeats_a),
                "",
            )
        )
        for label, unit, get in SPREAD_METRICS:
            stats_a = _stats(_values(runs_a, get))
            stats_b = _stats(_values(runs_b, get))
            rows.append(
                ("", f"{label} ({unit})", _cell(stats_a), _cell(stats_b), _ratio(stats_a, stats_b))
            )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in rows
    ]


def _by_level(records: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    levels: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        levels[record["workload"]["load"]["concurrency"]].append(record)
    return levels


def _values(records: list[dict[str, Any]], get: Any) -> list[float]:
    summaries = [r["results"]["summary"] for r in records]
    return [v for v in (get(s) for s in summaries) if v is not None]


def _observations(records: list[dict[str, Any]]) -> str:
    growth = [g for g in (swap_growth_mb(r) for r in records) if g is not None]
    failed = sum(r["results"]["summary"]["failed"] for r in records)
    swap = f"{max(growth):+.0f} MB" if growth else "unknown"
    return (f"runs: {len(records)}  failed requests: {failed}  swap_growth_max: {swap}  "
            f"kv_cache: {_kv_cache(records)}")


def _kv_cache(records: list[dict[str, Any]]) -> str:
    """The KV cache capacity the server reported (sweeps from before it was recorded: not recorded)."""
    shown = []
    for record in records:
        kv = record["environment"]["server"].get("kv_cache")
        text = "not recorded" if kv is None else "unknown" if "unknown" in kv else f"{kv['tokens']} tokens"
        if text not in shown:
            shown.append(text)
    return ", ".join(shown)


def settings_diff(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[str]:
    """Fields that differ between runs of A and B with the same concurrency and repeat."""
    runs_b = {_key(record): record for record in b}
    pairs = [(record, runs_b[_key(record)]) for record in a if _key(record) in runs_b]
    if not pairs:
        return ["no run pairs with the same concurrency and repeat"]
    found: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))
    for left, right in pairs:
        for path, value_a, value_b in runs.differences(left, right):
            found[path][(runs.show_value(value_a), runs.show_value(value_b))] += 1
    if not found:
        return [f"identical: all {len(pairs)} run pairs have the same environment and workload"]
    lines = [f"{len(found)} field(s) differ across {len(pairs)} run pairs:"]
    for path in sorted(found):
        for (value_a, value_b), count in found[path].items():
            share = "" if count == len(pairs) else f"  ({count} of {len(pairs)} pairs)"
            lines.append(f"{path}: {value_a} -> {value_b}{share}")
    return lines


def compare(runs_dir: Path, sweep_a: str, sweep_b: str) -> list[str]:
    a, b = load_sweep(runs_dir, sweep_a), load_sweep(runs_dir, sweep_b)
    lines = []
    for name, sweep_id, records in (("A", sweep_a, a), ("B", sweep_b, b)):
        lines.append(f"{name}: sweep {sweep_id}")
        lines += [f"   {line}" for line in describe_server(records)]
        lines.append(f"   client: {_client_hardware(records)}")
        lines.append(f"   {_observations(records)}")
    lines.append("")
    lines.append("Per concurrency level: median over repeats [min-max], B/A = ratio of medians")
    lines += metrics_table(a, b)
    lines.append("")
    lines.append("Run record differences (environment and workload, runs paired by concurrency and repeat)")
    lines += settings_diff(a, b)
    return lines
