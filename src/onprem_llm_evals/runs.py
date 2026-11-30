"""List recorded runs, compare the settings of two runs, and compare two sweeps."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onprem_llm_evals import compare
from onprem_llm_evals.run_record import DEFAULT_RUNS_DIR, RUN_FILE, read_run

COMPARED_SECTIONS = ("environment", "workload")
# Timestamps that differ between otherwise identical setups.
IGNORED_PATHS = {
    "environment.server.manifest.started_at",
    "environment.embedding_server.manifest.started_at",
    "workload.index.embedding_server_manifest.started_at",
}
MISSING = object()


@dataclass(frozen=True)
class KnownBlock:
    """Stands in for a block's fields when the other run has it as unknown."""

    fields: int


def _is_unknown(value: Any) -> bool:
    return isinstance(value, dict) and value.keys() == {"unknown"}


def flatten(value: Any, path: str) -> dict[str, Any]:
    """Map each leaf to a dotted path, indexing lists like `argv[3]`.

    An `{"unknown": reason}` block is one leaf, so it lines up against the
    whole block it replaces.
    """
    if isinstance(value, dict) and value and not _is_unknown(value):
        leaves: dict[str, Any] = {}
        for key, child in value.items():
            leaves.update(flatten(child, f"{path}.{key}"))
        return leaves
    if isinstance(value, list) and value:
        leaves = {}
        for index, child in enumerate(value):
            leaves.update(flatten(child, f"{path}[{index}]"))
        return leaves
    return {path: value}


def compared_leaves(record: dict[str, Any]) -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    for section in COMPARED_SECTIONS:
        leaves.update(flatten(record.get(section, MISSING), section))
    return {path: value for path, value in leaves.items() if path not in IGNORED_PATHS}


def differences(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    left, right = compared_leaves(a), compared_leaves(b)
    _fold_under_unknown(left, right)
    _fold_under_unknown(right, left)
    paths = sorted(left.keys() | right.keys())
    return [
        (path, left.get(path, MISSING), right.get(path, MISSING))
        for path in paths
        if left.get(path, MISSING) != right.get(path, MISSING)
    ]


def _fold_under_unknown(leaves: dict[str, Any], other: dict[str, Any]) -> None:
    for path, value in other.items():
        if not _is_unknown(value):
            continue
        below = [p for p in leaves if p.startswith((path + ".", path + "["))]
        if below:
            for p in below:
                del leaves[p]
            leaves[path] = KnownBlock(len(below))


def show_value(value: Any) -> str:
    if value is MISSING:
        return "<missing>"
    if isinstance(value, KnownBlock):
        return f"<{value.fields} known fields>"
    return json.dumps(value, ensure_ascii=False)


def _summary(record: dict[str, Any]) -> tuple[str, str, str, str, str]:
    workload = record.get("workload", {}).get("request", {})
    manifest = record.get("environment", {}).get("server", {}).get("manifest", {})
    engine = manifest.get("engine")
    engine_text = f"{engine['name']} {engine['version']}" if engine else "unknown"
    return (
        record.get("run_id", "?"),
        record.get("started_at", "?"),
        str(workload.get("model", "?")),
        engine_text,
        "stream" if workload.get("stream") else "no-stream",
    )


def list_runs(runs_dir: Path) -> int:
    run_files = sorted(runs_dir.glob(f"*/{RUN_FILE}"))
    if not run_files:
        print(f"no runs in {runs_dir}")
        return 0
    rows = [("RUN_ID", "STARTED_AT", "MODEL", "ENGINE", "STREAM")]
    rows += [_summary(read_run(path.parent)) for path in run_files]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)) + "  " + row[-1])
    return 0


def diff_runs(runs_dir: Path, a: str, b: str) -> int:
    found = differences(read_run(runs_dir / a), read_run(runs_dir / b))
    if not found:
        print(f"identical: {a} and {b} have the same environment and workload")
        return 0
    print(f"{len(found)} field(s) differ between {a} and {b}:")
    for path, left, right in found:
        print(f"{path}: {show_value(left)} -> {show_value(right)}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list runs, oldest first")
    diff = commands.add_parser(
        "diff",
        help="show environment and workload fields that differ; exit 1 if any",
    )
    diff.add_argument("run_a")
    diff.add_argument("run_b")
    sweeps = commands.add_parser(
        "compare",
        help="show two sweeps' metrics per concurrency level side by side, "
        "then the run record fields that differ",
    )
    sweeps.add_argument("sweep_a")
    sweeps.add_argument("sweep_b")
    args = parser.parse_args(argv)

    try:
        if args.command == "list":
            return list_runs(args.runs_dir)
        if args.command == "compare":
            for line in compare.compare(args.runs_dir, args.sweep_a, args.sweep_b):
                print(line)
            return 0
        return diff_runs(args.runs_dir, args.run_a, args.run_b)
    except (FileNotFoundError, compare.SweepNotFound) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
