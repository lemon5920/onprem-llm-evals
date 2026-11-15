"""Run records: one directory per command invocation under `runs/`.

`runs/<run_id>/run.json` holds the record and `runs/<run_id>/trace.jsonl` one
span per line. A record has three parts: `environment` (client and server),
`workload` (what was sent), and `results` (what came back).
"""

import importlib.metadata
import json
import platform
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from onprem_llm_evals.host import describe_hardware, describe_os, power_source
from onprem_llm_evals.trace import Tracer

SCHEMA_VERSION = 1
DEFAULT_RUNS_DIR = Path("runs")
RUN_FILE = "run.json"
TRACE_FILE = "trace.jsonl"


def describe_client() -> dict[str, Any]:
    return {
        "hardware": describe_hardware(),
        "os": describe_os(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("onprem-llm-evals", "httpx")
        },
        "git": _git_state(),
        "power_source": power_source(),
    }


def _git_state() -> dict[str, Any]:
    source_dir = Path(__file__).parent

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(source_dir), *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"unknown": "source is not in a git checkout"}
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else status != ""}


def time_ordered_id(wall_ns: int) -> str:
    """`20261115T134042864Z-3fa9c1`: UTC start time to the millisecond, then random hex."""
    stamp = datetime.fromtimestamp(wall_ns / 1e9, tz=UTC)
    prefix = stamp.strftime("%Y%m%dT%H%M%S") + f"{stamp.microsecond // 1000:03d}Z"
    return f"{prefix}-{secrets.token_hex(3)}"


def new_run_dir(runs_dir: Path, tracer: Tracer) -> tuple[str, Path]:
    """Create a fresh run directory named by start time plus a random suffix.

    The timestamp makes names sort by start time; `mkdir` without `exist_ok`
    turns the unlikely collision into a retry instead of an overwrite.
    """
    runs_dir.mkdir(parents=True, exist_ok=True)
    while True:
        run_id = time_ordered_id(tracer.origin_wall_ns)
        path = runs_dir / run_id
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return run_id, path


def write_run(run_dir: Path, record: dict[str, Any], tracer: Tracer) -> None:
    (run_dir / RUN_FILE).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    with (run_dir / TRACE_FILE).open("w") as trace_file:
        for span in tracer.to_jsonl_records():
            trace_file.write(json.dumps(span, ensure_ascii=False) + "\n")


def read_run(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / RUN_FILE).read_text())
