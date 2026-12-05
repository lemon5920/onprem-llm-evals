"""Sweep concurrency levels with a closed-loop load and print TTFT and throughput.

Every (repeat, concurrency) pair is one run with its own run record and
trace. Each record also holds the KV cache capacity the server reports
(`environment.server.kv_cache`). Repeats are the outer loop, so drift over the sweep (heat, memory)
spreads across all concurrency levels instead of landing on one.
"""

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import server_manifest
from onprem_llm_evals import workload as workloads
from onprem_llm_evals.chat import DEFAULT_BASE_URL, DEFAULT_MODEL, describe_kv_cache, describe_server
from onprem_llm_evals.host import memory_free_percent, power_source, swap_usage
from onprem_llm_evals.load import LoadSpec, request_metrics, run_closed_loop, summarize
from onprem_llm_evals.run_record import (
    DEFAULT_RUNS_DIR,
    SCHEMA_VERSION,
    describe_client,
    new_run_dir,
    time_ordered_id,
    write_run,
)
from onprem_llm_evals.trace import Tracer
from onprem_llm_evals.workload import Workload, WorkloadError

STOPPED_LOW_MEMORY = 3

ROW_FORMAT = (
    "{run_id:<27} {concurrency:>4} {repeat:>3} {n:>4} {failed:>4} {conn:>4} "
    "{ttft_p50:>9} {ttft_p95:>9} {itl_p50:>8} {decode_p50:>8} {e2e_p50:>8} "
    "{throughput:>8}  {mem:>7} {swap:>8}  {out_tokens:<9} {finish}"
)
HEADER = ROW_FORMAT.format(
    run_id="RUN_ID",
    concurrency="CONC",
    repeat="REP",
    n="N",
    failed="FAIL",
    conn="CONN",
    ttft_p50="TTFT_P50",
    ttft_p95="TTFT_P95",
    itl_p50="ITL_P50",
    decode_p50="DEC_P50",
    e2e_p50="E2E_P50",
    throughput="TPUT",
    mem="MEM%",
    swap="SWAP_MB",
    out_tokens="OUT_TOK",
    finish="FINISH",
)
# Per-run values compared across repeats in the summary: label, unit, getter.
SPREAD_METRICS = (
    ("ttft_p50", "ms", lambda s: s["ttft_ms"]["p50"]),
    ("ttft_p95", "ms", lambda s: s["ttft_ms"]["p95"]),
    ("decode_p50", "tok/s", lambda s: s["decode_tokens_per_s"]["p50"]),
    ("throughput", "tok/s", lambda s: s["throughput_tokens_per_s"]),
)


def _fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def swap_growth_mb(record: dict[str, Any]) -> float | None:
    """Swap used at the end of the run minus at the start."""
    start = record["observations"]["start"]["swap"]
    end = record["observations"]["end"]["swap"]
    if "used_mb" not in start or "used_mb" not in end:
        return None
    return end["used_mb"] - start["used_mb"]


def format_row(record: dict[str, Any]) -> str:
    summary = record["results"]["summary"]
    tokens = summary["completion_tokens"]
    start = record["observations"]["start"]["memory_free_percent"]
    end = record["observations"]["end"]["memory_free_percent"]
    mem = (
        f"{start}>{end}"
        if isinstance(start, int) and isinstance(end, int)
        else "unknown"
    )
    return ROW_FORMAT.format(
        run_id=record["run_id"],
        concurrency=record["workload"]["load"]["concurrency"],
        repeat=record["sweep"]["repeat"],
        n=summary["ttft_ms"]["n"],
        failed=summary["failed"],
        conn=summary["new_connections"],
        ttft_p50=_fmt(summary["ttft_ms"]["p50"]),
        ttft_p95=_fmt(summary["ttft_ms"]["p95"]),
        itl_p50=_fmt(summary["inter_chunk_ms"]["p50"]),
        decode_p50=_fmt(summary["decode_tokens_per_s"]["p50"]),
        e2e_p50=_fmt(summary["e2e_tokens_per_s"]["p50"]),
        throughput=_fmt(summary["throughput_tokens_per_s"]),
        mem=mem,
        swap=_fmt(swap_growth_mb(record), 0),
        out_tokens=f"{tokens['min']}-{tokens['max']}" if tokens else "-",
        finish=",".join(f"{k}={v}" for k, v in summary["finish_reasons"].items()) or "-",
    )


def format_kv_cache(kv_cache: dict[str, Any]) -> str:
    """The server's KV cache capacity, as the engine reported it at the first run."""
    if "unknown" in kv_cache:
        return f"kv_cache: unknown ({kv_cache['unknown']})"
    return f"kv_cache: {kv_cache['tokens']} tokens ({kv_cache['source']})"


def spread(values: list[float]) -> str:
    """Median, min to max, and (max - min) / median as a percentage."""
    if not values:
        return "-"
    median = statistics.median(values)
    low, high = min(values), max(values)
    relative = f"{(high - low) / median * 100:.1f}%" if median else "-"
    return f"{median:.1f} [{low:.1f}-{high:.1f}] {relative}"


def format_summary(records: list[dict[str, Any]]) -> list[str]:
    levels = sorted({r["workload"]["load"]["concurrency"] for r in records})
    lines = []
    for level in levels:
        runs = [r for r in records if r["workload"]["load"]["concurrency"] == level]
        summaries = [r["results"]["summary"] for r in runs]
        parts = [f"CONC {level:>3}  repeats={len(runs)}"]
        for label, unit, get in SPREAD_METRICS:
            values = [v for v in (get(s) for s in summaries) if v is not None]
            parts.append(f"{label} ({unit}) {spread(values)}")
        frees = [
            v
            for r in runs
            for v in (
                r["observations"]["start"]["memory_free_percent"],
                r["observations"]["end"]["memory_free_percent"],
            )
            if isinstance(v, int)
        ]
        parts.append(f"mem_free_min {min(frees)}%" if frees else "mem_free_min unknown")
        growth = [g for g in (swap_growth_mb(r) for r in runs) if g is not None]
        parts.append(f"swap_growth_max {max(growth):+.0f} MB" if growth else "swap_growth_max unknown")
        failed = sum(s["failed"] for s in summaries)
        parts.append(f"failed {failed}")
        lines.append("  ".join(parts))
    return lines


async def run_once(
    args: argparse.Namespace,
    workload: Workload,
    spec: LoadSpec,
    sweep: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[dict[str, Any], str | None]:
    tracer = Tracer()
    host_at_start = {"memory_free_percent": memory_free_percent(), "swap": swap_usage()}
    client_environment = describe_client()
    limits = httpx.Limits(
        max_connections=spec.concurrency, max_keepalive_connections=spec.concurrency
    )
    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=httpx.Timeout(600.0, connect=10.0),
        limits=limits,
        transport=transport,
    ) as client:
        server, warning = await describe_server(client, args.server_manifest)
        server["kv_cache"] = await describe_kv_cache(client)
        load_run = await run_closed_loop(client, workload, args.model, spec, tracer)
    observations = {
        "start": host_at_start,
        "end": {
            "memory_free_percent": memory_free_percent(),
            "swap": swap_usage(),
            "power_source": power_source(),
        },
    }

    measured = [request_metrics(s, load_run.measure_start_ns) for s in load_run.measured]
    warmup = [request_metrics(s, load_run.measure_start_ns) for s in load_run.warmup]
    request, _ = workload.request(args.model, 0)
    record = {
        "schema_version": SCHEMA_VERSION,
        "command": "sweep",
        "started_at": tracer.started_at(),
        "sweep": sweep,
        "environment": {"client": client_environment, "server": server},
        "workload": {
            **workload.record(),
            "request": request.parameters(),
            "load": spec.record(),
        },
        "observations": observations,
        "results": {
            "measure_started_at": tracer.wall_time(load_run.measure_start_ns),
            "summary": summarize(load_run.measured, measured),
            "requests": measured,
            "warmup": warmup,
        },
    }
    run_id, run_dir = new_run_dir(args.runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    return record, warning


def _levels(text: str) -> list[int]:
    try:
        levels = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of integers: {text}")
    if not levels or min(levels) < 1:
        raise argparse.ArgumentTypeError("concurrency levels must be positive")
    return levels


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(
    argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=_levels, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=_positive, default=3)
    parser.add_argument("--requests-per-worker", type=_positive, default=4)
    parser.add_argument("--warmup-requests-per-worker", type=int, default=1)
    parser.add_argument("--workload", type=Path, default=workloads.DEFAULT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH
    )
    parser.add_argument(
        "--min-free-memory",
        type=int,
        default=0,
        help="stop before a run when system free memory is below this percent; 0 turns the check off",
    )
    args = parser.parse_args(argv)
    try:
        workload = workloads.load(args.workload)
    except WorkloadError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return asyncio.run(_sweep(args, workload, transport))


async def _sweep(
    args: argparse.Namespace,
    workload: Workload,
    transport: httpx.AsyncBaseTransport | None,
) -> int:
    sweep_id = time_ordered_id(time.time_ns())
    print(
        f"sweep_id={sweep_id} workload={workload.path} "
        f"sha256={workload.sha256[:12]} levels={args.concurrency} repeats={args.repeats}"
    )
    print(HEADER, flush=True)
    records: list[dict[str, Any]] = []
    warned = False
    code = 0
    for repeat in range(1, args.repeats + 1):
        for level in args.concurrency:
            free = memory_free_percent()
            if isinstance(free, int) and free < args.min_free_memory:
                print(
                    f"stopped: free memory {free}% is below --min-free-memory "
                    f"{args.min_free_memory}% before concurrency {level} repeat {repeat}",
                    file=sys.stderr,
                )
                code = STOPPED_LOW_MEMORY
                break
            spec = LoadSpec(level, args.requests_per_worker, args.warmup_requests_per_worker)
            sweep = {
                "id": sweep_id,
                "repeat": repeat,
                "repeats": args.repeats,
                "concurrency_levels": args.concurrency,
            }
            record, warning = await run_once(args, workload, spec, sweep, transport)
            if warning and not warned:
                print(warning, file=sys.stderr)
                warned = True
            records.append(record)
            print(format_row(record), flush=True)
            if record["results"]["summary"]["failed"]:
                code = code or 1
        if code == STOPPED_LOW_MEMORY:
            break

    print()
    print("Across repeats: median [min-max] (max-min)/median")
    for line in format_summary(records):
        print(line)
    if records:
        print(format_kv_cache(records[0]["environment"]["server"]["kv_cache"]))
    print(f"runs: {len(records)} in {args.runs_dir}")
    return code


if __name__ == "__main__":
    sys.exit(main())
