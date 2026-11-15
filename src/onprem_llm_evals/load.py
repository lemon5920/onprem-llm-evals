"""Closed-loop load: N workers, each sending its next request when the last ends.

A run has two phases. In warm-up every worker sends its warm-up requests;
when all have finished, the measured phase starts and every worker sends its
measured requests back to back. Both phases go through `chat.call`, so
timing and spans come from the same code as a single `chat` call. Nothing is
written or printed until the run ends.
"""

import asyncio
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from onprem_llm_evals.chat import CallResult, call, request_result
from onprem_llm_evals.trace import Tracer
from onprem_llm_evals.workload import Workload

Phase = Literal["warmup", "measure"]


@dataclass(frozen=True)
class LoadSpec:
    concurrency: int
    requests_per_worker: int
    warmup_requests_per_worker: int

    def record(self) -> dict[str, Any]:
        return {
            "mode": "closed-loop",
            "concurrency": self.concurrency,
            "requests_per_worker": self.requests_per_worker,
            "warmup_requests_per_worker": self.warmup_requests_per_worker,
        }


@dataclass(frozen=True)
class Sample:
    phase: Phase
    worker: int
    sequence: int
    prompt_index: int
    tag: str | None
    result: CallResult


@dataclass(frozen=True)
class LoadRun:
    warmup: list[Sample]
    measured: list[Sample]
    measure_start_ns: int


async def run_closed_loop(
    client: httpx.AsyncClient,
    workload: Workload,
    model: str,
    spec: LoadSpec,
    tracer: Tracer,
) -> LoadRun:
    async def worker(index: int, phase: Phase, count: int) -> list[Sample]:
        samples = []
        for sequence in range(count):
            # Workers walk the prompt list from different offsets, so each
            # prompt is in flight about equally often.
            if phase == "measure":
                prompt_index = index * count + sequence
            else:
                prompt_index = index + sequence
            prompt_index %= len(workload.prompts)
            request, tag = workload.request(model, prompt_index)
            result = await call(
                client,
                request,
                tracer,
                attributes={
                    "load.phase": phase,
                    "load.worker": index,
                    "load.sequence": sequence,
                    "workload.prompt_index": prompt_index,
                },
            )
            samples.append(Sample(phase, index, sequence, prompt_index, tag, result))
        return samples

    async def phase(name: Phase, count: int) -> list[Sample]:
        batches = await asyncio.gather(
            *(worker(index, name, count) for index in range(spec.concurrency))
        )
        return [sample for batch in batches for sample in batch]

    warmup = await phase("warmup", spec.warmup_requests_per_worker)
    measure_start_ns = tracer.now_ns()
    measured = await phase("measure", spec.requests_per_worker)
    return LoadRun(warmup, measured, measure_start_ns)


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def _ms(ns: int) -> float:
    return round(ns / 1e6, 3)


def _rate(tokens: int, ns: int) -> float | None:
    return round(tokens / (ns / 1e9), 3) if ns > 0 else None


def request_metrics(sample: Sample, measure_start_ns: int) -> dict[str, Any]:
    """Per-request metrics. Every time is measured from just before the send."""
    result = sample.result
    text = result.text_chunk_ns
    gaps = [b - a for a, b in zip(text, text[1:])]
    completion = result.usage.completion_tokens if result.usage else None
    return {
        "phase": sample.phase,
        "worker": sample.worker,
        "sequence": sample.sequence,
        "prompt_index": sample.prompt_index,
        "tag": sample.tag,
        **request_result(result),
        "sent_at_ms": _ms(result.sent_ns - measure_start_ns),
        "connect_ms": _ms(result.connect_ns) if result.connect_ns is not None else None,
        "ttft_ms": _ms(text[0]) if text else None,
        "total_ms": _ms(result.ended_ns),
        "text_chunks": len(text),
        "inter_chunk_ms": {
            "mean": _ms(round(sum(gaps) / len(gaps))),
            "p50": _ms(percentile(gaps, 50)),
            "max": _ms(max(gaps)),
        }
        if gaps
        else None,
        # Tokens after the first text chunk over the time from the first to
        # the last text chunk. Assumes the first text chunk carries one token;
        # text_chunks == completion_tokens confirms it.
        "decode_tokens_per_s": _rate(completion - 1, text[-1] - text[0])
        if completion and len(text) >= 2
        else None,
        "e2e_tokens_per_s": _rate(completion, result.ended_ns) if completion else None,
    }


def _stat(values: list[float], *ps: int) -> dict[str, Any]:
    stats: dict[str, Any] = {"n": len(values)}
    for p in ps:
        value = percentile(values, p)
        stats[f"p{p}"] = round(value, 3) if value is not None else None
    return stats


def summarize(samples: list[Sample], metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the measured requests of one run; `metrics[i]` describes `samples[i]`.

    Failed requests are counted and left out of every latency and rate.
    Throughput is the completion tokens of all successful requests over the
    time from the first send to the last request's end.
    """
    results = [sample.result for sample in samples]
    ok = [m for m in metrics if m["error"] is None]
    window_ns = (
        max(r.sent_ns + r.ended_ns for r in results) - min(r.sent_ns for r in results)
        if results
        else 0
    )
    completion = [m["completion_tokens"] for m in ok if m["completion_tokens"] is not None]
    prompt = [m["prompt_tokens"] for m in ok if m["prompt_tokens"] is not None]
    gaps_ms = [
        (b - a) / 1e6
        for r in results
        if r.error is None
        for a, b in zip(r.text_chunk_ns, r.text_chunk_ns[1:])
    ]
    return {
        "requests": len(metrics),
        "succeeded": len(ok),
        "failed": len(metrics) - len(ok),
        "new_connections": sum(1 for m in metrics if m["connect_ms"] is not None),
        "finish_reasons": dict(sorted(Counter(str(m["finish_reason"]) for m in ok).items())),
        "completion_tokens": {"min": min(completion), "max": max(completion)}
        if completion
        else None,
        "prompt_tokens": {"min": min(prompt), "max": max(prompt)} if prompt else None,
        "text_chunks_equal_completion_tokens": all(
            m["text_chunks"] == m["completion_tokens"] for m in ok
        ),
        "ttft_ms": _stat([m["ttft_ms"] for m in ok if m["ttft_ms"] is not None], 50, 95),
        "inter_chunk_ms": _stat(gaps_ms, 50, 95),
        "decode_tokens_per_s": _stat(
            [m["decode_tokens_per_s"] for m in ok if m["decode_tokens_per_s"] is not None], 50
        ),
        "e2e_tokens_per_s": _stat(
            [m["e2e_tokens_per_s"] for m in ok if m["e2e_tokens_per_s"] is not None], 50
        ),
        "window_ms": _ms(window_ns),
        "throughput_tokens_per_s": _rate(sum(completion), window_ns),
    }
