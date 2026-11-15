from pathlib import Path

import pytest

from onprem_llm_evals.chat import CallResult, Usage
from onprem_llm_evals.load import Sample, percentile, request_metrics, summarize
from onprem_llm_evals.sweep import spread
from onprem_llm_evals.workload import WorkloadError, load

MS = 1_000_000


def result(
    sent_ms: int,
    text_ms: list[int],
    ended_ms: int,
    tokens: int | None = None,
    error: str | None = None,
    finish: str = "length",
) -> CallResult:
    return CallResult(
        trace_id="t",
        error=error,
        content="",
        finish_reason=None if error else finish,
        usage=None if error else Usage(10, len(text_ms) if tokens is None else tokens),
        chunks=None if error else len(text_ms) + 2,
        sent_ns=sent_ms * MS,
        ended_ns=ended_ms * MS,
        text_chunk_ns=tuple(t * MS for t in text_ms),
        connect_ns=None,
    )


def sample(r: CallResult) -> Sample:
    return Sample("measure", 0, 0, 0, None, r)


def test_nearest_rank_percentile():
    values = [float(v) for v in range(1, 21)]

    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile(values, 100) == 20
    assert percentile([7.0], 95) == 7
    assert percentile([], 50) is None


def test_request_metrics_separate_decode_rate_from_end_to_end_rate():
    # Sent 50 ms after the measured phase began; first text at 200 ms, then
    # one chunk every 50 ms; body ends 10 ms after the last chunk.
    metrics = request_metrics(sample(result(1050, [200, 250, 300, 350, 400], 410)), 1000 * MS)

    assert metrics["sent_at_ms"] == 50
    assert metrics["ttft_ms"] == 200
    assert metrics["total_ms"] == 410
    assert metrics["inter_chunk_ms"] == {"mean": 50, "p50": 50, "max": 50}
    assert metrics["decode_tokens_per_s"] == 20  # 4 tokens over 200 ms
    assert metrics["e2e_tokens_per_s"] == pytest.approx(5 / 0.41, abs=1e-3)


def test_summary_counts_failures_apart_and_spans_first_send_to_last_end():
    samples = [
        sample(result(0, [100, 200], 200)),
        sample(result(50, [300, 400], 450)),
        sample(result(60, [], 10, error="boom")),
        sample(result(70, [900, 950], 960, tokens=2, finish="stop")),
    ]
    metrics = [request_metrics(s, 0) for s in samples]

    summary = summarize(samples, metrics)

    assert (summary["requests"], summary["succeeded"], summary["failed"]) == (4, 3, 1)
    assert summary["ttft_ms"] == {"n": 3, "p50": 300, "p95": 900}
    assert summary["finish_reasons"] == {"length": 2, "stop": 1}
    assert summary["window_ms"] == 1030  # 0 ms to 70 + 960 ms
    assert summary["throughput_tokens_per_s"] == pytest.approx(6 / 1.03, abs=1e-3)


def test_spread_reports_median_range_and_relative_range():
    assert spread([100.0, 110.0, 90.0]) == "100.0 [90.0-110.0] 20.0%"
    assert spread([]) == "-"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "w.toml"
    path.write_text(text)
    return path


VALID = """
max_tokens = 16
unique_prefix = true
[sampling]
temperature = 0.0
seed = 7
ignore_eos = true
[[prompts]]
text = "  hello  "
"""


def test_workload_builds_streaming_requests_with_sampling_options_and_a_tag(tmp_path):
    workload = load(write(tmp_path, VALID))

    request, tag = workload.request("m", 3)

    assert request.parameters() == {
        "model": "m",
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 7,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert request.messages[0]["content"] == f"[{tag}] hello"
    assert len(workload.sha256) == 64
    assert workload.record()["file"]["path"] == "w.toml"


def test_workload_without_unique_prefix_sends_the_prompt_unchanged(tmp_path):
    workload = load(write(tmp_path, VALID.replace("unique_prefix = true", "")))

    request, tag = workload.request("m", 0)

    assert tag is None
    assert request.messages[0]["content"] == "hello"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("max_tokens = 1\n[sampling]\ntemperature = 0.0\n", "prompts"),
        (VALID.replace("max_tokens = 16", "max_tokens = 0"), "max_tokens"),
        (VALID.replace("temperature = 0.0", ""), "temperature"),
        ("max_tokens = [", "cannot read"),
    ],
    ids=["no-prompts", "zero-max-tokens", "no-temperature", "bad-toml"],
)
def test_invalid_workload_is_rejected(tmp_path, text, message):
    with pytest.raises(WorkloadError, match=message):
        load(write(tmp_path, text))
