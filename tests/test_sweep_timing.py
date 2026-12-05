"""The sweep against a real HTTP server in this process that streams on a fixed timeline.

The server runs its own event loop on another thread, so client-side work
cannot delay its sends. If the client parsed or recorded too slowly at the
highest default concurrency, measured TTFT and decode rate would drift from
the timeline.
"""

import asyncio
import gc
import json
import threading
from pathlib import Path

import pytest

from onprem_llm_evals import runs, sweep

MODEL = "org/model-4bit"
TTFT_S = 0.100
INTERVAL_S = 0.020
TOKENS = 20
TOP_CONCURRENCY = 8

WORKLOAD = """
max_tokens = 20
unique_prefix = true
[sampling]
temperature = 0.0
seed = 1
ignore_eos = true
[[prompts]]
text = "first"
[[prompts]]
text = "second"
"""


# What vLLM 0.33.0 serves at GET /metrics for its KV cache, trimmed to that gauge.
METRICS = """# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{block_size="16",enable_prefix_caching="True",engine="0",gpu_memory_utilization="0.92",kv_cache_max_concurrency="5.75",kv_cache_size_tokens="47120",num_gpu_blocks="2945"} 1.0
"""


class TimelineServer:
    """HTTP/1.1 with keep-alive; each stream follows the same schedule from receipt."""

    def __init__(self) -> None:
        self.connections = 0
        self.prompts: list[str] = []
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> "TimelineServer":
        self._thread.start()
        self._ready.wait()
        return self

    def __exit__(self, *exc: object) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()

    def _serve(self) -> None:
        asyncio.set_event_loop(self._loop)
        server = self._loop.run_until_complete(
            asyncio.start_server(self._handle, "127.0.0.1", 0)
        )
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        self._loop.run_forever()
        server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while request_line := await reader.readline():
                headers = {}
                while (line := await reader.readline()) not in (b"\r\n", b""):
                    name, _, value = line.decode().partition(":")
                    headers[name.strip().lower()] = value.strip()
                body = await reader.readexactly(int(headers.get("content-length", "0")))
                received = self._loop.time()
                path = request_line.decode().split(" ")[1]
                if path == "/v1/models":
                    await self._json(writer, {"data": [{"id": MODEL, "max_model_len": 4096}]})
                elif path == "/version":
                    await self._json(writer, {"version": "test"})
                elif path == "/metrics":
                    await self._text(writer, METRICS)
                elif not path.endswith("/chat/completions"):
                    await self._json(writer, {"detail": "Not Found"}, status=b"404 Not Found")
                else:
                    self.prompts.append(json.loads(body)["messages"][0]["content"])
                    await self._stream(writer, received)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _json(self, writer: asyncio.StreamWriter, data: dict, status: bytes = b"200 OK") -> None:
        await self._send(writer, json.dumps(data).encode(), b"application/json", status)

    async def _text(self, writer: asyncio.StreamWriter, text: str) -> None:
        await self._send(writer, text.encode(), b"text/plain; version=0.0.4", b"200 OK")

    async def _send(self, writer: asyncio.StreamWriter, payload: bytes, kind: bytes, status: bytes) -> None:
        writer.write(
            b"HTTP/1.1 " + status + b"\r\ncontent-type: " + kind + b"\r\n"
            + f"content-length: {len(payload)}\r\n\r\n".encode()
            + payload
        )
        await writer.drain()

    async def _stream(self, writer: asyncio.StreamWriter, received: float) -> None:
        async def send(event: str) -> None:
            data = f"data: {event}\n\n".encode()
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            await writer.drain()

        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\n\r\n"
        )
        await send(json.dumps({"choices": [{"delta": {"role": "assistant", "content": ""}}]}))
        for index in range(TOKENS):
            due = received + TTFT_S + index * INTERVAL_S
            await asyncio.sleep(max(0.0, due - self._loop.time()))
            await send(json.dumps({"choices": [{"delta": {"content": f"t{index} "}}]}))
        await send(json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}))
        usage = {"prompt_tokens": 9, "completion_tokens": TOKENS}
        await send(json.dumps({"choices": [], "usage": usage}))
        await send("[DONE]")
        writer.write(b"0\r\n\r\n")
        await writer.drain()


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    """One sweep shared by the tests below: levels 1 and the top default, two repeats."""
    workspace = tmp_path_factory.mktemp("sweep")
    (workspace / "workload.toml").write_text(WORKLOAD)
    # The objects earlier tests left in this process, frozen so that a full collection during the sweep does
    # not walk them: in the whole suite, such a pause landed in the TTFT p95 below.
    gc.collect()
    gc.freeze()
    with TimelineServer() as server:
        code = sweep.main(
            [
                "--concurrency", f"1,{TOP_CONCURRENCY}",
                "--repeats", "2",
                "--requests-per-worker", "2",
                "--workload", str(workspace / "workload.toml"),
                "--model", MODEL,
                "--base-url", f"http://127.0.0.1:{server.port}/v1",
                "--runs-dir", str(workspace / "runs"),
                "--server-manifest", str(workspace / "missing.json"),
                "--min-free-memory", "0",
            ]
        )
    gc.unfreeze()
    records = [
        json.loads(path.read_text()) for path in sorted((workspace / "runs").glob("*/run.json"))
    ]
    return code, records, server, workspace


def test_client_keeps_up_with_the_timeline_at_top_concurrency(swept):
    code, records, _, _ = swept
    (top, *_) = [r for r in records if r["workload"]["load"]["concurrency"] == TOP_CONCURRENCY]
    summary = top["results"]["summary"]

    assert code == 0
    assert summary["succeeded"] == TOP_CONCURRENCY * 2
    assert summary["ttft_ms"]["n"] == TOP_CONCURRENCY * 2
    assert TTFT_S * 1000 <= summary["ttft_ms"]["p50"] <= TTFT_S * 1000 + 15
    # p95 of 16 samples is the second largest, so one scheduler stall on a busy
    # machine lands in it; the median and the decode rate carry the claim.
    assert TTFT_S * 1000 <= summary["ttft_ms"]["p95"] <= TTFT_S * 1000 + 40
    assert summary["decode_tokens_per_s"]["p50"] == pytest.approx(1 / INTERVAL_S, rel=0.05)
    assert summary["inter_chunk_ms"]["p50"] == pytest.approx(INTERVAL_S * 1000, abs=2)
    assert summary["finish_reasons"] == {"length": TOP_CONCURRENCY * 2}
    assert summary["completion_tokens"] == {"min": TOKENS, "max": TOKENS}
    assert summary["text_chunks_equal_completion_tokens"] is True


def test_warmup_opens_the_connections_and_the_measured_workers_start_together(swept):
    _, records, _, _ = swept
    top = next(r for r in records if r["workload"]["load"]["concurrency"] == TOP_CONCURRENCY)
    requests = top["results"]["requests"]

    assert top["results"]["summary"]["new_connections"] == 0
    assert len(top["results"]["warmup"]) == TOP_CONCURRENCY
    assert {r["phase"] for r in top["results"]["warmup"]} == {"warmup"}
    first_wave = [r["sent_at_ms"] for r in requests if r["sequence"] == 0]
    assert max(first_wave) < 50  # against ~480 ms per request


def test_every_request_has_a_distinct_prefix(swept):
    _, _, server, _ = swept

    assert len(server.prompts) == len(set(server.prompts))
    assert all(prompt.startswith("[") for prompt in server.prompts)


def test_repeats_of_one_level_diff_as_identical(swept, capsys):
    _, records, _, workspace = swept
    a, b = [r["run_id"] for r in records if r["workload"]["load"]["concurrency"] == 1]
    capsys.readouterr()

    code = runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    assert code == 0
    assert capsys.readouterr().out.startswith("identical:")


def test_two_levels_of_one_sweep_differ_only_in_concurrency(swept, capsys):
    _, records, _, workspace = swept
    first_repeat = [r for r in records if r["sweep"]["repeat"] == 1]
    a, b = (r["run_id"] for r in first_repeat)
    capsys.readouterr()

    runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    assert capsys.readouterr().out.splitlines()[1:] == [
        f"workload.load.concurrency: 1 -> {TOP_CONCURRENCY}"
    ]


def test_runs_of_one_sweep_share_its_id(swept):
    _, records, _, _ = swept

    assert len({r["sweep"]["id"] for r in records}) == 1
    assert sorted((r["sweep"]["repeat"], r["workload"]["load"]["concurrency"]) for r in records) == [
        (1, 1), (1, TOP_CONCURRENCY), (2, 1), (2, TOP_CONCURRENCY)
    ]


def test_each_run_records_the_kv_cache_the_server_reports(swept):
    _, records, _, _ = swept
    assert {json.dumps(r["environment"]["server"]["kv_cache"], sort_keys=True) for r in records} == {
        json.dumps({"source": "GET /metrics vllm:cache_config_info", "tokens": 47120, "kv_cache_size_tokens": 47120,
                    "kv_cache_max_concurrency": 5.75, "gpu_memory_utilization": 0.92, "block_size": 16,
                    "num_gpu_blocks": 2945, "enable_prefix_caching": True}, sort_keys=True)}
