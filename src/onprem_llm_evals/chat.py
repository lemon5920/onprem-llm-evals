"""Call an OpenAI-compatible /chat/completions endpoint with raw HTTP.

Each invocation is one run: it writes `runs/<run_id>/run.json` and
`runs/<run_id>/trace.jsonl`. `call` is the only request path in the package;
the load generator runs many of them concurrently on one event loop.
"""

import argparse
import asyncio
import json
import math
import re
import sys
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx

from onprem_llm_evals import server_manifest
from onprem_llm_evals.host import unknown
from onprem_llm_evals.run_record import (
    DEFAULT_RUNS_DIR,
    SCHEMA_VERSION,
    describe_client,
    new_run_dir,
    write_run,
)
from onprem_llm_evals.trace import AttributeValue, Span, Tracer, mark_error

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DEFAULT_PROMPT = "Explain what an inference server does in two sentences."


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


# An agent's history also holds assistant messages with `tool_calls` and
# `tool` messages, in the OpenAI chat format.
AnyMessage = Message | dict[str, Any]


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[AnyMessage]
    max_tokens: int
    temperature: float
    stream: bool
    # Extra body fields such as `seed` or vLLM's `ignore_eos`, sent as given.
    options: dict[str, Any] = field(default_factory=dict)
    # Tool definitions in the OpenAI `tools` format; sent, but kept out of
    # `parameters()` like the messages, since a run records them on their own.
    tools: list[dict[str, Any]] | None = None

    def parameters(self) -> dict[str, Any]:
        """The request body except the messages."""
        parameters: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            **self.options,
            "stream": self.stream,
        }
        if self.stream:
            parameters["stream_options"] = {"include_usage": True}
        return parameters

    def body(self) -> dict[str, Any]:
        body = {**self.parameters(), "messages": self.messages}
        if self.tools is not None:
            body["tools"] = self.tools
        return body


# What `rag ask`, `rag eval-generation`, and `rag eval-judge` send by default since 2026-12-05 (#25): the value
# vLLM applied anyway from Qwen2.5's generation_config.json, now in the request so that it no longer
# depends on the model files. `--repetition-penalty server` sends none, as those commands did before.
DEFAULT_REPETITION_PENALTY = 1.05
# The flag value that sends no repetition_penalty, leaving the server's default.
SERVER_DEFAULT = "server"


def sampling_options(repetition_penalty: float | None) -> dict[str, Any]:
    """Sampling fields to send in a request body. A field left out is not sent, so the server's
    default applies (vLLM: from the model's generation_config.json, see the server manifest)."""
    if repetition_penalty is None:
        return {}
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError(f"repetition_penalty must be a positive finite number, got {repetition_penalty:g}")
    return {"repetition_penalty": repetition_penalty}


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ChatChunk:
    content: str
    finish_reason: str | None
    usage: Usage | None


@dataclass(frozen=True)
class CallResult:
    """One request's outcome and timing.

    `sent_ns` is on the tracer's clock (since the run's origin) and marks the
    instant just before the request is handed to the connection pool. Every
    other time is nanoseconds since `sent_ns`.
    """

    trace_id: str
    error: str | None
    content: str
    finish_reason: str | None
    usage: Usage | None
    chunks: int | None
    sent_ns: int
    ended_ns: int
    text_chunk_ns: tuple[int, ...]
    connect_ns: int | None
    # The assistant message's `tool_calls`, as the server returned them (non-streaming only).
    tool_calls: tuple[dict[str, Any], ...] = ()


class EndpointError(Exception):
    pass


async def call(
    client: httpx.AsyncClient,
    request: ChatRequest,
    tracer: Tracer,
    on_text: Callable[[str], None] | None = None,
    attributes: dict[str, AttributeValue] | None = None,
    parent: Span | None = None,
) -> CallResult:
    """Send one chat request as one trace: a root span with two children.

    With `parent`, the request's span is a child of it instead of a new trace.

    `http.response_headers` covers sending the request until the status line
    and headers arrive; `http.response_body` covers reading the body. When
    streaming, each server-sent event becomes a `chunk` event on the body span.
    A TCP connect made for this request becomes an `http.connect` span.
    """
    http_request = client.build_request("POST", "/chat/completions", json=request.body())
    connect: dict[str, int] = {}

    async def watch_connect(name: str, info: dict[str, Any]) -> None:
        if name == "connection.connect_tcp.started":
            connect["start"] = tracer.now_ns()
        elif name == "connection.connect_tcp.complete":
            connect["end"] = tracer.now_ns()

    http_request.extensions["trace"] = watch_connect
    span_attributes = {**_request_attributes(client, request), **(attributes or {})}
    with tracer.span("chat.completions", parent, span_attributes) as root:
        chunks = 0
        content: list[str] = []
        text_chunk_ns: list[int] = []
        finish_reason = None
        usage = None
        error = None
        tool_calls: list[dict[str, Any]] = []
        try:
            if request.stream:
                async for chunk, arrived_ns in _stream(client, http_request, tracer, root):
                    chunks += 1
                    if chunk.content:
                        text_chunk_ns.append(arrived_ns - root.start_ns)
                        content.append(chunk.content)
                        if on_text:
                            on_text(chunk.content)
                    finish_reason = chunk.finish_reason or finish_reason
                    usage = chunk.usage or usage
            else:
                text, finish_reason, usage, tool_calls = await _complete(
                    client, http_request, tracer, root
                )
                content.append(text)
        except (EndpointError, httpx.HTTPError, ValueError, KeyError) as caught:
            mark_error(root, caught)
            # Timeouts and dropped connections can have an empty message.
            error = f"{type(caught).__name__}: {caught}" if str(caught) else type(caught).__name__
        ended_ns = tracer.now_ns() - root.start_ns
        if "end" in connect:
            tracer.record_span("http.connect", root, connect["start"], connect["end"])
        result = CallResult(
            trace_id=root.trace_id,
            error=error,
            content="".join(content) if error is None else "",
            finish_reason=finish_reason if error is None else None,
            usage=usage if error is None else None,
            chunks=chunks if request.stream and error is None else None,
            sent_ns=root.start_ns,
            ended_ns=ended_ns,
            text_chunk_ns=tuple(text_chunk_ns),
            connect_ns=connect["end"] - connect["start"] if "end" in connect else None,
            tool_calls=tuple(tool_calls) if error is None else (),
        )
        if error is None:
            root.attributes.update(_response_attributes(result))
        return result


async def _complete(
    client: httpx.AsyncClient, http_request: httpx.Request, tracer: Tracer, root: Span
) -> tuple[str, str | None, Usage | None, list[dict[str, Any]]]:
    response = await _send(client, http_request, tracer, root)
    try:
        with tracer.span("http.response_body", root):
            await response.aread()
    finally:
        await response.aclose()
    _raise_for_status(response)
    data = response.json()
    choice = data["choices"][0]
    message = choice["message"]
    return (
        # A message that only calls tools may have null content.
        message.get("content") or "",
        choice.get("finish_reason"),
        _parse_usage(data.get("usage")),
        list(message.get("tool_calls") or []),
    )


async def _stream(
    client: httpx.AsyncClient, http_request: httpx.Request, tracer: Tracer, root: Span
) -> AsyncIterator[tuple[ChatChunk, int]]:
    response = await _send(client, http_request, tracer, root)
    try:
        with tracer.span("http.response_body", root) as body:
            if response.is_error:
                await response.aread()
                _raise_for_status(response)
            index = 0
            async for data in iter_sse_data(response.aiter_lines()):
                arrived_ns = tracer.now_ns()
                chunk = _parse_chunk(json.loads(data))
                tracer.event(
                    body,
                    "chunk",
                    request=root,
                    at_ns=arrived_ns,
                    attributes={
                        "index": index,
                        "content_chars": len(chunk.content),
                        "finish_reason": chunk.finish_reason,
                        "has_usage": chunk.usage is not None,
                    },
                )
                index += 1
                yield chunk, arrived_ns
    finally:
        await response.aclose()


async def _send(
    client: httpx.AsyncClient, http_request: httpx.Request, tracer: Tracer, root: Span
) -> httpx.Response:
    with tracer.span("http.response_headers", root):
        response = await client.send(http_request, stream=True)
    root.attributes["http.response.status_code"] = response.status_code
    return response


async def iter_sse_data(lines: AsyncIterable[str]) -> AsyncIterator[str]:
    """Yield the data payload of each server-sent event until `[DONE]`.

    Follows the WHATWG event-stream rules that matter here: an event ends at a
    blank line, multiple `data:` lines join with newlines, lines starting with
    `:` are comments, and an event cut off without its blank line is dropped.
    Lines after `[DONE]` are read and discarded: a response closed before its
    body ends cannot return its connection to the pool, so the next request
    would pay for a new connection inside its TTFT.
    """
    buffer: list[str] = []
    done = False
    async for line in lines:
        if done:
            continue
        if line == "":
            if buffer:
                data = "\n".join(buffer)
                buffer = []
                if data == "[DONE]":
                    done = True
                    continue
                yield data
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if name == "data":
            buffer.append(value.removeprefix(" "))


def _parse_chunk(data: dict[str, Any]) -> ChatChunk:
    usage = _parse_usage(data.get("usage"))
    # The final chunk requested by include_usage has an empty choices list.
    if not data.get("choices"):
        return ChatChunk(content="", finish_reason=None, usage=usage)
    choice = data["choices"][0]
    return ChatChunk(
        content=choice.get("delta", {}).get("content") or "",
        finish_reason=choice.get("finish_reason"),
        usage=usage,
    )


def _parse_usage(usage: dict[str, Any] | None) -> Usage | None:
    if not usage:
        return None
    return Usage(
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
    )


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_error:
        raise EndpointError(
            f"{response.request.method} {response.request.url} -> "
            f"{response.status_code}: {response.text}"
        )


def _request_attributes(
    client: httpx.AsyncClient, request: ChatRequest
) -> dict[str, AttributeValue]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": request.model,
        "gen_ai.request.max_tokens": request.max_tokens,
        "gen_ai.request.temperature": request.temperature,
        "gen_ai.request.stream": request.stream,
        "server.port": _port(client.base_url),
    }


def _response_attributes(result: CallResult) -> dict[str, AttributeValue]:
    return {
        "gen_ai.response.finish_reason": result.finish_reason,
        "gen_ai.usage.input_tokens": result.usage.prompt_tokens if result.usage else None,
        "gen_ai.usage.output_tokens": result.usage.completion_tokens if result.usage else None,
        "chunks": result.chunks,
    }


def _port(url: httpx.URL) -> int:
    return url.port or (443 if url.scheme == "https" else 80)


async def describe_endpoint(client: httpx.AsyncClient) -> dict[str, Any]:
    """Facts the server reports about itself over HTTP."""
    endpoint: dict[str, Any] = {"port": _port(client.base_url)}
    try:
        response = await client.get("/models")
        _raise_for_status(response)
        endpoint["models"] = [
            {key: entry.get(key) for key in ("id", "root", "owned_by", "max_model_len")}
            for entry in response.json()["data"]
        ]
    except (EndpointError, httpx.HTTPError, ValueError, KeyError) as error:
        endpoint["models"] = unknown(f"GET /models failed: {error}")
    # vLLM serves its version at the server root, outside the /v1 prefix.
    try:
        response = await client.get(client.base_url.join("/version"))
        _raise_for_status(response)
        endpoint["version"] = response.json()["version"]
    except (EndpointError, httpx.HTTPError, ValueError, KeyError) as error:
        endpoint["version"] = unknown(f"GET /version failed: {error}")
    return endpoint


# Labels of vLLM's `vllm:cache_config_info` gauge kept in the record, with their types. vLLM writes an
# unset field as "None".
_VLLM_CACHE_LABELS: dict[str, Callable[[str], Any]] = {
    "kv_cache_size_tokens": int,
    "kv_cache_max_concurrency": float,
    "gpu_memory_utilization": float,
    "block_size": int,
    "num_gpu_blocks": int,
    "enable_prefix_caching": lambda value: value == "True",
}
# Fields of SGLang's GET /server_info kept in the record.
_SGLANG_SERVER_INFO = ("mem_fraction_static", "disable_radix_cache", "max_running_requests")


def _vllm_cache_config(metrics: str) -> dict[str, Any] | None:
    line = next((line for line in metrics.splitlines() if line.startswith("vllm:cache_config_info{")), None)
    if line is None:
        return None
    labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', line[: line.rindex("}")]))
    return {
        name: None if labels.get(name, "None") == "None" else convert(labels[name])
        for name, convert in _VLLM_CACHE_LABELS.items()
    }


async def describe_kv_cache(client: httpx.AsyncClient) -> dict[str, Any]:
    """The KV cache the server allocated at startup, as the engine reports it over HTTP.

    `tokens` is the capacity in tokens. vLLM reports it as `kv_cache_size_tokens`, a label of the
    `vllm:cache_config_info` gauge at GET /metrics; SGLang as `max_total_num_tokens` at GET /server_info.
    Unknown for other servers.
    """
    reasons = []
    try:
        response = await client.get(client.base_url.join("/metrics"))
        _raise_for_status(response)
        config = _vllm_cache_config(response.text)
        if config is not None:
            return {"source": "GET /metrics vllm:cache_config_info", "tokens": config["kv_cache_size_tokens"],
                    **config}
        reasons.append("GET /metrics has no vllm:cache_config_info")
    except (EndpointError, httpx.HTTPError, ValueError) as error:
        reasons.append(f"GET /metrics failed: {_first_line(error)}")
    try:
        response = await client.get(client.base_url.join("/server_info"))
        _raise_for_status(response)
        info = response.json()
        if not isinstance(info, dict) or "max_total_num_tokens" not in info:
            reasons.append("GET /server_info has no max_total_num_tokens")
        else:
            return {"source": "GET /server_info", "tokens": info["max_total_num_tokens"],
                    **{key: info.get(key) for key in _SGLANG_SERVER_INFO}}
    except (EndpointError, httpx.HTTPError, ValueError) as error:
        reasons.append(f"GET /server_info failed: {_first_line(error)}")
    return unknown("; ".join(reasons))


def _first_line(error: Exception) -> str:
    return str(error).splitlines()[0][:200] if str(error) else type(error).__name__


async def describe_server(
    client: httpx.AsyncClient, manifest_path: Path
) -> tuple[dict[str, Any], str | None]:
    """Server facts for the run record, and a warning when the manifest is unusable."""
    endpoint = await describe_endpoint(client)
    models = endpoint["models"] if isinstance(endpoint["models"], list) else None
    try:
        manifest = server_manifest.load(
            manifest_path, port=endpoint["port"], served_models=models
        )
        warning = None
    except server_manifest.ManifestRejected as rejected:
        manifest = unknown(str(rejected))
        warning = (
            f"warning: server manifest {manifest_path} not used ({rejected}); "
            "server launch settings recorded as unknown"
        )
    return {"endpoint": endpoint, "manifest": manifest}, warning


def request_result(result: CallResult) -> dict[str, Any]:
    """The run record entry every command writes for a request."""
    return {
        "trace_id": result.trace_id,
        "error": result.error,
        "finish_reason": result.finish_reason,
        "prompt_tokens": result.usage.prompt_tokens if result.usage else None,
        "completion_tokens": result.usage.completion_tokens if result.usage else None,
        "chunks": result.chunks,
    }


def main(
    argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH
    )
    args = parser.parse_args(argv)
    return asyncio.run(_run(args, transport))


async def _run(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None) -> int:
    tracer = Tracer()
    request = ChatRequest(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stream=args.stream,
    )
    timeout = httpx.Timeout(300.0, connect=10.0)
    async with httpx.AsyncClient(
        base_url=args.base_url, timeout=timeout, transport=transport
    ) as client:
        server, warning = await describe_server(client, args.server_manifest)
        if warning:
            print(warning, file=sys.stderr)
        result = await call(
            client, request, tracer, lambda text: print(text, end="", flush=True)
        )

    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
    elif request.stream:
        print()
        print(f"chunks={result.chunks}")
    else:
        print(result.content)
    if result.usage:
        print(
            f"prompt_tokens={result.usage.prompt_tokens} "
            f"completion_tokens={result.usage.completion_tokens} "
            f"finish_reason={result.finish_reason}"
        )

    record = {
        "schema_version": SCHEMA_VERSION,
        "command": "chat",
        "started_at": tracer.started_at(),
        "environment": {"client": describe_client(), "server": server},
        "workload": {
            "request": request.parameters(),
            "prompt": {"source": "inline", "messages": request.messages},
        },
        "results": {"requests": [request_result(result)]},
    }
    run_id, run_dir = new_run_dir(args.runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    print(f"run_id={run_id} dir={run_dir}")
    return 1 if result.error else 0


if __name__ == "__main__":
    sys.exit(main())
