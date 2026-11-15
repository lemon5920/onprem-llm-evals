"""Call an OpenAI-compatible /chat/completions endpoint with raw HTTP.

Each invocation is one run: it writes `runs/<run_id>/run.json` and
`runs/<run_id>/trace.jsonl`.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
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
from onprem_llm_evals.trace import Span, Tracer, mark_error

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DEFAULT_PROMPT = "Explain what an inference server does in two sentences."


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[Message]
    max_tokens: int
    temperature: float
    stream: bool

    def parameters(self) -> dict[str, Any]:
        """The request body except the messages."""
        parameters: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": self.stream,
        }
        if self.stream:
            parameters["stream_options"] = {"include_usage": True}
        return parameters

    def body(self) -> dict[str, Any]:
        return {**self.parameters(), "messages": self.messages}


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
    trace_id: str
    error: str | None
    content: str
    finish_reason: str | None
    usage: Usage | None
    chunks: int | None


class EndpointError(Exception):
    pass


def call(
    client: httpx.Client,
    request: ChatRequest,
    tracer: Tracer,
    on_text: Callable[[str], None] = lambda text: None,
) -> CallResult:
    """Send one chat request as one trace: a root span with two children.

    `http.response_headers` covers sending the request until the status line
    and headers arrive; `http.response_body` covers reading the body. When
    streaming, each server-sent event becomes a `chunk` event on the body span.
    """
    with tracer.span(
        "chat.completions", attributes=_request_attributes(client, request)
    ) as root:
        try:
            if request.stream:
                chunks = 0
                content: list[str] = []
                finish_reason = None
                usage = None
                for chunk in _stream(client, request, tracer, root):
                    chunks += 1
                    content.append(chunk.content)
                    on_text(chunk.content)
                    finish_reason = chunk.finish_reason or finish_reason
                    usage = chunk.usage or usage
                result = CallResult(
                    root.trace_id, None, "".join(content), finish_reason, usage, chunks
                )
            else:
                result = _complete(client, request, tracer, root)
        except (EndpointError, httpx.HTTPError, ValueError, KeyError) as error:
            mark_error(root, error)
            return CallResult(root.trace_id, str(error), "", None, None, None)
        root.attributes.update(_response_attributes(result))
        return result


def _complete(
    client: httpx.Client, request: ChatRequest, tracer: Tracer, root: Span
) -> CallResult:
    response = _send(client, request, tracer, root)
    try:
        with tracer.span("http.response_body", root):
            response.read()
    finally:
        response.close()
    _raise_for_status(response)
    data = response.json()
    choice = data["choices"][0]
    return CallResult(
        trace_id=root.trace_id,
        error=None,
        content=choice["message"]["content"],
        finish_reason=choice.get("finish_reason"),
        usage=_parse_usage(data.get("usage")),
        chunks=None,
    )


def _stream(
    client: httpx.Client, request: ChatRequest, tracer: Tracer, root: Span
) -> Iterator[ChatChunk]:
    response = _send(client, request, tracer, root)
    try:
        with tracer.span("http.response_body", root) as body:
            if response.is_error:
                response.read()
                _raise_for_status(response)
            for index, data in enumerate(iter_sse_data(response.iter_lines())):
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
                yield chunk
    finally:
        response.close()


def _send(
    client: httpx.Client, request: ChatRequest, tracer: Tracer, root: Span
) -> httpx.Response:
    http_request = client.build_request("POST", "/chat/completions", json=request.body())
    with tracer.span("http.response_headers", root):
        response = client.send(http_request, stream=True)
    root.attributes["http.response.status_code"] = response.status_code
    return response


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield the data payload of each server-sent event until `[DONE]`.

    Follows the WHATWG event-stream rules that matter here: an event ends at a
    blank line, multiple `data:` lines join with newlines, lines starting with
    `:` are comments, and an event cut off without its blank line is dropped.
    """
    buffer: list[str] = []
    for line in lines:
        if line == "":
            if buffer:
                data = "\n".join(buffer)
                buffer = []
                if data == "[DONE]":
                    return
                yield data
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if field == "data":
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


def _request_attributes(client: httpx.Client, request: ChatRequest) -> dict[str, Any]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": request.model,
        "gen_ai.request.max_tokens": request.max_tokens,
        "gen_ai.request.temperature": request.temperature,
        "gen_ai.request.stream": request.stream,
        "server.port": _port(client.base_url),
    }


def _response_attributes(result: CallResult) -> dict[str, Any]:
    return {
        "gen_ai.response.finish_reason": result.finish_reason,
        "gen_ai.usage.input_tokens": result.usage.prompt_tokens if result.usage else None,
        "gen_ai.usage.output_tokens": result.usage.completion_tokens if result.usage else None,
        "chunks": result.chunks,
    }


def _port(url: httpx.URL) -> int:
    return url.port or (443 if url.scheme == "https" else 80)


def describe_endpoint(client: httpx.Client) -> dict[str, Any]:
    """Facts the server reports about itself over HTTP."""
    endpoint: dict[str, Any] = {"port": _port(client.base_url)}
    try:
        response = client.get("/models")
        _raise_for_status(response)
        endpoint["models"] = [
            {key: entry.get(key) for key in ("id", "root", "owned_by", "max_model_len")}
            for entry in response.json()["data"]
        ]
    except (EndpointError, httpx.HTTPError, ValueError, KeyError) as error:
        endpoint["models"] = unknown(f"GET /models failed: {error}")
    # vLLM serves its version at the server root, outside the /v1 prefix.
    try:
        response = client.get(client.base_url.join("/version"))
        _raise_for_status(response)
        endpoint["version"] = response.json()["version"]
    except (EndpointError, httpx.HTTPError, ValueError, KeyError) as error:
        endpoint["version"] = unknown(f"GET /version failed: {error}")
    return endpoint


def describe_server(
    client: httpx.Client, manifest_path: Path
) -> tuple[dict[str, Any], str | None]:
    """Server facts for the run record, and a warning when the manifest is unusable."""
    endpoint = describe_endpoint(client)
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


def main(
    argv: list[str] | None = None, transport: httpx.BaseTransport | None = None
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

    tracer = Tracer()
    request = ChatRequest(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stream=args.stream,
    )
    timeout = httpx.Timeout(300.0, connect=10.0)
    with httpx.Client(base_url=args.base_url, timeout=timeout, transport=transport) as client:
        server, warning = describe_server(client, args.server_manifest)
        if warning:
            print(warning, file=sys.stderr)
        result = call(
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
        "results": {
            "requests": [
                {
                    "trace_id": result.trace_id,
                    "error": result.error,
                    "finish_reason": result.finish_reason,
                    "prompt_tokens": result.usage.prompt_tokens if result.usage else None,
                    "completion_tokens": result.usage.completion_tokens if result.usage else None,
                    "chunks": result.chunks,
                }
            ]
        },
    }
    run_id, run_dir = new_run_dir(args.runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    print(f"run_id={run_id} dir={run_dir}")
    return 1 if result.error else 0


if __name__ == "__main__":
    sys.exit(main())
