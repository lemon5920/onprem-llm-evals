"""Call an OpenAI-compatible /chat/completions endpoint with raw HTTP."""

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[Message]
    max_tokens: int
    temperature: float

    def body(self, *, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": self.messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": stream,
        }


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ChatCompletion:
    content: str
    finish_reason: str | None
    usage: Usage


@dataclass(frozen=True)
class ChatChunk:
    content: str
    finish_reason: str | None


class EndpointError(Exception):
    pass


def complete(client: httpx.Client, request: ChatRequest) -> ChatCompletion:
    response = client.post("/chat/completions", json=request.body(stream=False))
    _raise_for_status(response)
    data = response.json()
    choice = data["choices"][0]
    usage = data["usage"]
    return ChatCompletion(
        content=choice["message"]["content"],
        finish_reason=choice.get("finish_reason"),
        usage=Usage(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
        ),
    )


def stream(client: httpx.Client, request: ChatRequest) -> Iterator[ChatChunk]:
    with client.stream(
        "POST", "/chat/completions", json=request.body(stream=True)
    ) as response:
        if response.is_error:
            response.read()
            _raise_for_status(response)
        for data in iter_sse_data(response.iter_lines()):
            yield _parse_chunk(json.loads(data))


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
    # vLLM's final chunk can carry only usage, with an empty choices list.
    if not data.get("choices"):
        return ChatChunk(content="", finish_reason=None)
    choice = data["choices"][0]
    return ChatChunk(
        content=choice.get("delta", {}).get("content") or "",
        finish_reason=choice.get("finish_reason"),
    )


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_error:
        raise EndpointError(
            f"{response.request.method} {response.request.url} -> "
            f"{response.status_code}: {response.text}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="Explain what an inference server does in two sentences.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)

    request = ChatRequest(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    timeout = httpx.Timeout(300.0, connect=10.0)
    with httpx.Client(base_url=args.base_url, timeout=timeout) as client:
        try:
            if args.stream:
                chunks = 0
                for chunk in stream(client, request):
                    chunks += 1
                    print(chunk.content, end="", flush=True)
                print()
                print(f"chunks={chunks}")
            else:
                result = complete(client, request)
                print(result.content)
                print(
                    f"prompt_tokens={result.usage.prompt_tokens} "
                    f"completion_tokens={result.usage.completion_tokens} "
                    f"finish_reason={result.finish_reason}"
                )
        except (EndpointError, httpx.HTTPError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
