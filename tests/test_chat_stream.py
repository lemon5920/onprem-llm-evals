import asyncio

import httpx

from onprem_llm_evals.chat import ChatRequest, call
from onprem_llm_evals.trace import Tracer

# A vLLM-style stream with the awkward parts real servers produce: a comment
# line, CRLF endings, and a role-only first chunk. It is cut into pieces that
# split a line and a multi-byte UTF-8 character across network reads.
SSE_BODY = (
    ": keep-alive\r\n\r\n"
    'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\r\n\r\n'
    'data: {"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\r\n\r\n'
    'data: {"choices":[{"index":0,"delta":{"content":"lo, "},"finish_reason":null}]}\r\n\r\n'
    'data: {"choices":[{"index":0,"delta":{"content":"世界"},"finish_reason":null}]}\r\n\r\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\r\n\r\n'
    "data: [DONE]\r\n\r\n"
    'data: {"choices":[{"index":0,"delta":{"content":"after done"}}]}\r\n\r\n'
).encode()
SPLIT_POINTS = [5, 40, 41, 150, SSE_BODY.index("世".encode()) + 1, 400]


def _pieces(body: bytes, points: list[int]) -> list[bytes]:
    bounds = [0, *points, len(body)]
    return [body[a:b] for a, b in zip(bounds, bounds[1:])]


def _client(pieces: list[bytes]) -> httpx.AsyncClient:
    async def body():
        for piece in pieces:
            yield piece

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body(),
        )

    return httpx.AsyncClient(
        base_url="http://test/v1", transport=httpx.MockTransport(handler)
    )


REQUEST = ChatRequest(
    model="m",
    messages=[{"role": "user", "content": "hi"}],
    max_tokens=8,
    temperature=0.0,
    stream=True,
)


def test_stream_yields_text_and_chunk_count_from_raw_bytes():
    result = asyncio.run(call(_client(_pieces(SSE_BODY, SPLIT_POINTS)), REQUEST, Tracer()))

    assert result.error is None
    assert result.content == "Hello, 世界"
    assert result.chunks == 5
    assert result.finish_reason == "stop"


def test_event_without_trailing_blank_line_is_dropped():
    body = 'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: {"choices":[{"delta":{"content":"b"}}]}\n'.encode()

    result = asyncio.run(call(_client([body]), REQUEST, Tracer()))

    assert result.content == "a"


def test_error_without_a_message_is_still_recorded_as_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    client = httpx.AsyncClient(base_url="http://test/v1", transport=httpx.MockTransport(handler))

    result = asyncio.run(call(client, REQUEST, Tracer()))

    assert result.error == "ReadTimeout"
    assert result.usage is None
