#!/usr/bin/env python3
"""A stand-in for a vLLM or SGLang server, for scripts/bench-cuda.sh: an OpenAI-compatible chat endpoint that
streams four tokens at once, and the engine's own KV cache report (vLLM's GET /metrics, SGLang's GET
/server_info), with the startup lines the engine logs.

Usage: fake_engine_server.py PORT MODE, where MODE is vllm or sglang, or a failure: oom (out of GPU memory
while loading), kv (no memory left for the KV cache), cxx (no C++ compiler for a JIT kernel), or hang (never
answers).
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, MODE = int(sys.argv[1]), sys.argv[2]

STARTUP = {
    "vllm": [
        "INFO [gpu_model_runner.py:5089] Model loading took 9.38 GiB memory and 41.2 seconds",
        "INFO [kv_cache_utils.py:1149] GPU KV cache size: 47,120 tokens",
        "INFO [kv_cache_utils.py:1149] Maximum concurrency for 8,192 tokens per request: 5.75x",
    ],
    "sglang": [
        "[2026-12-06 10:00:00] Load weight end. elapsed=20.1 s, type=Qwen2ForCausalLM, quant=awq, bits=4, "
        "mem usage=9.50 GB.",
        "[2026-12-06 10:00:05] KV Cache is allocated. dtype: torch.float16, #tokens: 27000, K size: 2.47 GB",
    ],
}
FAILURE = {
    "oom": "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 270.00 MiB.",
    "kv": "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`.",
    "cxx": "/bin/sh: 1: c++: not found",
}
METRICS = (
    "# TYPE vllm:cache_config_info gauge\n"
    'vllm:cache_config_info{block_size="16",enable_prefix_caching="True",engine="0",gpu_memory_utilization="0.92",'
    'kv_cache_max_concurrency="5.75",kv_cache_size_tokens="47120",num_gpu_blocks="2945"} 1.0\n'
)
SERVER_INFO = {"max_total_num_tokens": 27000, "mem_fraction_static": 0.684, "disable_radix_cache": False,
               "max_running_requests": 4096}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args: object) -> None:
        pass

    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            data = {"data": [{"id": MODEL, "root": MODEL, "owned_by": MODE, "max_model_len": 8192}]}
            self.send(200, json.dumps(data).encode(), "application/json")
        elif self.path == "/version" and MODE == "vllm":
            self.send(200, b'{"version": "0.33.0"}', "application/json")
        elif self.path == "/metrics" and MODE == "vllm":
            self.send(200, METRICS.encode(), "text/plain")
        elif self.path == "/server_info" and MODE == "sglang":
            self.send(200, json.dumps(SERVER_INFO).encode(), "application/json")
        else:
            self.send(404, b'{"detail": "Not Found"}', "application/json")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        tokens = body.get("max_tokens", 16)
        if not body.get("stream"):
            answer = {"choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}],
                      "usage": {"prompt_tokens": 9, "completion_tokens": tokens}}
            self.send(200, json.dumps(answer).encode(), "application/json")
            return
        events = [{"choices": [{"delta": {"role": "assistant", "content": ""}}]}]
        events += [{"choices": [{"delta": {"content": f"t{i} "}}]} for i in range(tokens)]
        events += [{"choices": [{"delta": {}, "finish_reason": "length"}]},
                   {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": tokens}}]
        payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        self.send(200, payload.encode(), "text/event-stream")


MODEL = sys.argv[3] if len(sys.argv) > 3 else "org/model"
if MODE in FAILURE:
    print(STARTUP["vllm"][0], flush=True)
    time.sleep(0.5)
    print(FAILURE[MODE], file=sys.stderr, flush=True)
    sys.exit(1)
if MODE == "hang":
    time.sleep(3600)
for line in STARTUP[MODE]:
    print(line, flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
