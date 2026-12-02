import json
from pathlib import Path

import httpx
import pytest

from onprem_llm_evals import chat, runs, server_manifest

MODEL = "org/model-4bit"
PORT = 8000

MANIFEST = {
    "schema_version": 1,
    "started_at": "2026-11-15T00:00:00.000+00:00",
    "engine": {"name": "vllm", "version": "0.33.0+cpu"},
    "backend": {"name": "mlx", "version": "0.32.4"},
    "packages": {"vllm": "0.33.0+cpu", "vllm-metal": "0.33.0"},
    "model": {"id": MODEL, "snapshot": {"revision": "abc", "quantization": {"bits": 4}}},
    "launch": {
        "argv": ["vllm", "serve", MODEL, "--port", str(PORT), "--max-model-len", "8192"]
    },
    "hardware": {"chip": "Apple M1 Pro"},
    "os": {"name": "macOS"},
}

COMPLETION = {
    "choices": [{"message": {"content": "Hi there."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
}

STREAM_EVENTS = [
    {"choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
    {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
    {"choices": [{"delta": {"content": " there."}, "finish_reason": None}]},
    {"choices": [{"delta": {}, "finish_reason": "length"}]},
    {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2}},
]


def server(max_model_len: int = 8192, served_model: str = MODEL):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": served_model,
                            "root": served_model,
                            "owned_by": "vllm",
                            "max_model_len": max_model_len,
                            "created": 123,
                        }
                    ]
                },
            )
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.33.0"})
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        if not body["stream"]:
            return httpx.Response(200, json=COMPLETION)
        sse = "".join(f"data: {json.dumps(event)}\n\n" for event in STREAM_EVENTS)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(sse + "data: [DONE]\n\n").encode(),
        )

    return httpx.MockTransport(handler)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "manifest.json").write_text(json.dumps(MANIFEST))
    return tmp_path


def run_chat(workspace: Path, *flags: str, transport=None) -> tuple[dict, list[dict], str]:
    """Run the chat command and return its run record, trace spans, and run_id."""
    before = set((workspace / "runs").glob("*")) if (workspace / "runs").exists() else set()
    code = chat.main(
        [
            "--base-url", f"http://127.0.0.1:{PORT}/v1",
            "--model", MODEL,
            "--prompt", "hello",
            "--runs-dir", str(workspace / "runs"),
            "--server-manifest", str(workspace / "manifest.json"),
            *flags,
        ],
        transport=transport or server(),
    )
    assert code == 0
    (run_dir,) = set((workspace / "runs").glob("*")) - before
    record = json.loads((run_dir / "run.json").read_text())
    spans = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    return record, spans, run_dir.name


def by_name(spans: list[dict]) -> dict[str, dict]:
    return {span["name"]: span for span in spans}


def test_non_stream_run_records_settings_results_and_server_manifest(workspace, capsys):
    record, _, run_id = run_chat(workspace, "--max-tokens", "64")

    assert record["run_id"] == run_id
    assert f"run_id={run_id}" in capsys.readouterr().out
    assert record["workload"]["request"] == {
        "model": MODEL,
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": False,
    }
    assert record["workload"]["prompt"]["messages"] == [{"role": "user", "content": "hello"}]
    server = record["environment"]["server"]
    assert server["manifest"] == MANIFEST
    assert server["endpoint"] == {
        "port": PORT,
        "models": [{"id": MODEL, "root": MODEL, "owned_by": "vllm", "max_model_len": 8192}],
        "version": "0.33.0",
    }
    (result,) = record["results"]["requests"]
    assert result["finish_reason"] == "stop"
    assert (result["prompt_tokens"], result["completion_tokens"]) == (11, 3)
    assert result["error"] is None


def test_run_ids_sort_by_start_time(workspace):
    _, _, first = run_chat(workspace)
    _, _, second = run_chat(workspace)

    assert first < second


def test_trace_is_one_tree_per_request_with_children_inside_parent(workspace):
    record, spans, _ = run_chat(workspace)
    named = by_name(spans)
    root = named["chat.completions"]
    headers = named["http.response_headers"]
    body = named["http.response_body"]

    assert len(spans) == 3
    assert root["parent_id"] is None
    assert headers["parent_id"] == body["parent_id"] == root["span_id"]
    assert {span["trace_id"] for span in spans} == {root["trace_id"]}
    assert record["results"]["requests"][0]["trace_id"] == root["trace_id"]
    assert (
        root["start_ns"]
        <= headers["start_ns"]
        <= headers["end_ns"]
        <= body["start_ns"]
        <= body["end_ns"]
        <= root["end_ns"]
    )
    assert root["start_time"] <= headers["start_time"] <= body["end_time"] <= root["end_time"]
    assert root["attributes"]["http.response.status_code"] == 200
    assert root["attributes"]["gen_ai.usage.output_tokens"] == 3


def test_stream_run_records_each_chunk_arrival_from_request_start(workspace):
    record, spans, _ = run_chat(workspace, "--stream")
    named = by_name(spans)
    root, body = named["chat.completions"], named["http.response_body"]
    events = body["events"]

    assert record["workload"]["request"]["stream"] is True
    assert record["workload"]["request"]["stream_options"] == {"include_usage": True}
    (result,) = record["results"]["requests"]
    assert result["chunks"] == len(STREAM_EVENTS) == len(events)
    assert result["finish_reason"] == "length"
    assert result["completion_tokens"] == 2
    assert [event["attributes"]["index"] for event in events] == list(range(len(events)))
    assert [event["attributes"]["content_chars"] for event in events] == [0, 2, 7, 0, 0]
    offsets = [event["since_request_start_ns"] for event in events]
    assert offsets == sorted(offsets)
    assert body["start_ns"] - root["start_ns"] <= offsets[0]
    assert offsets[-1] <= body["end_ns"] - root["start_ns"]


def test_missing_manifest_warns_and_records_server_launch_as_unknown(workspace, capsys):
    (workspace / "manifest.json").unlink()

    record, _, _ = run_chat(workspace)

    assert "warning: server manifest" in capsys.readouterr().err
    manifest = record["environment"]["server"]["manifest"]
    assert manifest == {"unknown": "manifest file not found"}
    assert record["environment"]["server"]["endpoint"]["version"] == "0.33.0"


@pytest.mark.parametrize(
    ("flags", "transport", "reason"),
    [
        (["--base-url", "http://127.0.0.1:8001/v1"], None, "port 8000 does not match endpoint port 8001"),
        ([], server(served_model="org/other"), "model 'org/model-4bit' is not served"),
        ([], server(max_model_len=4096), "--max-model-len 8192 does not match endpoint max_model_len 4096"),
    ],
    ids=["port", "model", "max-model-len"],
)
def test_stale_manifest_is_rejected_with_reason(workspace, capsys, flags, transport, reason):
    record, _, _ = run_chat(workspace, *flags, transport=transport)

    assert reason in capsys.readouterr().err
    assert reason in record["environment"]["server"]["manifest"]["unknown"]


SGLANG_MANIFEST = {
    **MANIFEST,
    "engine": {"name": "sglang", "version": "0.5.24"},
    "packages": {"sglang": "0.5.24"},
    "launch": {
        "argv": [
            "python", "-m", "sglang.launch_server", "--model-path", MODEL,
            "--port", str(PORT), "--context-length", "8192",
        ],
        "env": {"SGLANG_USE_MLX": "1"},
    },
}


def test_sglang_manifest_checks_context_length_against_max_model_len(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(SGLANG_MANIFEST))
    served = [{"id": MODEL, "max_model_len": 8192}]

    assert server_manifest.load(path, port=PORT, served_models=served) == SGLANG_MANIFEST
    with pytest.raises(server_manifest.ManifestRejected, match="--context-length 8192 does not match endpoint max_model_len 32768"):
        server_manifest.load(path, port=PORT, served_models=[{"id": MODEL, "max_model_len": 32768}])


def test_vllm_manifest_ignores_sglang_length_flag(tmp_path):
    manifest = json.loads(json.dumps(MANIFEST))
    manifest["launch"]["argv"] += ["--context-length", "4096"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    loaded = server_manifest.load(path, port=PORT, served_models=[{"id": MODEL, "max_model_len": 8192}])

    assert loaded == manifest


def test_manifest_of_unknown_engine_is_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**MANIFEST, "engine": {"name": "other", "version": "1"}}))

    with pytest.raises(server_manifest.ManifestRejected, match="engine 'other' is not a known engine"):
        server_manifest.load(path, port=PORT, served_models=[{"id": MODEL, "max_model_len": 8192}])


def test_build_records_runtime_environment_variables(monkeypatch):
    monkeypatch.setenv("SGLANG_USE_MLX", "1")
    monkeypatch.setenv("SGLANG_MLX_FUSE_SWIGLU", "0")
    monkeypatch.setenv("SGLANG_API_KEY", "secret")

    manifest = server_manifest.build("sglang", MODEL, ["python", "-m", "sglang.launch_server"])

    assert manifest["launch"]["env"] == {"SGLANG_MLX_FUSE_SWIGLU": "0", "SGLANG_USE_MLX": "1"}
    assert manifest["engine"]["name"] == "sglang"
    assert manifest["backend"]["name"] == "mlx"


def test_cuda_build_records_cuda_backend_and_no_api_keys(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    monkeypatch.setenv("SGLANG_API_KEY", "secret")
    monkeypatch.setattr(server_manifest, "_torch_cuda_version", lambda: "13.0")

    for key in ("vllm-cuda", "sglang-cuda"):
        manifest = server_manifest.build(key, MODEL, ["python", "--port", "8000"])

        assert manifest["launch"]["env"] == {"CUDA_VISIBLE_DEVICES": "0"}
    assert manifest["engine"]["name"] == "sglang"
    assert manifest["backend"] == {"name": "cuda", "version": "13.0"}


def test_cuda_reranker_records_its_gpu_share(monkeypatch):
    monkeypatch.setenv("TORCH_CUDA_MEMORY_FRACTION", "0.1")
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    monkeypatch.setattr(server_manifest, "_torch_cuda_version", lambda: "13.0")

    manifest = server_manifest.build("infinity-cuda", MODEL, ["infinity_emb", "v2"])

    assert manifest["launch"]["env"] == {
        "CUDA_VISIBLE_DEVICES": "0", "DO_NOT_TRACK": "1", "TORCH_CUDA_MEMORY_FRACTION": "0.1",
    }
    assert manifest["engine"]["name"] == "infinity-emb"
    assert manifest["backend"] == {"name": "cuda", "version": "13.0"}


def test_cuda_version_is_read_from_torch_version_file():
    text = "__version__ = '2.14.0+cu130'\ncuda: Optional[str] = '13.0'\nhip: Optional[str] = None\n"

    assert server_manifest.parse_torch_cuda_version(text) == "13.0"
    assert server_manifest.parse_torch_cuda_version("cuda: Optional[str] = None\n") is None


@pytest.mark.parametrize(
    ("snapshot", "label"),
    [
        ({"revision": "r", "quantization": None, "torch_dtype": "bfloat16"}, "unquantized, config dtype bfloat16"),
        (
            {"revision": "r", "quantization": {"bits": 4, "group_size": 128, "quant_method": "awq"}, "torch_dtype": "float16"},
            "awq 4-bit (group size 128), config dtype float16",
        ),
        ({"unknown": "not in cache"}, "unknown (not in cache)"),
    ],
)
def test_weights_are_described_by_quantization_and_dtype(snapshot, label):
    assert server_manifest.describe_weights(snapshot) == label


def test_diff_lists_only_the_changed_request_parameter(workspace, capsys):
    _, _, a = run_chat(workspace, "--max-tokens", "64")
    _, _, b = run_chat(workspace, "--max-tokens", "128")
    capsys.readouterr()

    code = runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    lines = capsys.readouterr().out.splitlines()
    assert code == 1
    assert lines[1:] == ["workload.request.max_tokens: 64 -> 128"]


def test_diff_of_identical_settings_says_identical(workspace, capsys):
    _, _, a = run_chat(workspace)
    _, _, b = run_chat(workspace)
    capsys.readouterr()

    code = runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    assert code == 0
    assert capsys.readouterr().out.startswith("identical:")


def test_diff_shows_server_launch_argument_change_after_restart(workspace, capsys):
    _, _, a = run_chat(workspace)
    restarted = json.loads(json.dumps(MANIFEST))
    restarted["started_at"] = "2026-11-15T01:00:00.000+00:00"
    restarted["launch"]["argv"][-1] = "4096"
    (workspace / "manifest.json").write_text(json.dumps(restarted))
    _, _, b = run_chat(workspace, transport=server(max_model_len=4096))
    capsys.readouterr()

    runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    assert capsys.readouterr().out.splitlines()[1:] == [
        "environment.server.endpoint.models[0].max_model_len: 8192 -> 4096",
        'environment.server.manifest.launch.argv[6]: "8192" -> "4096"',
    ]


def test_diff_against_unknown_manifest_is_one_line(workspace, capsys):
    _, _, a = run_chat(workspace)
    (workspace / "manifest.json").unlink()
    _, _, b = run_chat(workspace)
    capsys.readouterr()

    runs.main(["--runs-dir", str(workspace / "runs"), "diff", a, b])

    (line,) = capsys.readouterr().out.splitlines()[1:]
    assert line.startswith("environment.server.manifest: <")
    assert line.endswith('known fields> -> {"unknown": "manifest file not found"}')


def test_list_shows_model_engine_and_stream_mode(workspace, capsys):
    _, _, a = run_chat(workspace)
    (workspace / "manifest.json").unlink()
    _, _, b = run_chat(workspace, "--stream")
    capsys.readouterr()

    runs.main(["--runs-dir", str(workspace / "runs"), "list"])

    header, first, second = capsys.readouterr().out.splitlines()
    assert header.split() == ["RUN_ID", "STARTED_AT", "MODEL", "ENGINE", "STREAM"]
    assert first.split()[0] == a and first.split()[2:] == [MODEL, "vllm", "0.33.0+cpu", "no-stream"]
    assert second.split()[0] == b and second.split()[2:] == [MODEL, "unknown", "stream"]


def test_failed_request_still_writes_a_run_with_the_error(workspace, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(400, text="max_tokens too large")
        return server().handle_request(request)

    code = chat.main(
        [
            "--base-url", f"http://127.0.0.1:{PORT}/v1",
            "--model", MODEL,
            "--runs-dir", str(workspace / "runs"),
            "--server-manifest", str(workspace / "manifest.json"),
        ],
        transport=httpx.MockTransport(handler),
    )

    assert code == 1
    (run_dir,) = (workspace / "runs").iterdir()
    record = json.loads((run_dir / "run.json").read_text())
    assert "400: max_tokens too large" in record["results"]["requests"][0]["error"]
    root = by_name([json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()])[
        "chat.completions"
    ]
    assert root["status"] == "error"
