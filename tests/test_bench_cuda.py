"""scripts/bench-cuda.sh against fake engines (tests/fake_engine_server.py) in place of vLLM and SGLang, and a
fake `uv` that runs the sweep with fewer requests: what it starts, what it records in bench.txt and in the run
records, and how a server that fails to come up is recorded and stopped. No GPU or engine is used."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"

FAKE_SERVE = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_ARGS"
model=""; port=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --) shift; break ;;
    *) shift ;;
  esac
done
exec "$FAKE_PYTHON" "$FAKE_SERVER" "$port" "${FAKE_MODE:-ENGINE}" "$model"
"""
# The sweep `uv run sweep ...` starts, with one repeat of two levels and one request per worker.
FAKE_UV = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_ARGS"
shift 2
exec "$FAKE_PYTHON" -m onprem_llm_evals.sweep --concurrency 1,2 --repeats 1 --requests-per-worker 1 "$@"
"""

# Compiles anything: writes the file after -o.
FAKE_CXX = """#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do [[ "$1" == -o ]] && : > "$2"; shift; done
"""
# Compiles, but cannot link.
BROKEN_CXX = """#!/usr/bin/env bash
echo "/usr/bin/ld: cannot find -lstdc++" >&2
exit 1
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def answers(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture
def bench(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "bench-cuda.sh", tmp_path / "scripts")
    shutil.copytree(REPO / "workloads", tmp_path / "workloads")
    for engine in ("vllm", "sglang"):
        serve = tmp_path / "scripts" / f"serve-{engine}-cuda.sh"
        serve.write_text(FAKE_SERVE.replace("ENGINE", engine))
        serve.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    # A real nvidia-smi on the host is never called: it can take seconds on a GPU with no process.
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho '3 MiB, 23034 MiB'\n")
    for name in ("uv", "nvidia-smi"):
        (bin_dir / name).chmod(0o755)
    # The engine environments the script looks for before starting, and a C++ compiler for SGLang's check.
    for engine in ("vllm", "sglang"):
        python = tmp_path / ".engines" / f"{engine}-cuda" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
    shutil.copy(REPO / "scripts" / "check-cxx.sh", tmp_path / "scripts")
    for name in ("g++", "c++"):
        (bin_dir / name).write_text(FAKE_CXX)
        (bin_dir / name).chmod(0o755)
    port = free_port()
    args_file = tmp_path / "args"

    class Bench:
        def __call__(self, *args, **env):
            result = self.run_only(*args, **env)
            (self.dir,) = (tmp_path / ".server" / "bench").iterdir()
            self.notes = [line.split(": ", 1) for line in (self.dir / "bench.txt").read_text().splitlines()]
            return result

        def run_only(self, *args, **env):
            """Runs the script, without reading what it wrote: for a run that stops before making its directory."""
            args_file.write_text("")
            result = subprocess.run(
                ["bash", str(tmp_path / "scripts" / "bench-cuda.sh"), *args], capture_output=True, text=True,
                cwd=tmp_path, timeout=120,
                env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "BENCH_PORT": str(port),
                     "FAKE_ARGS": str(args_file), "FAKE_PYTHON": sys.executable,
                     "FAKE_SERVER": str(REPO / "tests" / "fake_engine_server.py"), **env})
            self.calls = args_file.read_text().splitlines()
            return result

        def note(self, key):
            return [value for k, value in self.notes if k == key]

        def records(self):
            return [json.loads(p.read_text()) for p in sorted((tmp_path / "runs").glob("*/run.json"))]

    run = Bench()
    run.port, run.root = port, tmp_path
    yield run
    shutil.rmtree(tmp_path / ".server", ignore_errors=True)


def test_vllm_is_started_measured_with_the_default_sweep_and_stopped(bench):
    result = bench("vllm", MODEL)
    assert result.returncode == 0, result.stderr
    assert bench.dir.name.endswith(f"-vllm-{MODEL.split('/')[1]}")
    assert bench.calls == [f"--model {MODEL} --port {bench.port} --",
                           f"run sweep --model {MODEL} --base-url http://127.0.0.1:{bench.port}/v1"]
    assert bench.note("command") == [f"scripts/bench-cuda.sh vllm {MODEL}"]
    assert bench.note("load") == [
        "INFO [gpu_model_runner.py:5089] Model loading took 9.38 GiB memory and 41.2 seconds",
        "INFO [kv_cache_utils.py:1149] GPU KV cache size: 47,120 tokens",
        "INFO [kv_cache_utils.py:1149] Maximum concurrency for 8,192 tokens per request: 5.75x"]
    assert int(bench.note("ready_seconds")[0]) >= 0 and bench.note("outcome") == ["measured"]
    records = bench.records()
    assert len(records) == 2 and bench.note("sweep_id") == [records[0]["sweep"]["id"]]
    assert {r["environment"]["server"]["kv_cache"]["tokens"] for r in records} == {47120}
    assert bench.note("gpu_memory_after_warmup") == ["3 MiB, 23034 MiB"] and not answers(bench.port)
    assert "kv_cache: 47120 tokens (GET /metrics vllm:cache_config_info)" in (bench.dir / "sweep.log").read_text()


def test_sglang_gets_the_extra_engine_args_and_reports_its_kv_cache(bench):
    result = bench("sglang", MODEL, "--", "--mem-fraction-static", "0.8")
    assert result.returncode == 0, result.stderr
    assert bench.calls[0] == f"--model {MODEL} --port {bench.port} -- --mem-fraction-static 0.8"
    assert bench.note("command") == [f"scripts/bench-cuda.sh sglang {MODEL} -- --mem-fraction-static 0.8"]
    assert [line.split("] ", 1)[1].split(".")[0] for line in bench.note("load")] == [
        "Load weight end", "KV Cache is allocated"]
    assert {r["environment"]["server"]["kv_cache"]["tokens"] for r in bench.records()} == {27000}


@pytest.mark.parametrize("mode, cause", [("oom", "out of GPU memory"), ("kv", "no memory left for the KV cache"),
                                         ("cxx", "no C++ compiler; run scripts/install-cxx.sh")])
def test_a_server_that_exits_while_loading_is_recorded_with_its_cause(bench, mode, cause):
    result = bench("vllm", MODEL, FAKE_MODE=mode)
    assert result.returncode == 1
    assert bench.note("outcome") == [f"failed: the server exited before it was ready ({cause})"]
    assert bench.note("server_exit") == ["1"] and bench.note("load")  # the lines logged before the failure
    assert len(bench.calls) == 1 and not bench.records()  # no sweep
    assert "Model loading took" in (bench.dir / "serve.log").read_text()


def test_a_server_that_never_answers_is_stopped_after_the_timeout(bench):
    began = time.monotonic()
    result = bench("sglang", MODEL, "--ready-timeout", "3", FAKE_MODE="hang")
    assert result.returncode == 1 and time.monotonic() - began < 60
    assert bench.note("outcome") == ["failed: not ready after 3 s (see serve.log)"]
    assert bench.note("gpu_memory_after_stop")
    assert subprocess.run(["pgrep", "-f", f"fake_engine_server.py {bench.port}"], capture_output=True).returncode == 1


def test_nothing_starts_when_the_port_already_answers(bench, tmp_path):
    other = subprocess.Popen([sys.executable, str(REPO / "tests" / "fake_engine_server.py"), str(bench.port), "vllm"],
                             stdout=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if answers(bench.port):
                break
            time.sleep(0.1)
        result = subprocess.run(["bash", str(bench.root / "scripts" / "bench-cuda.sh"), "vllm", MODEL],
                                capture_output=True, text=True, env={**os.environ, "BENCH_PORT": str(bench.port)})
    finally:
        other.terminate()
        other.wait()
    assert result.returncode == 1 and f"already answers on port {bench.port}" in result.stderr
    assert not (bench.root / ".server").exists()


def test_an_unknown_engine_prints_the_usage(bench):
    result = subprocess.run(["bash", str(bench.root / "scripts" / "bench-cuda.sh"), "tgi", MODEL],
                            capture_output=True, text=True)
    assert result.returncode == 2 and "Usage: scripts/bench-cuda.sh vllm|sglang MODEL" in result.stderr


def test_sglang_does_not_start_without_a_cxx_that_links(bench):
    (bench.root / "bin" / "c++").write_text(BROKEN_CXX)
    result = bench.run_only("sglang", MODEL)
    assert result.returncode == 1
    assert "cannot find -lstdc++" in result.stderr and "c++" in result.stderr and "install-cxx.sh" in result.stderr
    assert not (bench.root / ".server").exists() and not bench.calls


def test_nothing_starts_without_the_engine_environment(bench):
    shutil.rmtree(bench.root / ".engines" / "vllm-cuda")
    result = bench.run_only("vllm", MODEL)
    assert result.returncode == 1 and "run scripts/install-vllm-cuda.sh" in result.stderr
    assert not (bench.root / ".server").exists() and not bench.calls
