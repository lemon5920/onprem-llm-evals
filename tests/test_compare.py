import json
from pathlib import Path

import pytest

from onprem_llm_evals import runs

MODEL = "org/model-4bit"
MAC = {"chip": "Apple M1 Pro", "memory_bytes": 32 * 2**30}
L4 = {
    "cpu": "Intel(R) Xeon(R) CPU @ 2.20GHz",
    "cpu_count": 8,
    "memory_bytes": 32 * 2**30,
    "nvidia": {
        "driver_version": "580.95.05",
        "cuda_version": "13.0",
        "gpus": [{"name": "NVIDIA L4", "memory_mib": 23034}],
    },
}
VLLM = {
    "schema_version": 1,
    "started_at": "2026-11-26T00:00:00.000+00:00",
    "engine": {"name": "vllm", "version": "0.33.0+cpu"},
    "backend": {"name": "mlx", "version": "0.32.4"},
    "packages": {"vllm": "0.33.0+cpu", "torch": "2.16.0"},
    "model": {
        "id": MODEL,
        "snapshot": {"revision": "r1", "quantization": {"group_size": 64, "bits": 4}, "torch_dtype": "bfloat16"},
    },
    "launch": {"argv": ["vllm", "serve", MODEL, "--port", "8000"], "env": {}},
    "hardware": MAC,
}
SGLANG = {
    **VLLM,
    "started_at": "2026-11-26T01:00:00.000+00:00",
    "engine": {"name": "sglang", "version": "0.5.24"},
    "packages": {"sglang": "0.5.24", "torch": "2.13.0"},
    "launch": {
        "argv": ["python", "-m", "sglang.launch_server", "--model-path", MODEL, "--port", "8000"],
        "env": {"SGLANG_USE_MLX": "1"},
    },
}


def write_run(
    runs_dir: Path,
    sweep_id: str,
    manifest: dict,
    level: int,
    repeat: int,
    ttft: float,
    throughput: float,
    power: str = "ac",
    client: dict = MAC,
) -> None:
    run_id = f"{sweep_id}-c{level}-r{repeat}"
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "command": "sweep",
        "started_at": "2026-11-26T00:00:00.000+00:00",
        "sweep": {"id": sweep_id, "repeat": repeat, "repeats": 3, "concurrency_levels": [1, 2]},
        "environment": {
            "client": {"python": "3.12.8", "power_source": power, "hardware": client},
            "server": {"endpoint": {"port": 8000}, "manifest": manifest},
        },
        "workload": {
            "file": {"sha256": "abc"},
            "request": {"model": MODEL, "max_tokens": 128},
            "load": {"mode": "closed-loop", "concurrency": level, "requests_per_worker": 4},
        },
        "observations": {
            "start": {"memory_free_percent": 50, "swap": {"used_mb": 100.0}},
            "end": {"memory_free_percent": 40, "swap": {"used_mb": 100.0 + repeat}},
        },
        "results": {
            "summary": {
                "failed": 0,
                "ttft_ms": {"n": 4, "p50": ttft, "p95": ttft * 2},
                "decode_tokens_per_s": {"n": 4, "p50": 1000 / ttft},
                "throughput_tokens_per_s": throughput,
            }
        },
    }
    (runs_dir / run_id).mkdir(parents=True)
    (runs_dir / run_id / "run.json").write_text(json.dumps(record))


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    for repeat, (t1, t2) in enumerate([(100.0, 200.0), (110.0, 220.0), (90.0, 180.0)], 1):
        write_run(tmp_path, "A", VLLM, 1, repeat, t1, 20.0 + repeat)
        write_run(tmp_path, "A", VLLM, 2, repeat, t2, 30.0)
    for repeat in (1, 2, 3):
        write_run(tmp_path, "B", SGLANG, 1, repeat, 50.0 * repeat, 40.0)
    for repeat in (1, 2):
        write_run(tmp_path, "B", SGLANG, 2, repeat, 300.0, 60.0)
    write_run(tmp_path, "B", SGLANG, 4, 1, 500.0, 70.0)
    return tmp_path


def compare_output(runs_dir: Path, capsys, a: str = "A", b: str = "B") -> list[str]:
    code = runs.main(["--runs-dir", str(runs_dir), "compare", a, b])
    assert code == 0
    return capsys.readouterr().out.splitlines()


def section(lines: list[str], title: str) -> list[str]:
    """The lines after a section title, up to the next blank line."""
    start = next(i for i, line in enumerate(lines) if line.startswith(title)) + 1
    rest = lines[start:]
    return rest[: rest.index("")] if "" in rest else rest


def test_header_names_each_side_server_from_the_manifest(runs_dir, capsys):
    lines = compare_output(runs_dir, capsys)

    assert [line.strip() for line in lines[:7]] == [
        "A: sweep A",
        "hardware: Apple M1 Pro, 32 GiB unified memory",
        "engine: vllm 0.33.0+cpu  backend: mlx 0.32.4",
        f"model: {MODEL}",
        "weights: mlx 4-bit (group size 64), config dtype bfloat16",
        f"launch: vllm serve {MODEL} --port 8000",
        "client: Apple M1 Pro, 32 GiB unified memory",
    ]
    assert lines[7].strip() == "runs: 6  failed requests: 0  swap_growth_max: +3 MB  kv_cache: not recorded"
    assert lines[8] == "B: sweep B"
    assert lines[10].split()[:3] == ["engine:", "sglang", "0.5.24"]
    assert lines[13].strip() == (
        f"launch: SGLANG_USE_MLX=1 python -m sglang.launch_server --model-path {MODEL} --port 8000"
    )


def test_table_shows_median_min_max_ratio_and_missing_levels_and_repeats(runs_dir, capsys):
    lines = compare_output(runs_dir, capsys)

    assert section(lines, "Per concurrency level") == [
        "CONC  METRIC              A                    B                       B/A",
        "1     repeats             1,2,3                1,2,3",
        "      ttft_p50 (ms)       100.0 [90.0-110.0]   100.0 [50.0-150.0]      1.00",
        "      ttft_p95 (ms)       200.0 [180.0-220.0]  200.0 [100.0-300.0]     1.00",
        "      decode_p50 (tok/s)  10.0 [9.1-11.1]      10.0 [6.7-20.0]         1.00",
        "      throughput (tok/s)  22.0 [21.0-23.0]     40.0 [40.0-40.0]        1.82",
        "2     repeats             1,2,3                1,2 (missing 3)",
        "      ttft_p50 (ms)       200.0 [180.0-220.0]  300.0 [300.0-300.0]     1.50",
        "      ttft_p95 (ms)       400.0 [360.0-440.0]  600.0 [600.0-600.0]     1.50",
        "      decode_p50 (tok/s)  5.0 [4.5-5.6]        3.3 [3.3-3.3]           0.67",
        "      throughput (tok/s)  30.0 [30.0-30.0]     60.0 [60.0-60.0]        2.00",
        "4     repeats             missing              1",
        "      ttft_p50 (ms)       missing              500.0 [500.0-500.0]     -",
        "      ttft_p95 (ms)       missing              1000.0 [1000.0-1000.0]  -",
        "      decode_p50 (tok/s)  missing              2.0 [2.0-2.0]           -",
        "      throughput (tok/s)  missing              70.0 [70.0-70.0]        -",
    ]


def test_settings_section_lists_fields_that_differ_between_paired_runs(runs_dir, capsys):
    lines = compare_output(runs_dir, capsys)

    assert section(lines, "Run record differences") == [
        "14 field(s) differ across 5 run pairs:",
        'environment.server.manifest.engine.name: "vllm" -> "sglang"',
        'environment.server.manifest.engine.version: "0.33.0+cpu" -> "0.5.24"',
        'environment.server.manifest.launch.argv[0]: "vllm" -> "python"',
        'environment.server.manifest.launch.argv[1]: "serve" -> "-m"',
        'environment.server.manifest.launch.argv[2]: "org/model-4bit" -> "sglang.launch_server"',
        'environment.server.manifest.launch.argv[3]: "--port" -> "--model-path"',
        'environment.server.manifest.launch.argv[4]: "8000" -> "org/model-4bit"',
        'environment.server.manifest.launch.argv[5]: <missing> -> "--port"',
        'environment.server.manifest.launch.argv[6]: <missing> -> "8000"',
        "environment.server.manifest.launch.env: {} -> <missing>",
        'environment.server.manifest.launch.env.SGLANG_USE_MLX: <missing> -> "1"',
        'environment.server.manifest.packages.sglang: <missing> -> "0.5.24"',
        'environment.server.manifest.packages.torch: "2.16.0" -> "2.13.0"',
        'environment.server.manifest.packages.vllm: "0.33.0+cpu" -> <missing>',
    ]


def test_settings_section_shows_a_field_that_differs_in_some_pairs_only(tmp_path, capsys):
    for repeat in (1, 2):
        write_run(tmp_path, "A", VLLM, 1, repeat, 100.0, 20.0)
        write_run(tmp_path, "B", VLLM, 1, repeat, 100.0, 20.0, power="battery" if repeat == 2 else "ac")

    lines = compare_output(tmp_path, capsys)

    assert lines[-2:] == [
        "1 field(s) differ across 2 run pairs:",
        'environment.client.power_source: "ac" -> "battery"  (1 of 2 pairs)',
    ]


def test_identical_settings_say_identical(tmp_path, capsys):
    write_run(tmp_path, "A", VLLM, 1, 1, 100.0, 20.0)
    write_run(tmp_path, "B", VLLM, 1, 1, 120.0, 20.0)

    lines = compare_output(tmp_path, capsys)

    assert lines[-1] == "identical: all 1 run pairs have the same environment and workload"


CUDA_VLLM = {
    **VLLM,
    "engine": {"name": "vllm", "version": "0.33.0"},
    "backend": {"name": "cuda", "version": "13.0"},
    "model": {
        "id": "org/model-AWQ",
        "snapshot": {
            "revision": "r2",
            "quantization": {"bits": 4, "group_size": 128, "quant_method": "awq", "version": "gemm"},
            "torch_dtype": "float16",
        },
    },
    "hardware": L4,
}


def test_header_names_hardware_backend_and_weights_of_a_cuda_server(tmp_path, capsys):
    write_run(tmp_path, "A", VLLM, 1, 1, 100.0, 20.0)
    write_run(tmp_path, "B", CUDA_VLLM, 1, 1, 50.0, 40.0, client=MAC)
    write_run(tmp_path, "C", CUDA_VLLM, 1, 1, 40.0, 45.0, client=L4)

    lines = compare_output(tmp_path, capsys, "B", "C")

    assert [line.strip() for line in lines[:7]] == [
        "A: sweep B",
        "hardware: NVIDIA L4 23034 MiB (driver 580.95.05, CUDA 13.0)",
        "engine: vllm 0.33.0  backend: cuda 13.0",
        "model: org/model-AWQ",
        "weights: awq 4-bit (group size 128), config dtype float16",
        "launch: vllm serve org/model-4bit --port 8000",
        "client: Apple M1 Pro, 32 GiB unified memory",
    ]
    assert lines[9].strip() == "hardware: NVIDIA L4 23034 MiB (driver 580.95.05, CUDA 13.0)"
    assert lines[14].strip() == "client: NVIDIA L4 23034 MiB (driver 580.95.05, CUDA 13.0)"


def test_header_says_which_parts_of_the_manifest_were_not_recorded(tmp_path, capsys):
    bare = {key: value for key, value in VLLM.items() if key != "hardware"}
    bare["model"] = {"id": MODEL}
    write_run(tmp_path, "A", bare, 1, 1, 100.0, 20.0)

    lines = compare_output(tmp_path, capsys, "A", "A")

    assert lines[1].strip() == "hardware: unknown (not recorded)"
    assert lines[4].strip() == "weights: unknown (not recorded)"


def test_unknown_sweep_is_an_error(runs_dir, capsys):
    code = runs.main(["--runs-dir", str(runs_dir), "compare", "A", "nope"])

    assert code == 2
    assert "no runs of sweep nope" in capsys.readouterr().err


def test_header_shows_the_kv_cache_the_server_reported(tmp_path, capsys):
    write_run(tmp_path, "A", VLLM, 1, 1, 100.0, 20.0)
    write_run(tmp_path, "A", VLLM, 2, 1, 120.0, 35.0)
    for path, kv in zip(sorted(tmp_path.glob("A-*/run.json")),
                        [{"source": "GET /metrics vllm:cache_config_info", "tokens": 47120},
                         {"unknown": "GET /metrics failed"}]):
        record = json.loads(path.read_text())
        record["environment"]["server"]["kv_cache"] = kv
        path.write_text(json.dumps(record))

    lines = compare_output(tmp_path, capsys, "A", "A")

    assert lines[7].strip().endswith("kv_cache: 47120 tokens, unknown")
