"""The client hardware probe against a slow stand-in `nvidia-smi`: what the tests see, and that a run's
recorded time does not include the probe."""

import os
import time

import pytest
from agent_fakes import agent_run, completion
from test_host import NVIDIA_SMI_Q

from onprem_llm_evals import host, run_record

DELAY_S = 1.0


@pytest.fixture
def slow_nvidia_smi(tmp_path, monkeypatch):
    """A Linux host whose `nvidia-smi` takes DELAY_S per call, as on an idle GPU."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    q = bin_dir / "q.txt"
    q.write_text(NVIDIA_SMI_Q)
    script = bin_dir / "nvidia-smi"
    script.write_text(f'#!/bin/sh\nsleep {DELAY_S}\nif [ "$1" = "-q" ]; then cat "{q}"; else echo "NVIDIA L4, 23034"; fi\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(run_record, "describe_hardware", host._linux_hardware)  # the Linux probe, on any host


@pytest.mark.real_host_probes
def test_a_run_records_the_gpu_and_its_time_leaves_out_the_probe(tmp_path, slow_nvidia_smi):
    started = time.monotonic()
    code, record, _, _, _ = agent_run(tmp_path / "w", [completion("The disk is fine.")])
    elapsed = time.monotonic() - started
    assert code == 0
    nvidia = record["environment"]["client"]["hardware"]["nvidia"]
    assert nvidia["gpus"] == [{"name": "NVIDIA L4", "memory_mib": 23034}] and nvidia["driver_version"] == "580.95.05"
    assert elapsed >= 2 * DELAY_S  # the probe ran: two calls
    assert record["results"]["time_ms"]["run"] < DELAY_S * 1000  # and the run's own time is without it


def test_other_tests_never_call_the_hosts_nvidia_smi(tmp_path, slow_nvidia_smi):
    """Including module-scoped fixtures such as the sweep in test_sweep_timing.py: the stand-in is session-wide."""
    started = time.monotonic()
    code, record, _, _, _ = agent_run(tmp_path / "w", [completion("The disk is fine.")])
    assert code == 0 and time.monotonic() - started < DELAY_S
    assert record["environment"]["client"]["hardware"]["nvidia"] == {"unknown": "not probed in tests"}
