"""scripts/torch-memory-fraction/sitecustomize.py caps Torch's share of GPU memory.

Runs a Python subprocess with the script's directory and a stand-in `torch`
package on PYTHONPATH, so no Torch or GPU is needed.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "scripts" / "torch-memory-fraction"

FAKE_CUDA = textwrap.dedent(
    """
    calls = []
    queued = []

    def _lazy_call(fn):
        queued.append(fn)

    def set_per_process_memory_fraction(fraction):
        calls.append(fraction)

    def init():
        # What torch.cuda._lazy_init does with queued calls.
        for fn in queued:
            fn()
    """
)


def run(tmp_path: Path, env_value: str | None, code: str) -> subprocess.CompletedProcess[str]:
    fake = tmp_path / "fake" / "torch"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "cuda.py").write_text(FAKE_CUDA)
    env = {k: v for k, v in os.environ.items() if k != "TORCH_CUDA_MEMORY_FRACTION"}
    env["PYTHONPATH"] = f"{SITE}{os.pathsep}{tmp_path / 'fake'}"
    if env_value is not None:
        env["TORCH_CUDA_MEMORY_FRACTION"] = env_value
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)


def test_the_cap_waits_for_cuda_initialization(tmp_path):
    code = (
        "import sys, torch.cuda as c\n"
        "print(c.calls)\n"
        "c.init()\n"
        "print(c.calls)\n"
    )
    result = run(tmp_path, "0.1", code)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:2] == ["[]", "[0.1]"]


def test_nothing_happens_without_the_variable(tmp_path):
    result = run(tmp_path, None, "import sys; print('torch' in sys.modules)")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize("value", ["0", "1.5", "-0.2", "a tenth"])
def test_a_fraction_outside_zero_to_one_stops_the_process(tmp_path, value):
    result = run(tmp_path, value, "pass")

    assert result.returncode != 0
    assert "TORCH_CUDA_MEMORY_FRACTION must be in (0, 1]" in result.stderr


def test_a_missing_torch_stops_the_process_instead_of_running_uncapped(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(SITE), TORCH_CUDA_MEMORY_FRACTION="0.1")
    result = subprocess.run([sys.executable, "-c", "pass"], env=env, capture_output=True, text=True)

    assert result.returncode != 0
    assert "Torch cannot be imported" in result.stderr
