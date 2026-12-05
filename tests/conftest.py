"""Every test runs without the host's GPU tools.

On a Linux host, each run record describes the client hardware with two `nvidia-smi` calls. On an idle
GPU each call can take seconds (the driver initializes for every call), and the tests write hundreds of
records, so the suite's duration came to depend on whether anything held the GPU. Tests that probe the
host on purpose are marked `real_host_probes`.
"""

import pytest

from onprem_llm_evals import host


def pytest_configure(config):
    config.addinivalue_line("markers", "real_host_probes: run the host's GPU tools instead of a stand-in")


REAL_DESCRIBE_NVIDIA = host.describe_nvidia


@pytest.fixture(scope="session", autouse=True)
def no_host_gpu_tools():
    """For the whole session, so module-scoped fixtures (set up before any function-scoped one) get it too."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(host, "describe_nvidia", lambda: host.unknown("not probed in tests"))
        yield


@pytest.fixture(autouse=True)
def real_host_probes(request, monkeypatch):
    if request.node.get_closest_marker("real_host_probes") is not None:
        monkeypatch.setattr(host, "describe_nvidia", REAL_DESCRIBE_NVIDIA)
