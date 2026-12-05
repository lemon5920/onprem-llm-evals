from onprem_llm_evals.host import describe_accelerator, parse_nvidia_smi, parse_swapusage


def test_swapusage_is_read_in_megabytes():
    text = "total = 13312.00M  used = 12241.88M  free = 1070.12M  (encrypted)"

    assert parse_swapusage(text) == {"total_mb": 13312.0, "used_mb": 12241.88}


def test_unreadable_swapusage_is_unknown():
    assert parse_swapusage("nonsense") == {"unknown": "unrecognized vm.swapusage: 'nonsense'"}


NVIDIA_SMI_Q = """
==============NVSMI LOG==============

Timestamp                                 : Sat Nov 29 03:00:00 2026
Driver Version                            : 580.95.05
CUDA Version                              : 13.0

Attached GPUs                             : 1
GPU 00000000:00:03.0
    Product Name                          : NVIDIA L4
"""


def test_nvidia_smi_gives_driver_cuda_and_each_gpu():
    parsed = parse_nvidia_smi("NVIDIA L4, 23034\nNVIDIA L4, 23034\n", NVIDIA_SMI_Q)

    assert parsed == {
        "driver_version": "580.95.05",
        "cuda_version": "13.0",
        "gpus": [{"name": "NVIDIA L4", "memory_mib": 23034}] * 2,
    }


def test_linux_host_without_nvidia_gpu_is_described_by_its_cpu():
    hardware = {
        "cpu": "AMD EPYC",
        "cpu_count": 4,
        "memory_bytes": 16 * 2**30,
        "nvidia": {"unknown": "nvidia-smi not found or failed"},
    }

    assert describe_accelerator(hardware) == "AMD EPYC, 4 CPUs, 16 GiB, no NVIDIA GPU"


# /proc/meminfo as a Linux VM prints it (32 GB, 4 GB of swap with 1 GB used), cut to the lines read and a few others.
MEMINFO = """MemTotal:       32858692 kB
MemFree:         1203340 kB
MemAvailable:   24644019 kB
Buffers:          312004 kB
SwapCached:        10240 kB
SwapTotal:       4194300 kB
SwapFree:        3145724 kB
HugePages_Total:       0
Hugepagesize:       2048 kB
"""


def linux(monkeypatch, tmp_path, text):
    from onprem_llm_evals import host
    path = tmp_path / "meminfo"
    if text is not None:
        path.write_text(text)
    monkeypatch.setattr(host.sys, "platform", "linux")
    monkeypatch.setattr(host, "MEMINFO", path)
    return host


def test_linux_memory_and_swap_come_from_proc_meminfo_in_the_macos_fields(monkeypatch, tmp_path):
    host = linux(monkeypatch, tmp_path, MEMINFO)
    assert host.memory_free_percent() == 75  # 24644019 of 32858692 kB, rounded down
    assert host.swap_usage() == {"total_mb": 4194300 / 1024, "used_mb": (4194300 - 3145724) / 1024}
    assert host.swap_usage()["used_mb"] == 1024.0
    assert host.parse_meminfo(MEMINFO)["Hugepagesize"] == 2048 and "HugePages_Total" not in host.parse_meminfo(MEMINFO)


def test_linux_without_swap_records_zero_and_a_missing_file_is_unknown(monkeypatch, tmp_path):
    host = linux(monkeypatch, tmp_path, "MemTotal: 100 kB\nMemAvailable: 50 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
    assert host.memory_free_percent() == 50 and host.swap_usage() == {"total_mb": 0.0, "used_mb": 0.0}
    host = linux(monkeypatch, tmp_path / "absent", None)
    assert "unreadable" in host.memory_free_percent()["unknown"] and "unreadable" in host.swap_usage()["unknown"]


def test_linux_meminfo_without_the_fields_is_unknown(monkeypatch, tmp_path):
    host = linux(monkeypatch, tmp_path, "MemTotal: 100 kB\n")
    assert "MemAvailable" in host.memory_free_percent()["unknown"]
    assert "SwapTotal" in host.swap_usage()["unknown"]
