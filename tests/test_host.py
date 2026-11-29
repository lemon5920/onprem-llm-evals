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
