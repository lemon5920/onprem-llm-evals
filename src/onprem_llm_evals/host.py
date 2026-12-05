"""Describe the machine a process runs on, without identifying it.

Standard library only: the serve script runs this module with the engine's
Python, which does not have the client's dependencies.
"""

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def unknown(reason: str) -> dict[str, str]:
    return {"unknown": reason}


def describe_hardware() -> dict[str, Any]:
    if sys.platform == "darwin":
        return _mac_hardware()
    if sys.platform == "linux":
        return _linux_hardware()
    return unknown(f"hardware probe not implemented for {sys.platform}")


def _mac_hardware() -> dict[str, Any]:
    memory = _sysctl("hw.memsize")
    performance_cores = _sysctl("hw.perflevel0.physicalcpu")
    efficiency_cores = _sysctl("hw.perflevel1.physicalcpu")
    return {
        "machine_model": _sysctl("hw.model"),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "performance_cores": int(performance_cores) if performance_cores else None,
        "efficiency_cores": int(efficiency_cores) if efficiency_cores else None,
        "gpu_cores": _apple_gpu_cores(),
        "memory_bytes": int(memory) if memory else None,
    }


def _linux_hardware() -> dict[str, Any]:
    return {
        "cpu": _proc_field("/proc/cpuinfo", "model name"),
        "cpu_count": os.cpu_count(),
        "memory_bytes": _meminfo_bytes("MemTotal"),
        "nvidia": describe_nvidia(),
    }


def describe_nvidia() -> dict[str, Any]:
    """GPUs, driver, and the newest CUDA version the driver supports."""
    gpus = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    details = _run(["nvidia-smi", "-q"])
    if gpus is None or details is None:
        return unknown("nvidia-smi not found or failed")
    return parse_nvidia_smi(gpus, details)


def parse_nvidia_smi(gpus_csv: str, details: str) -> dict[str, Any]:
    """Parse `nvidia-smi --query-gpu=name,memory.total` CSV and `nvidia-smi -q`."""
    fields = dict(
        (key.strip(), value.strip())
        for key, _, value in (line.partition(":") for line in details.splitlines())
        if key.strip() in {"Driver Version", "CUDA Version"}
    )
    return {
        "driver_version": fields.get("Driver Version"),
        "cuda_version": fields.get("CUDA Version"),
        "gpus": [
            {"name": name.strip(), "memory_mib": int(memory)}
            for name, memory in (line.rsplit(",", 1) for line in gpus_csv.splitlines() if line.strip())
        ],
    }


def describe_accelerator(hardware: dict[str, Any]) -> str:
    """One line naming what runs the model, for report headers."""
    if "unknown" in hardware:
        return f"unknown ({hardware['unknown']})"
    if "chip" in hardware:
        memory = _gib(hardware.get("memory_bytes"))
        return f"{hardware['chip']}, {memory} unified memory"
    nvidia = hardware.get("nvidia", {})
    if "gpus" in nvidia and nvidia["gpus"]:
        gpus = ", ".join(f"{gpu['name']} {gpu['memory_mib']} MiB" for gpu in nvidia["gpus"])
        return f"{gpus} (driver {nvidia['driver_version']}, CUDA {nvidia['cuda_version']})"
    return f"{hardware.get('cpu')}, {hardware.get('cpu_count')} CPUs, {_gib(hardware.get('memory_bytes'))}, no NVIDIA GPU"


def _gib(value: int | None) -> str:
    return "? GiB" if value is None else f"{value / 2**30:.0f} GiB"


def _proc_field(path: str, name: str) -> str | None:
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == name:
            return value.strip()
    return None


def _meminfo_bytes(name: str) -> int | None:
    value = _proc_field("/proc/meminfo", name)
    return int(value.split()[0]) * 1024 if value else None


def describe_os() -> dict[str, Any]:
    if sys.platform == "darwin":
        return {
            "name": "macOS",
            "version": platform.mac_ver()[0] or None,
            "build": _run(["sw_vers", "-buildVersion"]),
            "arch": platform.machine(),
        }
    return {
        "name": platform.system(),
        "version": platform.release(),
        "build": None,
        "arch": platform.machine(),
    }


def power_source() -> str | dict[str, str]:
    """`ac` or `battery`, from the line pmset prints first."""
    if sys.platform != "darwin":
        return unknown(f"power probe not implemented for {sys.platform}")
    output = _run(["pmset", "-g", "ps"])
    first_line = output.splitlines()[0] if output else ""
    if "'AC Power'" in first_line:
        return "ac"
    if "'Battery Power'" in first_line:
        return "battery"
    return unknown(f"unrecognized pmset output: {first_line!r}")


MEMINFO = Path("/proc/meminfo")


def memory_free_percent() -> int | dict[str, str]:
    """System-wide free memory as a whole percent. macOS: the figure `memory_pressure` prints last
    (`kern.memorystatus_level`). Linux: `MemAvailable` of `MemTotal` in /proc/meminfo, rounded down."""
    if sys.platform == "linux":
        found = _meminfo()
        if "unknown" in found:
            return found
        if not {"MemTotal", "MemAvailable"} <= found.keys() or not found["MemTotal"]:
            return unknown("/proc/meminfo has no MemTotal or MemAvailable")
        return found["MemAvailable"] * 100 // found["MemTotal"]
    if sys.platform != "darwin":
        return unknown(f"memory probe not implemented for {sys.platform}")
    level = _sysctl("kern.memorystatus_level")
    return int(level) if level else unknown("sysctl kern.memorystatus_level failed")


def swap_usage() -> dict[str, Any]:
    """Swap size and use in MiB, the unit `vm.swapusage` prints. A rise during a run means the run paged.
    Linux: `SwapTotal`, and `SwapTotal` less `SwapFree`, from /proc/meminfo."""
    if sys.platform == "linux":
        found = _meminfo()
        if "unknown" in found:
            return found
        if not {"SwapTotal", "SwapFree"} <= found.keys():
            return unknown("/proc/meminfo has no SwapTotal or SwapFree")
        return {"total_mb": found["SwapTotal"] / 1024, "used_mb": (found["SwapTotal"] - found["SwapFree"]) / 1024}
    if sys.platform != "darwin":
        return unknown(f"swap probe not implemented for {sys.platform}")
    text = _sysctl("vm.swapusage")
    return parse_swapusage(text) if text else unknown("sysctl vm.swapusage failed")


def _meminfo() -> dict[str, Any]:
    try:
        return parse_meminfo(MEMINFO.read_text())
    except OSError as error:
        return unknown(f"{MEMINFO} unreadable: {type(error).__name__}")


def parse_meminfo(text: str) -> dict[str, int]:
    """`MemTotal:       32858692 kB` lines as {name: kB}; lines without a kB value (HugePages_Total) are left out."""
    return {name: int(value) for name, value in re.findall(r"^(\w+):\s+(\d+) kB$", text, re.MULTILINE)}


def parse_swapusage(text: str) -> dict[str, Any]:
    """Parse `total = 13312.00M  used = 12241.88M  free = 1070.12M  (encrypted)`."""
    fields = dict(re.findall(r"(\w+) = ([\d.]+)M", text))
    if not {"total", "used"} <= fields.keys():
        return unknown(f"unrecognized vm.swapusage: {text!r}")
    return {"total_mb": float(fields["total"]), "used_mb": float(fields["used"])}


def _sysctl(name: str) -> str | None:
    return _run(["sysctl", "-n", name])


def _apple_gpu_cores() -> int | None:
    output = _run(["ioreg", "-rc", "AGXAccelerator", "-d1"])
    if output is None:
        return None
    for line in output.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == '"gpu-core-count"':
            return int(value.strip())
    return None


def _run(argv: list[str]) -> str | None:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None
