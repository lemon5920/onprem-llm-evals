"""Describe the machine a process runs on, without identifying it.

Standard library only: the serve script runs this module with the engine's
Python, which does not have the client's dependencies.
"""

import platform
import subprocess
import sys
from typing import Any


def unknown(reason: str) -> dict[str, str]:
    return {"unknown": reason}


def describe_hardware() -> dict[str, Any]:
    if sys.platform != "darwin":
        return unknown(f"hardware probe not implemented for {sys.platform}")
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


def memory_free_percent() -> int | dict[str, str]:
    """System-wide free memory, the figure `memory_pressure` prints last."""
    if sys.platform != "darwin":
        return unknown(f"memory probe not implemented for {sys.platform}")
    level = _sysctl("kern.memorystatus_level")
    return int(level) if level else unknown("sysctl kern.memorystatus_level failed")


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
