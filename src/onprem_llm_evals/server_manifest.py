"""Write and check the server manifest: what a client cannot learn from the API.

The serve script runs `write` with the engine's Python each time it starts a
server, so package versions come from the environment that actually serves.
The client runs `load` to embed the manifest in a run record. Standard library
only, for the same reason as `host`.
"""

import argparse
import importlib.metadata
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from onprem_llm_evals.host import describe_hardware, describe_os, unknown

SCHEMA_VERSION = 1
DEFAULT_PATH = Path(".server/manifest.json")


@dataclass(frozen=True)
class Backend:
    """The runtime that executes the model's kernels."""

    name: str
    # Reads the backend's version from the engine's environment.
    version: Callable[[], str | None]


def _torch_cuda_version() -> str | None:
    """The CUDA runtime Torch was built against (`torch.version.cuda`).

    Read from torch/version.py instead of importing Torch, which would take
    seconds and initialize CUDA before the engine does.
    """
    try:
        path = importlib.metadata.distribution("torch").locate_file("torch/version.py")
        text = Path(str(path)).read_text()
    except (importlib.metadata.PackageNotFoundError, OSError):
        return None
    return parse_torch_cuda_version(text)


def parse_torch_cuda_version(version_py: str) -> str | None:
    match = re.search(r"^cuda\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", version_py, re.MULTILINE)
    return match.group(1) if match else None


MLX = Backend("mlx", lambda: _package_version("mlx"))
CUDA = Backend("cuda", lambda: _torch_cuda_version())
# Torch's Metal Performance Shaders backend on Apple Silicon; Torch is its version.
MPS = Backend("mps", lambda: _package_version("torch"))


@dataclass(frozen=True)
class EngineSpec:
    engine: str
    backend: Backend
    packages: tuple[str, ...]
    # The launch flag whose value the engine reports as `max_model_len` in
    # GET /v1/models.
    max_len_flag: str
    # Environment variables with these prefixes select the engine's runtime,
    # so the manifest records them next to argv. Kept narrow so that no API
    # key variable (VLLM_API_KEY, SGLANG_API_KEY) can match.
    env_prefixes: tuple[str, ...]


# Keyed by the serve script that launches the engine. The first package is the
# engine itself.
ENGINES = {
    "vllm-metal": EngineSpec(
        engine="vllm",
        backend=MLX,
        packages=("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers"),
        max_len_flag="--max-model-len",
        env_prefixes=("VLLM_METAL_", "MLX_CACHE_LIMIT_MB"),
    ),
    "sglang": EngineSpec(
        engine="sglang",
        backend=MLX,
        packages=("sglang", "mlx", "mlx-lm", "torch", "transformers"),
        max_len_flag="--context-length",
        env_prefixes=("SGLANG_USE_MLX", "SGLANG_MLX_"),
    ),
    "vllm-cuda": EngineSpec(
        engine="vllm",
        backend=CUDA,
        packages=(
            "vllm", "torch", "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache",
            "transformers",
        ),
        max_len_flag="--max-model-len",
        env_prefixes=("CUDA_VISIBLE_DEVICES", "VLLM_ATTENTION_BACKEND"),
    ),
    # The reranker server (scripts/serve-reranker.sh). Infinity has no
    # max-length flag and its model list reports none, so there is nothing to
    # cross-check; the flag below never appears in its argv.
    "infinity": EngineSpec(
        engine="infinity-emb",
        backend=MPS,
        packages=("infinity-emb", "torch", "transformers", "sentence-transformers"),
        max_len_flag="--max-model-len",
        env_prefixes=("INFINITY_ANONYMOUS_USAGE_STATS", "DO_NOT_TRACK"),
    ),
    # The same server on an NVIDIA GPU (scripts/serve-reranker-cuda.sh).
    # TORCH_CUDA_MEMORY_FRACTION is its share of the GPU's memory.
    "infinity-cuda": EngineSpec(
        engine="infinity-emb",
        backend=CUDA,
        packages=("infinity-emb", "torch", "transformers", "sentence-transformers"),
        max_len_flag="--max-model-len",
        env_prefixes=(
            "INFINITY_ANONYMOUS_USAGE_STATS", "DO_NOT_TRACK", "CUDA_VISIBLE_DEVICES",
            "TORCH_CUDA_MEMORY_FRACTION",
        ),
    ),
    "sglang-cuda": EngineSpec(
        engine="sglang",
        backend=CUDA,
        packages=(
            "sglang", "sglang-kernel", "torch", "flashinfer-python", "flashinfer-cubin",
            "flashinfer-jit-cache", "transformers",
        ),
        max_len_flag="--context-length",
        env_prefixes=("CUDA_VISIBLE_DEVICES", "SGLANG_ATTENTION_BACKEND"),
    ),
}


def build(engine_key: str, model: str, argv: list[str]) -> dict[str, Any]:
    spec = ENGINES[engine_key]
    packages = {name: _package_version(name) for name in spec.packages}
    return {
        "schema_version": SCHEMA_VERSION,
        "started_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "engine": {"name": spec.engine, "version": packages[spec.engine]},
        "backend": {"name": spec.backend.name, "version": spec.backend.version()},
        "packages": packages,
        "model": {
            "id": model,
            "snapshot": _model_snapshot(model, argv),
            "generation_config": describe_generation_config(spec.engine, model, argv),
        },
        "launch": {"argv": argv, "env": _runtime_env(spec.env_prefixes)},
        "hardware": describe_hardware(),
        "os": describe_os(),
    }


def _runtime_env(prefixes: tuple[str, ...]) -> dict[str, str]:
    return {
        name: value
        for name, value in sorted(os.environ.items())
        if name.startswith(prefixes)
    }


def write(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)


class ManifestRejected(Exception):
    pass


def load(
    path: Path, *, port: int, served_models: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Return the manifest if it describes the server at `port`.

    Raises ManifestRejected when the file is missing, unreadable, or describes
    a different server than the one the endpoint reports.
    """
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError:
        raise ManifestRejected("manifest file not found") from None
    except (OSError, ValueError) as error:
        raise ManifestRejected(f"manifest unreadable: {error}") from None

    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestRejected(
            f"manifest schema_version is not {SCHEMA_VERSION}"
        )
    argv = manifest.get("launch", {}).get("argv", [])
    manifest_port = flag_value(argv, "--port")
    if manifest_port != str(port):
        raise ManifestRejected(
            f"manifest port {manifest_port} does not match endpoint port {port}"
        )
    if served_models is None:
        raise ManifestRejected("cannot check manifest: endpoint model list unavailable")
    model_id = manifest.get("model", {}).get("id")
    served = {entry.get("id"): entry for entry in served_models}
    if model_id not in served:
        raise ManifestRejected(
            f"manifest model {model_id!r} is not served; endpoint serves {sorted(served)}"
        )
    engine = manifest.get("engine", {}).get("name")
    spec = engine_spec(engine)
    if spec is None:
        raise ManifestRejected(f"manifest engine {engine!r} is not a known engine")
    manifest_len = flag_value(argv, spec.max_len_flag)
    served_len = served[model_id].get("max_model_len")
    if manifest_len is not None and served_len is not None and int(manifest_len) != served_len:
        raise ManifestRejected(
            f"manifest {spec.max_len_flag} {manifest_len} does not match "
            f"endpoint max_model_len {served_len}"
        )
    return manifest


def engine_spec(engine: str | None) -> EngineSpec | None:
    """The spec whose engine name a manifest records in `engine.name`."""
    return next((spec for spec in ENGINES.values() if spec.engine == engine), None)


def flag_value(argv: list[str], flag: str) -> str | None:
    """Value of the last `flag` in argv, matching how argparse resolves repeats."""
    value = None
    for index, arg in enumerate(argv):
        if arg == flag and index + 1 < len(argv):
            value = argv[index + 1]
        elif arg.startswith(flag + "="):
            value = arg.removeprefix(flag + "=")
    return value


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _snapshot_dir(model: str, argv: list[str]) -> tuple[Path, str | None] | str:
    """The directory of the weights the engine will load and its revision, or why it is not found.

    Read from the local Hugging Face cache layout, which is what the engine
    resolves the model id against when it starts.
    """
    local = Path(model)
    if local.is_dir():
        return local, None
    repo_dir = _hf_hub_cache() / ("models--" + model.replace("/", "--"))
    requested = flag_value(argv, "--revision") or "main"
    ref = repo_dir / "refs" / requested
    if ref.is_file():
        revision = ref.read_text().strip()
    elif (repo_dir / "snapshots" / requested).is_dir():
        revision = requested
    else:
        return f"revision {requested!r} of {model} not in local Hugging Face cache"
    return repo_dir / "snapshots" / revision, revision


def _model_snapshot(model: str, argv: list[str]) -> dict[str, Any]:
    """Revision and quantization of the weights the engine will load."""
    found = _snapshot_dir(model, argv)
    if isinstance(found, str):
        return unknown(found)
    directory, revision = found
    return _read_config(directory / "config.json", revision=revision)


# The request fields vLLM 0.33.0 fills from the generation config when a request leaves them
# out (`ModelConfig.get_diff_sampling_param`, vllm/config/model.py); `max_new_tokens` becomes `max_tokens`.
VLLM_SAMPLING_FIELDS = (
    "repetition_penalty", "presence_penalty", "frequency_penalty", "temperature",
    "top_k", "top_p", "min_p", "max_new_tokens", "skip_special_tokens",
)


def describe_generation_config(engine: str, model: str, argv: list[str]) -> dict[str, Any]:
    """The generation config the engine reads at start and, for vLLM, the defaults it applies to a request.

    `launch` holds the two vLLM flags that decide it (`--generation-config`, default `auto`: the model's
    own file; `vllm`: none; else a folder) and `--override-generation-config`. `file` is the
    `generation_config.json` the engine reads, as it is on disk. `server_defaults` is what vLLM 0.33.0
    fills into a request that leaves a field out, worked out as `get_diff_sampling_param` does it, with
    the engine's own transformers; no vLLM API reports it.
    """
    source = flag_value(argv, "--generation-config") or "auto"
    override_text = flag_value(argv, "--override-generation-config")
    described: dict[str, Any] = {
        "launch": {"generation_config": source, "override_generation_config": override_text},
    }
    if source == "vllm":
        directory: Path | None = None
        described["file"] = None
    else:
        found = (Path(source), None) if source != "auto" else _snapshot_dir(model, argv)
        if isinstance(found, str):
            directory = None
            described["file"] = unknown(found)
        else:
            directory = found[0]
            described["file"] = _read_json(directory / "generation_config.json")
    if engine != "vllm":
        described["server_defaults"] = unknown(f"not worked out for {engine}")
        return described
    try:
        override = json.loads(override_text) if override_text else {}
    except ValueError as error:
        described["server_defaults"] = unknown(f"--override-generation-config is not JSON: {error}")
        return described
    described["server_defaults"] = vllm_server_defaults(directory, override)
    return described


def _read_json(path: Path) -> dict[str, Any] | None:
    """A JSON file as it is, None when it does not exist (vLLM then uses its own defaults)."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        return unknown(f"{path.name} unreadable: {type(error).__name__}")


def vllm_server_defaults(directory: Path | None, override: dict[str, Any],
                         diff: Callable[[Path], dict[str, Any]] | None = None) -> dict[str, Any]:
    """vLLM's `get_diff_sampling_param`: the generation config's fields that differ from transformers'
    `GenerationConfig` defaults (`to_diff_dict`), updated by the override, kept to the sampling fields.
    `directory` None is `--generation-config vllm`."""
    if directory is None:
        config: dict[str, Any] = {}
    else:
        try:
            config = dict((diff or _transformers_diff)(directory))
        except ImportError:
            return unknown("transformers is not importable in the engine's environment")
    config.update(override)
    defaults = {name: config[name] for name in VLLM_SAMPLING_FIELDS if config.get(name) is not None}
    if "max_new_tokens" in defaults:
        defaults["max_tokens"] = defaults.pop("max_new_tokens")
    return defaults


def _transformers_diff(directory: Path) -> dict[str, Any]:
    """The generation config as vLLM's `try_get_generation_config` loads it, `to_diff_dict()`: the file,
    or without one a config built from config.json (`GenerationConfig.from_model_config`)."""
    # The engine's environment has transformers; the client never calls this.
    from transformers import GenerationConfig, PretrainedConfig

    if (directory / "generation_config.json").is_file():
        return GenerationConfig.from_pretrained(str(directory)).to_diff_dict()
    return GenerationConfig.from_model_config(PretrainedConfig.from_pretrained(str(directory))).to_diff_dict()


def _read_config(path: Path, *, revision: str | None) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return unknown(f"model config.json unreadable: {type(error).__name__}")
    return {
        "revision": revision,
        "quantization": config.get("quantization") or config.get("quantization_config"),
        "torch_dtype": config.get("torch_dtype") or config.get("dtype"),
    }


def describe_weights(snapshot: dict[str, Any]) -> str:
    """One line naming the weights' quantization and stored dtype, for report headers.

    MLX checkpoints record `quantization` without a method; Hugging Face
    quantized checkpoints record `quantization_config.quant_method`.
    """
    if "unknown" in snapshot:
        return f"unknown ({snapshot['unknown']})"
    quantization = snapshot.get("quantization")
    dtype = snapshot.get("torch_dtype")
    if not quantization:
        return f"unquantized, config dtype {dtype}"
    method = quantization.get("quant_method", "mlx")
    bits = quantization.get("bits")
    group = quantization.get("group_size")
    return f"{method} {bits}-bit (group size {group}), config dtype {dtype}"


def _hf_hub_cache() -> Path:
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"])
    if "HF_HOME" in os.environ:
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write the server manifest for an engine launch."
    )
    parser.add_argument("--engine", required=True, choices=sorted(ENGINES))
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("launch_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    launch_argv = args.launch_argv
    if launch_argv[:1] == ["--"]:
        launch_argv = launch_argv[1:]
    if not launch_argv:
        parser.error("launch argv is required after --")

    write(build(args.engine, args.model, launch_argv), args.out)
    print(f"server manifest: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
