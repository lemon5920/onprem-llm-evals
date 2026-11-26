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
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from onprem_llm_evals.host import describe_hardware, describe_os, unknown

SCHEMA_VERSION = 1
DEFAULT_PATH = Path(".server/manifest.json")


@dataclass(frozen=True)
class EngineSpec:
    engine: str
    backend: str
    packages: tuple[str, ...]
    # The launch flag whose value the engine reports as `max_model_len` in
    # GET /v1/models.
    max_len_flag: str
    # Environment variables with these prefixes select the engine's runtime,
    # so the manifest records them next to argv.
    env_prefixes: tuple[str, ...]


# Keyed by the serve script that launches the engine. The first package is the
# engine itself; the backend's version is the package of the same name.
ENGINES = {
    "vllm-metal": EngineSpec(
        engine="vllm",
        backend="mlx",
        packages=("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers"),
        max_len_flag="--max-model-len",
        env_prefixes=("VLLM_METAL_",),
    ),
    "sglang": EngineSpec(
        engine="sglang",
        backend="mlx",
        packages=("sglang", "mlx", "mlx-lm", "torch", "transformers"),
        max_len_flag="--context-length",
        env_prefixes=("SGLANG_USE_MLX", "SGLANG_MLX_"),
    ),
}


def build(engine_key: str, model: str, argv: list[str]) -> dict[str, Any]:
    spec = ENGINES[engine_key]
    packages = {name: _package_version(name) for name in spec.packages}
    return {
        "schema_version": SCHEMA_VERSION,
        "started_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "engine": {"name": spec.engine, "version": packages[spec.engine]},
        "backend": {"name": spec.backend, "version": packages.get(spec.backend)},
        "packages": packages,
        "model": {"id": model, "snapshot": _model_snapshot(model, argv)},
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


def _model_snapshot(model: str, argv: list[str]) -> dict[str, Any]:
    """Revision and quantization of the weights the engine will load.

    Read from the local Hugging Face cache layout, which is what the engine
    resolves the model id against when it starts.
    """
    local = Path(model)
    if local.is_dir():
        return _read_config(local / "config.json", revision=None)

    hub = _hf_hub_cache()
    repo_dir = hub / ("models--" + model.replace("/", "--"))
    requested = flag_value(argv, "--revision") or "main"
    ref = repo_dir / "refs" / requested
    if ref.is_file():
        revision = ref.read_text().strip()
    elif (repo_dir / "snapshots" / requested).is_dir():
        revision = requested
    else:
        return unknown(f"revision {requested!r} of {model} not in local Hugging Face cache")
    return _read_config(repo_dir / "snapshots" / revision / "config.json", revision=revision)


def _read_config(path: Path, *, revision: str | None) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return unknown(f"model config.json unreadable: {type(error).__name__}")
    return {
        "revision": revision,
        "quantization": config.get("quantization") or config.get("quantization_config"),
        "torch_dtype": config.get("torch_dtype"),
    }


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
