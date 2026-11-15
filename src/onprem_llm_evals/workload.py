"""Workload files: fixed prompts, output length, and sampling for load runs.

A workload is a TOML file under version control. A run record names it by
path and SHA-256 of its bytes and embeds its parsed content, so two runs that
used different contents differ in `runs diff` even if the path is the same.
"""

import hashlib
import os
import secrets
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onprem_llm_evals.chat import ChatRequest

DEFAULT_PATH = Path("workloads/explain-128.toml")


class WorkloadError(Exception):
    pass


@dataclass(frozen=True)
class Workload:
    path: str
    sha256: str
    content: dict[str, Any]
    prompts: tuple[str, ...]
    max_tokens: int
    temperature: float
    options: dict[str, Any]
    unique_prefix: bool

    def request(self, model: str, prompt_index: int) -> tuple[ChatRequest, str | None]:
        """The streaming request for a prompt, and the tag prefixed to it if any.

        The tag is random per request, so with `unique_prefix` no two requests
        share a prefix the engine could serve from its prefix cache.
        """
        text = self.prompts[prompt_index % len(self.prompts)]
        tag = secrets.token_hex(6) if self.unique_prefix else None
        if tag:
            text = f"[{tag}] {text}"
        request = ChatRequest(
            model=model,
            messages=[{"role": "user", "content": text}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
            options=self.options,
        )
        return request, tag

    def record(self) -> dict[str, Any]:
        return {"file": {"path": self.path, "sha256": self.sha256}, "content": self.content}


def load(path: Path) -> Workload:
    try:
        raw = path.read_bytes()
        content = tomllib.loads(raw.decode())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise WorkloadError(f"cannot read workload {path}: {error}") from None

    prompts = content.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise WorkloadError(f"{path}: `prompts` must be a non-empty array of tables")
    if not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in prompts):
        raise WorkloadError(f"{path}: every prompt needs a string `text`")
    max_tokens = content.get("max_tokens")
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise WorkloadError(f"{path}: `max_tokens` must be a positive integer")
    sampling = dict(content.get("sampling", {}))
    temperature = sampling.pop("temperature", None)
    if not isinstance(temperature, int | float):
        raise WorkloadError(f"{path}: `sampling.temperature` must be a number")

    return Workload(
        path=_portable_path(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        content=content,
        prompts=tuple(p["text"].strip() for p in prompts),
        max_tokens=max_tokens,
        temperature=float(temperature),
        options=sampling,
        unique_prefix=bool(content.get("unique_prefix", False)),
    )


def _portable_path(path: Path) -> str:
    """The path as the user wrote it, normalized; absolute paths keep only the name.

    An absolute path would put the home directory, and so the user name, into
    the run record.
    """
    if path.is_absolute():
        return path.name
    return Path(os.path.normpath(path)).as_posix()
