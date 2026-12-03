"""Read JSONL: one JSON value per line, where a line ends at "\\n" and nowhere else.

The writers use `json.dumps(..., ensure_ascii=False)`, which escapes
U+0000-U+001F inside strings but writes U+0085, U+2028, and U+2029 as they
are. `str.splitlines` ends a line at each of those, so it would cut a record
whose text holds one (a ticket, a model's answer, a span's arguments) in two.
A "\\r" before the "\\n" is JSON whitespace, which `json.loads` ignores.
"""

import json
from pathlib import Path
from typing import Any


def lines(text: str) -> list[str]:
    return text.split("\n")


def records(text: str) -> list[Any]:
    """Every value in `text`, skipping blank lines."""
    return [json.loads(line) for line in lines(text) if line.strip()]


def read(path: Path) -> list[Any]:
    return records(path.read_text())
