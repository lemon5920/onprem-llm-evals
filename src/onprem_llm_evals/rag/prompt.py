"""The hand-written prompt: numbered sources, then the question.

The answer cites sources by their number. The template text and its SHA-256
go into every ask's run record, so two answers are comparable only when the
hashes match.
"""

import hashlib
import re
from dataclasses import dataclass

from onprem_llm_evals.chat import Message

SYSTEM = """\
You answer questions about software documentation. Use only the numbered \
sources in the user message. After each claim, cite the sources that support \
it by number in square brackets, such as [1] or [2][3]. If the sources do not \
contain the answer, say that they do not. Answer in the language of the question."""

SOURCE = """\
[{number}] {label}
{text}"""

USER = """\
Sources:

{sources}

Question: {question}"""

TEMPLATE = "\n\n---\n\n".join((SYSTEM, SOURCE, USER))
TEMPLATE_SHA256 = hashlib.sha256(TEMPLATE.encode()).hexdigest()

# A run of `[1]`, `[1][2]` or `[1, 2]` not attached to a preceding identifier,
# so `items[0]` in prose is not a citation. ASCII only: Chinese answers put
# citations right after a character, as in `保留[4]`.
CITATIONS = re.compile(r"(?<![A-Za-z0-9_\])])((?:\[\d+(?:\s*[,，]\s*\d+)*\])+)")
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)


@dataclass(frozen=True)
class Source:
    number: int
    label: str
    text: str


def source_label(corpus: str, path: str, headings: list[str]) -> str:
    """`corpus: path > heading > subheading`, so the model sees where a passage sits."""
    trail = " > ".join(headings)
    return f"{corpus}: {path}" + (f" > {trail}" if trail else "")


def messages(question: str, sources: list[Source]) -> list[Message]:
    blocks = "\n\n".join(
        SOURCE.format(number=s.number, label=s.label, text=s.text.strip()) for s in sources
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(sources=blocks, question=question)},
    ]


def cited_numbers(answer: str) -> list[int]:
    """Source numbers the answer cites, in order of first appearance.

    Code blocks and inline code are skipped: `deep[0]` is an index, not a source.
    """
    seen: list[int] = []
    for match in CITATIONS.finditer(CODE.sub(" ", answer)):
        for number in map(int, re.findall(r"\d+", match.group(1))):
            if number not in seen:
                seen.append(number)
    return seen
