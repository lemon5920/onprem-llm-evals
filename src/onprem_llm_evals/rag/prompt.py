"""The hand-written prompt: numbered sources, then the question.

The answer cites sources by their number. The template text and its SHA-256
go into every ask's and generation eval's run record, so two answers are
comparable only when the hashes match.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from onprem_llm_evals.chat import Message
from onprem_llm_evals.rag.parse import Heading

# The reply when the sources lack the answer, one fixed sentence per language
# of the question, so code can tell an abstention from an answer exactly.
ABSTENTION = {
    "en": "The sources do not contain the answer.",
    "zh-TW": "資料來源中沒有答案。",
}

# One system message per question language. A single English message that
# also spelled out the Chinese rules made Qwen2.5-7B answer English questions
# in Chinese, so each message names only its own language; the Chinese one
# is written in Traditional Chinese as used in Taiwan.
SYSTEM = {
    "en": f"""\
You answer questions about software documentation. Use only the numbered \
sources in the user message. After each claim, cite the sources that support \
it by number in square brackets, such as [1] or [2][3]. Answer in English. If \
the sources do not contain the answer, reply with only this sentence: \
{ABSTENTION['en']}""",
    "zh-TW": f"""\
你負責回答關於軟體文件的問題。只能使用使用者訊息中編號的資料來源。每個論點之後，\
用方括號標出支持它的來源編號，例如 [1] 或 [2][3]。請用台灣使用的繁體中文回答，\
不要使用簡體中文。如果資料來源中沒有答案，只回覆這一句：{ABSTENTION['zh-TW']}""",
}

# Any CJK character makes a question Chinese.
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def question_language(question: str) -> str:
    """The language whose system message answers the question: `zh-TW` when it
    has any CJK character, else `en`."""
    return "zh-TW" if CJK.search(question) else "en"


SOURCE = """\
[{number}] {label}
{text}"""

USER = """\
Sources:

{sources}

Question: {question}"""

TEMPLATE = "\n\n---\n\n".join((SYSTEM["en"], SYSTEM["zh-TW"], SOURCE, USER))
TEMPLATE_SHA256 = hashlib.sha256(TEMPLATE.encode()).hexdigest()

# How a source's label line is made. `start` is the heading path where the
# passage starts. `covered` adds the sections that begin inside the passage, so
# a passage that runs into the next function names it too. Each rule other than
# `start` is part of the template text, so its hash tells the rules apart, and
# `start` keeps the template and hash as they were before there was a choice.
SOURCE_LABELS = {
    "start": "the heading path where the passage starts",
    "covered": "the heading path where the passage starts, then the sections that begin inside the passage and "
               "are not inside another such section, in order; past four, the outermost ones are kept",
}
DEFAULT_SOURCE_LABEL = "start"
# At most this many sections after "then:", then "+N more". When there are more,
# the outermost (lowest heading level) are kept, earlier first among equals, so a
# function's own Since / Arguments / Returns do not crowd out the next function.
COVERED_SHOWN = 4
COVERED_RULE = f"""\
Source label: {{corpus}}: {{path}} > {{heading path at the passage start}} | then: {{section}} | ... \
(at most {COVERED_SHOWN} sections, the outermost kept, then +N more)"""


def template(source_label: str = DEFAULT_SOURCE_LABEL) -> str:
    """The template text; for `start` exactly TEMPLATE."""
    if source_label == "start":
        return TEMPLATE
    if source_label == "covered":
        return "\n\n---\n\n".join((TEMPLATE, COVERED_RULE))
    raise ValueError(f"unknown source label {source_label!r}; known: {list(SOURCE_LABELS)}")

# A run of `[1]`, `[1][2]` or `[1, 2]` not attached to a preceding name or
# bracket, so `items[0]`, `deep[0][1]` and `fn()[0]` in prose are not
# citations. A digit may precede one: `the default is 5[1]` cites [1].
# ASCII only: Chinese answers put citations right after a character, as in `保留[4]`.
CITATIONS = re.compile(r"(?<![A-Za-z_\])])((?:\[\d+(?:\s*[,，]\s*\d+)*\])+)")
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


def opened_sections(headings: Sequence[Heading], start: int, end: int) -> list[Heading]:
    """The headings that begin inside [start, end) after its first character and are not
    inside another heading that does: the sections the passage runs into.

    A heading at `start` itself is already in the start heading path."""
    opened: list[Heading] = []
    stack: list[tuple[Heading, bool]] = []  # each open heading, and whether it began inside
    for heading in headings:
        if heading.start >= end:
            break
        while stack and stack[-1][0].level >= heading.level:
            stack.pop()
        inside = heading.start > start
        if inside and not any(began for _, began in stack):
            opened.append(heading)
        stack.append((heading, inside))
    return opened


def shown_sections(opened: Sequence[Heading]) -> list[Heading]:
    """The opened sections a `covered` label names: all of them up to COVERED_SHOWN, else the
    outermost ones, earlier first among equals, kept in document order."""
    if len(opened) <= COVERED_SHOWN:
        return list(opened)
    kept = sorted(range(len(opened)), key=lambda i: (opened[i].level, i))[:COVERED_SHOWN]
    return [opened[i] for i in sorted(kept)]


def covered_label(corpus: str, path: str, headings: list[str], opened: Sequence[Heading]) -> str:
    """`source_label`, then `| then: A | B`, the sections that begin inside the passage."""
    label = source_label(corpus, path, headings)
    if not opened:
        return label
    shown = shown_sections(opened)
    more = len(opened) - len(shown)
    return f"{label} | then: " + " | ".join(h.title for h in shown) + (f" | +{more} more" if more else "")


def messages(question: str, sources: list[Source]) -> list[Message]:
    blocks = "\n\n".join(
        SOURCE.format(number=s.number, label=s.label, text=s.text.strip()) for s in sources
    )
    return [
        {"role": "system", "content": SYSTEM[question_language(question)]},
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


def describe(source_label: str = DEFAULT_SOURCE_LABEL) -> dict[str, object]:
    """What a run record keeps about the prompt. A record without `source_label` used `start`."""
    text = template(source_label)
    return {
        "template_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "template": text,
        "abstention": ABSTENTION,
        "system_by_language": "zh-TW when the question has any CJK character, else en",
        "source_label": {"name": source_label, "definition": SOURCE_LABELS[source_label]},
    }


def abstention(answer: str) -> str | None:
    """The language whose abstention sentence the answer contains, if any."""
    return next((language for language, sentence in ABSTENTION.items() if sentence in answer), None)
