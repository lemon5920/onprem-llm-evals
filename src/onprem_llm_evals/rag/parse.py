"""Parse a corpus file into one canonical text with heading metadata.

The canonical text is what every downstream offset refers to: a chunk is
`text[start:end]`, and a question bank marks answers as character ranges in
it. It is cleaned Markdown. Code blocks are kept verbatim with their fences,
headings stay as `#` lines, and markup that does not render as text is
removed. Every removal is counted in `Document.dropped` under a kind such as
`front_matter` or `jsx:Sandpack`, so a corpus report can say what was lost.

Formats:
- `lodash`: the docdown-generated `doc/README.md`. The table of contents,
  the source and npm link icons, and `---` separators are dropped; each
  `<h3><code>_.name(args)</code></h3>` becomes a `###` heading.
- `mdx`: react.dev and react-hook-form. Front matter, `import`/`export`
  lines, `{/* */}` comments, and JSX component tags are dropped; text and
  code blocks inside components are kept. A component's `title` attribute
  is kept as a line of text, and MDX escapes (a backslash before `<` or `{`)
  become the character. A `<CodeArea>` becomes the code in its `rawData`:
  a fenced block when the tag stands on its own lines, inline code inside a
  line (table cells).
- `hugo`: the Kubernetes website. Shortcodes that carry text are replaced by
  it (`glossary_tooltip`, `ref`, `heading`, `feature-state`, `note`, ...);
  `highlight` and `mermaid` become code fences, except an inline highlight
  (`hl_inline=true` or starting mid-line), which becomes inline code;
  shortcodes that pull in
  content from outside the corpus paths (`include`, `code_sample`,
  `glossary_definition`) or render site parameters (`param`, `skew`) are
  dropped.

All formats drop HTML comments, inline HTML tags (keeping their text), and
heading anchors such as `{#title-id}`. Lines inside an HTML `<pre>` block
keep their text but never become headings. They take the document title from
front matter or the first `#` heading and collapse runs of blank lines
outside code blocks.
"""

import html
import re
from collections import Counter
from dataclasses import dataclass

FORMATS = ("lodash", "mdx", "hugo")


@dataclass(frozen=True)
class Heading:
    start: int
    level: int
    title: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    corpus: str
    path: str
    title: str | None
    text: str
    headings: tuple[Heading, ...]
    dropped: dict[str, int]
    source_chars: int


def doc_id(corpus: str, path: str) -> str:
    return f"{corpus}/{path}"


def heading_path(headings: tuple[Heading, ...], offset: int) -> tuple[str, ...]:
    """Titles of the headings in effect at `offset`, outermost first."""
    stack: list[Heading] = []
    for heading in headings:
        if heading.start > offset:
            break
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        stack.append(heading)
    return tuple(heading.title for heading in stack)


FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
FRONT_MATTER = re.compile(r"\A(---|\+\+\+)[ \t]*\n(.*?)\n\1[ \t]*(\n|\Z)", re.S)
TITLE_FIELD = re.compile(r"""^title\s*[:=]\s*(.+?)\s*$""", re.M)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
HTML_TAGS = (
    "a abbr b blockquote br caption center code col colgroup dd del details div dl dt em figcaption figure "
    "font h1 h2 h3 h4 h5 h6 hr i iframe img input ins kbd label li nav ol p picture pre "
    "s section small source span strong sub summary sup table tbody td tfoot th thead "
    "tr tt u ul video"
).split()
HTML_TAG = re.compile(r"</?(" + "|".join(HTML_TAGS) + r")\b(?:\s[^<>]*)?/?>", re.I)
# Tags that separate words when rendered; the rest join their neighbours.
SPACING_TAGS = {"br", "li", "p", "td", "th", "tr", "dd", "dt", "hr", "div"}
JSX_TAG = re.compile(r"</?([A-Z][\w.]*)(?:\s(?:[^<>{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)?/?>")
JSX_OPEN_START = re.compile(r"<[A-Z][\w.]*(\s|$)")
JSX_TITLE = re.compile(r"""\btitle=(?:"([^"]*)"|'([^']*)')""")
MDX_COMMENT = re.compile(r"\{/\*.*?\*/\}")
MDX_ESM = re.compile(r"^(import|export)\s")
# `\<` and `\{` are how MDX writes a literal `<` or `{`.
MDX_ESCAPE = re.compile(r"\\([<>{}])")
# react-hook-form's `<CodeArea rawData=... />` holds example code in a prop: a
# template literal, a string, or a variable defined in another file.
CODE_AREA = re.compile(
    r"<CodeArea\b((?:[^<>{}\"]|\"[^\"]*\"|\{`(?:[^`\\]|\\.)*`\}|\{[^{}]*\})*?)/>", re.S
)
RAW_DATA = re.compile(r"\brawData=(?:\{`((?:[^`\\]|\\.)*)`\}|\"([^\"]*)\")", re.S)
JS_ESCAPE = re.compile(r"\\(.)")
JS_ESCAPES = {"n": "\n", "t": "\t"}
# A line inside an HTML `<pre>` block keeps its text but is never a heading.
PRE_TAG = re.compile(r"<(/?)pre\b[^>]*>", re.I)
# `## Title {#title-id}` sets a heading's anchor in Hugo and in MDX.
HEADING_ID = re.compile(r"[ \t]*\{#[\w.:-]+\}[ \t]*$")


class _Builder:
    """Accumulates canonical text line by line, tracking offsets."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.pos = 0
        self.headings: list[Heading] = []
        self.last_blank = True

    def prose(self, line: str, heading: bool = True) -> None:
        line = line.rstrip()
        if not line.strip():
            if not self.last_blank:
                self._append("")
                self.last_blank = True
            return
        match = HEADING.match(line) if heading else None
        if match and match.group(2):
            self.headings.append(Heading(self.pos, len(match.group(1)), match.group(2)))
        self._append(line)
        self.last_blank = False

    def code(self, line: str) -> None:
        self._append(line.rstrip("\n"))
        self.last_blank = False

    def _append(self, line: str) -> None:
        self.parts.append(line + "\n")
        self.pos += len(line) + 1

    def text(self) -> str:
        return "".join(self.parts).rstrip("\n") + "\n" if self.parts else ""


def parse(corpus: str, path: str, source: str, fmt: str) -> Document:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; known: {FORMATS}")
    dropped: Counter[str] = Counter()
    source = source.replace("\r\n", "\n")
    body, title = _split_front_matter(source, dropped)
    if fmt == "lodash":
        body = _lodash_prepass(body, dropped)
    elif fmt == "hugo":
        body = _hugo_shortcodes(body, dropped)
    elif fmt == "mdx":
        body = _mdx_code_areas(body, dropped)

    builder = _Builder()
    if title:
        builder.prose(f"# {title}")
    _line_pass(body, fmt, builder, dropped)
    text = builder.text()
    headings = tuple(builder.headings)
    if title is None:
        title = next((h.title for h in headings if h.level == 1), None)
    return Document(
        doc_id=doc_id(corpus, path),
        corpus=corpus,
        path=path,
        title=title,
        text=text,
        headings=headings,
        dropped={kind: count for kind, count in sorted(dropped.items()) if count},
        source_chars=len(source),
    )


def _split_front_matter(source: str, dropped: Counter[str]) -> tuple[str, str | None]:
    match = FRONT_MATTER.match(source)
    if not match:
        return source, None
    dropped["front_matter"] += 1
    title_match = TITLE_FIELD.search(match.group(2))
    title = None
    if title_match:
        title = title_match.group(1).strip().strip("'\"").strip() or None
    return source[match.end():], title


def _line_pass(body: str, fmt: str, builder: _Builder, dropped: Counter[str]) -> None:
    lines = body.split("\n")
    fence: str | None = None
    in_comment = False
    in_pre = False
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if fence is not None:
            builder.code(line)
            stripped = line.strip()
            if stripped.startswith(fence) and stripped.strip(fence[0]) == "":
                fence = None
            continue
        if in_comment:
            end = line.find("-->")
            if end < 0:
                continue
            in_comment = False
            line = line[end + 3:]
        fence_match = FENCE.match(line)
        if fence_match:
            fence = fence_match.group(1)
            builder.code(line)
            continue
        if "<!--" in line:
            line = HTML_COMMENT.sub(lambda _: _count(dropped, "html_comment"), line)
            start = line.find("<!--")
            if start >= 0:
                dropped["html_comment"] += 1
                in_comment = True
                line = line[:start]
        if fmt == "mdx":
            if MDX_ESM.match(line):
                dropped["mdx_import_export"] += 1
                continue
            # A JSX opening tag may spread its attributes over several lines.
            while _unclosed_jsx_tag(line) and index < len(lines):
                line = line + " " + lines[index].strip()
                index += 1
        if fmt == "lodash" and _lodash_drop_line(line, dropped):
            continue
        pre_tags = PRE_TAG.findall(INLINE_CODE.sub("", line))
        preformatted = in_pre or bool(pre_tags)
        if pre_tags:
            in_pre = pre_tags[-1] == ""
        line = _transform_prose(line, fmt, dropped)
        if not preformatted and HEADING.match(line) and HEADING_ID.search(line):
            dropped["heading_id"] += 1
            line = HEADING_ID.sub("", line)
        builder.prose(line, heading=not preformatted)


def _unclosed_jsx_tag(line: str) -> bool:
    for match in JSX_OPEN_START.finditer(line):
        rest = line[match.start():]
        if JSX_TAG.match(rest) is None and ">" not in _outside_braces(rest):
            return True
    return False


def _outside_braces(text: str) -> str:
    depth = 0
    out = []
    for char in text:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(char)
    return "".join(out)


def _transform_prose(line: str, fmt: str, dropped: Counter[str]) -> str:
    """Apply markup removal to the parts of a line outside inline code spans."""
    pieces: list[str] = []
    last = 0
    for match in INLINE_CODE.finditer(line):
        pieces.append(_clean_markup(line[last:match.start()], fmt, dropped))
        pieces.append(match.group(0))
        last = match.end()
    pieces.append(_clean_markup(line[last:], fmt, dropped))
    return "".join(pieces)


def _clean_markup(text: str, fmt: str, dropped: Counter[str]) -> str:
    if fmt == "mdx":
        text = MDX_COMMENT.sub(lambda _: _count(dropped, "mdx_comment"), text)
        text = JSX_TAG.sub(lambda match: _jsx_replacement(match, dropped), text)
        text = MDX_ESCAPE.sub(r"\1", text)
    text = HTML_TAG.sub(lambda match: _html_replacement(match, dropped), text)
    return html.unescape(text) if "&" in text else text


def _jsx_replacement(match: re.Match[str], dropped: Counter[str]) -> str:
    dropped[f"jsx:{match.group(1)}"] += 1
    title = JSX_TITLE.search(match.group(0))
    if title and not match.group(0).startswith("</"):
        return (title.group(1) or title.group(2) or "") + " "
    return ""


def _html_replacement(match: re.Match[str], dropped: Counter[str]) -> str:
    name = match.group(1).lower()
    dropped[f"html_tag:{name}"] += 1
    return " " if name in SPACING_TAGS else ""


def _inline_code(code: str) -> str:
    """`code` as one inline code span, its whitespace runs collapsed to one space."""
    code = " ".join(code.split())
    ticks = "`" * (max((len(run) for run in re.findall(r"`+", code)), default=0) + 1)
    pad = " " if code.startswith("`") or code.endswith("`") else ""
    return f"{ticks}{pad}{code}{pad}{ticks}"


def _mdx_code_areas(body: str, dropped: Counter[str]) -> str:
    """Replace each `<CodeArea>` with its `rawData` code.

    A tag alone on its lines becomes a fenced code block at the tag's
    indentation; a tag inside a line (a table cell) becomes inline code.
    Code held in a variable defined elsewhere is dropped.
    """

    def replace(match: re.Match[str]) -> str:
        dropped["jsx:CodeArea"] += 1
        raw = RAW_DATA.search(match.group(1))
        if raw is None:
            dropped["mdx_code_reference"] += 1
            return ""
        if raw.group(1) is not None:
            code = JS_ESCAPE.sub(lambda m: JS_ESCAPES.get(m.group(1), m.group(1)), raw.group(1))
        else:
            code = raw.group(2)
        line_start = body.rfind("\n", 0, match.start()) + 1
        line_end = body.find("\n", match.end())
        before = body[line_start:match.start()]
        after = body[match.end():] if line_end < 0 else body[match.end():line_end]
        if before.strip() or after.strip():
            # The component renders as a block, so it separates the words around it.
            return f" {_inline_code(code)} "
        lines = code.strip("\n").split("\n")
        block = "\n".join(before + line if line else "" for line in lines)
        return f"```\n{block}\n{before}```"

    return CODE_AREA.sub(replace, body)


def _count(dropped: Counter[str], kind: str) -> str:
    dropped[kind] += 1
    return ""


# Lodash ---------------------------------------------------------------------

LODASH_TOC = re.compile(
    r'<!-- div class="toc-container" -->.*?(?=<!-- div class="doc-container" -->)', re.S
)
LODASH_H3 = re.compile(r'^<h3 id="[^"]*"><code>(.*?)</code></h3>\s*$', re.M)
LODASH_ICON_LINE = re.compile(r"^\[&#x24C[0-9A-F];\]")
LODASH_LINK_DEF = re.compile(r"^\s*\[\d+\]:\s*#")


def _lodash_prepass(body: str, dropped: Counter[str]) -> str:
    body, count = LODASH_TOC.subn("", body)
    dropped["lodash_toc"] += count
    return LODASH_H3.sub(lambda match: "### " + html.unescape(match.group(1)), body)


def _lodash_drop_line(line: str, dropped: Counter[str]) -> bool:
    if LODASH_ICON_LINE.match(line):
        dropped["lodash_source_links"] += 1
        return True
    if line.strip() == "---":
        dropped["lodash_separator"] += 1
        return True
    if LODASH_LINK_DEF.match(line):
        dropped["lodash_link_definition"] += 1
        return True
    return False


# Hugo -----------------------------------------------------------------------

SHORTCODE = re.compile(
    r"\{\{([<%])\s*(/?)\s*([\w/.-]+)((?:[^{}]|\{[^{}]*\})*?)\s*/?\s*[%>]\}\}", re.S
)
SHORTCODE_ARG = re.compile(r"""(?:([\w-]+)\s*=\s*)?(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|([^\s"']+))""")
# `{{</* note */>}}` is how the docs show shortcode syntax; Hugo prints it as `{{< note >}}`.
HUGO_ESCAPED = re.compile(r"\{\{([<%])/\*\s*(.*?)\s*\*/([%>])\}\}", re.S)
# A highlight shortcode with `hl_inline=true`, or one that starts mid-line,
# renders inline; only a highlight on its own line is a code block.
HUGO_HIGHLIGHT = re.compile(
    r"\{\{<\s*highlight\b((?:[^{}]|\{[^{}]*\})*?)>\}\}(.*?)\{\{<\s*/\s*highlight\s*>\}\}", re.S
)
HUGO_COMMENT = re.compile(
    r"\{\{[<%]\s*comment\s*[%>]\}\}.*?\{\{[<%]\s*/comment\s*[%>]\}\}", re.S
)
# What `{{% heading "x" %}}` renders, from the website's i18n/en strings.
HUGO_HEADINGS = {
    "prerequisites": "Before you begin",
    "objectives": "Objectives",
    "lessoncontent": "Lesson content",
    "cleanup": "Cleaning up",
    "whatsnext": "What's next",
    "synopsis": "Synopsis",
    "options": "Options",
    "seealso": "See Also",
    "inheritedoptions": "Options inherited from parent commands",
}
# Callout shortcodes render a bold label before their content.
HUGO_LABELS = {"note": "Note:", "caution": "Caution:", "warning": "Warning:"}
# Paired shortcodes whose tags are dropped and whose content is kept.
HUGO_CONTAINERS = {"tabs", "table", "example", "pageinfo", "tutorials/modules", "tutorials/carousel"}
# Shortcodes that render content from files outside the corpus paths.
HUGO_EXTERNAL = {"include", "code_sample", "glossary_definition"}
# Attributes that carry the text a shortcode renders, in order of preference.
# A glossary tooltip without `text` shows its term, and an API reference
# without `text` links its page.
HUGO_TEXT_ATTRS = ("text", "title", "summary", "name", "caption", "term_id", "page")


def _hugo_args(raw: str) -> tuple[list[str], dict[str, str]]:
    positional: list[str] = []
    named: dict[str, str] = {}
    for match in SHORTCODE_ARG.finditer(raw):
        value = next((g for g in match.group(2, 3, 4) if g is not None), "")
        if match.group(1):
            named[match.group(1)] = value
        else:
            positional.append(value)
    return positional, named


def _hugo_shortcodes(body: str, dropped: Counter[str]) -> str:
    body, comments = HUGO_COMMENT.subn("", body)
    dropped["shortcode:comment"] += comments
    literals: list[str] = []

    def hold(match: re.Match[str]) -> str:
        literals.append(f"{{{{{match.group(1)} {match.group(2)} {match.group(3)}}}}}")
        return f"\x00{len(literals) - 1}\x00"

    body = HUGO_ESCAPED.sub(hold, body)
    source = body

    def inline_highlight(match: re.Match[str]) -> str:
        before = source[source.rfind("\n", 0, match.start()) + 1:match.start()]
        if "hl_inline=true" not in match.group(1) and not before.strip():
            return match.group(0)
        return _inline_code(match.group(2))

    body = HUGO_HIGHLIGHT.sub(inline_highlight, body)

    def replace(match: re.Match[str]) -> str:
        closing, name = match.group(2) == "/", match.group(3)
        positional, named = _hugo_args(match.group(4))
        if name in ("highlight", "mermaid"):
            if closing:
                return "```"
            return "```" + (positional[0] if name == "highlight" and positional else name)
        if closing or name in HUGO_CONTAINERS:
            return ""
        if name in HUGO_LABELS:
            return HUGO_LABELS[name]
        if name == "heading":
            key = positional[0] if positional else ""
            return HUGO_HEADINGS.get(key, key)
        if name in ("ref", "relref"):
            return positional[0] if positional else ""
        if name == "feature-state":
            return (
                f"FEATURE STATE: Kubernetes {named.get('for_k8s_version', '')} "
                f"[{named.get('state', '')}]"
            )
        if name in HUGO_EXTERNAL:
            dropped[f"shortcode:{name}"] += 1
            return ""
        for attr in HUGO_TEXT_ATTRS:
            if attr in named:
                return named[attr]
        if name in ("alert", "details", "tab", "figure"):
            return ""
        dropped[f"shortcode:{name}"] += 1
        return ""

    body = SHORTCODE.sub(replace, body)
    return re.sub("\x00(\\d+)\x00", lambda match: literals[int(match.group(1))], body)
