import pytest
from test_rag_parse import HUGO, LODASH, MDX

from onprem_llm_evals.rag.chunk import (
    FixedLengthChunker,
    HeadingChunker,
    ParagraphChunker,
    blocks,
    chunk_document,
    chunker_from_settings,
    make_chunker,
)
from onprem_llm_evals.rag.parse import Heading, heading_path, parse


@pytest.mark.parametrize("length", [0, 1, 999, 1000, 1001, 1800, 1801, 5000, 12345])
def test_windows_cover_the_text_with_fixed_overlap(length):
    chunker = FixedLengthChunker(size=1000, overlap=200)
    spans = chunker.spans(length)

    if length == 0:
        assert spans == []
        return
    assert spans[0][0] == 0
    assert spans[-1][1] == length
    assert all(0 < end - start <= 1000 for start, end in spans)
    assert all(end - start == 1000 for start, end in spans[:-1])
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert start == end - 200


def test_text_no_longer_than_one_window_is_one_chunk():
    assert FixedLengthChunker(size=1000, overlap=200).spans(1000) == [(0, 1000)]


def test_settings_name_the_method_and_unit():
    assert FixedLengthChunker(500, 50).settings() == {
        "method": "fixed_length",
        "unit": "character",
        "size": 500,
        "overlap": 50,
    }


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        FixedLengthChunker(size, overlap)


def test_fixed_with_the_defaults_is_the_baseline():
    chunker = make_chunker("fixed", 1000, None)
    assert chunker == FixedLengthChunker(1000, 200)
    assert chunker.settings() == {"method": "fixed_length", "unit": "character", "size": 1000, "overlap": 200}


@pytest.mark.parametrize("name", ["paragraph", "heading"])
def test_structural_chunkers_take_no_overlap(name):
    assert make_chunker(name, 1000, 0).settings()["overlap"] == 0
    with pytest.raises(ValueError, match="no overlap"):
        make_chunker(name, 1000, 200)


@pytest.mark.parametrize("name", ["fixed", "paragraph", "heading"])
def test_an_index_description_rebuilds_its_chunker(name):
    chunker = make_chunker(name, 700, None)
    assert chunker_from_settings(chunker.settings()) == chunker


def assert_tiles(text, spans, cap):
    position = 0
    for start, end in spans:
        assert start == position, f"gap or overlap at {position}"
        assert 0 < end - start <= cap
        position = end
    assert position == len(text)


def split(chunker, text, headings=()):
    return chunker.split(text, list(headings))


def heading_list(text):
    """Headings at every line that starts with `#`, as the parser records them."""
    found, position = [], 0
    for line in text.splitlines(keepends=True):
        hashes = len(line) - len(line.lstrip("#"))
        if hashes and line[hashes:hashes + 1] == " ":
            found.append(Heading(position, hashes, line[hashes:].strip()))
        position += len(line)
    return found


@pytest.mark.parametrize("fmt, source", [("lodash", LODASH), ("mdx", MDX), ("hugo", HUGO)])
@pytest.mark.parametrize("chunker_class", [ParagraphChunker, HeadingChunker])
@pytest.mark.parametrize("cap", [12, 40, 120, 400, 1000])
def test_structural_chunks_tile_parsed_documents(fmt, source, chunker_class, cap):
    document = parse("c", "p.md", source, fmt)
    chunks = chunk_document(document, chunker_class(cap))

    assert_tiles(document.text, [(c.start, c.end) for c in chunks], cap)
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start:chunk.end]
        assert chunk.headings == heading_path(document.headings, chunk.start)


def test_blocks_split_at_blank_lines_and_keep_the_blank_line():
    text = "# Title\n\nOne line.\nSame paragraph.\n\nNext paragraph.\n"
    found = blocks(text, heading_list(text))

    assert [(text[b.start:b.end], b.kind) for b in found] == [
        ("# Title\n\n", "heading"),
        ("One line.\nSame paragraph.\n\n", "prose"),
        ("Next paragraph.\n", "prose"),
    ]


def test_a_code_block_with_blank_lines_and_a_table_are_one_block_each():
    text = "Intro:\n```js\na();\n\nb();\n```\n| a | b |\n| - | - |\n| 1 | 2 |\nAfter.\n"
    found = blocks(text, [])

    assert [(text[b.start:b.end], b.kind) for b in found] == [
        ("Intro:\n", "prose"),
        ("```js\na();\n\nb();\n```\n", "code"),
        ("| a | b |\n| - | - |\n| 1 | 2 |\n", "table"),
        ("After.\n", "prose"),
    ]


def test_a_hash_line_inside_code_is_not_a_heading_block():
    text = "```sh\n# comment\n```\n"
    assert [b.kind for b in blocks(text, [])] == ["code"]


def test_blocks_are_packed_greedily_up_to_the_cap():
    paragraphs = ["a" * 30 + "\n\n", "b" * 30 + "\n\n", "c" * 30 + "\n\n", "d" * 10 + "\n"]
    text = "".join(paragraphs)

    spans = split(ParagraphChunker(70), text).spans

    assert [text[s:e] for s, e in spans] == [
        paragraphs[0] + paragraphs[1],
        paragraphs[2] + paragraphs[3],
    ]


def test_a_long_table_is_split_at_rows_without_repeating_its_header():
    header = "| name | meaning |\n| --- | --- |\n"
    rows = [f"| row{i} | {'x' * 20} |\n" for i in range(6)]
    text = header + "".join(rows)

    result = split(ParagraphChunker(100), text)

    pieces = [text[s:e] for s, e in result.spans]
    assert "".join(pieces) == text
    assert all(piece.endswith("|\n") for piece in pieces)
    assert sum(piece.count("| name |") for piece in pieces) == 1
    assert result.forced == {"table": 1}


def test_a_long_code_block_is_split_at_lines():
    lines = [f"line_{i} = {i}\n" for i in range(20)]
    text = "```py\n" + "".join(lines) + "```\n"

    result = split(ParagraphChunker(60), text)

    assert all(text[s:e].endswith("\n") for s, e in result.spans)
    assert result.forced == {"code": 1}


def test_long_prose_is_split_at_sentences():
    sentences = [f"Sentence number {i} ends here. " for i in range(10)]
    text = "".join(sentences).rstrip() + "\n"

    result = split(ParagraphChunker(100), text)

    for start, end in result.spans[:-1]:
        assert text[start:end].endswith(". ")
    assert result.forced == {"prose": 1}


def test_only_an_unbreakable_line_is_cut_at_a_character():
    text = "x" * 250 + "\n"

    result = split(ParagraphChunker(100), text)

    assert result.spans == [(0, 100), (100, 200), (200, 251)]
    assert result.forced == {"prose": 1, "character": 1}


def test_a_section_that_fits_is_one_chunk_with_its_subsections():
    text = "# T\n\nIntro.\n\n## A\n\nAlpha.\n\n### A1\n\nDeep.\n\n## B\n\nBeta.\n"
    spans = split(HeadingChunker(1000), text, heading_list(text)).spans
    assert spans == [(0, len(text))]


def test_a_section_too_long_emits_its_own_text_then_each_subsection():
    text = "# T\n\nIntro.\n\n## A\n\nAlpha.\n\n## B\n\n" + "Beta. " * 10 + "\n"
    headings = heading_list(text)
    a, b = headings[1].start, headings[2].start

    spans = split(HeadingChunker(40), text, headings).spans

    assert spans[0] == (0, a)
    assert (a, b) in spans
    assert_tiles(text, spans, 40)
    assert all(not (s < b < e) for s, e in spans), "a chunk crosses into section B"


def test_small_sibling_sections_are_not_merged():
    text = "# T\n\n" + "x" * 50 + "\n\n## A\n\nA.\n\n## B\n\nB.\n"
    headings = heading_list(text)

    spans = split(HeadingChunker(60), text, headings).spans

    assert [text[s:e] for s, e in spans][1:] == ["## A\n\nA.\n\n", "## B\n\nB.\n"]


def test_text_before_the_first_heading_is_a_section_of_its_own():
    text = "Preamble text.\n\n# T\n\nBody.\n"
    headings = heading_list(text)

    spans = split(HeadingChunker(1000), text, headings).spans

    assert spans == [(0, headings[0].start), (headings[0].start, len(text))]


def test_a_skipped_level_is_a_child_of_the_nearest_heading_above():
    text = "## A\n\n" + "a" * 30 + "\n\n#### A1\n\nx\n\n### A2\n\ny\n\n## B\n\nz\n"
    headings = heading_list(text)

    spans = split(HeadingChunker(40), text, headings).spans

    starts = [s for s, _ in spans]
    assert [h.start for h in headings] == [h.start for h in headings if h.start in starts]
    assert_tiles(text, spans, 40)
