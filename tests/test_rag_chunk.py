import pytest

from onprem_llm_evals.rag.chunk import FixedLengthChunker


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
