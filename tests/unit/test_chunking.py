from app.ingestion.chunking import CHUNK_SIZE, make_chunks, split_oversized


def test_make_chunks_preserves_paragraphs_and_limit():
    text = "First paragraph.\\n\\nSecond paragraph."
    assert make_chunks(text) == ["First paragraph.\\n\\nSecond paragraph."]


def test_make_chunks_splits_at_configured_limit():
    chunks = make_chunks("a" * 25 + "\\n\\n" + "b" * 25, chunk_size=30)
    assert chunks == ["a" * 25, "b" * 25]
    assert all(len(chunk) <= 30 for chunk in chunks)


def test_oversized_sentence_is_hard_split():
    assert split_oversized("x" * 21, chunk_size=10) == ["x" * 10, "x" * 10, "x"]


def test_sentence_boundary_is_preferred():
    chunks = split_oversized("First sentence. Second sentence.", chunk_size=20)
    assert chunks == ["First sentence.", "Second sentence."]


def test_default_chunk_size_remains_900():
    assert CHUNK_SIZE == 900


def test_empty_text_returns_no_chunks():
    assert make_chunks("  \\n\\n ") == []
