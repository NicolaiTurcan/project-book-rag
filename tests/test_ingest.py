from book_rag.catalog import BOOKS, get_book
from book_rag.ingest import CHUNK_SIZE, chunk_ids, clean_gutenberg_text, split_book

RAW = """The Project Gutenberg eBook of Test Book
Licence header that must disappear.

*** START OF THE PROJECT GUTENBERG EBOOK TEST BOOK ***

Chapter I

It was a dark
and stormy night.

  The wind   howled
  over the hills.

*** END OF THE PROJECT GUTENBERG EBOOK TEST BOOK ***
Licence footer that must disappear.
"""


def test_clean_strips_gutenberg_boilerplate():
    text = clean_gutenberg_text(RAW)
    assert "Licence" not in text
    assert "START OF" not in text and "END OF" not in text


def test_clean_joins_wrapped_lines_and_keeps_paragraphs():
    text = clean_gutenberg_text(RAW)
    assert text.split("\n\n") == [
        "Chapter I",
        "It was a dark and stormy night.",
        "The wind howled over the hills.",
    ]


def test_clean_handles_windows_line_endings():
    assert clean_gutenberg_text(RAW.replace("\n", "\r\n")) == clean_gutenberg_text(RAW)


def test_clean_without_markers_keeps_whole_text():
    assert clean_gutenberg_text("one\ntwo\n\nthree") == "one two\n\nthree"


def test_every_catalog_book_has_a_text_file():
    for book in BOOKS:
        assert book.path.is_file(), book.file


def test_split_book_chunks_carry_position_metadata():
    book = get_book("time-machine")
    chunks = split_book(book)
    assert len(chunks) > 100
    assert all(len(c.page_content) <= CHUNK_SIZE for c in chunks)
    positions = [c.metadata["position"] for c in chunks]
    assert positions == sorted(positions)
    assert 0 <= positions[0] < 0.01 and 0.9 < positions[-1] <= 1
    assert chunks[0].metadata["source"] == book.file


def test_chunk_ids_are_deterministic():
    book = get_book("oz")
    assert chunk_ids(book, 3) == [f"{book.file}-0", f"{book.file}-1", f"{book.file}-2"]
