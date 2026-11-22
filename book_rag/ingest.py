"""Load a Gutenberg book, strip the licence boilerplate and split it into chunks."""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from book_rag.catalog import Book

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

_GUTENBERG_BODY = re.compile(
    r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK .*?\*\*\*(.*?)\*\*\* END OF THE PROJECT GUTENBERG EBOOK",
    re.DOTALL,
)


def clean_gutenberg_text(raw_text: str) -> str:
    """Keep only the book body; join wrapped lines and collapse spaces in each paragraph."""
    match = _GUTENBERG_BODY.search(raw_text)
    body = match.group(1).strip() if match else raw_text.strip()

    # Normalise Windows line endings so paragraph breaks are always "\n\n"
    body = body.replace("\r\n", "\n")
    paragraphs = (re.sub(r"\s+", " ", p).strip() for p in body.split("\n\n"))
    return "\n\n".join(p for p in paragraphs if p)


def load_book(book: Book) -> Document:
    """Read a book from disk and return it as a single cleaned Document."""
    raw_text = book.path.read_text(encoding="utf-8")
    return Document(
        page_content=clean_gutenberg_text(raw_text),
        metadata={"source": book.file, "title": book.title, "author": book.author},
    )


def split_book(book: Book) -> list[Document]:
    """Split a book into overlapping chunks that remember their position in the text."""
    document = load_book(book)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents([document])

    # Relative position lets the UI show "found at 42% of the book"
    book_length = len(document.page_content)
    for chunk in chunks:
        chunk.metadata["position"] = round(chunk.metadata["start_index"] / book_length, 4)
    return chunks


def chunk_ids(book: Book, count: int) -> list[str]:
    """Deterministic ids, so re-indexing a book overwrites instead of duplicating."""
    return [f"{book.file}-{i}" for i in range(count)]
