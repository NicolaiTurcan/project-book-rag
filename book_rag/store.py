"""Chroma vector store holding every book in one collection."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from book_rag.catalog import BOOKS_BY_FILE, ROOT_DIR, Book
from book_rag.ingest import chunk_ids, split_book

PERSIST_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "books"
BATCH_SIZE = 128

ProgressCallback = Callable[[int, int], None]


class MiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 running on ONNX Runtime.

    Same model as `sentence-transformers/all-MiniLM-L6-v2`, but without PyTorch,
    which keeps the deployed app small and quick to start.
    """

    def __init__(self) -> None:
        self._model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass(frozen=True)
class Passage:
    """A retrieved chunk of a book, with everything the UI needs to cite it."""

    text: str
    book: Book
    start_index: int
    position: float
    score: float


class BookStore:
    def __init__(self, persist_dir: Path = PERSIST_DIR) -> None:
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=MiniLMEmbeddings(),
            persist_directory=str(persist_dir),
            # Cosine distance turns into an intuitive 0..1 relevance score
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def _collection(self):
        return self.vectorstore._collection

    def is_indexed(self, book: Book) -> bool:
        """A book counts as indexed when its first chunk is stored."""
        return bool(self._collection.get(ids=[f"{book.file}-0"], include=[])["ids"])

    def index_book(self, book: Book, progress: ProgressCallback | None = None) -> int:
        """Embed a book and store its chunks. Returns the number of chunks."""
        chunks = split_book(book)
        ids = chunk_ids(book, len(chunks))

        # Drop chunks from an earlier run, which may have used other chunk settings
        self._collection.delete(where={"source": book.file})

        # Write in batches so callers can show progress. The first chunk goes
        # last: `is_indexed` then only returns True for a complete book.
        order = list(range(1, len(chunks))) + [0]
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            self.vectorstore.add_documents(
                documents=[chunks[i] for i in batch],
                ids=[ids[i] for i in batch],
            )
            if progress:
                progress(min(start + BATCH_SIZE, len(order)), len(order))
        return len(chunks)

    def ensure_indexed(self, book: Book, progress: ProgressCallback | None = None) -> bool:
        """Index a book only if needed. Returns True when indexing happened."""
        if self.is_indexed(book):
            return False
        self.index_book(book, progress)
        return True

    def search(self, query: str, books: Sequence[Book], k: int = 4) -> list[Passage]:
        """Return the k passages closest to the query from the selected books."""
        if not books:
            return []
        files = [book.file for book in books]
        where = {"source": files[0]} if len(files) == 1 else {"source": {"$in": files}}

        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k, filter=where)
        return [
            Passage(
                text=doc.page_content,
                book=BOOKS_BY_FILE[doc.metadata["source"]],
                start_index=doc.metadata.get("start_index", 0),
                position=doc.metadata.get("position", 0.0),
                score=score,
            )
            for doc, score in results
        ]
