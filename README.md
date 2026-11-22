# 📚 Book RAG: Ask the Classics

**A conversational reading companion that answers questions about classic books only from the books themselves, and cites the exact passages every answer is based on.**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://project-book-rag.streamlit.app)
[![CI](https://github.com/NicolaiTurcan/project-book-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NicolaiTurcan/project-book-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![Chroma](https://img.shields.io/badge/vector%20store-Chroma-FF6446)
![Groq](https://img.shields.io/badge/LLM-gpt--oss%20on%20Groq-F55036)

**▶ Live demo: [project-book-rag.streamlit.app](https://project-book-rag.streamlit.app)**

![Book RAG web app](assets/screenshot.png)

---

## The Problem

A public library wants a reading companion on its website: readers ask about a book in their own words ("Why does the Tin Woodman want a heart?") and get a short answer they can **verify**.

A plain LLM is a poor fit. It knows famous books only roughly, mixes up details, invents facts about lesser-known titles and never shows its sources. This project uses **retrieval-augmented generation (RAG)**: it first finds the relevant passages in the book, then lets the model answer **only from those passages**, with inline citations like `[1]` that link the answer to the text. When the book doesn't contain the answer, the model says so instead of guessing.

Real answers from the exploration notebook (*The Adventures of Pinocchio*):

```
Q: Why is the carpenter called Mastro Cherry?
A: The carpenter is called Mastro Cherry because his nose was so round, red,
   and shiny that it resembled a ripe cherry.

Q: What did Geppetto sell to buy Pinocchio an A-B-C book?
A: Geppetto sold his coat to buy Pinocchio an A-B-C book.

Q: What kind of car does Geppetto drive?
A: I cannot find the answer in the provided passages of the book.
```

## Features

- **A library of eight books.** Chat with one book or search several (or all eight) at once. Passages are tagged with their book, so the model can compare them.
- **Grounded, cited answers.** Every answer cites its numbered passages. Each passage shows its book, its position in the book ("62% in") and a relevance score.
- **Follow-up questions.** The chat keeps a short history. A follow-up like *"and what about the Lion?"* is first rewritten into a standalone search query, and the app shows that query.
- **Streaming responses** from `gpt-oss` models on Groq, with a choice of the 20B and 120B models.
- **Token accounting** for each answer and for the session.
- **Indexing on demand.** A book is embedded the first time someone selects it, with a progress bar, and stays cached after that.
- **Two interfaces** on one core package: a Streamlit web app and a colourful terminal CLI.

## How It Works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once per book)"]
        A[Gutenberg .txt] --> B[Strip licence,<br/>unwrap lines]
        B --> C[Split into 700-char<br/>chunks, 100 overlap]
        C --> D[Embed with<br/>all-MiniLM-L6-v2]
        D --> E[(Chroma<br/>one collection,<br/>book as metadata)]
    end

    subgraph Chat["For each question"]
        Q[Question + chat history] --> R[Condense into a<br/>standalone query]
        R --> S[Similarity search<br/>filtered to selected books]
        E --> S
        S --> G[gpt-oss on Groq<br/>answers only from passages]
        G --> O[Streamed answer<br/>with citations]
    end
```

1. **Clean.** A regex keeps only the text between Project Gutenberg's `*** START OF ...` / `*** END OF ...` markers. Hard-wrapped lines are joined back into paragraphs.
2. **Chunk.** `RecursiveCharacterTextSplitter` splits paragraph-first into ~700-character chunks. Each chunk stores its `start_index` and its relative `position` in the book.
3. **Embed and store.** The chunks of all books live in **one Chroma collection** with cosine distance. Chunk ids are deterministic (`<file>-<n>`), so indexing again overwrites instead of duplicating.
4. **Retrieve.** A metadata filter (`source $in [...]`) limits the search to the books the reader selected.
5. **Generate.** The model gets numbered passages with book titles and strict rules: cite, never use outside knowledge, and admit when the answer isn't there.

## Engineering Decisions

| Decision | Why |
|---|---|
| **ONNX embeddings instead of PyTorch** | It is the same `all-MiniLM-L6-v2` model, running on ONNX Runtime (already a Chroma dependency) behind a small LangChain `Embeddings` adapter. This removes ~2 GB of PyTorch from the deployment, so the app starts fast on the free tier. |
| **One collection plus a metadata filter** | Searching one book, three books or the whole library is the same query with a different filter. There is no collection per book to manage. |
| **Incremental, crash-safe indexing** | A book is embedded only when it is first needed. Its first chunk is written last, so a book counts as indexed only when it is complete. A lock stops two visitors from embedding the same book at the same time. |
| **Question condensing** | Retrieval needs a self-contained query, and "why did he do that?" retrieves nothing useful. A cheap low-effort LLM call rewrites follow-ups first. The first question skips this step. |
| **Numbered, attributed passages** | Citations make answers checkable. Book names in the context let the model compare books without mixing them up. |
| **Shared core, thin UIs** | `book_rag/` holds all the logic. The web app and the CLI are thin layers over it, and the core has unit tests. |

## Tech Stack

| Layer | Tools |
|---|---|
| Orchestration | LangChain (`langchain-core`, `langchain-text-splitters`) |
| Vector store | Chroma (`langchain-chroma`) |
| Embeddings | `all-MiniLM-L6-v2` on ONNX Runtime |
| LLM | `openai/gpt-oss-20b` / `gpt-oss-120b` on Groq (`langchain-groq`) |
| Web UI | Streamlit 1.67 with custom light and dark themes |
| Tooling | uv, pytest, Ruff, GitHub Actions |

## Project Structure

```
├── app.py                    # Streamlit web app
├── rag_cli.py                # Terminal chat
├── book_rag/
│   ├── catalog.py            # The eight books: metadata, sample questions
│   ├── ingest.py             # Cleaning and chunking
│   ├── store.py              # ONNX embeddings, Chroma store, indexing, search
│   └── chat.py               # Condensing, prompts, streaming, token usage
├── tests/                    # Unit tests (no network or API key needed)
├── data/                     # The eight books as Project Gutenberg distributes them
├── 01_book_rag_project.ipynb # Step-by-step exploration notebook
├── .streamlit/config.toml    # Theme
└── requirements.txt          # Runtime dependencies for Streamlit Cloud
```

## Run Locally

You need [uv](https://docs.astral.sh/uv/) and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/NicolaiTurcan/project-book-rag.git
cd project-book-rag
uv sync
cp .env.example .env          # then paste your key after GROQ_API_KEY=
```

**Web app:**

```bash
uv run streamlit run app.py
```

**Terminal:**

```bash
uv run python rag_cli.py                        # The Wonderful Wizard of Oz
uv run python rag_cli.py --books oz sherlock    # several books
uv run python rag_cli.py --books all -k 6       # the whole library, 6 passages per answer
```

Book slugs: `oz`, `sherlock`, `frankenstein`, `time-machine`, `pinocchio`, `tom-brown`, `penguins`, `climate`.

The first question about a book embeds it (about 10 to 30 seconds per book). The vectors are saved in `chroma_db/` and reused after that.

**Tests and lint:**

```bash
uv run pytest
uv run ruff check .
```

**Notebook:** the exploration notebook uses `sentence-transformers` (PyTorch), which is kept out of the app's dependencies. Install it with `uv sync --group notebook`.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, then choose this repository, the `main` branch and `app.py`.
3. Under **Advanced settings**, choose Python **3.13**, set the custom subdomain to `project-book-rag`, and add the secret:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy**. Streamlit installs `requirements.txt`, and books are embedded on demand as visitors select them.

Visitors can also paste their own Groq key under **Settings** in the sidebar, which helps when the shared key reaches Groq's free-tier rate limit.

## The Books

| | Book | Author | Year |
|---|---|---|---|
| 🌪️ | The Wonderful Wizard of Oz | L. Frank Baum | 1900 |
| 🔍 | The Adventures of Sherlock Holmes | Arthur Conan Doyle | 1892 |
| ⚡ | Frankenstein | Mary Shelley | 1818 |
| ⏳ | The Time Machine | H. G. Wells | 1895 |
| 🤥 | The Adventures of Pinocchio | Carlo Collodi | 1883 |
| 🏉 | Tom Brown's School Days | Thomas Hughes | 1857 |
| 🐧 | Antarctic Penguins | G. Murray Levick | 1914 |
| 🌍 | Climate, Considered Especially in Relation to Man | Robert DeCourcy Ward | 1918 |

All books come from [Project Gutenberg](https://www.gutenberg.org/) and are in the public domain in the United States. Sources are listed in [`data/README.md`](data/README.md).

## Possible Next Steps

- Hybrid search (BM25 + vectors) and a cross-encoder re-ranker for names and rare words
- An evaluation set of question/answer pairs scored with RAGAS-style metrics
- Letting readers upload their own Gutenberg book

## References

- Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [LangChain: Build a semantic search engine](https://docs.langchain.com/oss/python/langchain/knowledge-base)
- [Chroma integration in LangChain](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [Groq: supported models](https://console.groq.com/docs/models)

---

Built by [Nicolai Turcan](https://github.com/NicolaiTurcan) during the AI & ML Engineering Bootcamp by neue fische × SPICED.
