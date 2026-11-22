# Book Q&A — Retrieval-Augmented Generation (RAG)

Ask questions about a full-length book and get answers that come **only from the book itself**.
Each answer shows the passages it is based on. If the passages don't contain the answer, the
assistant says so instead of making something up.

The book is *The Adventures of Pinocchio* by Carlo Collodi, from Project Gutenberg.

> Built during the AI & ML Engineering Bootcamp by neue fische × SPICED.

![Project workflow](assets/book_rag_project_workflow.png)

## How it works

1. **Clean.** Regular expressions strip the Project Gutenberg licence header and footer and normalise
   the paragraphs (213k characters of clean text).
2. **Chunk.** `RecursiveCharacterTextSplitter` (1,000 characters, 150 overlap) produces **263 chunks**.
   Each chunk keeps its `start_index`, its position in the book.
3. **Embed & store.** Chunks are embedded locally with `sentence-transformers/all-MiniLM-L6-v2` and
   stored in a persistent **Chroma** vector store. They are embedded only once and reused on later runs.
4. **Retrieve.** The 4 chunks closest to the question by embedding similarity.
5. **Generate.** A LangChain Expression Language chain (`prompt | llm | parser`) sends the passages
   to **`openai/gpt-oss-20b` on Groq** (temperature 0). The prompt only allows answers from the
   given passages.

Real answers from the notebook:

```
QUESTION: Why is the carpenter called Mastro Cherry?
ANSWER:   The carpenter is called Mastro Cherry because his nose was so round, red,
          and shiny that it resembled a ripe cherry.
PASSAGES (start_index): [716, 3223, 4737, 0]

QUESTION: What did Geppetto sell to buy Pinocchio an A-B-C book?
ANSWER:   Geppetto sold his coat to buy Pinocchio an A-B-C book.
PASSAGES (start_index): [29159, 28160, 40949, 26490]

QUESTION: What kind of car does Geppetto drive?
ANSWER:   I cannot find the answer in the provided passages of the book.
```

## Tech stack

Python 3.13 · LangChain (LCEL) · Chroma · Hugging Face sentence-transformers · Groq API ·
regex · colorama · uv

## Project structure

```
├── 01_book_rag_project.ipynb   # step-by-step build: clean → chunk → embed → retrieve → generate
├── rag_cli.py                  # the finished RAG system as an interactive terminal app
├── data/                       # Project Gutenberg books as plain text
├── assets/                     # workflow diagram (+ Mermaid source)
├── pyproject.toml / uv.lock    # dependencies
```

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/NicolaiTurcan/project-book-rag.git
cd project-book-rag
uv sync
cp .env.example .env          # then put your key into .env
```

### Ask questions in the terminal

```bash
uv run python rag_cli.py
```

On the first run the book is embedded and saved to `chroma_db/` (takes a minute). Later runs start
right away. Type `quit` to exit.

### Explore the notebook

Open `01_book_rag_project.ipynb` in VS Code (or Jupyter), select the `.venv` kernel and run all cells.
