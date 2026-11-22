"""Streamlit web app: chat with one or several classic books."""

import html
import os
import threading

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from book_rag.catalog import BOOKS, BOOKS_BY_SLUG, Book
from book_rag.chat import AVAILABLE_MODELS, DEFAULT_MODEL, BookChat, TokenUsage, trim_history
from book_rag.store import BookStore, Passage

load_dotenv()

REPO_URL = "https://github.com/NicolaiTurcan/project-book-rag"
DEFAULT_BOOKS = ["oz"]
ACCENT = "#6D5DFC"

st.set_page_config(
    page_title="Book RAG · Ask the classics",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&display=swap');

.block-container {{ max-width: 880px; padding-top: 2.2rem; }}

.hero-eyebrow {{
  font-size: .74rem; letter-spacing: .09em; text-transform: uppercase;
  font-weight: 600; opacity: .6;
}}
.hero-title {{
  display: inline-block;
  font-family: 'Fraunces', Georgia, serif; font-weight: 700;
  font-size: clamp(2.2rem, 6vw, 3.3rem); line-height: 1.08; margin: .35rem 0 .7rem;
  background: linear-gradient(95deg, {ACCENT} 0%, #B072F5 45%, #F59E0B 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.hero-sub {{ font-size: 1.05rem; opacity: .8; max-width: 38rem; margin-bottom: 1.2rem; }}

.book-grid {{
  display: grid; gap: .7rem; margin: .4rem 0 1.4rem;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
}}
.book-card {{
  border: 1px solid rgba(128,128,128,.22); border-radius: 14px;
  padding: .85rem 1rem; background: rgba(128,128,128,.045);
  transition: transform .15s ease, border-color .15s ease;
}}
.book-card:hover {{ transform: translateY(-2px); border-color: {ACCENT}88; }}
.book-card .emoji {{ font-size: 1.55rem; line-height: 1; }}
.book-card .title {{
  font-family: 'Fraunces', Georgia, serif; font-weight: 600; margin-top: .45rem; line-height: 1.25;
}}
.book-card .meta {{ font-size: .78rem; opacity: .65; margin-top: .25rem; }}

.section-label {{
  font-size: .74rem; letter-spacing: .08em; text-transform: uppercase;
  font-weight: 600; opacity: .55; margin: .2rem 0 .5rem;
}}

.passage {{
  border-left: 3px solid {ACCENT}; border-radius: 0 12px 12px 0;
  background: {ACCENT}0F; padding: .7rem 1rem; margin: .7rem 0;
}}
.passage-head {{
  display: flex; flex-wrap: wrap; align-items: center; gap: .4rem;
  font-size: .8rem; margin-bottom: .45rem;
}}
.passage-num {{ font-weight: 700; color: {ACCENT}; }}
.passage-book {{ font-weight: 600; }}
.chip {{
  padding: .08rem .55rem; border-radius: 999px; font-size: .72rem;
  background: rgba(128,128,128,.15); white-space: nowrap;
}}
.passage-text {{
  font-family: 'Fraunces', Georgia, serif; font-size: .95rem; line-height: 1.6; opacity: .92;
}}
.search-query {{ font-size: .82rem; opacity: .65; margin-bottom: .3rem; }}
</style>
"""


# ---------- cached resources ----------


@st.cache_resource(show_spinner=False)
def get_store() -> BookStore:
    return BookStore()


@st.cache_resource(show_spinner=False)
def index_lock() -> threading.Lock:
    # Shared across sessions, so two visitors never embed the same book at once
    return threading.Lock()


def server_api_key() -> str | None:
    """Key from Streamlit secrets (cloud) or the environment / .env (local)."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml at all
        key = None
    return key or os.getenv("GROQ_API_KEY")


# ---------- session state ----------


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("usage", TokenUsage())
    st.session_state.setdefault("library", DEFAULT_BOOKS)


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.usage = TokenUsage()


def select_all_books() -> None:
    st.session_state.library = [book.slug for book in BOOKS]


def clear_books() -> None:
    st.session_state.library = []


def chat_history() -> list[BaseMessage]:
    history: list[BaseMessage] = []
    for message in st.session_state.messages:
        cls = HumanMessage if message["role"] == "user" else AIMessage
        history.append(cls(message["content"]))
    return trim_history(history)


# ---------- rendering helpers ----------


def render_hero() -> None:
    st.html(
        """
        <div class="hero-eyebrow">Retrieval-augmented generation · LangChain · Chroma · Groq</div>
        <div class="hero-title">Ask the classics.</div>
        <div class="hero-sub">
          Chat with eight books from Project Gutenberg. Every answer is grounded in the
          book itself and cites the exact passages it came from.
        </div>
        """
    )


def render_book_cards(books: list[Book]) -> None:
    cards = "".join(
        f"""
        <div class="book-card">
          <div class="emoji">{book.emoji}</div>
          <div class="title">{html.escape(book.title)}</div>
          <div class="meta">{html.escape(book.author)} · {book.year}</div>
          <div class="meta">{html.escape(book.kind)}</div>
        </div>"""
        for book in books
    )
    st.html(f'<div class="book-grid">{cards}</div>')


def render_passages(passages: list[Passage]) -> None:
    if not passages:
        return
    with st.expander(f"Source passages ({len(passages)})", icon=":material/menu_book:"):
        blocks = []
        for i, p in enumerate(passages, start=1):
            blocks.append(
                f"""
                <div class="passage">
                  <div class="passage-head">
                    <span class="passage-num">[{i}]</span>
                    <span class="passage-book">{p.book.emoji} {html.escape(p.book.short_title)}</span>
                    <span class="chip">{p.position:.0%} into the book</span>
                    <span class="chip">relevance {max(p.score, 0):.0%}</span>
                  </div>
                  <div class="passage-text">{html.escape(p.text)}</div>
                </div>"""
            )
        st.html("".join(blocks))


def render_answer_meta(message: dict) -> None:
    render_passages(message["passages"])
    usage: TokenUsage = message["usage"]
    st.caption(
        f":material/toll: {usage.input:,} input · {usage.output:,} output · **{usage.total:,} tokens**"
    )


def render_search_query(message: dict) -> None:
    query = message.get("search_query")
    if query and query != message.get("question"):
        st.html(f'<div class="search-query">🔎 Searched for: <em>{html.escape(query)}</em></div>')


def render_history() -> None:
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant", avatar=":material/auto_stories:"):
                render_search_query(message)
                st.markdown(message["content"])
                render_answer_meta(message)


# ---------- sidebar ----------


def render_sidebar() -> tuple[list[Book], str | None, str, int]:
    with st.sidebar:
        st.markdown("### 📚 Book RAG")
        st.caption("A reading companion that only answers from the books.")

        st.markdown("**Library**")
        st.pills(
            "Books to search",
            options=[book.slug for book in BOOKS],
            format_func=lambda slug: BOOKS_BY_SLUG[slug].label,
            selection_mode="multi",
            key="library",
            label_visibility="collapsed",
        )
        col_all, col_clear = st.columns(2)
        col_all.button(
            "Select all", on_click=select_all_books, width="stretch", icon=":material/library_books:"
        )
        col_clear.button("Clear", on_click=clear_books, width="stretch", icon=":material/close:")

        with st.expander("Settings", icon=":material/tune:"):
            model = st.selectbox(
                "Model (Groq)", AVAILABLE_MODELS, index=AVAILABLE_MODELS.index(DEFAULT_MODEL)
            )
            k = st.slider("Passages per answer", min_value=2, max_value=10, value=4)
            own_key = st.text_input(
                "Your Groq API key (optional)",
                type="password",
                help="Overrides the app's key. Get a free one at console.groq.com/keys.",
            )

        api_key = own_key or server_api_key()
        if not api_key:
            st.warning("Add a Groq API key in **Settings** to start chatting.", icon=":material/key:")

        st.divider()
        usage: TokenUsage = st.session_state.usage
        questions = sum(1 for m in st.session_state.messages if m["role"] == "user")
        col_q, col_t = st.columns(2)
        col_q.metric("Questions", questions)
        col_t.metric("Tokens", f"{usage.total:,}")
        st.button("New chat", on_click=reset_chat, width="stretch", icon=":material/add_comment:")

        st.divider()
        st.caption(
            f"[Source code on GitHub]({REPO_URL}) · Books from "
            "[Project Gutenberg](https://www.gutenberg.org/), public domain."
        )

    books = [BOOKS_BY_SLUG[slug] for slug in st.session_state.library]
    return books, api_key, model, k


# ---------- main flow ----------


def ensure_books_indexed(store: BookStore, books: list[Book]) -> None:
    missing = [book for book in books if not store.is_indexed(book)]
    if not missing:
        return
    with st.status(f"Preparing {len(missing)} book(s) for search…", expanded=True) as status:
        with index_lock():
            for book in missing:
                if store.is_indexed(book):  # another session finished it meanwhile
                    continue
                bar = st.progress(0.0, text=f"Embedding *{book.title}*")
                store.index_book(
                    book,
                    progress=lambda done, total, b=book, bar=bar: bar.progress(
                        done / total, text=f"Embedding *{b.title}* · {done}/{total} passages"
                    ),
                )
        status.update(label="Books ready", state="complete", expanded=False)


def render_suggestions(books: list[Book]) -> None:
    if len(books) == 1:
        questions = list(books[0].sample_questions)
    else:
        questions = [book.sample_questions[0] for book in books][:6]
    st.html('<div class="section-label">Try asking</div>')
    cols = st.columns(2)
    for i, question in enumerate(questions):
        if cols[i % 2].button(question, key=f"suggest-{i}", width="stretch", icon=":material/arrow_outward:"):
            st.session_state.pending_question = question
            st.rerun()


def answer(question: str, books: list[Book], api_key: str, model: str, k: int) -> None:
    history = chat_history()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        try:
            chat = BookChat(get_store(), api_key=api_key, model=model)
            with st.spinner("Searching the books…"):
                turn = chat.ask(question, books, history=history, k=k)
            message = {"role": "assistant", "question": question, "search_query": turn.search_query}
            render_search_query(message)
            st.write_stream(turn.answer)
        except Exception as error:  # surface API problems without crashing the app
            st.session_state.messages.pop()
            st.error(friendly_error(error), icon=":material/error:")
            return

        message.update(content=turn.answer.text, passages=turn.passages, usage=turn.usage)
        render_answer_meta(message)

    st.session_state.messages.append(message)
    st.session_state.usage += turn.usage
    st.rerun()  # refresh sidebar counters


def friendly_error(error: Exception) -> str:
    text = str(error)
    if "invalid_api_key" in text or "expired_api_key" in text or "401" in text:
        return "The Groq API key is invalid or expired. Add a valid key in **Settings**."
    if "rate_limit" in text or "429" in text:
        return "Groq rate limit reached. Wait a minute or use your own key in **Settings**."
    return f"Something went wrong: {text}"


def main() -> None:
    st.html(CSS)
    init_state()
    books, api_key, model, k = render_sidebar()

    if not st.session_state.messages:
        render_hero()

    if not books:
        st.info("Pick at least one book in the sidebar to start.", icon=":material/arrow_back:")
        return

    ensure_books_indexed(get_store(), books)

    if not st.session_state.messages:
        st.html('<div class="section-label">Searching in</div>')
        render_book_cards(books)
        render_suggestions(books)

    render_history()

    placeholder = (
        f"Ask about {books[0].short_title}…" if len(books) == 1 else f"Ask across {len(books)} books…"
    )
    typed = st.chat_input(placeholder, disabled=not api_key)
    question = typed or st.session_state.pop("pending_question", None)
    if question and api_key:
        answer(question, books, api_key, model, k)


main()
