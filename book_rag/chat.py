"""Conversational RAG: condense the question, retrieve passages, stream a cited answer."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from book_rag.catalog import Book
from book_rag.store import BookStore, Passage

DEFAULT_MODEL = "openai/gpt-oss-20b"
AVAILABLE_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
HISTORY_MESSAGES = 6  # last 3 question/answer pairs
NOT_FOUND = "I cannot find the answer in the selected books."

CONDENSE_PROMPT = (
    "Given a chat history and the latest user question, which might reference the "
    "chat history, write a standalone question that can be understood without it. "
    "Do NOT answer the question. Return only the question, reformulated if needed "
    "and otherwise unchanged."
)

ANSWER_PROMPT = (
    "You are a reading companion for a public library. Answer the reader's question "
    "using ONLY the numbered book passages below.\n"
    "- Cite the passages you rely on inline, like [1] or [2][3].\n"
    "- When passages come from different books, make clear which book you mean.\n"
    f'- If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"\n'
    "- Never use outside knowledge and never invent details.\n"
    "- Be concise: a few sentences, unless the reader asks for more.\n\n"
    "Passages:\n{passages}"
)


@dataclass
class TokenUsage:
    input: int = 0
    output: int = 0

    @property
    def total(self) -> int:
        return self.input + self.output

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(self.input + other.input, self.output + other.output)

    @classmethod
    def from_message(cls, message: BaseMessage) -> "TokenUsage":
        usage = getattr(message, "usage_metadata", None) or {}
        return cls(usage.get("input_tokens", 0), usage.get("output_tokens", 0))


class AnswerStream:
    """Iterates over answer text chunks and collects token usage on the way."""

    def __init__(self, chunks: Iterator[BaseMessage]) -> None:
        self._chunks = chunks
        self.text = ""
        self.usage = TokenUsage()

    def __iter__(self) -> Iterator[str]:
        for chunk in self._chunks:
            self.usage += TokenUsage.from_message(chunk)
            piece = chunk.content if isinstance(chunk.content, str) else ""
            if piece:
                self.text += piece
                yield piece


@dataclass
class Turn:
    """One question/answer exchange. Iterate `answer` to stream the reply."""

    question: str
    search_query: str
    passages: list[Passage]
    answer: AnswerStream
    condense_usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def usage(self) -> TokenUsage:
        return self.condense_usage + self.answer.usage


def format_passages(passages: Sequence[Passage]) -> str:
    return "\n\n".join(
        f"[{i}] {p.book.title} by {p.book.author} ({p.position:.0%} into the book)\n{p.text}"
        for i, p in enumerate(passages, start=1)
    )


def trim_history(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    return list(history[-HISTORY_MESSAGES:])


class BookChat:
    def __init__(self, store: BookStore, api_key: str, model: str = DEFAULT_MODEL) -> None:
        self.store = store
        # gpt-oss models are reasoning models: low effort is enough for rewriting
        is_reasoning = model.startswith("openai/gpt-oss")
        self.llm = ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
            reasoning_effort="medium" if is_reasoning else None,
        )
        self.condense_llm = ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
            reasoning_effort="low" if is_reasoning else None,
        )

    def condense(self, question: str, history: Sequence[BaseMessage]) -> tuple[str, TokenUsage]:
        """Turn a follow-up like "why did he do that?" into a standalone search query."""
        if not history:
            return question, TokenUsage()
        messages = [SystemMessage(CONDENSE_PROMPT), *trim_history(history), HumanMessage(question)]
        response = self.condense_llm.invoke(messages)
        query = response.content.strip() or question
        return query, TokenUsage.from_message(response)

    def ask(
        self,
        question: str,
        books: Sequence[Book],
        history: Sequence[BaseMessage] = (),
        k: int = 4,
    ) -> Turn:
        search_query, condense_usage = self.condense(question, history)
        passages = self.store.search(search_query, books, k=k)

        system = SystemMessage(ANSWER_PROMPT.format(passages=format_passages(passages)))
        messages = [system, *trim_history(history), HumanMessage(question)]
        return Turn(
            question=question,
            search_query=search_query,
            passages=passages,
            answer=AnswerStream(self.llm.stream(messages)),
            condense_usage=condense_usage,
        )


def history_from_pairs(pairs: Sequence[tuple[str, str]]) -> list[BaseMessage]:
    """Build LangChain history from (question, answer) pairs."""
    messages: list[BaseMessage] = []
    for question, answer in pairs:
        messages += [HumanMessage(question), AIMessage(answer)]
    return trim_history(messages)
