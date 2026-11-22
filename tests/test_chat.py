import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from book_rag.catalog import get_book
from book_rag.chat import (
    HISTORY_MESSAGES,
    AnswerStream,
    TokenUsage,
    format_passages,
    history_from_pairs,
    trim_history,
)
from book_rag.store import Passage


def test_unknown_book_raises():
    with pytest.raises(ValueError, match="Unknown book"):
        get_book("missing")


def test_token_usage_adds_up():
    total = TokenUsage(10, 2) + TokenUsage(5, 3)
    assert (total.input, total.output, total.total) == (15, 5, 20)


def test_token_usage_from_message_without_metadata():
    assert TokenUsage.from_message(AIMessage("hi")) == TokenUsage()


def test_answer_stream_collects_text_and_usage():
    chunks = [
        AIMessageChunk(content="Dorothy "),
        AIMessageChunk(content="clicks her heels [1]."),
        AIMessageChunk(
            content="", usage_metadata={"input_tokens": 50, "output_tokens": 7, "total_tokens": 57}
        ),
    ]
    stream = AnswerStream(iter(chunks))
    assert list(stream) == ["Dorothy ", "clicks her heels [1]."]
    assert stream.text == "Dorothy clicks her heels [1]."
    assert stream.usage == TokenUsage(50, 7)


def test_format_passages_numbers_and_names_books():
    passage = Passage(text="Toto barked.", book=get_book("oz"), start_index=0, position=0.25, score=0.7)
    text = format_passages([passage, passage])
    assert text.startswith("[1] The Wonderful Wizard of Oz by L. Frank Baum (25% into the book)")
    assert "\n\n[2] " in text


def test_history_is_trimmed_to_last_messages():
    pairs = [(f"q{i}", f"a{i}") for i in range(10)]
    history = history_from_pairs(pairs)
    assert len(history) == HISTORY_MESSAGES
    assert isinstance(history[0], HumanMessage) and history[-1].content == "a9"
    assert trim_history(history[:2]) == history[:2]
