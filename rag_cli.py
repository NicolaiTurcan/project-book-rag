"""Terminal chat with one or several books.

Examples:
    uv run python rag_cli.py                      # The Wonderful Wizard of Oz
    uv run python rag_cli.py --books oz sherlock  # search two books
    uv run python rag_cli.py --books all          # search the whole library
"""

import argparse
import os
import sys

from colorama import Fore, Style, just_fix_windows_console
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from book_rag.catalog import BOOKS, Book, get_book
from book_rag.chat import AVAILABLE_MODELS, DEFAULT_MODEL, BookChat, trim_history
from book_rag.store import BookStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask questions about classic books.")
    parser.add_argument(
        "--books",
        nargs="+",
        default=["oz"],
        metavar="SLUG",
        help=f"Books to search, or 'all'. Choices: {', '.join(b.slug for b in BOOKS)}",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=AVAILABLE_MODELS)
    parser.add_argument("-k", type=int, default=4, help="Passages retrieved per question")
    parser.add_argument("--reindex", action="store_true", help="Embed the selected books again")
    return parser.parse_args()


def resolve_books(slugs: list[str]) -> list[Book]:
    if "all" in slugs:
        return list(BOOKS)
    return [get_book(slug) for slug in slugs]


def dim(text: str) -> str:
    return Style.DIM + text + Style.RESET_ALL


def main() -> None:
    just_fix_windows_console()
    load_dotenv()
    args = parse_args()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")

    try:
        books = resolve_books(args.books)
    except ValueError as error:
        sys.exit(str(error))

    store = BookStore()
    for book in books:
        if not args.reindex and store.is_indexed(book):
            continue
        store.index_book(
            book,
            progress=lambda done, total, b=book: print(
                Fore.YELLOW + f"\rEmbedding {b.title}: {done}/{total}" + Style.RESET_ALL, end=""
            ),
        )
        print()

    chat = BookChat(store, api_key=api_key, model=args.model)
    titles = ", ".join(book.title for book in books)
    print(Fore.CYAN + f"=== Book RAG: {titles} ===" + Style.RESET_ALL)
    print("Ask a question (type 'quit' to exit).\n")

    history: list[BaseMessage] = []
    while True:
        try:
            question = input(Fore.CYAN + "Question: " + Style.RESET_ALL).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        try:
            turn = chat.ask(question, books, history=history, k=args.k)
            if turn.search_query != question:
                print(dim(f"  [Searched for: {turn.search_query}]"))

            print("\n" + Fore.GREEN + "Answer:" + Style.RESET_ALL)
            for piece in turn.answer:
                print(Fore.GREEN + piece + Style.RESET_ALL, end="", flush=True)
            print("\n\n" + dim("Passages used:"))
            for i, passage in enumerate(turn.passages, start=1):
                snippet = passage.text.replace("\n", " ")[:150]
                print(dim(f"  [{i}] {passage.book.short_title}, {passage.position:.0%} in: {snippet}..."))

            usage = turn.usage
            print(
                Fore.YELLOW + f"\n[Tokens: input {usage.input} | output {usage.output} | total {usage.total}]"
            )
            print(Style.RESET_ALL + "-" * 70)

            history = trim_history([*history, HumanMessage(question), AIMessage(turn.answer.text)])
        except Exception as error:
            print(Fore.RED + f"\nError: {error}" + Style.RESET_ALL)

    print(Fore.CYAN + "Goodbye!" + Style.RESET_ALL)


if __name__ == "__main__":
    main()
