"""Catalog of the Project Gutenberg books shipped in `data/`."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


@dataclass(frozen=True)
class Book:
    slug: str
    file: str
    title: str
    short_title: str
    author: str
    year: int
    kind: str
    gutenberg_id: int
    emoji: str
    sample_questions: tuple[str, ...]

    @property
    def path(self) -> Path:
        return DATA_DIR / self.file

    @property
    def gutenberg_url(self) -> str:
        return f"https://www.gutenberg.org/ebooks/{self.gutenberg_id}"

    @property
    def label(self) -> str:
        return f"{self.emoji} {self.short_title}"


BOOKS: tuple[Book, ...] = (
    Book(
        slug="oz",
        file="wonderful_wizard_of_oz_baum.txt",
        title="The Wonderful Wizard of Oz",
        short_title="Wizard of Oz",
        author="L. Frank Baum",
        year=1900,
        kind="Children's fantasy",
        gutenberg_id=55,
        emoji="🌪️",
        sample_questions=(
            "Why does the Tin Woodman want a heart?",
            "What does the Scarecrow ask the Wizard for?",
            "How does Dorothy get back to Kansas?",
        ),
    ),
    Book(
        slug="sherlock",
        file="adventures_of_sherlock_holmes_doyle.txt",
        title="The Adventures of Sherlock Holmes",
        short_title="Sherlock Holmes",
        author="Arthur Conan Doyle",
        year=1892,
        kind="Detective stories",
        gutenberg_id=1661,
        emoji="🔍",
        sample_questions=(
            "How does Irene Adler outwit Holmes?",
            "What is the Red-Headed League really for?",
            "What is the speckled band?",
        ),
    ),
    Book(
        slug="frankenstein",
        file="frankenstein_shelley.txt",
        title="Frankenstein",
        short_title="Frankenstein",
        author="Mary Shelley",
        year=1818,
        kind="Gothic novel",
        gutenberg_id=84,
        emoji="⚡",
        sample_questions=(
            "Why does the creature ask Victor for a companion?",
            "Where does Walton first meet Victor?",
            "How does the creature learn to speak?",
        ),
    ),
    Book(
        slug="time-machine",
        file="the_time_machine_wells.txt",
        title="The Time Machine",
        short_title="The Time Machine",
        author="H. G. Wells",
        year=1895,
        kind="Science fiction",
        gutenberg_id=35,
        emoji="⏳",
        sample_questions=(
            "Who are the Eloi and the Morlocks?",
            "What happens to Weena?",
            "How does the Time Traveller lose his machine?",
        ),
    ),
    Book(
        slug="pinocchio",
        file="adventures_of_pinocchio_collodi.txt",
        title="The Adventures of Pinocchio",
        short_title="Pinocchio",
        author="Carlo Collodi",
        year=1883,
        kind="Children's novel",
        gutenberg_id=500,
        emoji="🪵",
        sample_questions=(
            "What happens to Pinocchio's nose when he lies?",
            "Why is the carpenter called Mastro Cherry?",
            "What did Geppetto sell to buy the A-B-C book?",
        ),
    ),
    Book(
        slug="tom-brown",
        file="tom_browns_school_days_hughes.txt",
        title="Tom Brown's School Days",
        short_title="Tom Brown",
        author="Thomas Hughes",
        year=1857,
        kind="School novel",
        gutenberg_id=1480,
        emoji="🏉",
        sample_questions=(
            "Who is Flashman and how does he treat Tom?",
            "How does Tom become friends with East?",
            "Why is George Arthur put in Tom's study?",
        ),
    ),
    Book(
        slug="penguins",
        file="antarctic_penguins_levick.txt",
        title="Antarctic Penguins",
        short_title="Antarctic Penguins",
        author="G. Murray Levick",
        year=1914,
        kind="Natural history",
        gutenberg_id=36922,
        emoji="🐧",
        sample_questions=(
            "How do Adélie penguins build their nests?",
            "Why do penguins steal stones from each other?",
            "How do penguins escape from sea leopards?",
        ),
    ),
    Book(
        slug="climate",
        file="climate_in_relation_to_man_ward.txt",
        title="Climate, Considered Especially in Relation to Man",
        short_title="Climate and Man",
        author="Robert DeCourcy Ward",
        year=1918,
        kind="Climatology",
        gutenberg_id=79803,
        emoji="🌍",
        sample_questions=(
            "How does a tropical climate affect human energy?",
            "What are the main features of a desert climate?",
            "How does climate influence where people settle?",
        ),
    ),
)

BOOKS_BY_SLUG: dict[str, Book] = {book.slug: book for book in BOOKS}
BOOKS_BY_FILE: dict[str, Book] = {book.file: book for book in BOOKS}


def get_book(slug: str) -> Book:
    """Return a book by its slug, raising ValueError for unknown slugs."""
    try:
        return BOOKS_BY_SLUG[slug]
    except KeyError:
        known = ", ".join(BOOKS_BY_SLUG)
        raise ValueError(f"Unknown book '{slug}'. Known books: {known}") from None
