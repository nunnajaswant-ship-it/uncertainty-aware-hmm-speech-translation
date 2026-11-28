"""Contract tests for src/textnorm.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.textnorm import (  # noqa: E402
    BRITISH_TO_US,
    is_usable,
    normalise_de,
    normalise_en,
    tokenise_de,
    tokenise_en,
)

# (British spelling, required US spelling) straight from docs/CONTRACTS.md.
CONTRACT_TABLE = [
    ("colour", "color"),
    ("honour", "honor"),
    ("behaviour", "behavior"),
    ("favourite", "favorite"),
    ("neighbourhood", "neighborhood"),
    ("criticised", "criticized"),
    ("programme", "program"),
    ("maths", "math"),
]


@pytest.mark.parametrize("uk, us", CONTRACT_TABLE)
def test_contract_british_to_us_words(uk: str, us: str) -> None:
    assert normalise_en(uk) == us
    assert normalise_en(uk.upper()) == us


@pytest.mark.parametrize("uk, us", CONTRACT_TABLE)
def test_british_to_us_inside_sentence(uk: str, us: str) -> None:
    out = normalise_en(f"The {uk} looked fine.")
    assert out == f"the {us} looked fine"
    assert uk not in out


def test_table_is_explicit_and_consistent() -> None:
    for uk, us in CONTRACT_TABLE:
        assert BRITISH_TO_US[uk] == us
        # every target is already normalised: applying the table is a fixed point
        assert normalise_en(us) == us


@pytest.mark.parametrize("word", ["four", "hour", "tour", "your", "precise", "wise", "rise"])
def test_no_suffix_heuristic(word: str) -> None:
    """Words that merely look British must be untouched (table, not heuristic)."""
    assert normalise_en(word) == word


def test_apostrophe_survives_inside_word() -> None:
    assert tokenise_en("Don't stop") == ["don't", "stop"]
    assert normalise_en("I don't know") == "i don't know"
    # curly and accent apostrophes fold to the same token
    assert normalise_en("don\u2019t") == normalise_en("don`t") == "don't"


def test_edge_apostrophes_and_quotes_are_stripped() -> None:
    assert normalise_en("'quoted'") == "quoted"
    assert normalise_en("\u201cHello\u201d") == "hello"
    assert normalise_en("dogs'") == "dogs"
    assert normalise_en("''") == ""


def test_punctuation_stripped_and_whitespace_collapsed() -> None:
    assert normalise_en("  Hello,   WORLD!!  ") == "hello world"
    assert normalise_en("well-known") == "well known"
    assert normalise_en("a\tb\n c") == "a b c"
    assert normalise_en("e.g. this") == "e g this"


def test_digits_are_kept() -> None:
    assert normalise_en("2024 was 5") == "2024 was 5"
    assert tokenise_en("2nd place") == ["2nd", "place"]


def test_empty_and_non_str_inputs() -> None:
    assert normalise_en("") == ""
    assert tokenise_en("") == []
    assert normalise_de("") == ""
    assert normalise_en(None) == ""  # type: ignore[arg-type]
    assert normalise_en("...") == ""


def test_normalise_en_is_idempotent() -> None:
    text = "The NEIGHBOURHOOD\u2019s favourite programme, don't you know!"
    once = normalise_en(text)
    assert normalise_en(once) == once


def test_german_keeps_umlauts_and_sharp_s() -> None:
    assert normalise_de("Sch\u00f6ne Gr\u00fc\u00dfe f\u00fcr \u00d6l!") == (
        "sch\u00f6ne gr\u00fc\u00dfe f\u00fcr \u00f6l"
    )
    assert tokenise_de("\u00c4pfel und \u00dcbermut") == ["\u00e4pfel", "und", "\u00fcbermut"]
    assert tokenise_de("Stra\u00dfe") == ["stra\u00dfe"]
    assert normalise_de("GRO\u00df") == "gro\u00df"


def test_german_strips_other_punctuation() -> None:
    assert normalise_de("Die Stra\u00dfe, sie ist (sehr) sch\u00f6n!") == (
        "die stra\u00dfe sie ist sehr sch\u00f6n"
    )
    assert normalise_de("geht's") == "geht's"
    assert normalise_de("...") == ""


def test_german_does_not_apply_british_table() -> None:
    # the table is English-only; the German side must stay literal
    assert normalise_de("Colour") == "colour"


def test_english_side_drops_umlauts() -> None:
    assert normalise_en("M\u00fcnchen") == "m nchen"


def test_is_usable_empty_quotes() -> None:
    assert is_usable('""', "") is False


@pytest.mark.parametrize(
    "sentence, translation",
    [
        ("", ""),
        ("...", ""),
        ("123", "456"),
        ("!!!", "???"),
        ("hello", ""),
        ("", "hallo"),
        ("the", "..."),
    ],
)
def test_is_usable_rejects_side_without_alpha(sentence: str, translation: str) -> None:
    assert is_usable(sentence, translation) is False


@pytest.mark.parametrize(
    "sentence, translation",
    [
        ("Hello world.", "Hallo Welt."),
        ("don't", "stra\u00dfe"),
        ("2024 was loud", "2024 war laut"),
        ("A", "\u00c4"),
        ("British colour", "britische Farbe"),
    ],
)
def test_is_usable_accepts_alphabetic_both_sides(sentence: str, translation: str) -> None:
    assert is_usable(sentence, translation) is True


def test_is_usable_returns_bool_not_truthy() -> None:
    assert isinstance(is_usable("hello", "hallo"), bool)
    assert isinstance(is_usable('""', ""), bool)
