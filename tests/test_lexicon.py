"""Contract tests for src/lexicon.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lexicon import (  # noqa: E402
    PHONE_INDEX,
    PHONES,
    build_lexicon,
    g2p,
    lexicon_stats,
    load_cmudict,
    strip_stress,
    word_phones,
)

# 200 frequent English words: the acceptance sample for phone validity.
COMMON_WORDS = """
the of and to in is you that it he was for on are as with his they i at
be this have from or one had by word but not what all were we when your can said there
use an each which she do how their if will up other about out many then them these so some
her would make like him into time has look two more write go see number no way could people than
my first water been call who oil its now find long down day did get come made may part over
new sound take only little work know place year live me back give most very after thing our just
name good sentence man think say help low line differ turn cause much mean before move right same
old too any tell boy follow came want show also around form three small set put end does another
well large must big even such because here why ask went men read need land different home hand picture
again off play spell air away animal house point page letter mother answer found study still learn should world high
night light river music garden
""".split()

# 50 words for the stats acceptance, including a deliberate OOV to move oov_rate off zero.
STATS_WORDS = [
    "the", "of", "and", "to", "in", "is", "you", "that", "it", "he",
    "was", "for", "on", "are", "as", "with", "his", "they", "at", "be",
    "this", "have", "from", "or", "one", "had", "by", "but", "not", "what",
    "all", "were", "we", "when", "your", "can", "said", "there", "use", "an",
    "which", "she", "do", "how", "their", "if", "will", "up", "zzyzx", "covost",
]


def test_phone_table_shape() -> None:
    assert PHONES[0] == "SIL"
    assert PHONE_INDEX["SIL"] == 0
    assert PHONES[1:] == sorted(PHONES[1:])
    assert len(PHONES) == len(set(PHONES))
    assert len(PHONES) == 40  # SIL + 39 ARPAbet phones
    assert set(PHONE_INDEX) == set(PHONES)
    assert [PHONE_INDEX[p] for p in PHONES] == list(range(len(PHONES)))
    assert all(not p[-1].isdigit() for p in PHONES)


def test_common_word_sample_is_200_unique_words() -> None:
    assert len(COMMON_WORDS) == 200
    assert len(set(COMMON_WORDS)) == 200
    assert len(STATS_WORDS) == 50


@pytest.mark.parametrize(
    "raw, expected", [("AH0", "AH"), ("ER2", "ER"), ("IY1", "IY"), ("B", "B"), ("SIL", "SIL")]
)
def test_strip_stress(raw: str, expected: str) -> None:
    assert strip_stress(raw) == expected
    assert strip_stress(strip_stress(raw)) == expected


def test_load_cmudict_is_populated_and_cached() -> None:
    table = load_cmudict()
    assert isinstance(table, dict)
    assert len(table) > 100_000
    assert "color" in table
    assert load_cmudict() is table  # cached in memory, not reloaded
    assert all(isinstance(prons, list) and prons for prons in table.values())


def test_colour_equals_color() -> None:
    uk = word_phones("colour")
    us = word_phones("color")
    assert uk == us
    assert uk  # non-empty
    assert uk[0] == "K"
    assert all(p in PHONE_INDEX for p in uk)


def test_word_phones_is_case_and_whitespace_insensitive() -> None:
    assert word_phones("  COLOUR ") == word_phones("color")
    assert word_phones("Don't") == word_phones("don't")


def test_word_phones_returns_stress_free_phones() -> None:
    phones = word_phones("speech")
    assert phones
    assert all(p in PHONE_INDEX for p in phones)
    assert all(not p[-1].isdigit() for p in phones)


def test_word_phones_falls_back_to_g2p_on_empty_dict() -> None:
    assert word_phones("zzyzx", cmudict={}) == g2p("zzyzx")


def test_word_phones_never_empty() -> None:
    for raw in ["", "   ", "...", "123", "!!!"]:
        phones = word_phones(raw)
        assert phones
        assert all(p in PHONE_INDEX for p in phones)


def test_every_phone_for_200_common_words_is_known() -> None:
    table = load_cmudict()
    checked = 0
    for word in COMMON_WORDS:
        phones = word_phones(word, table)
        assert phones, word
        unknown = [p for p in phones if p not in PHONE_INDEX]
        assert not unknown, (word, unknown)
        checked += 1
    assert checked == 200


def test_g2p_zzzz_is_valid_and_deterministic() -> None:
    phones = g2p("zzzz")
    assert phones
    assert all(p in PHONE_INDEX for p in phones)
    assert g2p("zzzz") == phones
    assert g2p("ZZZZ") == phones


@pytest.mark.parametrize(
    "word",
    ["", "   ", "123", "...", "qwrtp", "xylophone", "strengths", "a", "e", "y", "ough", "mb"],
)
def test_g2p_is_total_and_valid(word: str) -> None:
    phones = g2p(word)
    assert isinstance(phones, list)
    assert phones
    assert all(p in PHONE_INDEX for p in phones)
    assert g2p(word) == phones


def test_g2p_respects_silent_final_e() -> None:
    assert g2p("make") == ["M", "AE", "K"]  # final e is silent
    assert g2p("make") == g2p("mak")
    assert g2p("the") == ["TH", "EH"]       # but "the" keeps its vowel


def test_g2p_us_normalises_first() -> None:
    assert g2p("colour") == g2p("color")


def test_build_lexicon_covers_every_word_once() -> None:
    words = ["colour", "Colour", "color", "zzyzx", "don't"]
    lex = build_lexicon(words)
    assert set(lex) == {"color", "zzyzx", "don't"}
    for key, phones in lex.items():
        assert phones, key
        assert all(p in PHONE_INDEX for p in phones)
    assert lex["color"] == word_phones("color")


def test_lexicon_stats_on_50_words() -> None:
    stats = lexicon_stats(STATS_WORDS)
    assert set(stats) == {"n_words", "cmudict_hits", "g2p_used", "oov_rate", "phone_inventory"}
    assert stats["n_words"] == 50
    assert stats["cmudict_hits"] + stats["g2p_used"] == stats["n_words"]
    assert stats["g2p_used"] >= 2  # zzyzx and covost are not in CMUdict
    assert 0.0 <= stats["oov_rate"] <= 1.0
    assert stats["oov_rate"] == pytest.approx(stats["g2p_used"] / stats["n_words"])
    assert stats["oov_rate"] > 0.0
    assert stats["oov_rate"] < 1.0
    assert stats["phone_inventory"]
    assert set(stats["phone_inventory"]) <= set(PHONE_INDEX)
    assert stats["phone_inventory"] == sorted(stats["phone_inventory"])


def test_lexicon_stats_is_real_not_constant() -> None:
    all_known = lexicon_stats(["the", "of", "and"])
    all_oov = lexicon_stats(["zzyzx", "qwrtpz"])
    assert all_known["cmudict_hits"] == 3
    assert all_known["oov_rate"] == 0.0
    assert all_oov["cmudict_hits"] == 0
    assert all_oov["oov_rate"] == 1.0
    empty = lexicon_stats([])
    assert empty["n_words"] == 0
    assert empty["oov_rate"] == 0.0
