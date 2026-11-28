"""Pronunciation lexicon: CMUdict lookup with a deterministic G2P fallback.

Word tokens become phone sequences here. The phone alphabet is a fixed, sorted
ARPAbet inventory with ``SIL`` at index 0, so downstream acoustic models can treat
phone ids as small dense integers that never move between runs.

Lookup is always performed on the US-normalised word (``src.textnorm.normalise_en``),
which is what makes ``colour`` and ``color`` identical inputs. Words missing from
CMUdict are handled by ``g2p``, a total deterministic letter-rule transducer.

Public API is frozen in docs/CONTRACTS.md.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

try:  # imported as part of the src package
    from .textnorm import normalise_en
except ImportError:  # pragma: no cover - direct module import (script style)
    from textnorm import normalise_en

__all__ = [
    "PHONES",
    "PHONE_INDEX",
    "strip_stress",
    "load_cmudict",
    "g2p",
    "word_phones",
    "build_lexicon",
    "lexicon_stats",
]

# The 39 ARPAbet phones used by CMUdict, without stress digits.
_ARPABET_BASE: tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY", "P", "R", "S", "SH",
    "T", "TH",
    "UH", "UW", "V", "W", "Y", "Z", "ZH",
)

PHONES: list[str] = ["SIL"] + sorted(_ARPABET_BASE)
PHONE_INDEX: dict[str, int] = {phone: i for i, phone in enumerate(PHONES)}

_STRESS_RE = re.compile(r"[0-2]$")


def strip_stress(phone: str) -> str:
    """Remove a trailing CMUdict stress digit: "AH0" -> "AH" (idempotent)."""
    return _STRESS_RE.sub("", phone)


# --- CMUdict loading ---------------------------------------------------------
def _ensure_cmudict_resource() -> None:
    """Download the ~1 MB cmudict corpus once, quietly, if it is absent."""
    import nltk

    try:
        nltk.data.find("corpora/cmudict")
    except LookupError:
        nltk.download("cmudict", quiet=True)


@lru_cache(maxsize=1)
def load_cmudict() -> dict[str, list[list[str]]]:
    """Lowercase word -> list of stress-marked pronunciations, cached in memory."""
    _ensure_cmudict_resource()
    from nltk.corpus import cmudict

    return cmudict.dict()


def _lookup(word: str, cmudict: dict[str, list[list[str]]] | None) -> list[str] | None:
    """First stress-stripped pronunciation of ``word``, or None when unavailable."""
    table = load_cmudict() if cmudict is None else cmudict
    entries = table.get(word)
    if not entries:
        return None
    phones = [strip_stress(p) for p in entries[0]]
    phones = [p for p in phones if p in PHONE_INDEX]
    return phones or None


# --- Grapheme-to-phoneme fallback -------------------------------------------
_VOWELS = frozenset("aeiou")

# Multi-letter rules, longest match wins at each position.
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ough", ("AO",)),
    ("augh", ("AO",)),
    ("eigh", ("EY",)),
    ("cious", ("SH", "AH", "S")),
    ("tious", ("SH", "AH", "S")),
    ("tion", ("SH", "AH", "N")),
    ("sion", ("ZH", "AH", "N")),
    ("ture", ("CH", "ER")),
    ("igh", ("AY",)),
    ("tch", ("CH",)),
    ("sch", ("S", "K")),
    ("dge", ("JH",)),
    ("ck", ("K",)),
    ("ch", ("CH",)),
    ("sh", ("SH",)),
    ("th", ("TH",)),
    ("ph", ("F",)),
    ("wh", ("W",)),
    ("gh", ("",)),
    ("ng", ("NG",)),
    ("qu", ("K", "W")),
    ("ee", ("IY",)),
    ("ea", ("IY",)),
    ("oo", ("UW",)),
    ("ou", ("AW",)),
    ("ow", ("OW",)),
    ("oa", ("OW",)),
    ("oi", ("OY",)),
    ("oy", ("OY",)),
    ("ai", ("EY",)),
    ("ay", ("EY",)),
    ("au", ("AO",)),
    ("aw", ("AO",)),
    ("ei", ("EY",)),
    ("ie", ("IY",)),
    ("ue", ("UW",)),
    ("ui", ("UW",)),
)

_SINGLE: dict[str, tuple[str, ...]] = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",),
    "f": ("F",), "g": ("G",), "h": ("HH",), "i": ("IH",), "j": ("JH",),
    "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",), "o": ("AA",),
    "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",),
    "u": ("AH",), "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("IH",),
    "z": ("Z",),
}

_R_CONTROLLED: dict[str, tuple[str, ...]] = {
    "ar": ("AA", "R"),
    "er": ("ER",),
    "ir": ("ER",),
    "or": ("AO", "R"),
    "ur": ("ER",),
}


def _letters(word: str) -> str:
    """US-normalised, dash/apostrophe-free lowercase letters of ``word``."""
    return "".join(ch for ch in "".join(normalise_en(word).split()) if "a" <= ch <= "z")


def _preprocess(word: str) -> str:
    """Apply word-edge letter rules: silent onset consonants and silent final e."""
    if word.startswith("kn"):
        word = "n" + word[2:]
    elif word.startswith("wr"):
        word = "r" + word[2:]
    elif word.startswith("ps"):
        word = "s" + word[2:]
    if word.endswith("mb") and len(word) > 2:
        word = word[:-1]
    # "make" -> "mak", but "the"/"see"/"pie"/"blue" keep their final e.
    if len(word) >= 3 and word.endswith("e") and any(ch in _VOWELS for ch in word[:-2]):
        word = word[:-1]
    return word


def g2p(word: str) -> list[str]:
    """Deterministic letter-rule phones for an OOV word; always non-empty and in PHONE_INDEX."""
    spelling = _preprocess(_letters(word))
    if not spelling:
        return ["SIL"]

    phones: list[str] = []
    i = 0
    while i < len(spelling):
        matched = None
        for pattern, expansion in _RULES:
            if spelling.startswith(pattern, i):
                matched = (pattern, expansion)
                break
        if matched is not None:
            phones.extend(matched[1])
            i += len(matched[0])
            continue

        ch = spelling[i]
        nxt = spelling[i + 1] if i + 1 < len(spelling) else ""
        if ch in _VOWELS and nxt == "r" and (
            i + 2 >= len(spelling) or spelling[i + 2] not in _VOWELS
        ):
            phones.extend(_R_CONTROLLED[ch + "r"])
            i += 2
        elif ch == "c" and nxt in ("e", "i", "y"):
            phones.append("S")
            i += 1
        elif ch == "g" and nxt in ("e", "i", "y"):
            phones.append("JH")
            i += 1
        elif ch == "y":
            phones.append("Y" if i == 0 else "IH")
            i += 1
        else:
            phones.extend(_SINGLE[ch])
            i += 1

    phones = [p for p in phones if p in PHONE_INDEX]
    return phones or ["SIL"]


# --- Public lexicon ----------------------------------------------------------
def word_phones(word: str, cmudict: dict[str, list[list[str]]] | None = None) -> list[str]:
    """US-normalised word -> stress-free phones from CMUdict, else g2p(); never empty."""
    key = normalise_en(word)
    if not key:
        return ["SIL"]
    phones = _lookup(key, cmudict)
    if phones is not None:
        return phones
    return g2p(key)


def build_lexicon(words: Iterable[str]) -> dict[str, list[str]]:
    """Map every distinct normalised word to its phone list (CMUdict first, g2p on miss)."""
    table = load_cmudict()
    lexicon: dict[str, list[str]] = {}
    for word in words:
        key = normalise_en(word)
        if key and key not in lexicon:
            lexicon[key] = word_phones(key, table)
    return lexicon


def lexicon_stats(words: list[str]) -> dict:
    """Counts over distinct normalised words: dict with n_words, cmudict_hits, g2p_used,
    oov_rate and phone_inventory (sorted phones actually produced)."""
    table = load_cmudict()
    entries: dict[str, list[str]] = {}
    hits = 0
    for word in words:
        key = normalise_en(word)
        if not key or key in entries:
            continue
        phones = _lookup(key, table)
        if phones is None:
            phones = g2p(key)
        else:
            hits += 1
        entries[key] = phones

    n_words = len(entries)
    g2p_used = n_words - hits
    inventory = sorted({p for phones in entries.values() for p in phones})
    return {
        "n_words": n_words,
        "cmudict_hits": hits,
        "g2p_used": g2p_used,
        "oov_rate": (g2p_used / n_words) if n_words else 0.0,
        "phone_inventory": inventory,
    }
