"""Text normalisation for English and German.

This is the single authority for how raw CoVoST-2 text becomes word tokens. Every
consumer (lexicon, LM, evaluation) must go through these functions, otherwise the
train/score token distributions drift apart and WER stops meaning anything.

Design rules, in order of application:

1. NFKC + Unicode quote/dash folding, then lowercase.
2. Split on anything that is not a letter, digit or in-word apostrophe.
3. English only: explicit British -> US spelling table (whole word, no heuristics).
4. Apostrophes are kept only inside a word ("don't"), never at its edges.
5. Umlauts and sharp s survive on the German side; they do not on the English side.

Public API is frozen in docs/CONTRACTS.md.
"""
from __future__ import annotations

import re
import unicodedata

__all__ = [
    "BRITISH_TO_US",
    "normalise_en",
    "normalise_de",
    "tokenise_en",
    "tokenise_de",
    "is_usable",
]

# --- British -> US spellings -------------------------------------------------
# Deliberately an explicit word table. A suffix heuristic ("-our" -> "-or") would
# corrupt four/hour/tour/your and "-ise" -> "-ize" would corrupt precise/wise.
BRITISH_TO_US: dict[str, str] = {
    # required by the contract
    "colour": "color",
    "honour": "honor",
    "behaviour": "behavior",
    "favourite": "favorite",
    "neighbourhood": "neighborhood",
    "criticised": "criticized",
    "programme": "program",
    "maths": "math",
    # inflections of the above
    "colours": "colors",
    "coloured": "colored",
    "colouring": "coloring",
    "colourful": "colorful",
    "honours": "honors",
    "honoured": "honored",
    "honourable": "honorable",
    "behaviours": "behaviors",
    "behavioural": "behavioral",
    "favourites": "favorites",
    "neighbourhoods": "neighborhoods",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "criticise": "criticize",
    "criticises": "criticizes",
    "criticising": "criticizing",
    "programmes": "programs",
    # other frequent mismatches in speech corpora
    "centre": "center",
    "centres": "centers",
    "theatre": "theater",
    "metre": "meter",
    "metres": "meters",
    "litre": "liter",
    "litres": "liters",
    "flavour": "flavor",
    "flavours": "flavors",
    "labour": "labor",
    "labours": "labors",
    "favour": "favor",
    "favours": "favors",
    "harbour": "harbor",
    "rumour": "rumor",
    "humour": "humor",
    "realise": "realize",
    "realised": "realized",
    "realises": "realizes",
    "organise": "organize",
    "organised": "organized",
    "organisation": "organization",
    "organisations": "organizations",
    "recognise": "recognize",
    "recognised": "recognized",
    "apologise": "apologize",
    "emphasise": "emphasize",
    "summarise": "summarize",
    "optimise": "optimize",
    "analyse": "analyze",
    "analysed": "analyzed",
    "practise": "practice",
    "defence": "defense",
    "licence": "license",
    "travelling": "traveling",
    "travelled": "traveled",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "grey": "gray",
    "aluminium": "aluminum",
    "catalogue": "catalog",
    "dialogue": "dialog",
}

# --- Character preparation ---------------------------------------------------
# Typographic variants are folded to ASCII before tokenisation so that "don’t",
# "don`t" and "don't" all produce the same token.
_CHAR_MAP = {
    ord("\u2018"): "'",  # left single quote
    ord("\u2019"): "'",  # right single quote / apostrophe
    ord("\u02bc"): "'",  # modifier letter apostrophe
    ord("\u2032"): "'",  # prime
    ord("\u0060"): "'",  # grave accent
    ord("\u00b4"): "'",  # acute accent
    ord("\u201c"): '"',
    ord("\u201d"): '"',
    ord("\u2010"): " ",  # hyphen variants -> word break
    ord("\u2011"): " ",
    ord("\u2012"): " ",
    ord("\u2013"): " ",
    ord("\u2014"): " ",
    ord("\u2015"): " ",
    ord("\u2212"): " ",
    ord("\u2026"): " ",  # ellipsis
    ord("\u00ad"): "",   # soft hyphen
}

_EN_NON_WORD = re.compile(r"[^a-z0-9']+")
_DE_NON_WORD = re.compile(r"[^a-z0-9\u00e4\u00f6\u00fc\u00df']+")


def _prepare(s: str) -> str:
    """NFKC + quote folding + lowercase; non-str input becomes the empty string."""
    if not isinstance(s, str):
        return ""
    return unicodedata.normalize("NFKC", s).translate(_CHAR_MAP).lower()


def _tokens(text: str, separator: re.Pattern[str]) -> list[str]:
    """Split prepared text, drop edge apostrophes and empty tokens."""
    tokens = []
    for raw in separator.sub(" ", text).split():
        tok = raw.strip("'")
        if tok and any(ch.isalnum() for ch in tok):
            tokens.append(tok)
    return tokens


def normalise_en(s: str) -> str:
    """English text -> lowercase space-separated tokens with British spellings mapped to US."""
    tokens = _tokens(_prepare(s), _EN_NON_WORD)
    return " ".join(BRITISH_TO_US.get(tok, tok) for tok in tokens)


def normalise_de(s: str) -> str:
    """German text -> lowercase space-separated tokens keeping a/o/u-umlaut and sharp s."""
    return " ".join(_tokens(_prepare(s), _DE_NON_WORD))


def tokenise_en(s: str) -> list[str]:
    """English text -> list of normalised word tokens (never empty strings)."""
    return normalise_en(s).split()


def tokenise_de(s: str) -> list[str]:
    """German text -> list of normalised word tokens (never empty strings)."""
    return normalise_de(s).split()


def _has_alpha(tokens: list[str]) -> bool:
    """True when at least one token contains an alphabetic character."""
    return any(ch.isalpha() for tok in tokens for ch in tok)


def is_usable(sentence: str, translation: str) -> bool:
    """Filter rule: False when either side has no alphabetic token after normalisation."""
    return _has_alpha(tokenise_en(sentence)) and _has_alpha(tokenise_de(translation))
