"""Contract tests for src/translate.py.

The German side is ASCII-transliterated ("schlaeft") except in the one test that
checks non-ASCII tokens survive untouched, so the suite is safe on any console
encoding.
"""
import math

import pytest

from src.lm import NgramLM
from src.translate import TranslationDecoder, build_table

LM_CORPUS = [
    ["die", "katze", "schlaeft", "auf", "dem", "sofa"],
    ["der", "hund", "schlaeft", "auf", "dem", "boden"],
    ["die", "katze", "ist", "muede"],
    ["der", "hund", "ist", "wach"],
    ["ich", "sehe", "die", "katze"],
    ["ich", "sehe", "den", "hund"],
]

TOY_TABLE = {
    "the": {"die": 0.8, "der": 0.2},
    "cat": {"katze": 0.9, "hund": 0.1},
    "sleeps": {"schlaeft": 0.85, "ist": 0.15},
    "dog": {"hund": 0.9, "katze": 0.1},
    "on": {"auf": 0.9, "unter": 0.1},
}

FIVE_WORDS = {
    "one": {"eins": 0.99, "zwei": 0.01},
    "two": {"zwei": 0.99, "eins": 0.01},
    "three": {"drei": 0.99, "vier": 0.01},
    "four": {"vier": 0.99, "drei": 0.01},
    "five": {"fuenf": 0.99, "sechs": 0.01},
}


@pytest.fixture(scope="module")
def lm() -> NgramLM:
    return NgramLM(order=2, discount=0.75).fit(LM_CORPUS)


@pytest.fixture(scope="module")
def decoder(lm: NgramLM) -> TranslationDecoder:
    return TranslationDecoder(TOY_TABLE, lm)


# ---------------------------------------------------------------- build_table
def test_cooccurrence_fallback_is_normalised_per_source_word() -> None:
    pairs = [(["the", "cat"], ["die", "katze"]), (["the", "cat"], ["die", "katze"])]
    table = build_table(pairs)
    assert sorted(table) == ["cat", "the"]
    for row in table.values():
        assert sum(row.values()) == pytest.approx(1.0)
    # identical multiplicities -> the two co-occurring words share the mass
    assert table["the"]["die"] == pytest.approx(0.5)
    assert table["the"]["katze"] == pytest.approx(0.5)


def test_align_fn_scores_only_aligned_pairs() -> None:
    pairs = [(["the", "cat"], ["die", "katze"])]
    table = build_table(pairs, align_fn=lambda e, f: [0, 1])
    assert table == {"the": {"die": pytest.approx(1.0)},
                     "cat": {"katze": pytest.approx(1.0)}}


def test_align_fn_null_links_are_ignored() -> None:
    pairs = [(["the", "cat"], ["die", "katze"])]
    table = build_table(pairs, align_fn=lambda e, f: [0, -1])
    assert table == {"the": {"die": pytest.approx(1.0)}}
    assert "cat" not in table


def test_align_fn_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_table([(["a", "b"], ["x", "y"])], align_fn=lambda e, f: [0])


def test_min_prob_prunes_and_renormalises() -> None:
    pairs = [(["a"], ["x"])] * 9 + [(["a"], ["y"])]
    raw = build_table(pairs, align_fn=lambda e, f: [0], min_prob=0.0)
    assert raw["a"]["y"] == pytest.approx(0.1)
    pruned = build_table(pairs, align_fn=lambda e, f: [0], min_prob=0.2)
    assert list(pruned["a"]) == ["x"]
    assert pruned["a"]["x"] == pytest.approx(1.0)


def test_build_table_rejects_negative_min_prob() -> None:
    with pytest.raises(ValueError):
        build_table([(["a"], ["b"])], min_prob=-1.0)


# ------------------------------------------------------------------ decoding
def test_toy_sentence_translates_in_source_order(decoder: TranslationDecoder) -> None:
    out = decoder.translate(["the", "cat", "sleeps"])
    assert out["words"] == ["die", "katze", "schlaeft"]
    assert math.isfinite(out["score"]) and out["score"] < 0.0
    assert out["expansions"] > 0


def test_lm_weight_flips_an_ambiguous_choice() -> None:
    # Equal lexical probability, so only the LM can break the tie.  "katze" is
    # twice as frequent as "hund" in this corpus, so the LM prefers it.
    model = NgramLM(order=2, discount=0.75).fit([
        ["die", "katze", "schmaust"],
        ["die", "katze", "schmaust"],
        ["der", "hund", "bellt"],
    ])
    table = {"cat": {"katze": 0.5, "hund": 0.5}}
    common = dict(null_penalty=-10.0)  # keep emission viable for every weight
    no_lm = TranslationDecoder(table, model, lm_weight=0.0, **common).translate(["cat"])
    strong_lm = TranslationDecoder(table, model, lm_weight=2.0, **common).translate(["cat"])
    # Without the LM the raw scores tie and the word tuple breaks it:
    # "hund" < "katze".
    assert no_lm["words"] == ["hund"]
    assert strong_lm["words"] == ["katze"], strong_lm
    # The high weight really did move the score, not just the tie-break order.
    assert strong_lm["score"] < no_lm["score"]


def test_unknown_source_word_is_skipped_not_hallucinated(decoder: TranslationDecoder) -> None:
    out = decoder.translate(["the", "zzz", "cat"])
    assert out["words"] == ["die", "katze"]


def test_unk_token_rows_are_never_emitted(decoder: TranslationDecoder) -> None:
    # A table row whose only entries are the unk token must not emit anything.
    table = {"cat": {"<unk>": 1.0}}
    out = TranslationDecoder(table, decoder.lm).translate(["cat"])
    assert out["words"] == []


def test_empty_source_returns_empty_output(lm: NgramLM) -> None:
    out = TranslationDecoder(TOY_TABLE, lm).translate([])
    assert out["words"] == []
    assert math.isfinite(out["score"])
    assert out["expansions"] == 0


def test_translate_batch_preserves_order(decoder: TranslationDecoder) -> None:
    sources = [["the", "cat", "sleeps"], ["dog"], ["zzz", "on"], ["cat"]]
    out = decoder.translate_batch(sources)
    assert [r["words"] for r in out] == [
        ["die", "katze", "schlaeft"],
        ["hund"],
        ["auf"],
        ["katze"],
    ]


def test_max_len_truncates_instead_of_looping(lm: NgramLM) -> None:
    source = ["one", "two", "three", "four", "five"]
    capped = TranslationDecoder(FIVE_WORDS, lm, max_len=2).translate(source)
    assert len(capped["words"]) == 2
    full = TranslationDecoder(FIVE_WORDS, lm, max_len=10).translate(source)
    assert len(full["words"]) == 5
    empty = TranslationDecoder(FIVE_WORDS, lm, max_len=0).translate(source)
    assert empty["words"] == []


def test_null_penalty_controls_emission(lm: NgramLM) -> None:
    # A very shallow penalty cannot pay for a low-probability word, so the
    # decoder prefers the empty output; a deep one forces emission.
    table = {"cat": {"katze": 1e-4, "hund": 1e-4}}
    shallow = TranslationDecoder(table, lm, null_penalty=-0.01).translate(["cat"])
    deep = TranslationDecoder(table, lm, null_penalty=-40.0).translate(["cat"])
    assert shallow["words"] == []
    assert len(deep["words"]) == 1


def test_length_norm_is_optional_and_documented(lm: NgramLM) -> None:
    source = ["the", "cat", "sleeps"]
    raw = TranslationDecoder(TOY_TABLE, lm).translate(source)
    normed = TranslationDecoder(TOY_TABLE, lm, length_norm=1.0).translate(source)
    assert raw["words"] == normed["words"] == ["die", "katze", "schlaeft"]
    # raw score is reported in both cases; normalisation only changes ranking
    assert raw["score"] == pytest.approx(normed["score"])


def test_decoding_is_deterministic(decoder: TranslationDecoder) -> None:
    first = decoder.translate(["the", "cat", "sleeps", "on", "the", "dog"])
    second = decoder.translate(["the", "cat", "sleeps", "on", "the", "dog"])
    assert first == second


def test_non_ascii_target_tokens_survive(lm: NgramLM) -> None:
    table = {"cat": {"müde": 1.0}}
    out = TranslationDecoder(table, lm).translate(["cat"])
    assert out["words"] == ["müde"]


def test_constructor_validation(lm: NgramLM) -> None:
    with pytest.raises(ValueError):
        TranslationDecoder(TOY_TABLE, lm, beam=0)
    with pytest.raises(ValueError):
        TranslationDecoder(TOY_TABLE, lm, max_len=-1)
    with pytest.raises(ValueError):
        TranslationDecoder(TOY_TABLE, lm, n_best=0)
    with pytest.raises(TypeError):
        TranslationDecoder(TOY_TABLE, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TranslationDecoder(TOY_TABLE, lm).translate("the cat")  # type: ignore[arg-type]
