"""Contract tests for src/lm.py."""
import json
import math

import pytest

from src.lm import NgramLM

CORPUS = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "sat", "on", "the", "log"],
    ["a", "cat", "and", "a", "dog"],
    ["the", "cat", "on", "the", "mat", "mat"],
    ["the", "cat", "sat"],
]

BIGRAM_CONTEXTS = [(), ("the",), ("cat",), ("<s>",), ("on",), ("never", "seen")]
TRIGRAM_CONTEXTS = [(), ("the",), ("the", "cat"), ("<s>",), ("never", "seen", "here")]


@pytest.fixture(scope="module")
def lm() -> NgramLM:
    return NgramLM(order=2, discount=0.75).fit(CORPUS)


@pytest.fixture(scope="module")
def lm3() -> NgramLM:
    return NgramLM(order=3, discount=0.75).fit(CORPUS)


def _mass(model: NgramLM, ctx: tuple[str, ...]) -> float:
    """Total probability assigned to the vocabulary under one context."""
    return sum(math.exp(model.logprob(ctx, w)) for w in model.vocab)


# --------------------------------------------------------------- structure
def test_vocab_is_sorted_and_contains_markers(lm: NgramLM) -> None:
    assert lm.vocab == sorted(lm.vocab)
    assert len(lm.vocab) == len(set(lm.vocab))
    assert "<s>" in lm.vocab and "</s>" in lm.vocab and "<unk>" in lm.vocab
    assert "cat" in lm.vocab and "mat" in lm.vocab


def test_fit_returns_self_and_refit_replaces_statistics(lm: NgramLM) -> None:
    model = NgramLM(order=2)
    assert model.fit(CORPUS) is model
    assert math.isfinite(model.sentence_logprob(CORPUS[0]))
    first = model.logprob(("the",), "cat")
    model.fit([["zebra", "zebra"]])
    assert model.logprob(("the",), "cat") != first
    assert "cat" not in model.vocab


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        NgramLM(order=0)
    with pytest.raises(ValueError):
        NgramLM(discount=1.0)
    with pytest.raises(ValueError):
        NgramLM(discount=0.0)
    with pytest.raises(ValueError):
        NgramLM(discount=-0.1)


def test_unfitted_model_raises() -> None:
    with pytest.raises(RuntimeError):
        NgramLM().logprob(("the",), "cat")


# ----------------------------------------------------------- normalisation
@pytest.mark.parametrize("ctx", BIGRAM_CONTEXTS)
def test_bigram_probabilities_sum_to_one(lm: NgramLM, ctx: tuple[str, ...]) -> None:
    assert _mass(lm, ctx) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("ctx", TRIGRAM_CONTEXTS)
def test_trigram_probabilities_sum_to_one(lm3: NgramLM, ctx: tuple[str, ...]) -> None:
    assert _mass(lm3, ctx) == pytest.approx(1.0, abs=1e-6)


def test_all_probabilities_are_finite_and_positive(lm: NgramLM) -> None:
    for ctx in BIGRAM_CONTEXTS:
        for word in lm.vocab + ["zebra", "qqqq"]:
            value = lm.logprob(ctx, word)
            assert math.isfinite(value)
            assert value <= 0.0


# ----------------------------------------------------------------- backoff
def test_unseen_word_gets_unk_probability(lm: NgramLM) -> None:
    assert "zebra" not in lm.vocab
    p_unknown = lm.logprob(("the",), "zebra")
    assert math.isfinite(p_unknown)
    assert p_unknown == pytest.approx(lm.logprob(("the",), "<unk>"))
    assert math.exp(p_unknown) > 0.0


def test_unseen_context_backs_off_to_unigram(lm: NgramLM) -> None:
    for word in ("the", "cat", "zebra"):
        assert lm.logprob(("zebra",), word) == pytest.approx(lm.logprob((), word))


def test_context_longer_than_order_minus_one_is_truncated(lm: NgramLM) -> None:
    assert lm.logprob(("a", "the"), "cat") == pytest.approx(lm.logprob(("the",), "cat"))
    assert lm.logprob(("x", "y", "z"), "mat") == pytest.approx(lm.logprob(("z",), "mat"))


def test_longer_context_changes_prediction(lm3: NgramLM) -> None:
    trigram = lm3.logprob(("the", "cat"), "sat")
    bigram = lm3.logprob(("cat",), "sat")
    assert trigram != pytest.approx(bigram)


def test_min_count_folds_singletons_into_unk() -> None:
    model = NgramLM(order=2).fit(CORPUS, min_count=2)
    assert "log" not in model.vocab  # appears once
    assert model.logprob(("<s>",), "log") == pytest.approx(
        model.logprob(("<s>",), "<unk>")
    )
    assert all(math.isfinite(model.logprob(("<unk>",), w)) for w in model.vocab)
    assert _mass(model, ("<unk>",)) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------- sentence scoring
def test_sentence_logprob_matches_manual_sum(lm: NgramLM) -> None:
    words = ["the", "cat", "sat"]
    hist = ["<s>"] + words + ["</s>"]
    manual = sum(lm.logprob((hist[i - 1],), hist[i]) for i in range(1, len(hist)))
    assert lm.sentence_logprob(words) == pytest.approx(manual)


def test_sentence_logprob_prefers_observed_text(lm: NgramLM) -> None:
    natural = lm.sentence_logprob(["the", "cat", "sat", "on", "the", "mat"])
    scrambled = lm.sentence_logprob(["mat", "the", "on", "sat", "cat", "the"])
    assert natural > scrambled


def test_sentence_logprob_handles_empty_sentence(lm: NgramLM) -> None:
    value = lm.sentence_logprob([])
    assert math.isfinite(value)
    assert value == pytest.approx(math.log(lm.prob(("<s>",), "</s>")))


# ----------------------------------------------------------- persistence
def test_roundtrip_through_dict(lm: NgramLM) -> None:
    d = lm.to_dict()
    assert json.loads(json.dumps(d)) == d
    clone = NgramLM.from_dict(d)
    assert clone.vocab == lm.vocab
    assert clone.order == lm.order and clone.discount == lm.discount
    for ctx in BIGRAM_CONTEXTS:
        for word in lm.vocab + ["zebra"]:
            assert clone.logprob(ctx, word) == pytest.approx(lm.logprob(ctx, word))
    sentence = ["the", "cat", "on", "the", "mat"]
    assert clone.sentence_logprob(sentence) == pytest.approx(
        lm.sentence_logprob(sentence)
    )
    assert _mass(clone, ("the",)) == pytest.approx(1.0, abs=1e-6)


def test_roundtrip_preserves_trigram_model(lm3: NgramLM) -> None:
    clone = NgramLM.from_dict(lm3.to_dict())
    assert clone.logprob(("the", "cat"), "sat") == pytest.approx(
        lm3.logprob(("the", "cat"), "sat")
    )
    assert _mass(clone, ("the", "cat")) == pytest.approx(1.0, abs=1e-6)
