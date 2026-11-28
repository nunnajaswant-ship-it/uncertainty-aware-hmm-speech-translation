"""Tests for the lexicon-tree beam decoder.

The acoustic model here is synthetic and exact: each phone emits a fixed 39-dim vector with
unit variance, so the correct word sequence is known by construction.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.acoustic import AcousticModel
from src.decode import LexiconTree, decode

DIM = 39


def make_model(means: dict[str, float], states: int = 1) -> AcousticModel:
    phones = ["SIL"] + sorted(k for k in means if k != "SIL")
    m = AcousticModel(phones, states_per_phone=states, n_mixtures=1, dim=DIM, seed=0)
    m.set_transitions(0.5)
    for p, name in enumerate(phones):
        centre = means.get(name, 1e3 * (p + 1))
        for s in range(states):
            g = m.gmms[p][s]
            g.weights[:] = 1.0
            g.means[:] = centre
            g.variances[:] = 1.0
    return m


def frames(centres: list[float], repeat: int = 4) -> np.ndarray:
    rows = []
    for c in centres:
        rows.extend([np.full(DIM, c, dtype=np.float64)] * repeat)
    return np.asarray(rows)


@pytest.fixture()
def setup():
    model = make_model({"SIL": 50.0, "A": 0.0, "B": 5.0, "C": -5.0})
    lexicon = {"ab": ["A", "B"], "ba": ["B", "A"], "cab": ["C", "A", "B"]}
    tree = LexiconTree(lexicon, model)
    return model, lexicon, tree


def test_decodes_known_sequence(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0])                      # A then B
    out = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, gamma=0.0, beam=100)
    assert out["words"] == ["ab"], out


def test_decodes_reverse_sequence(setup):
    model, lexicon, tree = setup
    feats = frames([5.0, 0.0])                      # B then A
    out = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, gamma=0.0, beam=100)
    assert out["words"] == ["ba"], out


def test_decodes_three_phone_word(setup):
    model, lexicon, tree = setup
    feats = frames([-5.0, 0.0, 5.0])                # C, A, B
    out = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, gamma=0.0, beam=200)
    assert out["words"] == ["cab"], out


def test_wider_beam_never_scores_lower(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0, -5.0])
    narrow = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=2)
    wide = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=500)
    assert wide["score"] >= narrow["score"] - 1e-9


def test_empty_input_returns_empty(setup):
    model, lexicon, tree = setup
    out = decode(np.zeros((0, DIM)), model, tree, lm=None)
    assert out["words"] == []
    assert out["frames"] == 0


def test_language_model_changes_preference(setup):
    model, lexicon, tree = setup

    class BiasedLM:
        """Strongly prefers 'ba' over 'ab' after the sentence start."""
        def logprob(self, context, word):
            if word == "ba":
                return 0.0
            if word == "ab":
                return -20.0
            return -1.0

    # genuinely ambiguous audio: each frame sits exactly between A and B, so the two
    # pronunciations score identically and only the language model can break the tie
    feats = np.vstack([np.full(DIM, 2.5), np.full(DIM, 2.5)])
    acoustic_only = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200)
    with_lm = decode(feats, model, tree, lm=BiasedLM(), alpha=1.0, beta=1.0, beam=200)
    assert acoustic_only["words"] == ["ab"]
    assert with_lm["words"] == ["ba"], with_lm


def test_respects_max_words(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0, 0.0, 5.0])
    out = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200, max_words=1)
    assert len(out["words"]) <= 1


def test_frame_weight_identity_is_a_noop(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0])
    base = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200)
    same = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200,
                  frame_weight=np.ones(len(feats)))
    assert base["words"] == same["words"]
    assert abs(base["score"] - same["score"]) < 1e-9


def test_frame_weight_downweights_evidence(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0])
    full = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200)
    half = decode(feats, model, tree, lm=None, alpha=1.0, beta=0.0, beam=200,
                  frame_weight=np.full(len(feats), 0.5))
    # halving the acoustic evidence must change the score (it cannot be a no-op)
    assert half["score"] != full["score"]


def test_frame_weight_wrong_length_raises(setup):
    model, lexicon, tree = setup
    feats = frames([0.0, 5.0])
    with pytest.raises(ValueError):
        decode(feats, model, tree, lm=None, frame_weight=np.ones(len(feats) + 3))
