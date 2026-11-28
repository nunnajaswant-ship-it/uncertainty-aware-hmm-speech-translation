"""Tests for src/align.py: IBM1, HMM alignment, Viterbi and symmetrisation.

No real data is touched.  Every random draw uses a fixed seed, and the HMM
forward recursion is checked against exhaustive enumeration of all alignments.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.align import (  # noqa: E402
    HMMAligner,
    NULL_WORD,
    _HMMPair,
    _hmm_emissions,
    _hmm_forward,
    _hmm_transition,
    symmetrise,
    train_ibm1,
    viterbi_ibm1,
)

# A small corpus with repeated function words, so EM has something to learn.
TOY_PAIRS = [
    (["the", "cat", "sat", "on", "the", "mat"],
     ["die", "katze", "sass", "auf", "der", "matte"]),
    (["the", "dog", "sat", "on", "the", "mat"],
     ["der", "hund", "sass", "auf", "der", "matte"]),
    (["a", "cat", "sat", "on", "a", "mat"],
     ["eine", "katze", "sass", "auf", "einer", "matte"]),
    (["the", "bird", "sat", "on", "the", "mat"],
     ["der", "vogel", "sass", "auf", "der", "matte"]),
    (["the", "cat", "slept", "on", "the", "mat"],
     ["die", "katze", "schlief", "auf", "der", "matte"]),
    (["a", "dog", "slept", "on", "a", "mat"],
     ["ein", "hund", "schlief", "auf", "einer", "matte"]),
]

# Identical sequences plus singleton pairs: the singletons pin the lexical
# identity, which makes the diagonal the unique Viterbi optimum.
IDENTICAL_PAIRS = [(["w%d" % i], ["w%d" % i]) for i in range(8)] + [
    (["w0", "w1", "w2"], ["w0", "w1", "w2"]),
    (["w3", "w4", "w5", "w6"], ["w3", "w4", "w5", "w6"]),
]


@pytest.fixture(scope="module")
def toy_models():
    t, ibm_hist = train_ibm1(TOY_PAIRS, n_iter=5)
    aligner = HMMAligner(p0=0.2)
    hmm_hist = aligner.fit(TOY_PAIRS, t, n_iter=5)
    return t, ibm_hist, aligner, hmm_hist


@pytest.fixture(scope="module")
def identical_models():
    t, _ = train_ibm1(IDENTICAL_PAIRS, n_iter=5)
    aligner = HMMAligner(p0=0.2)
    aligner.fit(IDENTICAL_PAIRS, t, n_iter=5)
    return t, aligner


def _random_t_table(e_words, f_words, seed=13):
    """A proper t(f|e) table over NULL + e_words and the given target words."""
    rng = np.random.default_rng(seed)
    source = [NULL_WORD, *e_words]
    probs = rng.dirichlet(np.ones(len(f_words)), size=len(source))
    return {
        (fw, ew): float(probs[i, k])
        for i, ew in enumerate(source)
        for k, fw in enumerate(f_words)
    }


def _bruteforce_loglik(e, f, t, c_log, offset, p0):
    """Sum p(f, a | e) over every alignment a, in log space."""
    if not f:
        return 0.0
    pair = _HMMPair(e, f)
    log_t = HMMAligner._log_table_from_probs(t)
    log_b = _hmm_emissions(pair, log_t)
    log_trans, _ = _hmm_transition(len(e), c_log, offset, p0)
    init = log_trans[0]

    total = -np.inf
    for path in itertools.product(range(len(e) + 1), repeat=len(f)):
        lp = float(init[path[0]] + log_b[0, path[0]])
        for j in range(1, len(f)):
            lp += float(log_trans[path[j - 1], path[j]] + log_b[j, path[j]])
        total = float(np.logaddexp(total, lp))
    return total


def test_viterbi_length_and_range(toy_models):
    t, _ibm_hist, aligner, _hmm_hist = toy_models
    cases = [
        (["s0", "s1", "s2"], ["t0", "t1"]),
        ([], ["t0"]),
        (["s0"], []),
        (["s0", "s1", "s2", "s3"], ["t0", "t1", "t2"]),
        (["s0", "s1"], ["t0", "t1", "t2", "t3"]),
    ]
    for e, f in cases:
        for path in (viterbi_ibm1(e, f, t), aligner.viterbi(e, f)):
            assert len(path) == len(f)
            assert all(-1 <= i < len(e) for i in path), (e, f, path)


def test_ibm1_loglik_monotone(toy_models):
    _t, history, _aligner, _hmm_hist = toy_models
    assert len(history) == 6  # initial model + five M-steps
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-9), diffs


def test_hmm_loglik_monotone(toy_models):
    _t, _ibm_hist, _aligner, history = toy_models
    assert len(history) == 6
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-9), diffs


def test_forward_matches_bruteforce():
    e_words = ["e0", "e1", "e2", "e3"]
    f_words = ["f0", "f1", "f2", "f3"]
    t = _random_t_table(e_words, f_words, seed=13)
    offset = 4
    d = np.arange(-offset, offset + 1)
    c = np.exp(-np.abs(d))
    c /= c.sum()
    c_log = np.log(c)

    for e, f in [
        ([], ["f0", "f1"]),
        (["e0"], ["f0", "f1", "f2"]),
        (["e0", "e1"], ["f0", "f1"]),
        (["e0", "e1", "e2"], ["f0", "f1", "f2", "f3"]),
        (e_words, ["f0", "f1", "f2", "f3"]),
    ]:
        pair = _HMMPair(e, f)
        log_t = HMMAligner._log_table_from_probs(t)
        log_b = _hmm_emissions(pair, log_t)
        log_trans, _ = _hmm_transition(len(e), c_log, offset, p0=0.2)
        init = log_trans[0]
        ll, _alpha = _hmm_forward(log_b, log_trans, init)
        brute = _bruteforce_loglik(e, f, t, c_log, offset, p0=0.2)
        assert abs(ll - brute) <= 1e-10, (e, f, ll, brute)


def test_symmetrise_intersection_is_subset_of_union():
    fwd = [0, 1, -1]
    bwd = [0, -1, 1]
    inter = set(symmetrise(fwd, bwd, "intersection"))
    union = set(symmetrise(fwd, bwd, "union"))
    assert inter <= union
    assert inter == {(1, 1)}
    assert union == {(1, 1), (2, 2), (3, 2)}
    with pytest.raises(ValueError):
        symmetrise(fwd, bwd, "refined")


def test_identical_corpus_aligns_to_diagonal(identical_models):
    t, aligner = identical_models
    for e, f in [
        (["w0", "w1", "w2"], ["w0", "w1", "w2"]),
        (["w3", "w4", "w5", "w6"], ["w3", "w4", "w5", "w6"]),
        (["w7"], ["w7"]),
    ]:
        diagonal = list(range(len(f)))
        assert viterbi_ibm1(e, f, t) == diagonal
        assert aligner.viterbi(e, f) == diagonal


def test_oov_target_aligns_to_null(identical_models):
    t, aligner = identical_models
    e = ["w0", "w1", "w2"]
    f = ["w0", "w1", "w2", "never_seen_token"]
    assert viterbi_ibm1(e, f, t)[-1] == -1
    assert aligner.viterbi(e, f)[-1] == -1


def test_symmetrise_drops_null_and_is_one_based():
    # fwd: j0 -> source 0, j1 -> source 1, j2 -> NULL
    # bwd: i0 -> target 0, i1 -> NULL, i2 -> target 1
    fwd = [0, 1, -1]
    bwd = [0, -1, 1]
    union = symmetrise(fwd, bwd, "union")
    intersection = symmetrise(fwd, bwd, "intersection")

    assert union == [(1, 1), (2, 2), (3, 2)]
    assert intersection == [(1, 1)]
    for pair in union + intersection:
        assert len(pair) == 2
        src, tgt = pair
        assert 1 <= src <= len(bwd)   # bwd length is the source sentence length
        assert 1 <= tgt <= len(fwd)   # fwd length is the target sentence length
        assert src != 0 and tgt != 0  # no 0-based/NULL sentinel leaked through

    assert symmetrise([-1, -1], [-1]) == []
