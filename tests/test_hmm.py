"""Tests for src/hmm.py. Fixed seeds; brute-force path enumeration as the oracle."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import entropy as scipy_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hmm import (  # noqa: E402
    forward_backward,
    log_backward,
    log_forward,
    state_entropy,
    viterbi,
)

SELF = float(np.log(0.7))
NEXT = float(np.log(0.3))


def _random_logB(T, S, seed):
    rng = np.random.default_rng(seed)
    return np.log(rng.dirichlet(np.ones(S), size=T))


def _default_start(S):
    s = np.full(S, -np.inf)
    s[0] = 0.0
    return s


def _enumerate_paths(T, S, start_log):
    """All monotone lattice paths allowed by start_log, as tuples of states."""
    paths: list[tuple[int, ...]] = []

    def rec(t, prev, acc):
        if t == T:
            paths.append(tuple(acc))
            return
        if prev is None:
            for s in range(S):
                if start_log[s] > -np.inf:
                    rec(t + 1, s, acc + [s])
        else:
            for s in (prev, prev + 1):
                if s < S:
                    rec(t + 1, s, acc + [s])

    rec(0, None, [])
    return paths


def _path_score(path, logB, self_log, next_log, start_log):
    score = start_log[path[0]] + logB[0, path[0]]
    for t in range(1, len(path)):
        trans = self_log if path[t] == path[t - 1] else next_log
        score += trans + logB[t, path[t]]
    return score


def _brute_force(logB, self_log, next_log, start_log):
    """Exact forward likelihood, gamma, xi_sum and best path by enumeration."""
    T, S = logB.shape
    paths = _enumerate_paths(T, S, start_log)
    assert paths, "no path is feasible"
    scores = np.array([_path_score(p, logB, self_log, next_log, start_log)
                       for p in paths])
    ll = float(logsumexp(scores))
    post = np.exp(scores - ll)

    gamma = np.zeros((T, S))
    for p, w in zip(paths, post):
        for t in range(T):
            gamma[t, p[t]] += w

    xi = np.zeros((max(S - 1, 0), 2))
    for p, w in zip(paths, post):
        for t in range(T - 1):
            if p[t] == p[t + 1] and p[t] < S - 1:
                xi[p[t], 0] += w
            elif p[t] + 1 == p[t + 1]:
                xi[p[t], 1] += w

    best = int(np.argmax(scores))
    return ll, gamma, xi, scores[best], np.array(paths[best], dtype=np.int64)


def _check_path(path, T, S, start_log):
    assert path.shape == (T,)
    assert path.dtype == np.int64
    assert np.all((path >= 0) & (path < S))
    assert start_log[path[0]] > -np.inf
    steps = np.diff(path)
    assert np.all((steps == 0) | (steps == 1)), steps


# ------------------------------------------------------ forward / backward

def test_forward_and_backward_likelihood_agree():
    T, S = 50, 6
    logB = _random_logB(T, S, seed=0)
    start = _default_start(S)

    alpha = log_forward(logB, SELF, NEXT)
    beta = log_backward(logB, SELF, NEXT)
    ll_f = float(logsumexp(alpha[-1]))
    ll_b = float(logsumexp(start + logB[0] + beta[0]))
    ll_ll, _, _ = forward_backward(logB, SELF, NEXT)

    assert alpha.shape == (T, S) and beta.shape == (T, S)
    assert abs(ll_f - ll_b) <= 1e-6 * abs(ll_f), (ll_f, ll_b)
    assert abs(ll_f - ll_ll) <= 1e-9 * abs(ll_f)
    assert not np.any(np.isnan(alpha)) and not np.any(np.isnan(beta))
    # states beyond frame index t are unreachable, everything else is finite
    for t in range(min(T, 8)):
        assert np.all(np.isfinite(alpha[t, :t + 1]))
        assert np.all(alpha[t, t + 1:] == -np.inf)
    assert np.all(np.isfinite(alpha[T - 1]))


def test_forward_backward_relative_error_on_random_lattices():
    worst = 0.0
    for seed in range(5):
        T, S = 50, 6
        logB = _random_logB(T, S, seed=seed)
        start = _default_start(S)
        ll_f = float(logsumexp(log_forward(logB, SELF, NEXT)[-1]))
        ll_b = float(logsumexp(start + logB[0] + log_backward(logB, SELF, NEXT)[0]))
        worst = max(worst, abs(ll_f - ll_b) / abs(ll_f))
    assert worst <= 1e-6, worst


def test_alpha_first_frame_and_beta_last_frame_boundaries():
    T, S = 7, 4
    logB = _random_logB(T, S, seed=2)
    start = _default_start(S)
    alpha = log_forward(logB, SELF, NEXT)
    beta = log_backward(logB, SELF, NEXT)
    assert np.array_equal(alpha[0], start + logB[0])
    assert np.all(beta[-1] == 0.0)


def test_forward_matches_brute_force():
    for (T, S, seed) in ((5, 3, 0), (6, 3, 1), (7, 4, 2), (10, 5, 19)):
        logB = _random_logB(T, S, seed=seed)
        start = _default_start(S)
        ll_bf, gamma_bf, xi_bf, _, _ = _brute_force(logB, SELF, NEXT, start)
        ll, gamma, xi = forward_backward(logB, SELF, NEXT, start)
        assert abs(ll - ll_bf) <= 1e-10 * abs(ll_bf)
        assert np.allclose(gamma, gamma_bf, atol=1e-10)
        assert np.allclose(xi, xi_bf, atol=1e-10)


def test_xi_sum_matches_brute_force_with_custom_start():
    T, S = 6, 4
    logB = _random_logB(T, S, seed=3)
    start = np.array([-np.inf, 0.0, -np.inf, -np.inf])
    ll_bf, gamma_bf, xi_bf, _, _ = _brute_force(logB, SELF, NEXT, start)
    ll, gamma, xi = forward_backward(logB, SELF, NEXT, start)
    assert abs(ll - ll_bf) <= 1e-10 * abs(ll_bf)
    assert np.allclose(gamma, gamma_bf, atol=1e-10)
    assert np.allclose(xi, xi_bf, atol=1e-10)
    # paths must start in state 1, so states 0, 2, 3 are unreachable at t=0
    alpha = log_forward(logB, SELF, NEXT, start)
    assert np.array_equal(alpha[0] - logB[0], start)
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-9)


# ------------------------------------------------------------------ gamma

def test_gamma_rows_sum_to_one():
    T, S = 50, 6
    logB = _random_logB(T, S, seed=4)
    _, gamma, _ = forward_backward(logB, SELF, NEXT)
    assert gamma.shape == (T, S)
    assert np.all(gamma >= 0.0)
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-9)
    assert np.max(np.abs(gamma.sum(axis=1) - 1.0)) <= 1e-9


def test_xi_sum_row_sums_match_gamma_occupancy():
    T, S = 30, 5
    logB = _random_logB(T, S, seed=5)
    _, gamma, xi = forward_backward(logB, SELF, NEXT)
    assert xi.shape == (S - 1, 2)
    # every transition out of a non-final state at t < T-1 is recorded
    assert np.isclose(xi.sum(), gamma[:T - 1, :S - 1].sum(), atol=1e-9)
    assert np.allclose(xi.sum(axis=1), gamma[:T - 1, :S - 1].sum(axis=0), atol=1e-9)


def test_gamma_matches_alpha_beta_definition():
    T, S = 12, 4
    logB = _random_logB(T, S, seed=6)
    ll, gamma, _ = forward_backward(logB, SELF, NEXT)
    alpha = log_forward(logB, SELF, NEXT)
    beta = log_backward(logB, SELF, NEXT)
    log_ref = alpha + beta - ll
    reachable = np.isfinite(log_ref)
    assert reachable.any()
    assert np.allclose(gamma[reachable], np.exp(log_ref[reachable]), atol=1e-12)
    assert np.all(gamma[~reachable] == 0.0)


# --------------------------------------------------------------- degenerate

def test_single_state_equals_sum_of_emissions():
    T, S = 20, 1
    logB = _random_logB(T, S, seed=7)
    ll, gamma, xi = forward_backward(logB, SELF, NEXT)
    assert np.isclose(ll, logB[:, 0].sum(), atol=1e-12)
    assert np.allclose(gamma, 1.0, atol=1e-15)
    assert xi.shape == (0, 2)

    score, path = viterbi(logB, SELF, NEXT)
    assert np.isclose(score, logB[:, 0].sum(), atol=1e-12)
    assert np.array_equal(path, np.zeros(T, dtype=np.int64))


def test_single_frame():
    T, S = 1, 4
    logB = _random_logB(T, S, seed=8)
    ll, gamma, xi = forward_backward(logB, SELF, NEXT)
    assert np.isclose(ll, logB[0, 0], atol=1e-14)
    assert xi.shape == (S - 1, 2)
    assert np.allclose(xi, 0.0)
    assert np.allclose(gamma[0], np.array([1.0, 0.0, 0.0, 0.0]))
    score, path = viterbi(logB, SELF, NEXT)
    assert np.isclose(score, logB[0, 0])
    assert np.array_equal(path, np.array([0]))


def test_negative_infinity_emissions_are_handled():
    T, S = 15, 4
    logB = _random_logB(T, S, seed=9)
    logB[3, 2] = -np.inf
    logB[4, 2] = -np.inf
    logB[10, 3] = -np.inf

    alpha = log_forward(logB, SELF, NEXT)
    beta = log_backward(logB, SELF, NEXT)
    ll, gamma, xi = forward_backward(logB, SELF, NEXT)
    score, path = viterbi(logB, SELF, NEXT)

    assert not np.any(np.isnan(alpha)) and not np.any(np.isnan(beta))
    assert np.isfinite(ll)
    assert not np.any(np.isnan(gamma))
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-9)
    assert np.all(np.isfinite(xi))
    assert abs(gamma[3, 2]) < 1e-12
    assert abs(gamma[10, 3]) < 1e-12
    _check_path(path, T, S, _default_start(S))
    assert np.isfinite(score) and score <= ll + 1e-12


# ------------------------------------------------------------------ viterbi

def test_viterbi_score_never_exceeds_forward_loglik():
    for seed in range(5):
        T, S = 50, 6
        logB = _random_logB(T, S, seed=seed)
        ll, _, _ = forward_backward(logB, SELF, NEXT)
        score, path = viterbi(logB, SELF, NEXT)
        assert score <= ll + 1e-12, (score, ll)
        _check_path(path, T, S, _default_start(S))


def test_viterbi_path_score_is_consistent_with_its_returned_score():
    T, S = 25, 5
    logB = _random_logB(T, S, seed=10)
    start = _default_start(S)
    score, path = viterbi(logB, SELF, NEXT)
    recomputed = _path_score(tuple(int(s) for s in path), logB, SELF, NEXT, start)
    assert np.isclose(score, recomputed, atol=1e-11)


def test_viterbi_matches_brute_force_best_path():
    for (T, S, seed) in ((5, 3, 11), (6, 3, 12), (6, 4, 13)):
        logB = _random_logB(T, S, seed=seed)
        start = _default_start(S)
        _, _, _, best_score, best_path = _brute_force(logB, SELF, NEXT, start)
        score, path = viterbi(logB, SELF, NEXT, start)
        assert np.isclose(score, best_score, atol=1e-11)
        assert np.isclose(_path_score(tuple(int(s) for s in path), logB, SELF,
                                      NEXT, start), best_score, atol=1e-11)
        _check_path(path, T, S, start)
        assert len(path) == T and best_path.shape == (T,)


def test_viterbi_respects_custom_start():
    T, S = 8, 4
    logB = _random_logB(T, S, seed=14)
    start = np.array([-np.inf, -np.inf, 0.0, -np.inf])
    score, path = viterbi(logB, SELF, NEXT, start)
    _check_path(path, T, S, start)
    assert path[0] >= 2
    ll, _, _ = forward_backward(logB, SELF, NEXT, start)
    assert score <= ll + 1e-12


def test_all_paths_blocked_returns_minus_infinity():
    T, S = 4, 3
    logB = _random_logB(T, S, seed=15)
    start = np.full(S, -np.inf)
    ll, gamma, xi = forward_backward(logB, SELF, NEXT, start)
    assert ll == -np.inf
    assert xi.shape == (S - 1, 2)
    with np.errstate(invalid="ignore"):
        score, _ = viterbi(logB, SELF, NEXT, start)
    assert score == -np.inf


# ------------------------------------------------------------------ entropy

def test_state_entropy_extremes_and_reference():
    S = 5
    uniform = np.full((3, S), 1.0 / S)
    assert np.allclose(state_entropy(uniform), np.log(S), atol=1e-14)

    onehot = np.zeros((2, S))
    onehot[0, 0] = 1.0
    onehot[1, 3] = 1.0
    assert np.allclose(state_entropy(onehot), 0.0, atol=1e-15)

    rng = np.random.default_rng(16)
    gamma = rng.dirichlet(np.ones(S), size=10)
    assert np.allclose(state_entropy(gamma), scipy_entropy(gamma, axis=1), atol=1e-12)
    assert state_entropy(gamma).shape == (10,)


def test_state_entropy_zero_probabilities_do_not_produce_nan():
    gamma = np.array([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
    out = state_entropy(gamma)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, [0.0, np.log(2.0)], atol=1e-15)


def test_state_entropy_matches_gamma_from_forward_backward():
    T, S = 15, 4
    logB = _random_logB(T, S, seed=17)
    _, gamma, _ = forward_backward(logB, SELF, NEXT)
    ent = state_entropy(gamma)
    assert ent.shape == (T,)
    assert np.all(ent >= 0.0)
    assert np.all(ent <= np.log(S) + 1e-12)


# --------------------------------------------------------------- validation

def test_input_validation():
    logB = _random_logB(5, 3, seed=18)
    with pytest.raises(ValueError):
        log_forward(logB[:, 0], SELF, NEXT)
    with pytest.raises(ValueError):
        log_forward(np.zeros((0, 3)), SELF, NEXT)
    with pytest.raises(ValueError):
        log_forward(logB, 0.5, NEXT)          # positive "log" probability
    with pytest.raises(ValueError):
        log_forward(logB, SELF, NEXT, start_log=np.zeros(2))
    with pytest.raises(ValueError):
        state_entropy(np.zeros(4))
    bad = logB.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        log_forward(bad, SELF, NEXT)
