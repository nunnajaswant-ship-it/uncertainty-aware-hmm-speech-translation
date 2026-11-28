"""Tests for src/gmm.py. Fixed seeds; every threshold is measured, not guessed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gmm import DiagonalGMM  # noqa: E402


def _manual_component_log_prob(x, w, mu, var):
    """Independent reference: log w_k - 0.5*sum_d(log(2*pi*var) + (x-mu)^2/var)."""
    quad = (np.log(2.0 * np.pi * var) + (x[None, :] - mu) ** 2 / var).sum(axis=1)
    return np.log(w) - 0.5 * quad


def _blobs(seed=11, n=200, centres=((-3.0, 0.3), (3.0, 0.3))):
    rng = np.random.default_rng(seed)
    parts = [rng.normal(m, s, size=(n, 1)) for m, s in centres]
    return np.vstack(parts), np.repeat(np.arange(len(centres)), n)


# --------------------------------------------------------------- construction

def test_shapes_and_initial_state():
    g = DiagonalGMM(n_components=3, dim=4, var_floor=1e-2, seed=5)
    assert g.weights.shape == (3,)
    assert g.means.shape == (3, 4)
    assert g.variances.shape == (3, 4)
    assert g.weights.dtype == np.float64 and g.means.dtype == np.float64
    assert np.isclose(g.weights.sum(), 1.0)
    assert np.all(g.variances >= 1e-2)
    assert g.var_floor == 1e-2 and g.seed == 5


@pytest.mark.parametrize("bad", [dict(n_components=0), dict(dim=0),
                                 dict(var_floor=0.0), dict(var_floor=-1.0)])
def test_constructor_rejects_bad_arguments(bad):
    kwargs = dict(n_components=2, dim=2)
    kwargs.update(bad)
    with pytest.raises(ValueError):
        DiagonalGMM(**kwargs)


# ------------------------------------------------------------------ densities

def test_component_log_prob_matches_reference_formula():
    rng = np.random.default_rng(0)
    K, D = 4, 5
    g = DiagonalGMM(K, D, var_floor=1e-3, seed=0)
    g.weights = rng.dirichlet(np.ones(K))
    g.means = rng.normal(size=(K, D))
    g.variances = rng.uniform(0.2, 2.0, size=(K, D))
    g._sync()
    x = rng.normal(size=D)

    got = g.component_log_prob(x)
    ref = _manual_component_log_prob(x, g.weights, g.means, g.variances)
    assert got.shape == (K,)
    assert np.allclose(got, ref, rtol=0.0, atol=1e-12)


def test_log_prob_equals_logsumexp_of_components():
    rng = np.random.default_rng(1)
    K, D, T = 5, 3, 17
    g = DiagonalGMM(K, D, seed=1)
    g.weights = rng.dirichlet(np.ones(K))
    g.means = rng.normal(size=(K, D))
    g.variances = rng.uniform(0.3, 1.5, size=(K, D))
    g._sync()
    X = rng.normal(size=(T, D))

    lp = g.log_prob(X)
    ref = logsumexp(np.stack([g.component_log_prob(x) for x in X], axis=0), axis=1)
    assert lp.shape == (T,)
    assert np.allclose(lp, ref, rtol=0.0, atol=1e-12)
    # 2-D component_log_prob agrees with the per-row form
    assert np.allclose(g.component_log_prob(X), np.stack([g.component_log_prob(x)
                                                          for x in X]), atol=1e-14)


def test_posteriors_rows_sum_to_one_and_consistent_with_log_prob():
    rng = np.random.default_rng(2)
    g = DiagonalGMM(6, 4, seed=2)
    g.weights = rng.dirichlet(np.ones(6))
    g.means = rng.normal(size=(6, 4))
    g.variances = rng.uniform(0.2, 1.8, size=(6, 4))
    g._sync()
    X = rng.normal(size=(40, 4))

    post = g.posteriors(X)
    assert post.shape == (40, 6)
    assert np.allclose(post.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(post >= 0.0)
    # log post = log w_k + log N(x; mu_k, var_k) - log_prob(x), componentwise
    per_component = (g._log_norm[None, :] - 0.5 * np.einsum(
        "tkd,kd->tk", (X[:, None, :] - g.means[None]) ** 2, g._inv_var)
        + np.log(g.weights)[None, :])
    assert np.allclose(np.log(post), per_component - g.log_prob(X)[:, None],
                       atol=1e-10)


def test_component_log_prob_rejects_wrong_dim():
    g = DiagonalGMM(2, 3, seed=0)
    with pytest.raises(ValueError):
        g.component_log_prob(np.zeros(4))
    with pytest.raises(ValueError):
        g.log_prob(np.zeros((5, 4)))


# ------------------------------------------------------------------------ EM

def test_gmm_recovers_two_separated_clusters_1d():
    X, label = _blobs(seed=11, n=200, centres=((-3.0, 0.3), (3.0, 0.3)))
    g = DiagonalGMM(n_components=2, dim=1, var_floor=1e-3, seed=0)
    ll = g.fit(X, n_iter=30)

    order = np.argsort(g.means[:, 0])
    means = g.means[order, 0]
    weights = g.weights[order]
    variances = g.variances[order, 0]

    assert np.allclose(means, [-3.0, 3.0], atol=0.1), means
    assert np.allclose(weights, [0.5, 0.5], atol=0.03), weights
    assert np.all(variances < 0.5), variances
    # every frame is assigned to the component of its generating cluster
    assigned = np.argmax(g.posteriors(X), axis=1)
    mapped = np.where(assigned == order[0], 0, 1)
    assert (mapped == label).all()
    assert np.isfinite(ll)
    assert np.isclose(ll, g.log_prob(X).mean(), atol=1e-12)


def test_em_loglik_non_decreasing_over_10_iterations():
    rng = np.random.default_rng(3)
    a = rng.normal(-1.0, 1.0, size=(150, 2))
    b = rng.normal(1.0, 1.0, size=(150, 2))
    X = np.vstack([a, b])

    g = DiagonalGMM(n_components=2, dim=2, var_floor=1e-3, seed=4)
    history = [g.fit(X, n_iter=1) for _ in range(10)]

    assert len(history) == 10
    assert all(np.isfinite(history))
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-9), diffs
    assert history[-1] > history[0]


def test_em_monotone_from_poor_initialisation():
    """Several EM steps with visible gains: monotonicity must hold at every step."""
    rng = np.random.default_rng(5)
    X = rng.normal(0.0, 1.0, size=(300, 2))
    g = DiagonalGMM(n_components=2, dim=2, var_floor=1e-3, seed=0)
    g.weights = np.array([0.5, 0.5])
    g.means = np.array([[0.2, -0.2], [-0.6, 0.4]])
    g.variances = np.array([[1.5, 1.5], [0.4, 0.4]])
    g._fitted = True
    g._sync()

    history = [g.fit(X, n_iter=1) for _ in range(10)]
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-9), diffs
    assert diffs.min() > 0.0
    assert history[-1] - history[0] > 1e-3


def test_reference_em_implementation_matches_one_pass():
    """Independent single EM pass written in plain numpy must match fit(sp=1)."""
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(-1.5, 0.7, size=(60, 2)),
                   rng.normal(1.5, 0.7, size=(60, 2))])
    mu = np.array([[-1.0, -1.0], [1.0, 1.0]])
    var = np.array([[0.5, 0.5], [0.5, 0.5]])
    w = np.array([0.5, 0.5])

    # reference E-step
    logc = (np.log(w)[None, :]
            - 0.5 * (np.log(2 * np.pi * var) + (X[:, None, :] - mu[None]) ** 2 / var).sum(2))
    gamma = np.exp(logc - logsumexp(logc, axis=1, keepdims=True))
    nk = gamma.sum(0)
    ref_w = nk / nk.sum()
    ref_mu = (gamma.T @ X) / nk[:, None]
    ref_var = np.stack([(gamma[:, k:k + 1] * (X - ref_mu[k]) ** 2).sum(0) / nk[k]
                        for k in range(2)])
    ref_ll = logsumexp(logc, axis=1).mean()

    g = DiagonalGMM(2, 2, var_floor=1e-6, seed=0)
    g.weights, g.means, g.variances = w.copy(), mu.copy(), var.copy()
    g._fitted = True
    g._sync()
    ll = g.fit(X, n_iter=1, min_count=0.0)

    assert np.allclose(g.weights, ref_w, atol=1e-12)
    assert np.allclose(g.means, ref_mu, atol=1e-12)
    assert np.allclose(g.variances, ref_var, atol=1e-12)
    # returned value is the likelihood after the update
    assert np.isclose(ll, g.log_prob(X).mean(), atol=1e-12)
    assert ll > ref_ll


def test_fit_is_deterministic_given_seed():
    X, _ = _blobs(seed=21, n=100)
    ga = DiagonalGMM(2, 1, seed=7)
    gb = DiagonalGMM(2, 1, seed=7)
    ga.fit(X, n_iter=5)
    gb.fit(X, n_iter=5)
    assert np.array_equal(ga.means, gb.means)
    assert np.array_equal(ga.variances, gb.variances)
    assert np.array_equal(ga.weights, gb.weights)
    assert ga.fit(X, n_iter=1) == gb.fit(X, n_iter=1)


def test_different_seeds_can_differ_but_stay_valid():
    X, _ = _blobs(seed=22, n=80)
    g = DiagonalGMM(3, 1, seed=99)
    ll = g.fit(X, n_iter=10)
    assert np.isclose(g.weights.sum(), 1.0)
    assert np.all(g.variances >= g.var_floor)
    assert np.isfinite(ll)


# ------------------------------------------------------------- variance floor

def test_var_floor_respected_on_degenerate_data():
    X = np.ones((50, 2)) * 3.0          # zero variance in every dimension
    g = DiagonalGMM(2, 2, var_floor=0.05, seed=0)
    g.fit(X, n_iter=5)
    assert np.all(g.variances >= 0.05 - 0.0)
    assert np.allclose(g.variances, 0.05)
    assert np.all(np.isfinite(g.log_prob(X)))


def test_var_floor_default_floor_is_applied():
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(-5.0, 1e-6, size=(30, 3)),
                   rng.normal(5.0, 1e-6, size=(30, 3))])
    g = DiagonalGMM(2, 3, var_floor=1e-3, seed=0)
    g.fit(X, n_iter=5)
    assert np.all(g.variances >= 1e-3 - 0.0)


def test_from_dict_rejects_floor_violation():
    d = DiagonalGMM(2, 2, var_floor=0.1, seed=0).to_dict()
    d["variances"][0][0] = 0.01
    with pytest.raises(ValueError):
        DiagonalGMM.from_dict(d)


# -------------------------------------------------------- fixed responsibilities

def test_fixed_responsibilities_drive_the_m_step():
    X, label = _blobs(seed=31, n=50)
    resp = np.zeros((X.shape[0], 2))
    resp[np.arange(X.shape[0]), label] = 1.0
    g = DiagonalGMM(2, 1, var_floor=1e-6, seed=0)
    g.fit(X, resp=resp, n_iter=1)

    for k in (0, 1):
        rows = X[label == k, 0]
        assert np.isclose(g.means[k, 0], rows.mean(), atol=1e-12)
        assert np.isclose(g.variances[k, 0], rows.var(), atol=1e-12)
        assert np.isclose(g.weights[k], 0.5, atol=1e-12)


def test_responsibility_scale_does_not_change_estimates():
    X, label = _blobs(seed=32, n=20)
    resp = np.zeros((X.shape[0], 2))
    resp[np.arange(X.shape[0]), label] = 4.0
    g = DiagonalGMM(2, 1, seed=0)
    g.fit(X, resp=resp, n_iter=1)
    assert np.allclose(g.weights, [0.5, 0.5], atol=1e-12)
    for k in (0, 1):
        assert np.isclose(g.means[k, 0], X[label == k, 0].mean(), atol=1e-12)


def test_resp_shape_is_validated():
    g = DiagonalGMM(2, 1, seed=0)
    with pytest.raises(ValueError):
        g.fit(np.zeros((4, 1)), resp=np.zeros((4, 3)))


def test_resp_rows_without_mass_are_allowed():
    """Lattice posteriors carry exact zeros for states unreachable at a frame."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(30, 2))
    resp = np.zeros((30, 2))
    resp[:20, 0] = 1.0
    resp[20:, 1] = 1.0
    resp[5] = 0.0                       # a frame no component claims

    g = DiagonalGMM(2, 2, var_floor=1e-3, seed=0)
    g.fit(X, resp=resp, n_iter=1, min_count=0.0)
    rows0 = X[:20][np.arange(20) != 5]
    assert np.isclose(g.means[0, 0], rows0[:, 0].mean(), atol=1e-12)
    assert np.isclose(g.weights.sum(), 1.0)
    assert np.all(np.isfinite(g.log_prob(X)))


def test_resp_must_be_non_negative():
    g = DiagonalGMM(2, 1, seed=0)
    bad = np.array([[1.0, 0.0], [-0.5, 1.5], [0.0, 1.0]])
    with pytest.raises(ValueError):
        g.fit(np.zeros((3, 1)), resp=bad)


def test_resp_fit_marks_model_as_initialised():
    """A resp-driven fit must not let a later unweighted fit re-initialise."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(40, 1))
    resp = np.zeros((40, 2))
    resp[:25, 0] = 1.0
    resp[25:, 1] = 1.0
    g = DiagonalGMM(2, 1, seed=0)
    g.fit(X, resp=resp, n_iter=1)
    assert g._fitted is True
    before = g.means.copy()
    g.fit(X, n_iter=1)
    assert np.all(np.abs(g.means - before) < 0.5)


def test_min_count_reseeds_dead_component():
    rng = np.random.default_rng(8)
    X = rng.normal(0.0, 1.0, size=(80, 2))
    resp = np.zeros((80, 3))
    resp[:, 0] = 1.0                     # components 1 and 2 receive nothing
    g = DiagonalGMM(3, 2, var_floor=1e-2, seed=0)
    g.fit(X, resp=resp, n_iter=1)

    assert np.isclose(g.weights.sum(), 1.0)
    assert np.all(np.isfinite(g.means))
    # dead components are re-seeded to the global mean / variance
    assert np.allclose(g.means[1], X.mean(axis=0), atol=1e-12)
    assert np.allclose(g.means[2], X.mean(axis=0), atol=1e-12)
    assert np.allclose(g.variances[1], X.var(axis=0), atol=1e-12)
    assert np.all(g.variances >= 1e-2 - 0.0)
    assert g.weights[0] > g.weights[1]


# --------------------------------------------------------------- persistence

def test_to_dict_from_dict_roundtrip():
    X, _ = _blobs(seed=41, n=60)
    g = DiagonalGMM(2, 1, var_floor=1e-3, seed=3)
    g.fit(X, n_iter=4)

    d = g.to_dict()
    assert json.loads(json.dumps(d)) == d          # JSON-safe
    back = DiagonalGMM.from_dict(d)

    assert back.n_components == g.n_components
    assert back.dim == g.dim
    assert back.var_floor == g.var_floor
    assert back.seed == g.seed
    assert np.array_equal(back.weights, g.weights)
    assert np.array_equal(back.means, g.means)
    assert np.array_equal(back.variances, g.variances)
    assert np.array_equal(back.log_prob(X), g.log_prob(X))


def test_from_dict_allows_missing_var_floor():
    d = DiagonalGMM(2, 2, seed=0).to_dict()
    del d["var_floor"]
    back = DiagonalGMM.from_dict(d)
    assert back.var_floor == 1e-3
