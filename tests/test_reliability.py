"""Tests for src/reliability.py: the latent reliability chain over the phone lattice.

Oracles used here:
  * a DiagonalGMM rebuilt with every variance multiplied by kappa (independent code path),
  * the closed-form single-Gaussian log-density ratio,
  * brute-force enumeration of the joint (lattice path, reliability path) space,
  * src/hmm.py forward-backward for the degenerate reliability settings.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic import AcousticModel  # noqa: E402
from src.gmm import DiagonalGMM  # noqa: E402
from src.hmm import forward_backward  # noqa: E402
from src.reliability import (  # noqa: E402
    ReliabilityParams,
    fit_params,
    frame_weights,
    inflated_emission,
)

DIM = 4


# ----------------------------------------------------------------------- fixtures

def _toy_model(n_phones: int = 3, states_per_phone: int = 2, n_mixtures: int = 1,
               seed: int = 0) -> AcousticModel:
    """Well-separated Gaussian states, trained deterministically on synthetic data."""
    model = AcousticModel(phones=["SIL", "AA", "IY"][:n_phones],
                          states_per_phone=states_per_phone,
                          n_mixtures=n_mixtures, dim=DIM)
    rng = np.random.default_rng(seed)
    for p in range(model.n_phones):
        for s in range(states_per_phone):
            centre = rng.normal(scale=1.0, size=DIM) + 4.0 * (p * states_per_phone + s)
            X = centre + rng.normal(scale=0.4, size=(200, DIM))
            model.gmms[p][s].fit(X, n_iter=2)
    return model


def _emissions(model: AcousticModel, X: np.ndarray, cols: np.ndarray,
               kappa: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference emission stacks: reliable from the GMM itself, unreliable from the column."""
    T, S = X.shape[0], len(cols)
    rel = np.empty((T, S), dtype=np.float64)
    unrel = np.empty((T, S), dtype=np.float64)
    inflated = inflated_emission(model, X, kappa)
    for i, sid in enumerate(cols):
        p, s = divmod(int(sid), model.states_per_phone)
        rel[:, i] = model.gmms[p][s].log_prob(X)
        unrel[:, i] = inflated[:, int(sid)]
    return rel, unrel


def _lattice_paths(T: int, S: int) -> list[tuple[int, ...]]:
    """Monotone lattice paths starting in position 0, as src/hmm.py allows them."""
    out: list[tuple[int, ...]] = []

    def rec(t: int, prev: int | None, acc: list[int]) -> None:
        if t == T:
            out.append(tuple(acc))
            return
        if prev is None:
            rec(1, 0, [0])
            return
        rec(t + 1, prev, acc + [prev])
        if prev + 1 < S:
            rec(t + 1, prev + 1, acc + [prev + 1])

    rec(0, None, [])
    return out


def _brute_force(logB: np.ndarray, self_log: float, next_log: float,
                 logR: np.ndarray, logpi: np.ndarray) -> tuple[float, np.ndarray]:
    """Enumerate every (lattice path, reliability path) pair; return (loglik, gamma_r)."""
    T, S, R = logB.shape
    self_factor = 0.0 if S == 1 else self_log
    terms: list[tuple[float, tuple[int, ...]]] = []
    for path in _lattice_paths(T, S):
        for rpath in itertools.product(range(R), repeat=T):
            sc = logpi[rpath[0]] + logB[0, path[0], rpath[0]]
            for t in range(1, T):
                step = self_factor if path[t] == path[t - 1] else next_log
                sc += step + logR[rpath[t - 1], rpath[t]] + logB[t, path[t], rpath[t]]
            terms.append((sc, rpath))
    best = max(sc for sc, _ in terms)
    total = float(best + np.log(sum(np.exp(sc - best) for sc, _ in terms)))
    gamma = np.zeros((T, R), dtype=np.float64)
    for sc, rpath in terms:
        weight = float(np.exp(sc - total))
        for t, r in enumerate(rpath):
            gamma[t, r] += weight
    return total, gamma


def _stationary_unreliable(self_reliable: float, self_unreliable: float) -> float:
    """Stationary P(r = unreliable) of the two-state chain."""
    return (1.0 - self_reliable) / (2.0 - self_reliable - self_unreliable)


def _synthetic_utterance(model: AcousticModel, T: int, rng: np.random.Generator,
                         contaminated: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Frames drawn from the phone lattice states, optionally with heavy corruption."""
    cols = model.state_ids(["AA", "IY"])
    X = np.empty((T, DIM), dtype=np.float64)
    bounds = np.linspace(0, T, len(cols) + 1).astype(int)
    for i, sid in enumerate(cols):
        p, s = divmod(int(sid), model.states_per_phone)
        gmm = model.gmms[p][s]
        n = int(bounds[i + 1] - bounds[i])
        sd = np.sqrt(gmm.variances[0])
        X[bounds[i]:bounds[i + 1]] = gmm.means[0] + rng.normal(size=(n, DIM)) * sd
    if contaminated > 0.0:
        k = int(round(contaminated * T))
        idx = rng.choice(T, size=k, replace=False)
        sd = np.sqrt(model.gmms[0][0].variances[0])
        X[idx] = model.gmms[0][0].means[0] + rng.normal(size=(k, DIM)) * 6.0 * sd
    return X, cols


# --------------------------------------------------------------------- emissions

def test_inflated_matches_variance_scaled_gmm_copy():
    """The analytic inflation equals a GMM rebuilt with variances * kappa."""
    model = _toy_model(n_mixtures=3)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(17, DIM)) + 1.5
    kappa = 3.7
    got = inflated_emission(model, X, kappa)
    assert got.shape == (17, model.n_states)
    assert got.dtype == np.float64
    for p in range(model.n_phones):
        for s in range(model.states_per_phone):
            d = model.gmms[p][s].to_dict()
            d["variances"] = (np.asarray(d["variances"]) * kappa).tolist()
            oracle = DiagonalGMM.from_dict(d).log_prob(X)
            col = p * model.states_per_phone + s
            assert np.allclose(got[:, col], oracle, rtol=1e-12, atol=1e-10)


def test_inflated_matches_closed_form_single_gaussian():
    """For one component the log ratio is -D/2*log(kappa) + 0.5*(1-1/kappa)*quad."""
    model = _toy_model(states_per_phone=1, n_mixtures=1)
    gmm = model.gmms[0][0]
    mu, var = gmm.means[0], gmm.variances[0]
    X = mu + np.array([[0.0], [0.7], [-2.3], [4.1]]) * np.sqrt(var)
    kappa = 5.0
    rel = gmm.log_prob(X)
    unrel = inflated_emission(model, X, kappa)[:, 0]
    quad = (((X - mu) ** 2) / var).sum(axis=1)
    expected = rel - 0.5 * DIM * np.log(kappa) + 0.5 * (1.0 - 1.0 / kappa) * quad
    assert np.allclose(unrel, expected, rtol=1e-12, atol=1e-10)
    # the inflated density is worse on-model and better off-model
    assert unrel[0] < rel[0]
    assert unrel[-1] > rel[-1]


def test_inflated_does_not_mutate_model():
    """No GMM object or array is touched by the inflation."""
    model = _toy_model()
    before = model.to_dict()
    arrays = [(g.weights.copy(), g.means.copy(), g.variances.copy())
              for row in model.gmms for g in row]
    inflated_emission(model, np.random.default_rng(3).normal(size=(9, DIM)), 2.5)
    after = model.to_dict()
    assert before == after
    for (w0, m0, v0), g in zip(arrays, [g for row in model.gmms for g in row]):
        assert np.array_equal(w0, g.weights)
        assert np.array_equal(m0, g.means)
        assert np.array_equal(v0, g.variances)


# ------------------------------------------------------------ product-chain inference

def test_product_chain_matches_brute_force():
    """loglik and gamma_r agree with full enumeration of both chains."""
    model = _toy_model(n_phones=2, states_per_phone=1)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(4, DIM)) + np.array([0.0, 4.0, 8.0, 0.5])[:, None]
    cols = model.state_ids(["SIL", "AA"])          # S = 2 lattice positions
    params = ReliabilityParams(kappa=3.0, p_unreliable=0.35,
                               self_reliable=0.8, self_unreliable=0.6)
    out = frame_weights(model, X, cols, params)

    rel, unrel = _emissions(model, X, cols, 3.0)
    logB = np.stack([rel, unrel], axis=2)
    logR = np.array([[np.log(0.8), np.log(0.2)], [np.log(0.4), np.log(0.6)]])
    logpi = np.array([np.log(0.65), np.log(0.35)])
    ll, gamma_r = _brute_force(logB, model.self_log, model.next_log, logR, logpi)

    assert out["loglik"] == pytest.approx(ll, rel=1e-12, abs=1e-10)
    assert np.allclose(out["gamma_r"], gamma_r, atol=1e-12)
    assert np.allclose(out["gamma_r"].sum(axis=1), 1.0, atol=1e-12)


def test_lattice_semantics_match_hmm_when_reliability_is_deterministic():
    """Pinning r makes the product chain the src/hmm.py chain, exactly."""
    model = _toy_model()
    rng = np.random.default_rng(5)
    X = rng.normal(size=(12, DIM)) + np.repeat([0.0, 4.0, 8.0, 12.0], 3)[:, None]
    cols = model.state_ids(["AA", "IY", "AA"])
    rel, unrel = _emissions(model, X, cols, 3.0)

    always_reliable = ReliabilityParams(kappa=3.0, p_unreliable=0.0,
                                        self_reliable=1.0, self_unreliable=0.5)
    out = frame_weights(model, X, cols, always_reliable)
    ll, gamma, _ = forward_backward(rel, model.self_log, model.next_log)
    assert out["loglik"] == pytest.approx(ll, rel=1e-12, abs=1e-9)
    assert np.allclose(out["gamma_r"][:, 0], 1.0, atol=1e-12)
    assert np.allclose(out["w"], 1.0, atol=1e-12)

    always_unreliable = ReliabilityParams(kappa=3.0, p_unreliable=1.0,
                                          self_reliable=0.9, self_unreliable=1.0)
    out_u = frame_weights(model, X, cols, always_unreliable)
    ll_u, _, _ = forward_backward(unrel, model.self_log, model.next_log)
    assert out_u["loglik"] == pytest.approx(ll_u, rel=1e-12, abs=1e-9)
    assert np.allclose(out_u["w"], 0.0, atol=1e-12)

    # S == 1: src/hmm.py applies no lattice transition factor, and the reliability chain
    # still normalises away, so loglik is the plain sum of the single column's emissions.
    single = _toy_model(states_per_phone=1, n_mixtures=1)
    X1 = rng.normal(size=(6, DIM)) + single.gmms[1][0].means[0]
    cols1 = single.state_ids(["AA"])
    assert cols1.shape[0] == 1
    p1 = ReliabilityParams(kappa=1.0, p_unreliable=0.3, self_reliable=0.7,
                           self_unreliable=0.8)
    out1 = frame_weights(single, X1, cols1, p1)
    ll1, _, _ = forward_backward(single.gmms[1][0].log_prob(X1)[:, None],
                                 single.self_log, single.next_log)
    assert out1["loglik"] == pytest.approx(ll1, rel=1e-12, abs=1e-9)


def test_w_in_unit_interval_for_every_frame():
    """The posterior weight is a probability, whatever the parameters."""
    model = _toy_model()
    rng = np.random.default_rng(13)
    X = rng.normal(size=(25, DIM)) * 3.0 + 5.0
    cols = model.state_ids(["SIL", "IY", "AA", "IY", "SIL"])
    for i, params in enumerate([
        ReliabilityParams(kappa=1.0, p_unreliable=0.5, self_reliable=0.5,
                          self_unreliable=0.5),
        ReliabilityParams(kappa=2.0, p_unreliable=0.01, self_reliable=0.999,
                          self_unreliable=0.999),
        ReliabilityParams(kappa=8.0, p_unreliable=0.9, self_reliable=0.0,
                          self_unreliable=0.0),
        ReliabilityParams(kappa=1.5, p_unreliable=0.2, self_reliable=0.95,
                          self_unreliable=0.4),
    ]):
        out = frame_weights(model, X, cols, params)
        assert out["w"].shape == (25,)
        assert out["gamma_r"].shape == (25, 2)
        assert np.all(out["w"] >= 0.0) and np.all(out["w"] <= 1.0), f"case {i}"
        assert isinstance(out["loglik"], float) and isinstance(out["degenerate"], bool)
        assert np.isfinite(out["loglik"])


def test_kappa_one_leaves_reliability_unidentifiable():
    """Documented property: kappa == 1 collapses w to the chain's own marginal."""
    model = _toy_model()
    rng = np.random.default_rng(17)
    X = rng.normal(size=(12, DIM)) * 2.0 + 4.0
    cols = model.state_ids(["AA", "IY", "AA"])
    self_rel, self_unrel = 0.93, 0.87
    p_unrel = _stationary_unreliable(self_rel, self_unrel)

    stationary = ReliabilityParams(kappa=1.0, p_unreliable=p_unrel,
                                   self_reliable=self_rel, self_unreliable=self_unrel)
    out = frame_weights(model, X, cols, stationary)
    assert np.allclose(out["w"], 1.0 - p_unrel, atol=1e-12)
    assert np.allclose(out["gamma_r"], np.array([1.0 - p_unrel, p_unrel]), atol=1e-12)

    # a non-stationary prior: the t = 0 posterior is the prior itself, then the chain drifts
    # towards its stationary marginal at the chain's mixing rate (a + b - 1) per frame.
    shifted = ReliabilityParams(kappa=1.0, p_unreliable=0.25,
                               self_reliable=self_rel, self_unreliable=self_unrel)
    out2 = frame_weights(model, X, cols, shifted)
    stationary_w = 1.0 - p_unrel
    assert out2["w"][0] == pytest.approx(0.75, abs=1e-12)
    assert abs(out2["w"][-1] - stationary_w) < 0.1 * abs(out2["w"][0] - stationary_w)
    assert out2["w"][-1] == pytest.approx(stationary_w, abs=0.02)

    # any kappa > 1 does make the state identifiable: the weight must move
    identifiable = ReliabilityParams(kappa=6.0, p_unreliable=0.25,
                                     self_reliable=self_rel, self_unreliable=self_unrel)
    out3 = frame_weights(model, X, cols, identifiable)
    assert np.max(np.abs(out3["w"] - out2["w"])) > 1e-3


def test_far_frame_has_lower_weight_than_on_mean_frame():
    """Off-model frames favour r = unreliable, monotonically in the distance."""
    model = _toy_model(states_per_phone=1, n_mixtures=1)
    gmm = model.gmms[0][0]
    mu, sd = gmm.means[0], np.sqrt(gmm.variances[0])
    cols = model.state_ids(["SIL"])
    params = ReliabilityParams(kappa=4.0, p_unreliable=0.5,
                               self_reliable=0.9, self_unreliable=0.9)
    ws = [float(frame_weights(model, (mu + k * sd)[None, :], cols, params)["w"][0])
          for k in (0.0, 1.0, 2.0, 3.0, 6.0)]
    assert ws[0] > 0.9
    assert ws[-1] < 0.1
    assert ws[0] < 1.0 and ws[-1] > 0.0
    assert all(a > b for a, b in zip(ws, ws[1:])), ws

    # analytic break-even distance: log p(x|s,rel) - log p(x|s,unrel) = 0
    kappa = 4.0
    quad = DIM * np.log(kappa) / (1.0 - 1.0 / kappa)
    flat = ReliabilityParams(kappa=kappa, p_unreliable=0.5,
                             self_reliable=0.5, self_unreliable=0.5)
    w_flat = float(frame_weights(model, (mu + np.sqrt(quad / DIM) * sd)[None, :],
                                 cols, flat)["w"][0])
    assert w_flat == pytest.approx(0.5, abs=1e-8)


def test_chain_smooths_an_isolated_outlier_frame():
    """Context matters: the same outlier scores more reliable among on-model frames."""
    model = _toy_model(states_per_phone=1, n_mixtures=1)
    gmm = model.gmms[0][0]
    mu, sd = gmm.means[0], np.sqrt(gmm.variances[0])
    cols = model.state_ids(["SIL"])
    params = ReliabilityParams(kappa=4.0, p_unreliable=0.3,
                               self_reliable=0.98, self_unreliable=0.98)
    outlier = mu + 4.0 * sd
    alone = float(frame_weights(model, outlier[None, :], cols, params)["w"][0])
    X = np.tile(mu, (11, 1))
    X[5] = outlier
    in_context = float(frame_weights(model, X, cols, params)["w"][5])
    assert in_context > alone
    assert 0.0 <= alone <= 1.0 and 0.0 <= in_context <= 1.0


# ------------------------------------------------------------------------- misfit

def test_fit_params_stays_in_the_open_unit_interval_and_is_monotone():
    """EM over the reliability chain returns valid probabilities and non-decreasing ll."""
    model = _toy_model(seed=3)
    rng = np.random.default_rng(21)
    utts = [_synthetic_utterance(model, 24, rng, contaminated=0.25) for _ in range(5)]
    start = ReliabilityParams(kappa=6.0, p_unreliable=0.1,
                              self_reliable=0.9, self_unreliable=0.9)
    fitted, history = fit_params(model, utts, start, n_iter=4)

    assert isinstance(fitted, ReliabilityParams)
    assert fitted.kappa == start.kappa            # kappa is a fixed inflation, not estimated
    for name in ("p_unreliable", "self_reliable", "self_unreliable"):
        value = getattr(fitted, name)
        assert 0.0 < value < 1.0, (name, value)
    assert len(history) == 4
    assert all(np.isfinite(h) for h in history)
    diffs = np.diff(history)
    assert np.all(diffs >= -1e-9), history        # EM monotonicity on the chain
    assert history[-1] >= history[0]


def test_fit_params_detects_contamination():
    """Corrupted frames raise the fitted chain's unreliable rate; clean data keeps it low."""
    model = _toy_model(seed=4)
    rng = np.random.default_rng(31)
    clean = [_synthetic_utterance(model, 22, rng) for _ in range(6)]
    dirty = [_synthetic_utterance(model, 22, rng, contaminated=0.35) for _ in range(6)]
    start = ReliabilityParams(kappa=8.0, p_unreliable=0.2,
                              self_reliable=0.9, self_unreliable=0.9)
    fit_clean, _ = fit_params(model, clean, start, n_iter=5)
    fit_dirty, _ = fit_params(model, dirty, start, n_iter=5)

    # the reported contamination statistic is the chain's stationary unreliable rate
    stat_clean = _stationary_unreliable(fit_clean.self_reliable, fit_clean.self_unreliable)
    stat_dirty = _stationary_unreliable(fit_dirty.self_reliable, fit_dirty.self_unreliable)
    assert stat_clean < 0.05
    assert stat_dirty > stat_clean + 0.2

    # and the dirty-fit chain really does reweight contaminated frames toward unreliable
    def unreliable_mass(params: ReliabilityParams, utts) -> float:
        masses = [1.0 - float(frame_weights(model, X, cols, params)["w"].mean())
                  for X, cols in utts]
        return float(np.mean(masses))

    mass_clean = unreliable_mass(fit_clean, dirty)
    mass_dirty = unreliable_mass(fit_dirty, dirty)
    assert mass_dirty > mass_clean + 0.05
    # the clean-fit chain is not simply always on: it leaves clean audio reliable
    assert unreliable_mass(fit_clean, clean) < 0.1
    print(f"\nstationary unreliable: clean={stat_clean:.4f} dirty={stat_dirty:.4f}")
    print(f"unreliable posterior, clean-fit chain: on clean audio "
          f"{unreliable_mass(fit_clean, clean):.4f}, on dirty audio {mass_clean:.4f}")
    print(f"unreliable posterior, dirty-fit chain: on dirty audio {mass_dirty:.4f}")


def test_degenerate_flag_fires_when_posterior_saturates():
    """The failure mode is reported: a saturated prior plus uninformative emissions."""
    model = _toy_model(states_per_phone=1, n_mixtures=1)
    gmm = model.gmms[0][0]
    mu, sd = gmm.means[0], np.sqrt(gmm.variances[0])
    cols = model.state_ids(["SIL"])
    kappa = 4.0
    # frames at the break-even distance carry no evidence either way, so w follows the prior
    quad = DIM * np.log(kappa) / (1.0 - 1.0 / kappa)
    X = np.tile(mu + np.sqrt(quad / DIM) * sd, (8, 1))

    saturated = ReliabilityParams(kappa=kappa, p_unreliable=0.999,
                                  self_reliable=0.5, self_unreliable=0.999)
    bad = frame_weights(model, X, cols, saturated)
    assert bad["degenerate"] is True
    assert np.all(bad["w"] < 0.01)

    balanced = ReliabilityParams(kappa=kappa, p_unreliable=0.5,
                                 self_reliable=0.5, self_unreliable=0.5)
    good = frame_weights(model, X, cols, balanced)
    assert good["degenerate"] is False
    assert 0.01 <= float(good["w"].mean()) <= 0.99


def test_params_roundtrip_and_validation():
    """to_dict/from_dict is lossless and invalid parameters are rejected."""
    params = ReliabilityParams(kappa=2.5, p_unreliable=0.3,
                               self_reliable=0.9, self_unreliable=0.8)
    assert ReliabilityParams.from_dict(params.to_dict()).to_dict() == params.to_dict()
    with pytest.raises(ValueError):
        ReliabilityParams(kappa=0.5, p_unreliable=0.3, self_reliable=0.9,
                          self_unreliable=0.8)
    with pytest.raises(ValueError):
        ReliabilityParams(kappa=2.0, p_unreliable=1.5, self_reliable=0.9,
                          self_unreliable=0.8)
    with pytest.raises(ValueError):
        ReliabilityParams(kappa=2.0, p_unreliable=0.3, self_reliable=-0.1,
                          self_unreliable=0.8)
