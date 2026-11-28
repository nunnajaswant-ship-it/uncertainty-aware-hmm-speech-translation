"""Reliability-augmented HMM: a latent per-frame reliability state on the lattice.

Model
-----
For a phone-sequence lattice with S positions and the acoustic model held fixed, the joint
distribution of the features X, the lattice path s and the reliability path r is

    P(X, s, r) = pi[r_0] * prod_t P(r_t | r_{t-1}) * prod_t P(x_t | s_t, r_t)
                 * prod_t P(s_t | s_{t-1})

with ``pi[r]`` the reliability prior, ``P(r_t | r_{t-1})`` a two-state Markov chain
(self-transition ``self_reliable`` / ``self_unreliable``), and the emission

    P(x | s, reliable)   = the acoustic model's own GMM for state s
    P(x | s, unreliable) = the same GMM with every variance scaled by kappa > 1

so an unreliable frame is one the acoustic model cannot explain at its own sharpness.
Marginalising r gives the paper's form
``P(x_t | s_t) = sum_r P(r_t | r_{t-1}) P(x_t | s_t, r_t)``, and the per-frame weight used
downstream is ``w_t = P(r_t = reliable | X)``, returned by :func:`frame_weights`.

The lattice is the one in ``src/hmm.py``: after position i only ``i -> i`` (self) and
``i -> i+1`` (next) are possible, both with the acoustic model's uniform transition
log-probabilities, and a path starts in position 0. Following that module's degenerate
convention, an S == 1 lattice applies no lattice transition factor at all (the reliability
chain is still applied there, since that is the point of this module).

Inflated emission, analytic form
--------------------------------
For a diagonal Gaussian, scaling every variance by kappa multiplies the normaliser by
``kappa**(-D/2)`` and divides the quadratic form by kappa:

    log N(x; mu, kappa*var) = log N(x; mu, var) - 0.5*D*log(kappa)
                              + 0.5*(1 - 1/kappa) * sum_d (x_d-mu_d)**2/var_d

so the inflated mixture density is the same ``log-sum-exp`` over the same components with
the same weights, and no GMM object is copied or mutated. Specialising *within* a mixture
component (not across it) is what the test suite checks against a variance-scaled copy.

Documented properties (asserted in tests/test_reliability.py)
------------------------------------------------------------
* ``kappa == 1`` makes the reliability state unidentifiable: both emissions are equal, the
  product chain factorises, and ``w_t`` collapses to the chain's own marginal - equal to the
  prior at t = 0, and equal to the prior at every t when the prior is stationary for the
  transition matrix. This is a property, not a bug, and it is the control that shows the
  weight carries information only through the emission asymmetry.
* The chain smooths: an isolated outlier frame is scored more reliable than the same frame
  seen alone. That is the reason for a Markov chain over r rather than an i.i.d. mixture.
* Saturation is reported, not hidden: ``frame_weights()["degenerate"]`` is True when the mean
  weight leaves [0.01, 0.99] - the regime where w stops discriminating.

All arrays are ``np.float64``; all recursions are in log space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.special import logsumexp

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .acoustic import AcousticModel
    from .gmm import DiagonalGMM

__all__ = ["ReliabilityParams", "inflated_emission", "frame_weights", "fit_params"]

RELIABLE = 0
UNRELIABLE = 1
N_RELIABILITY = 2

_LOG_2PI = float(np.log(2.0 * np.pi))
_BLOCK = 2048              # rows per chunk in the emission kernels
_PARAM_MIN = 1e-6          # keeps fitted probabilities strictly inside (0, 1)
_DEGENERATE_LO = 0.01
_DEGENERATE_HI = 0.99


# ------------------------------------------------------------------------- params

@dataclass
class ReliabilityParams:
    """Reliability chain parameters: kappa, the prior and the two self-transitions."""

    kappa: float            # variance inflation for r = unreliable, >= 1
    p_unreliable: float     # prior P(r = unreliable), also the initial state distribution
    self_reliable: float    # P(r_t = reliable    | r_{t-1} = reliable)
    self_unreliable: float  # P(r_t = unreliable  | r_{t-1} = unreliable)

    def __post_init__(self) -> None:
        """Validate and coerce to python floats; kappa == 1 is allowed as the control."""
        self.kappa = float(self.kappa)
        self.p_unreliable = float(self.p_unreliable)
        self.self_reliable = float(self.self_reliable)
        self.self_unreliable = float(self.self_unreliable)
        if not np.isfinite(self.kappa) or self.kappa < 1.0:
            raise ValueError(
                "kappa must be finite and >= 1; kappa == 1 is the unidentifiable control")
        for name in ("p_unreliable", "self_reliable", "self_unreliable"):
            v = float(getattr(self, name))
            if not np.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"{name} must be a probability in [0,1], got {v}")

    def to_dict(self) -> dict:
        """JSON-safe dict with the four parameters as python floats."""
        return {"kappa": self.kappa, "p_unreliable": self.p_unreliable,
                "self_reliable": self.self_reliable,
                "self_unreliable": self.self_unreliable}

    @classmethod
    def from_dict(cls, d: dict) -> "ReliabilityParams":
        """Rebuild from ``to_dict()`` output; extra keys are ignored."""
        return cls(kappa=d["kappa"], p_unreliable=d["p_unreliable"],
                   self_reliable=d["self_reliable"],
                   self_unreliable=d["self_unreliable"])


def _log_prob(p: float) -> float:
    """Natural log mapping exact 0.0 to -inf (an impossible transition is legitimate)."""
    return float(np.log(p)) if p > 0.0 else -np.inf


def _log_prior(params: ReliabilityParams) -> np.ndarray:
    """(2,) float64 log initial distribution over r, ordered (reliable, unreliable)."""
    return np.array([_log_prob(1.0 - params.p_unreliable),
                     _log_prob(params.p_unreliable)], dtype=np.float64)


def _log_transition(params: ReliabilityParams) -> np.ndarray:
    """(2,2) float64 log P(r_t | r_{t-1}), index [from, to]."""
    return np.array(
        [[_log_prob(params.self_reliable), _log_prob(1.0 - params.self_reliable)],
         [_log_prob(1.0 - params.self_unreliable), _log_prob(params.self_unreliable)]],
        dtype=np.float64)


def _check_kappa(kappa: float) -> float:
    """Coerce and validate the variance inflation factor."""
    k = float(kappa)
    if not np.isfinite(k) or k < 1.0:
        raise ValueError("kappa must be finite and >= 1")
    return k


def _check_feats(feats: np.ndarray, dim: int) -> np.ndarray:
    """Coerce features to (T,D) float64 with finite entries."""
    X = np.asarray(feats, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != int(dim):
        raise ValueError(f"feats must be (T,{int(dim)}), got {X.shape}")
    if X.shape[0] < 1:
        raise ValueError("feats must have T >= 1 frames")
    if not np.all(np.isfinite(X)):
        raise ValueError("feats contains non-finite values")
    return X


def _check_state_ids(model: "AcousticModel", state_ids: np.ndarray) -> np.ndarray:
    """Coerce to a 1-D int64 array of lattice column indices; order is preserved."""
    orig = np.asarray(state_ids)
    if orig.ndim != 1:
        raise ValueError(f"state_ids must be 1-D, got shape {orig.shape}")
    if orig.shape[0] < 1:
        raise ValueError("state_ids must contain at least one lattice position")
    orig = orig.astype(np.float64)
    if not np.all(np.isfinite(orig)) or np.any(orig != np.round(orig)):
        raise ValueError("state_ids must be finite integral lattice column indices")
    cols = orig.astype(np.int64)
    if cols.min() < 0 or cols.max() >= int(model.n_states):
        raise ValueError(
            f"state_ids must lie in [0,{int(model.n_states) - 1}] for this model")
    return cols


def _gmm_for(model: "AcousticModel", state_id: int) -> "DiagonalGMM":
    """Lattice column index -> the (phone, HMM state) GMM that owns it."""
    p, s = divmod(int(state_id), int(model.states_per_phone))
    return model.gmms[p][s]


# ---------------------------------------------------------------------- emissions

def _inflated_gmm_log_prob(gmm: "DiagonalGMM", X: np.ndarray, kappa: float) -> np.ndarray:
    """X (T,D) -> (T,) float64 log density with every variance multiplied by kappa."""
    T = X.shape[0]
    D = int(gmm.dim)
    var = np.asarray(gmm.variances, dtype=np.float64)
    means = np.asarray(gmm.means, dtype=np.float64)
    log_w = np.log(np.asarray(gmm.weights, dtype=np.float64))
    inv_var = 1.0 / var
    log_norm = -0.5 * (D * _LOG_2PI + np.log(var).sum(axis=1))
    # every variance grows by kappa: the normaliser gains kappa**(-D/2) and the quadratic
    # term is divided by kappa. Read from the public attributes only - nothing is mutated.
    log_norm = log_norm - 0.5 * D * np.log(kappa)

    comp = np.empty((T, int(gmm.n_components)), dtype=np.float64)
    for s in range(0, T, _BLOCK):
        e = min(s + _BLOCK, T)
        diff = X[s:e, None, :] - means[None, :, :]
        quad = np.einsum("tkd,kd->tk", diff * diff, inv_var)
        comp[s:e] = log_norm[None, :] - 0.5 * (quad / kappa) + log_w[None, :]
    return logsumexp(comp, axis=1)


def inflated_emission(model: "AcousticModel", feats: np.ndarray,
                      kappa: float) -> np.ndarray:
    """(T,39) feats -> (T, n_states) float64 log p(x_t | s, r=unreliable), variances*kappa."""
    X = _check_feats(feats, model.dim)
    k = _check_kappa(kappa)
    out = np.empty((X.shape[0], int(model.n_states)), dtype=np.float64)
    col = 0
    for p in range(int(model.n_phones)):
        for s in range(int(model.states_per_phone)):
            out[:, col] = _inflated_gmm_log_prob(model.gmms[p][s], X, k)
            col += 1
    return out


def _emission_stack(model: "AcousticModel", X: np.ndarray, cols: np.ndarray,
                    kappa: float, cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """X (T,D) + lattice columns (S,) -> (rel (T,S), unrel (T,S)) float64, cached by column."""
    T = X.shape[0]
    S = cols.shape[0]
    rel = np.empty((T, S), dtype=np.float64)
    unrel = np.empty((T, S), dtype=np.float64)
    for i in range(S):
        sid = int(cols[i])
        block = cache.get(sid)
        if block is None:
            gmm = _gmm_for(model, sid)
            block = (np.asarray(gmm.log_prob(X), dtype=np.float64),
                     _inflated_gmm_log_prob(gmm, X, kappa))
            cache[sid] = block
        rel[:, i] = block[0]
        unrel[:, i] = block[1]
    return rel, unrel


# ------------------------------------------------------------------ recursions

def _product_forward_backward(logB: np.ndarray, self_log: float, next_log: float,
                              logR: np.ndarray, logpi: np.ndarray,
                              want_xi: bool = False
                              ) -> tuple[float, np.ndarray, np.ndarray]:
    """Product chain (state, r) forward-backward.

    logB (T,S,2) -> (loglik float, gamma_r (T,2) posteriors of r, xi_r (T-1,2,2) where
    ``xi_r[t,a,b] = P(r_t=a, r_{t+1}=b | X)``). Lattice semantics are those of src/hmm.py.
    """
    T, S, R = logB.shape
    if R != N_RELIABILITY:
        raise ValueError(f"logB must be (T,S,2), got {logB.shape}")

    alpha = np.full((T, S, R), -np.inf, dtype=np.float64)
    alpha[0, 0] = logpi + logB[0, 0]          # lattice starts in position 0 only
    for t in range(1, T):
        prev = alpha[t - 1]
        # mix[i, r'] = log sum_r P(r_t = r' | r_{t-1} = r) * alpha[t-1, i, r]
        mix = logsumexp(prev[:, :, None] + logR[None, :, :], axis=1)
        cur = np.empty((S, R), dtype=np.float64)
        if S == 1:
            # degenerate lattice: src/hmm.py applies no lattice transition factor
            cur[:] = mix
        else:
            cur[0] = self_log + mix[0]
            cur[1:] = np.logaddexp(self_log + mix[1:], next_log + mix[:-1])
        cur += logB[t]
        alpha[t] = cur
    loglik = float(logsumexp(alpha[T - 1]))

    beta = np.zeros((T, S, R), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        nxt = logB[t + 1] + beta[t + 1]
        # rev[i, r] = log sum_r' P(r_{t+1} = r' | r_t = r) * nxt[i, r']
        rev = logsumexp(nxt[:, None, :] + logR[None, :, :], axis=2)
        if S == 1:
            beta[t] = rev
        else:
            beta[t, :S - 1] = np.logaddexp(self_log + rev[:S - 1], next_log + rev[1:])
            beta[t, S - 1] = self_log + rev[S - 1]

    if np.isfinite(loglik):
        with np.errstate(invalid="ignore"):
            log_gamma = alpha + beta - loglik
        gamma = np.where(np.isfinite(log_gamma), np.exp(log_gamma), 0.0)
    else:
        gamma = np.zeros_like(alpha)
    gamma_r = gamma.sum(axis=1)                       # (T,2)
    total = gamma_r.sum(axis=1, keepdims=True)
    np.divide(gamma_r, total, out=gamma_r, where=total > 0.0)

    xi_r = np.zeros((max(T - 1, 0), R, R), dtype=np.float64)
    if want_xi and T > 1:
        A = alpha[:T - 1]                             # (T-1,S,2)
        N = logB[1:] + beta[1:]                       # (T-1,S,2)
        # pair[t,a,b] = log sum_i alpha[t,i,a] * P(s_{t+1}=i | i) * N[t,i,b]
        pair = logsumexp(A[:, :, :, None] + N[:, :, None, :], axis=1)
        if S > 1:
            pair = pair + self_log
            # jump branch: lattice transition i -> i+1
            jump = logsumexp(A[:, :-1, :, None] + N[:, 1:, None, :], axis=1) + next_log
            pair = np.logaddexp(pair, jump)
        pair = pair + logR[None, :, :]
        if np.isfinite(loglik):
            xi_r = np.exp(pair - loglik)
    return loglik, gamma_r, xi_r


# ----------------------------------------------------------------------- public

def frame_weights(model: "AcousticModel", feats: np.ndarray, state_ids: np.ndarray,
                  params: ReliabilityParams) -> dict:
    """Reliability posteriors over a phone-sequence lattice.

    feats (T,39), state_ids (S,) lattice columns -> {'w': (T,) float64
    P(r_t = reliable | X), 'gamma_r': (T,2) float64, 'loglik': float of the product chain,
    'degenerate': bool, True when mean(w) < 0.01 or > 0.99}.
    """
    X = _check_feats(feats, model.dim)
    cols = _check_state_ids(model, state_ids)
    if not isinstance(params, ReliabilityParams):
        raise TypeError("params must be a ReliabilityParams")
    T = X.shape[0]
    rel, unrel = _emission_stack(model, X, cols, _check_kappa(params.kappa), {})

    logB = np.empty((T, cols.shape[0], N_RELIABILITY), dtype=np.float64)
    logB[:, :, RELIABLE] = rel
    logB[:, :, UNRELIABLE] = unrel

    loglik, gamma_r, _ = _product_forward_backward(
        logB, float(model.self_log), float(model.next_log),
        _log_transition(params), _log_prior(params))

    w = np.ascontiguousarray(gamma_r[:, RELIABLE], dtype=np.float64)
    mean_w = float(w.mean())
    return {"w": w, "gamma_r": gamma_r, "loglik": loglik,
            "degenerate": bool(mean_w < _DEGENERATE_LO or mean_w > _DEGENERATE_HI)}


def fit_params(model: "AcousticModel", utterances: Sequence[tuple[np.ndarray, np.ndarray]],
               params: ReliabilityParams, n_iter: int = 3
               ) -> tuple[ReliabilityParams, list[float]]:
    """EM over the reliability chain only, acoustic model fixed.

    utterances: list of (feats (T,39), state_ids (S,)). Estimates ``p_unreliable`` from the
    expected count of r = unreliable at t = 0 and the two self-transitions from expected
    transition counts; ``kappa`` is a fixed inflation and is never estimated. Returns
    (fitted params, total log-likelihood per EM iteration, non-decreasing).

    ``p_unreliable`` is an *initial-state* prior, so its M-step sees only the expected
    occupancy of r = unreliable at t = 0: on utterances that start clean it is weakly
    identified and can sit at the clipping floor of 1e-6. That is the correct constrained
    MLE, not a bug, but it means ``p_unreliable`` is not a contamination statistic. The
    identifiable one is the chain's stationary unreliable rate
    ``(1 - self_reliable) / (2 - self_reliable - self_unreliable)``; report that.
    """
    if not isinstance(params, ReliabilityParams):
        raise TypeError("params must be a ReliabilityParams")
    n_iter = int(n_iter)
    if n_iter < 0:
        raise ValueError("n_iter must be >= 0")
    kappa = _check_kappa(params.kappa)

    # Emissions do not depend on the reliability parameters, so they are built once.
    cache: dict = {}
    stacks: list[np.ndarray] = []
    for feats, state_ids in utterances:
        X = _check_feats(feats, model.dim)
        cols = _check_state_ids(model, state_ids)
        rel, unrel = _emission_stack(model, X, cols, kappa, cache)
        logB = np.empty((X.shape[0], cols.shape[0], N_RELIABILITY), dtype=np.float64)
        logB[:, :, RELIABLE] = rel
        logB[:, :, UNRELIABLE] = unrel
        stacks.append(logB)
    if not stacks:
        raise ValueError("utterances must contain at least one (feats, state_ids) pair")

    current = ReliabilityParams.from_dict(params.to_dict())
    history: list[float] = []
    for _ in range(n_iter):
        logR = _log_transition(current)
        logpi = _log_prior(current)
        total_ll = 0.0
        init_counts = np.zeros(N_RELIABILITY, dtype=np.float64)
        xi_total = np.zeros((N_RELIABILITY, N_RELIABILITY), dtype=np.float64)
        for logB in stacks:
            loglik, gamma_r, xi_r = _product_forward_backward(
                logB, float(model.self_log), float(model.next_log),
                logR, logpi, want_xi=True)
            total_ll += loglik
            init_counts += gamma_r[0]
            xi_total += xi_r.sum(axis=0)
        history.append(float(total_ll))

        # M-step: closed form for an initial distribution and a transition matrix.
        p_unrel = float(init_counts[UNRELIABLE]) / float(len(stacks))
        row_rel = float(xi_total[RELIABLE].sum())
        row_unrel = float(xi_total[UNRELIABLE].sum())
        self_rel = (float(xi_total[RELIABLE, RELIABLE]) / row_rel
                    if row_rel > 0.0 else current.self_reliable)
        self_unrel = (float(xi_total[UNRELIABLE, UNRELIABLE]) / row_unrel
                      if row_unrel > 0.0 else current.self_unreliable)
        current = ReliabilityParams(
            kappa=kappa,
            p_unreliable=float(np.clip(p_unrel, _PARAM_MIN, 1.0 - _PARAM_MIN)),
            self_reliable=float(np.clip(self_rel, _PARAM_MIN, 1.0 - _PARAM_MIN)),
            self_unreliable=float(np.clip(self_unrel, _PARAM_MIN, 1.0 - _PARAM_MIN)))
    return current, history
