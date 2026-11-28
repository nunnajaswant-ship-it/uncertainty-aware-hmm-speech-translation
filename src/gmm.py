"""Diagonal-covariance Gaussian mixture model trained with EM.

Public API is frozen in docs/CONTRACTS.md (section src/gmm.py). All internal
arrays are ``np.float64``.

Conventions
-----------
per-component log density, with ``d`` indexing the feature dimension::

    log N(x; mu_k, diag(var_k)) = -0.5 * sum_d [log(2*pi*var_d)
                                                + (x_d - mu_d)**2 / var_d]

The mixture log density is ``logsumexp_k(log N(x; mu_k, var_k) + log w_k)``.

``var_floor`` is applied to every variance at every M-step, so the model family
is the constrained one and EM stays monotone while the floor is active.

Components whose total responsibility drops below ``min_count`` (empty or
numerically dead) are re-seeded to the global data mean/variance and given a
weight of ``min_count / T`` before the weights are renormalised. This is the
only non-standard step and it is reachable only for degenerate data.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))
_BLOCK = 2048          # rows per chunk, keeps peak memory bounded
_INIT_MAX_ROWS = 2000  # subsample size used by the k-means++ initialiser
_INIT_LLOYD = 10       # Lloyd refinement iterations during initialisation


class DiagonalGMM:
    """Diagonal-covariance GMM: weights (K,), means (K,D), variances (K,D)."""

    def __init__(self, n_components: int, dim: int, var_floor: float = 1e-3,
                 seed: int = 0) -> None:
        """n_components K, feature dim D; deterministic initialisation from `seed`."""
        if int(n_components) < 1:
            raise ValueError("n_components must be >= 1")
        if int(dim) < 1:
            raise ValueError("dim must be >= 1")
        if not np.isfinite(var_floor) or float(var_floor) <= 0.0:
            raise ValueError("var_floor must be finite and > 0")
        self.n_components = int(n_components)
        self.dim = int(dim)
        self.var_floor = float(var_floor)
        self.seed = int(seed)

        # Deterministic prior parameters, used until fit() sees data.
        self.weights = np.full(self.n_components, 1.0 / self.n_components,
                               dtype=np.float64)
        self.means = np.zeros((self.n_components, self.dim), dtype=np.float64)
        self.variances = np.ones((self.n_components, self.dim), dtype=np.float64)
        self._fitted = False
        self._sync()

    # ------------------------------------------------------------------ internals

    def _sync(self) -> None:
        """Cache log weights, log normalisers and inverse variances."""
        if not np.all(np.isfinite(self.variances)):
            raise ValueError("variances must be finite")
        if np.any(self.variances <= 0.0):
            raise ValueError("variances must be > 0 (apply var_floor)")
        self._log_w = np.log(self.weights)
        # -0.5 * (D*log(2*pi) + sum_d log var_d)
        self._log_norm = -0.5 * (self.dim * _LOG_2PI
                                 + np.log(self.variances).sum(axis=1))
        self._inv_var = 1.0 / self.variances

    def _comp_log_prob_2d(self, X: np.ndarray) -> np.ndarray:
        """X (T,D) -> (T,K) log w_k + log N(x_t; mu_k, diag(var_k))."""
        T = X.shape[0]
        out = np.empty((T, self.n_components), dtype=np.float64)
        for s in range(0, T, _BLOCK):
            e = min(s + _BLOCK, T)
            diff = X[s:e, None, :] - self.means[None, :, :]
            quad = np.einsum("tkd,kd->tk", diff * diff, self._inv_var)
            out[s:e] = self._log_norm[None, :] - 0.5 * quad + self._log_w[None, :]
        return out

    def _nearest(self, X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """X (T,D), centers (K,D) -> (T,) index of the nearest centre."""
        lab = np.empty(X.shape[0], dtype=np.int64)
        c2 = (centers * centers).sum(axis=1)[None, :]
        for s in range(0, X.shape[0], _BLOCK):
            e = min(s + _BLOCK, X.shape[0])
            blk = X[s:e]
            d2 = (blk * blk).sum(axis=1)[:, None] - 2.0 * (blk @ centers.T) + c2
            lab[s:e] = np.argmin(d2, axis=1)
        return lab

    def _init_from_data(self, X: np.ndarray) -> None:
        """k-means++ seeding + Lloyd refinement + hard-assignment M-step."""
        rng = np.random.default_rng(self.seed)
        T = X.shape[0]
        K = self.n_components
        if T > _INIT_MAX_ROWS:
            sub = X[np.sort(rng.choice(T, size=_INIT_MAX_ROWS, replace=False))]
        else:
            sub = X
        n = sub.shape[0]
        centers = np.empty((K, self.dim), dtype=np.float64)
        centers[0] = sub[int(rng.integers(n))]
        closest = ((sub - centers[0]) ** 2).sum(axis=1)
        for k in range(1, K):
            total = float(closest.sum())
            if not np.isfinite(total) or total <= 0.0:
                centers[k] = sub[int(rng.integers(n))]
            else:
                centers[k] = sub[int(rng.choice(n, p=closest / total))]
            dist = ((sub - centers[k]) ** 2).sum(axis=1)
            closest = np.minimum(closest, dist)
        for _ in range(_INIT_LLOYD):
            lab = self._nearest(sub, centers)
            for k in range(K):
                members = sub[lab == k]
                if members.shape[0]:
                    centers[k] = members.mean(axis=0)
        lab = self._nearest(X, centers)
        resp = np.zeros((T, K), dtype=np.float64)
        resp[np.arange(T), lab] = 1.0
        self._m_step(X, resp, min_count=1.0)
        self._fitted = True

    def _m_step(self, X: np.ndarray, resp: np.ndarray, min_count: float) -> None:
        """Maximise the expected complete log-likelihood under `resp` (T,K)."""
        T = X.shape[0]
        K = self.n_components
        counts = resp.sum(axis=0)
        gmean = X.mean(axis=0)
        gvar = np.maximum(X.var(axis=0), self.var_floor)

        means = np.empty_like(self.means)
        variances = np.empty_like(self.variances)
        for k in range(K):
            nk = float(counts[k])
            if not np.isfinite(nk) or nk <= 0.0:
                means[k] = gmean
                variances[k] = gvar
                continue
            mu = np.zeros(self.dim, dtype=np.float64)
            for s in range(0, T, _BLOCK):
                e = min(s + _BLOCK, T)
                mu += resp[s:e, k] @ X[s:e]
            mu /= nk
            var = np.zeros(self.dim, dtype=np.float64)
            for s in range(0, T, _BLOCK):
                e = min(s + _BLOCK, T)
                diff = X[s:e] - mu
                var += resp[s:e, k] @ (diff * diff)
            var /= nk
            means[k] = mu
            variances[k] = np.maximum(var, self.var_floor)

        counts = np.where(np.isfinite(counts), counts, 0.0).copy()
        dead = counts < float(min_count)
        if dead.any():
            means[dead] = gmean
            variances[dead] = gvar
            counts[dead] = float(min_count)
        total = float(counts.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("responsibilities carry no mass")
        self.weights = counts / total
        self.means = means
        self.variances = variances
        self._sync()

    # ------------------------------------------------------------------ public

    def component_log_prob(self, x: np.ndarray) -> np.ndarray:
        """x (D,) -> (K,) log N(x; mu_k, diag(var_k)) + log w_k (2-D x -> (T,K))."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"expected feature dim {self.dim}, got {arr.shape[0]}")
            return self._comp_log_prob_2d(arr[None, :])[0]
        if arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(f"expected feature dim {self.dim}, got {arr.shape[1]}")
            return self._comp_log_prob_2d(arr)
        raise ValueError("x must be 1-D (D,) or 2-D (T,D)")

    def log_prob(self, X: np.ndarray) -> np.ndarray:
        """X (T,D) -> (T,) mixture log density, log-sum-exp over components."""
        X = self._check_X(X)
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return logsumexp(self._comp_log_prob_2d(X), axis=1)

    def posteriors(self, X: np.ndarray) -> np.ndarray:
        """X (T,D) -> (T,K) responsibilities; each row sums to 1."""
        X = self._check_X(X)
        T = X.shape[0]
        if T == 0:
            return np.empty((0, self.n_components), dtype=np.float64)
        lp = self._comp_log_prob_2d(X)
        norm = logsumexp(lp, axis=1)
        post = np.exp(lp - norm[:, None])
        bad = ~np.isfinite(norm)
        if bad.any():
            post[bad] = 1.0 / self.n_components
        return post

    def fit(self, X: np.ndarray, resp: np.ndarray | None = None,
            n_iter: int = 1, min_count: float = 1.0) -> float:
        """Run `n_iter` EM passes on X (T,D); returns mean log-likelihood per frame.

        ``resp`` (T,K) is used as given when supplied: it is a per-frame weight
        matrix, so a GMM embedded in an HMM can be updated with ``resp = gamma``
        of its owning state, including rows of exact zeros.
        """
        X = self._check_X(X)
        if X.shape[0] == 0:
            raise ValueError("cannot fit on an empty batch")
        if int(n_iter) < 0:
            raise ValueError("n_iter must be >= 0")
        if resp is not None:
            resp = np.asarray(resp, dtype=np.float64)
            if resp.shape != (X.shape[0], self.n_components):
                raise ValueError("resp must have shape (T, n_components)")
            if not np.all(np.isfinite(resp)):
                raise ValueError("resp contains non-finite values")
            if np.any(resp < 0.0):
                raise ValueError("resp must be non-negative")
            if float(resp.sum()) <= 0.0:
                raise ValueError("resp carries no mass")
            # resp is used as given: an extra per-frame weight is meaningful for a
            # GMM embedded in an HMM (resp = gamma of the owning state). Rows of
            # exact zeros are legitimate (state unreachable at that frame).
        if int(n_iter) == 0:
            return float(self.log_prob(X).mean())
        if not self._fitted and resp is None:
            self._init_from_data(X)
        ll = float("-inf")
        for _ in range(int(n_iter)):
            R = resp if resp is not None else self.posteriors(X)
            self._m_step(X, R, min_count)
            self._fitted = True
            ll = float(self.log_prob(X).mean())
        return ll

    def to_dict(self) -> dict:
        """JSON-safe dict of the parameters (arrays as nested lists)."""
        return {
            "n_components": self.n_components,
            "dim": self.dim,
            "var_floor": self.var_floor,
            "seed": self.seed,
            "weights": self.weights.tolist(),
            "means": self.means.tolist(),
            "variances": self.variances.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DiagonalGMM":
        """Rebuild a DiagonalGMM from `to_dict()` output."""
        model = cls(int(d["n_components"]), int(d["dim"]),
                    var_floor=float(d.get("var_floor", 1e-3)),
                    seed=int(d.get("seed", 0)))
        weights = np.asarray(d["weights"], dtype=np.float64).reshape(model.n_components)
        means = np.asarray(d["means"], dtype=np.float64).reshape(
            model.n_components, model.dim)
        variances = np.asarray(d["variances"], dtype=np.float64).reshape(
            model.n_components, model.dim)
        if np.any(variances < model.var_floor):
            raise ValueError("stored variances violate var_floor")
        model.weights = weights
        model.means = means
        model.variances = variances
        model._fitted = True
        model._sync()
        return model

    # ------------------------------------------------------------------ helpers

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"X must be (T,{self.dim}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("X contains non-finite values")
        return arr

    def __repr__(self) -> str:
        return (f"DiagonalGMM(n_components={self.n_components}, dim={self.dim}, "
                f"var_floor={self.var_floor}, seed={self.seed})")
