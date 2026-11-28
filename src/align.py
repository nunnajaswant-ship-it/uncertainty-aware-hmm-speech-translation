"""Statistical word alignment: IBM Model 1 and the first-order HMM of Och & Ney (2003).

Notation follows the paper: ``e`` is the source (English) sentence of length ``I``,
``f`` is the target (German) sentence of length ``J``.  Source position 0 is an
explicit empty word (NULL); real source words are positions 1..I.

The alignment model is

    P(f, a | e) = p(J | I) * prod_j p(a_j | a_{j-1}, I) * p(f_j | e_{a_j})

with jump-width transitions ``c(i - i')`` normalised per conditioning position and
an explicit empty-word probability ``p0``.  ``p(J | I)`` does not depend on any
estimated parameter, so it is omitted from the reported log-likelihoods.

Public API is frozen in ``docs/CONTRACTS.md``.  Every table is held sparsely in
nested dicts keyed by word strings; all arithmetic is in log space.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

#: Sentinel used for the explicit empty source word.  It cannot collide with a
#: normalised corpus token because tokenisation strips angle brackets.
NULL_WORD = "<null>"

#: Finite log floor.  exp(-745) is 5e-324, i.e. the smallest positive float64.
_LOG_FLOOR = -745.0


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------


def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """Overflow-safe log(sum(exp(a))) along one axis; returns float when axis is None."""
    a = np.asarray(a, dtype=np.float64)
    if axis is None:
        m = float(np.max(a)) if a.size else -math.inf
        if not math.isfinite(m):
            return m
        return m + math.log(float(np.sum(np.exp(a - m))))
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = m + np.log(s)
    return np.squeeze(out, axis=axis)


def _safe_log(x: float) -> float:
    """log of a probability clipped away from exactly zero."""
    return math.log(x) if x > 0.0 else _LOG_FLOOR


def _word_counts(words: Sequence[str]) -> dict[str, int]:
    """Preserve first-seen order while counting duplicate words."""
    out: dict[str, int] = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return out


def _lookup_row(log_t: dict[str, dict[str, float]], fw: str,
                source_words: Sequence[str]) -> np.ndarray:
    """One row of the sparse log t-table over a list of source word types."""
    row = log_t.get(fw)
    if row is None:
        return np.full(len(source_words), _LOG_FLOOR, dtype=np.float64)
    return np.fromiter((row.get(w, _LOG_FLOOR) for w in source_words),
                       dtype=np.float64, count=len(source_words))


def _mstep_lexical(counts: dict[str, dict[str, float]]
                   ) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """t(f|e) = c(f,e) / sum_f' c(f',e); returns (log t-table, normaliser per e)."""
    norm: dict[str, float] = {}
    for row in counts.values():
        for ew, c in row.items():
            norm[ew] = norm.get(ew, 0.0) + c
    log_t: dict[str, dict[str, float]] = {}
    for fw, row in counts.items():
        out: dict[str, float] = {}
        for ew, c in row.items():
            denom = norm.get(ew, 0.0)
            out[ew] = math.log(c / denom) if c > 0.0 and denom > 0.0 else _LOG_FLOOR
        log_t[fw] = out
    return log_t, norm


def _flatten_log_table(log_t: dict[str, dict[str, float]]
                       ) -> dict[tuple[str, str], float]:
    """Sparse log t-table -> {(f, e): p} public representation."""
    out: dict[tuple[str, str], float] = {}
    for fw, row in log_t.items():
        for ew, lp in row.items():
            if lp > _LOG_FLOOR:
                out[(fw, ew)] = math.exp(lp)
    return out


# ---------------------------------------------------------------------------
# IBM Model 1
# ---------------------------------------------------------------------------


def _prepare_ibm1_pair(e: Sequence[str], f: Sequence[str]):
    """Precompute unique-word counts for one sentence pair in both directions."""
    uf_counts = _word_counts(f)
    uf = list(uf_counts)
    mf = np.fromiter(uf_counts.values(), dtype=np.float64, count=len(uf))

    # NULL is always the first source candidate; its multiplicity is one.
    ue = [NULL_WORD]
    me = [1.0]
    seen = {NULL_WORD: 0}
    for w in e:
        k = seen.get(w)
        if k is None:
            seen[w] = len(ue)
            ue.append(w)
            me.append(1.0)
        else:
            me[k] += 1.0
    me_arr = np.asarray(me, dtype=np.float64)
    return uf, mf, ue, me_arr, len(f), len(e)


def _normalise_log_table(log_t: dict[str, dict[str, float]]
                         ) -> dict[str, dict[str, float]]:
    """Enforce sum_f t(f|e) = 1 for every source word ``e`` present in the table."""
    norm: dict[str, float] = {}
    for row in log_t.values():
        for ew, lp in row.items():
            norm[ew] = norm.get(ew, 0.0) + math.exp(lp)
    for row in log_t.values():
        for ew in row:
            row[ew] -= math.log(norm[ew])
    return log_t


def _initial_ibm1_table(prepared) -> dict[str, dict[str, float]]:
    """Uniform over the source word types present in each pair plus NULL.

    The raw table is renormalised per source word so the first E-step already
    evaluates a proper conditional distribution; without that, the initial
    likelihood can be artificially high and the first EM update appears to
    decrease it.
    """
    log_t: dict[str, dict[str, float]] = {}
    for uf, _mf, ue, _me, _J, _I in prepared:
        lp = -math.log(len(ue))
        for fw in uf:
            row = log_t.get(fw)
            if row is None:
                row = {}
                log_t[fw] = row
            for ew in ue:
                # first occurrence wins; this only sets relative initial weights
                if ew not in row:
                    row[ew] = lp
    return _normalise_log_table(log_t)


def _ibm1_estep(prepared, log_t: dict[str, dict[str, float]],
                update_counts: bool):
    """One E-step.  Returns (corpus log-likelihood, expected counts or None)."""
    counts: dict[str, dict[str, float]] | None = {} if update_counts else None
    ll = 0.0
    for uf, mf, ue, me, J, I in prepared:
        if J == 0:
            continue
        log_me = np.log(me)
        L = np.empty((len(uf), len(ue)), dtype=np.float64)
        for a, fw in enumerate(uf):
            L[a] = _lookup_row(log_t, fw, ue)
        L += log_me[None, :]
        log_z = _logsumexp(L, axis=1)  # (nf,)
        ll += float(mf @ log_z) - J * math.log(I + 1)
        if counts is None:
            continue
        post = np.exp(L - log_z[:, None]) * mf[:, None]  # (nf, ne)
        for a, fw in enumerate(uf):
            row = counts.get(fw)
            if row is None:
                row = {}
                counts[fw] = row
            prow = post[a]
            for b in range(len(ue)):
                v = float(prow[b])
                if v > 0.0:
                    ew = ue[b]
                    row[ew] = row.get(ew, 0.0) + v
    return ll, counts


def train_ibm1(pairs: list[tuple[list[str], list[str]]], n_iter: int = 5
               ) -> tuple[dict[tuple[str, str], float], list[float]]:
    """EM for IBM Model 1.

    ``pairs`` is a list of ``(e, f)`` with ``e`` the English source sentence and
    ``f`` the German target sentence.  Returns ``(t, history)`` where ``t`` maps
    ``(f_word, e_word) -> float`` and ``history`` has ``n_iter + 1`` corpus
    log-likelihood values: the initial model followed by one per M-step.
    """
    prepared = [_prepare_ibm1_pair(e, f) for e, f in pairs]
    log_t = _initial_ibm1_table(prepared) if prepared else {}

    history: list[float] = []
    if n_iter <= 0:
        ll, _ = _ibm1_estep(prepared, log_t, update_counts=False)
        return _flatten_log_table(log_t), [ll]

    for _ in range(n_iter):
        ll, counts = _ibm1_estep(prepared, log_t, update_counts=True)
        history.append(ll)
        if counts is None or not counts:
            break
        log_t, _norm = _mstep_lexical(counts)

    # Measure the returned table itself so history[-1] always describes t.
    ll_final, _ = _ibm1_estep(prepared, log_t, update_counts=False)
    history.append(ll_final)
    return _flatten_log_table(log_t), history


def viterbi_ibm1(e: list[str], f: list[str], t: dict[tuple[str, str], float]
                 ) -> list[int]:
    """For each target word ``f[j]``, argmax source index over NULL and ``e``.

    Returns ``len(f)`` ints using 0-based real-word indices; -1 denotes the
    empty word.  Ties prefer the empty word, and an unseen target word falls
    back to NULL.
    """
    out: list[int] = []
    for fw in f:
        best_i = 0
        best_p = t.get((fw, NULL_WORD), 0.0)
        for i, ew in enumerate(e, start=1):
            p = t.get((fw, ew), 0.0)
            if p > best_p:
                best_p = p
                best_i = i
        out.append(best_i - 1 if best_i > 0 else -1)
    return out


def _viterbi_ibm1_nested(e: Sequence[str], f: Sequence[str],
                         log_t: dict[str, dict[str, float]]) -> list[int]:
    """Log-space IBM1 Viterbi used for jump-width initialisation."""
    source = [NULL_WORD, *e]
    out: list[int] = []
    for fw in f:
        row = log_t.get(fw)
        best_i = 0
        best_v = row.get(NULL_WORD, _LOG_FLOOR) if row is not None else _LOG_FLOOR
        for i, ew in enumerate(source[1:], start=1):
            v = row.get(ew, _LOG_FLOOR) if row is not None else _LOG_FLOOR
            if v > best_v:
                best_v = v
                best_i = i
        out.append(best_i)
    return out


# ---------------------------------------------------------------------------
# HMM alignment model
# ---------------------------------------------------------------------------


class _HMMPair:
    """One sentence pair with the index maps needed by both recursions."""

    __slots__ = ("e", "f", "I", "J", "ue", "e_idx", "uf", "f_idx",
                 "fmat", "emat")

    def __init__(self, e: Sequence[str], f: Sequence[str]):
        self.e = list(e)
        self.f = list(f)
        self.I = len(self.e)
        self.J = len(self.f)

        self.ue = [NULL_WORD]
        seen: dict[str, int] = {NULL_WORD: 0}
        self.e_idx = np.zeros(self.I + 1, dtype=np.int64)
        for i, w in enumerate(self.e, start=1):
            k = seen.get(w)
            if k is None:
                seen[w] = len(self.ue)
                self.ue.append(w)
                k = seen[w]
            self.e_idx[i] = k

        uf_counts = _word_counts(self.f)
        self.uf = list(uf_counts)
        fmap = {w: k for k, w in enumerate(self.uf)}
        self.f_idx = np.fromiter((fmap[w] for w in self.f),
                                 dtype=np.int64, count=self.J)

        # one-hot maps for grouping posterior mass by word type
        self.fmat = np.zeros((self.J, len(self.uf)), dtype=np.float64)
        if self.J:
            self.fmat[np.arange(self.J), self.f_idx] = 1.0
        self.emat = np.zeros((self.I + 1, len(self.ue)), dtype=np.float64)
        self.emat[np.arange(self.I + 1), self.e_idx] = 1.0


def _hmm_emissions(pair: _HMMPair, log_t: dict[str, dict[str, float]]
                   ) -> np.ndarray:
    """(J, I+1) emission log-probs for one pair.

    A target word never seen in the lexical table is treated as an insertion:
    its only plausible source is the empty word.  Without that backoff an OOV
    German word would be forced onto whichever source position the transition
    prior happens to favour.
    """
    if pair.J == 0:
        return np.zeros((0, pair.I + 1), dtype=np.float64)
    L = np.empty((len(pair.uf), len(pair.ue)), dtype=np.float64)
    for a, fw in enumerate(pair.uf):
        if fw in log_t:
            L[a] = _lookup_row(log_t, fw, pair.ue)
        else:
            L[a] = _LOG_FLOOR
            L[a, 0] = 0.0  # pair.ue[0] is NULL_WORD
    return L[pair.f_idx[:, None], pair.e_idx[None, :]]


def _hmm_transition(I: int, c_log: np.ndarray, offset: int, p0: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(I+1, I+1) log transition matrix and its exponentiated copy.

    Row index is the previous source position ``i'``, column index the current
    position ``i``.  Column 0 is the empty word with probability ``p0``; columns
    1..I share the remaining mass according to jump width ``c(i - i')``.
    """
    if I == 0:
        return np.zeros((1, 1), dtype=np.float64), np.ones((1, 1), dtype=np.float64)

    idx = np.arange(I + 1)
    d = idx[None, :] - idx[:, None]  # (i', i)
    raw = d + offset
    # Jump widths outside the trained window (long sentences, or a direction swap) must not
    # crash: clamp the lookup and charge a fixed penalty so probability mass still decreases
    # with distance but stays finite.
    inb = (raw >= 0) & (raw < len(c_log))
    log_c = c_log[np.clip(raw, 0, len(c_log) - 1)]
    if not inb.all():
        log_c = np.where(inb, log_c, float(np.min(c_log)) - 12.0)
    log_z = _logsumexp(log_c[:, 1:], axis=1)  # per previous position

    log_p0 = _safe_log(p0)
    log_move = _safe_log(1.0 - p0)
    log_t = np.empty((I + 1, I + 1), dtype=np.float64)
    log_t[:, 0] = log_p0
    log_t[:, 1:] = log_move + log_c[:, 1:] - log_z[:, None]
    return log_t, np.exp(log_t)


def _hmm_forward(log_b: np.ndarray, log_t: np.ndarray, init_log: np.ndarray
                 ) -> tuple[float, np.ndarray]:
    """Log forward recursion.  Returns (loglik, alpha (J, I+1))."""
    J = log_b.shape[0]
    alpha = np.empty_like(log_b)
    if J == 0:
        return 0.0, alpha
    alpha[0] = init_log + log_b[0]
    for j in range(1, J):
        alpha[j] = log_b[j] + _logsumexp(alpha[j - 1][:, None] + log_t, axis=0)
    return float(_logsumexp(alpha[-1])), alpha


def _hmm_backward(log_b: np.ndarray, log_t: np.ndarray) -> np.ndarray:
    """Log backward recursion with beta[J-1] = 0; returns (J, I+1)."""
    J = log_b.shape[0]
    beta = np.zeros_like(log_b)
    for j in range(J - 2, -1, -1):
        beta[j] = _logsumexp(log_t + (log_b[j + 1] + beta[j + 1])[None, :], axis=1)
    return beta


class HMMAligner:
    """First-order alignment HMM with jump-width transitions and an empty word.

    ``p0`` is the (fixed) probability of jumping to the empty source word; the
    paper optimises it on held-out data.  After :meth:`fit`, ``t`` is the sparse
    lexical translation table ``{(f_word, e_word): p}``, ``jump_logprobs`` the
    log of the global jump-width weights ``c`` (index ``d + jump_offset``), and
    ``history`` the corpus log-likelihood after each M-step.
    """

    def __init__(self, p0: float = 0.2):
        if not 0.0 <= p0 <= 1.0:
            raise ValueError(f"p0 must be in [0, 1], got {p0!r}")
        self.p0 = float(p0)
        self._log_t_cache = None
        self.t: dict[tuple[str, str], float] = {}
        self.jump_logprobs: np.ndarray = np.zeros(1, dtype=np.float64)
        self.jump_offset: int = 0
        self.history: list[float] = []

    # -- transition helpers -------------------------------------------------

    def _transition_cache_for(self, I: int, cache: dict[int, tuple]
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hit = cache.get(I)
        if hit is None:
            log_t, exp_t = _hmm_transition(I, self.jump_logprobs,
                                           self.jump_offset, self.p0)
            hit = (log_t, exp_t, log_t[0].copy())
            cache[I] = hit
        return hit

    # -- training -----------------------------------------------------------

    def fit(self, pairs: list[tuple[list[str], list[str]]],
            t_init: dict[tuple[str, str], float], n_iter: int = 5) -> list[float]:
        self._log_t_cache = None
        """EM for the HMM alignment model, warm-started from an IBM1 t-table.

        Returns the corpus log-likelihood history with ``n_iter + 1`` entries
        (initial model plus one value after each M-step).
        """
        reps = [_HMMPair(e, f) for e, f in pairs]
        max_I = max((p.I for p in reps), default=0)
        self.jump_offset = max_I
        n_d = 2 * max_I + 1

        log_t = self._log_table_from_probs(t_init)
        if not log_t:
            log_t = self._initial_table(reps)

        # Initial jump-width weights: Laplace-smoothed counts from IBM1 Viterbi.
        jump_counts = np.ones(n_d, dtype=np.float64)
        offset = self.jump_offset
        for p in reps:
            path = _viterbi_ibm1_nested(p.e, p.f, log_t)
            prev = path[0] if path else 0
            for cur in path[1:]:
                if prev > 0 and cur > 0:
                    jump_counts[cur - prev + offset] += 1.0
                prev = cur
        self.jump_logprobs = self._normalise_jump_counts(jump_counts)

        if n_iter <= 0:
            ll = self._corpus_loglik(reps, log_t)
            self.history = [ll]
            self.t = _flatten_log_table(log_t)
            return list(self.history)

        history: list[float] = []
        for _ in range(n_iter):
            cache: dict[int, tuple] = {}
            counts: dict[str, dict[str, float]] = {}
            jump_counts = np.zeros(n_d, dtype=np.float64)
            n_by_len: dict[int, np.ndarray] = {}
            ll_total = 0.0
            for p in reps:
                ll, c, jc, nb = self._estep(p, log_t, cache)
                ll_total += ll
                for fw, row in c.items():
                    dst = counts.get(fw)
                    if dst is None:
                        counts[fw] = row
                    else:
                        for ew, v in row.items():
                            dst[ew] = dst.get(ew, 0.0) + v
                jump_counts += jc
                acc = n_by_len.get(p.I)
                if acc is None:
                    n_by_len[p.I] = nb
                else:
                    acc += nb
            history.append(ll_total)
            log_t, _norm = _mstep_lexical(counts)
            self.jump_logprobs = self._jump_mstep(
                jump_counts, n_by_len, self.jump_logprobs)

        ll_final = self._corpus_loglik(reps, log_t)
        history.append(ll_final)
        self.history = history
        self.t = _flatten_log_table(log_t)
        return list(history)

    @staticmethod
    def _log_table_from_probs(t: dict[tuple[str, str], float]
                              ) -> dict[str, dict[str, float]]:
        log_t: dict[str, dict[str, float]] = {}
        for (fw, ew), p in t.items():
            if p <= 0.0:
                continue
            row = log_t.get(fw)
            if row is None:
                row = {}
                log_t[fw] = row
            row[ew] = math.log(p)
        return log_t

    @staticmethod
    def _initial_table(reps: Iterable[_HMMPair]) -> dict[str, dict[str, float]]:
        """Uniform fallback when no IBM1 table is supplied (renormalised per e)."""
        log_t: dict[str, dict[str, float]] = {}
        for p in reps:
            lp = -math.log(p.I + 1)
            for fw in p.uf:
                row = log_t.get(fw)
                if row is None:
                    row = {}
                    log_t[fw] = row
                for ew in p.ue:
                    if ew not in row:
                        row[ew] = lp
        return _normalise_log_table(log_t)

    def _estep(self, p: _HMMPair, log_t: dict[str, dict[str, float]],
               cache: dict[int, tuple]):
        """Forward-backward for one pair; returns (ll, lexical counts, jumps)."""
        if p.J == 0:
            empty: dict[str, dict[str, float]] = {}
            return 0.0, empty, np.zeros_like(self.jump_logprobs)

        log_b = _hmm_emissions(p, log_t)
        log_trans, exp_trans, init_log = self._transition_cache_for(p.I, cache)
        ll, alpha = _hmm_forward(log_b, log_trans, init_log)
        beta = _hmm_backward(log_b, log_trans)

        gamma = np.exp(alpha + beta - ll)  # (J, I+1)
        # Group posterior mass by target word type and source word type.
        grouped = (p.fmat.T @ gamma) @ p.emat  # (nf, ne)
        counts: dict[str, dict[str, float]] = {}
        for a, fw in enumerate(p.uf):
            row: dict[str, float] = {}
            vals = grouped[a]
            for b in range(len(p.ue)):
                v = float(vals[b])
                if v > 0.0:
                    row[p.ue[b]] = v
            counts[fw] = row

        jumps = np.zeros_like(self.jump_logprobs)
        n_by_prev = np.zeros(p.I + 1, dtype=np.float64)
        if p.J > 0:
            # The first alignment is drawn from position 0 (NULL) as well, so its
            # expected non-empty transitions contribute to the jump statistics.
            first = gamma[0, 1:]
            n_by_prev[0] += float(first.sum())
            if p.I > 0:
                d0 = np.arange(1, p.I + 1) + self.jump_offset
                jumps += np.bincount(d0, weights=first, minlength=len(jumps))
        if p.J > 1:
            # xi_t(i', i) = alpha[t,i'] + logT[i',i] + logB[t+1,i] + beta[t+1,i] - ll
            wsum = np.zeros((p.I + 1, p.I + 1), dtype=np.float64)
            for t in range(p.J - 1):
                future = np.exp(log_b[t + 1] + beta[t + 1] - ll)  # (I+1,)
                wsum += np.exp(alpha[t])[:, None] * exp_trans * future[None, :]
            sub = wsum[:, 1:]  # all previous positions, non-empty destinations
            n_by_prev += sub.sum(axis=1)
            if sub.size:
                rows = np.arange(p.I + 1)
                cols = np.arange(1, p.I + 1)
                d = (cols[None, :] - rows[:, None]).ravel() + self.jump_offset
                jumps += np.bincount(d, weights=sub.ravel(),
                                     minlength=len(jumps))
        return ll, counts, jumps, n_by_prev

    def _corpus_loglik(self, reps: Sequence[_HMMPair],
                       log_t: dict[str, dict[str, float]]) -> float:
        cache: dict[int, tuple] = {}
        total = 0.0
        for p in reps:
            if p.J == 0:
                continue
            log_b = _hmm_emissions(p, log_t)
            log_trans, _exp, init_log = self._transition_cache_for(p.I, cache)
            ll, _alpha = _hmm_forward(log_b, log_trans, init_log)
            total += ll
        return total

    @staticmethod
    def _jump_mstep(counts: np.ndarray, n_by_len: dict[int, np.ndarray],
                    old_log: np.ndarray, n_fixed: int = 40) -> np.ndarray:
        """Exact M-step for the shared jump-width weights ``c``.

        The transition normaliser ``Z_{I,i'} = sum_{i=1..I} c(i - i')`` couples
        all jump widths, so simply normalising expected counts is not the EM
        update.  The stationary condition

            c(d) = A(d) / sum_{I,i'} N(I,i') / Z_{I,i'} [i' + d in 1..I]

        is solved by a few fixed-point iterations, where ``A(d)`` are the
        expected jump counts and ``N(I,i')`` the expected number of non-empty
        transitions leaving position ``i'`` in sentences of length ``I``.
        """
        total = float(counts.sum())
        if total <= 0.0:
            return old_log
        n_d = len(counts)
        offset = (n_d - 1) // 2
        c = np.maximum(counts / total, 1e-15)
        c /= c.sum()

        for _ in range(n_fixed):
            k = np.zeros(n_d, dtype=np.float64)
            for I, n_prev in n_by_len.items():
                if I == 0:
                    continue
                idx = np.arange(I + 1)
                cvals = c[offset + (idx[None, :] - idx[:, None])]
                z = cvals[:, 1:].sum(axis=1)  # one normaliser per i'
                dest = offset + np.arange(1, I + 1)
                for ip in range(I + 1):
                    nv = float(n_prev[ip])
                    if nv <= 0.0 or z[ip] <= 0.0:
                        continue
                    k[dest - ip] += nv / z[ip]
            new = np.zeros(n_d, dtype=np.float64)
            pos = (counts > 0.0) & (k > 0.0)
            new[pos] = counts[pos] / k[pos]
            new[~pos] = c[~pos]
            s = float(new.sum())
            if s <= 0.0:
                break
            new /= s
            new = np.maximum(new, 1e-12)
            new /= new.sum()
            if np.max(np.abs(new - c)) < 1e-13:
                c = new
                break
            c = new
        with np.errstate(divide="ignore"):
            return np.log(c)

    @staticmethod
    def _normalise_jump_counts(counts: np.ndarray) -> np.ndarray:
        total = float(counts.sum())
        if total <= 0.0:
            return np.zeros_like(counts)
        probs = counts / total
        with np.errstate(divide="ignore"):
            return np.log(np.maximum(probs, 1e-12))

    # -- inference ----------------------------------------------------------

    def viterbi(self, e: list[str], f: list[str]) -> list[int]:
        """Viterbi alignment: exactly ``len(f)`` 0-based indices; -1 is NULL."""
        p = _HMMPair(e, f)
        if p.J == 0:
            return []
        if not self.t:
            return [-1] * p.J
        if self._log_t_cache is None:
            self._log_t_cache = self._log_table_from_probs(self.t)
        log_t = self._log_t_cache
        if not log_t:
            return [-1] * p.J
        cache: dict[int, tuple] = {}
        log_b = _hmm_emissions(p, log_t)
        log_trans, _exp, init_log = self._transition_cache_for(p.I, cache)

        J, S = log_b.shape
        delta = np.empty_like(log_b)
        psi = np.zeros((J, S), dtype=np.int64)
        delta[0] = init_log + log_b[0]
        for j in range(1, J):
            cand = delta[j - 1][:, None] + log_trans  # (prev, cur)
            psi[j] = np.argmax(cand, axis=0)
            delta[j] = log_b[j] + np.max(cand, axis=0)

        path = np.empty(J, dtype=np.int64)
        path[-1] = int(np.argmax(delta[-1]))
        for j in range(J - 1, 0, -1):
            path[j - 1] = psi[j, path[j]]
        # internal lattice uses 0 for NULL and 1..I for real words
        return [int(x) - 1 if int(x) > 0 else -1 for x in path]


# ---------------------------------------------------------------------------
# symmetrisation
# ---------------------------------------------------------------------------


def symmetrise(fwd: list[int], bwd: list[int], method: str = "intersection"
               ) -> list[tuple[int, int]]:
    """Combine two directional Viterbi alignments.

    ``fwd[j]`` is the 0-based source index aligned to target word ``j`` (or -1
    for NULL); ``bwd[i]`` is the 0-based target index aligned to source word
    ``i`` (or -1).  Returns sorted ``(source_index, target_index)`` pairs using
    1-based real-word indices on both sides; NULL links are dropped.
    """
    if method not in ("intersection", "union"):
        raise ValueError(f"method must be 'intersection' or 'union', got {method!r}")

    # keep only real-word links, still in 0-based model coordinates
    fwd_pairs = [(int(i), j) for j, i in enumerate(fwd) if 0 <= int(i) < len(bwd)]
    bwd_pairs = [(i, int(j)) for i, j in enumerate(bwd) if 0 <= int(j) < len(fwd)]

    if method == "intersection":
        bwd_set = set(bwd_pairs)
        pairs = {(i, j) for i, j in fwd_pairs if (i, j) in bwd_set}
    else:
        pairs = set(fwd_pairs) | set(bwd_pairs)
    return sorted((i + 1, j + 1) for i, j in pairs)
