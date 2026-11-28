"""Left-to-right HMM inference over a flat lattice, in log space.

Public API is frozen in docs/CONTRACTS.md (section src/hmm.py).

Lattice: S states, and exactly two transitions per state - ``i -> i`` (self) and
``i -> i+1`` (next), both with the same log probability for every i. The last
state therefore has a self-loop only. A path starts in a state allowed by
``start_log`` (default: state 0 with log 1, all others -inf) and ends in any
state; there is no explicit end-of-utterance transition, so ``loglik`` is the
total probability of all paths through all T frames.

All recursions are in log space and tolerate -inf entries (unreachable states,
zero-probability emissions). ``gamma`` is returned as a probability: states that
are unreachable at time t hold exactly 0.0 there. If no path has non-zero
probability at all, ``loglik`` is -inf and the returned posteriors are zeros.

Degenerate S == 1: the lattice has no transitions, so the contract's identity
``loglik == sum_t logB[t,0]`` holds exactly - no transition factor is applied,
``gamma`` is all ones and ``xi_sum`` is empty (0,2). For S >= 2 both transition
terms are counted once per frame boundary, as in any standard HMM recursion.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

__all__ = ["log_forward", "log_backward", "forward_backward", "viterbi",
           "state_entropy"]


# --------------------------------------------------------------------- helpers

def _check_logB(logB: np.ndarray) -> np.ndarray:
    arr = np.asarray(logB, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"logB must be 2-D (T,S), got shape {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError("logB must have T >= 1 frames")
    if arr.shape[1] < 1:
        raise ValueError("logB must have S >= 1 states")
    if np.any(np.isnan(arr)):
        raise ValueError("logB contains NaN")
    return arr


def _check_logprob(name: str, value: float) -> float:
    v = float(value)
    if np.isnan(v) or v > 0.0:
        raise ValueError(f"{name} must be a finite log-probability or -inf")
    return v


def _start_vector(start_log: np.ndarray | None, n_states: int) -> np.ndarray:
    if start_log is None:
        s = np.full(n_states, -np.inf, dtype=np.float64)
        s[0] = 0.0
        return s
    s = np.asarray(start_log, dtype=np.float64).reshape(-1)
    if s.shape[0] != n_states:
        raise ValueError(f"start_log must have length {n_states}")
    if np.any(np.isnan(s)):
        raise ValueError("start_log contains NaN")
    return s


# ------------------------------------------------------------------- recursions

def log_forward(logB: np.ndarray, self_log: float, next_log: float,
                start_log: np.ndarray | None = None) -> np.ndarray:
    """logB (T,S) -> alpha (T,S) with alpha[0,j] = start_log[j] + logB[0,j]."""
    logB = _check_logB(logB)
    T, S = logB.shape
    self_log = _check_logprob("self_log", self_log)
    next_log = _check_logprob("next_log", next_log)
    start = _start_vector(start_log, S)

    alpha = np.empty((T, S), dtype=np.float64)
    alpha[0] = start + logB[0]
    if S == 1:
        # degenerate lattice: no transition is ever taken, so no transition
        # factor is applied (contract: loglik == sum_t logB[t,0])
        alpha[:, 0] = start[0] + np.cumsum(logB[:, 0])
        return alpha
    prev = alpha[0]
    for t in range(1, T):
        cur = np.empty(S, dtype=np.float64)
        cur[0] = prev[0] + self_log
        cur[1:] = np.logaddexp(prev[1:] + self_log, prev[:-1] + next_log)
        cur += logB[t]
        alpha[t] = cur
        prev = cur
    return alpha


def log_backward(logB: np.ndarray, self_log: float, next_log: float) -> np.ndarray:
    """logB (T,S) -> beta (T,S) with beta[T-1,j] = 0 for every j."""
    logB = _check_logB(logB)
    T, S = logB.shape
    self_log = _check_logprob("self_log", self_log)
    next_log = _check_logprob("next_log", next_log)

    beta = np.empty((T, S), dtype=np.float64)
    beta[T - 1] = 0.0
    if S == 1:
        beta[:, 0] = 0.0
        return beta
    nxt = beta[T - 1]
    for t in range(T - 2, -1, -1):
        emis = logB[t + 1]
        cur = np.empty(S, dtype=np.float64)
        cur[S - 1] = self_log + emis[S - 1] + nxt[S - 1]
        if S > 1:
            cur[:S - 1] = np.logaddexp(
                self_log + emis[:S - 1] + nxt[:S - 1],
                next_log + emis[1:] + nxt[1:])
        beta[t] = cur
        nxt = cur
    return beta


def forward_backward(logB: np.ndarray, self_log: float, next_log: float,
                     start_log: np.ndarray | None = None
                     ) -> tuple[float, np.ndarray, np.ndarray]:
    """logB (T,S) -> (loglik, gamma (T,S), xi_sum (S-1,2))."""
    logB = _check_logB(logB)
    T, S = logB.shape
    self_log = _check_logprob("self_log", self_log)
    next_log = _check_logprob("next_log", next_log)
    start = _start_vector(start_log, S)

    alpha = log_forward(logB, self_log, next_log, start)
    beta = log_backward(logB, self_log, next_log)
    loglik = float(logsumexp(alpha[T - 1]))
    if S == 1:
        gamma = (np.ones((T, 1), dtype=np.float64) if np.isfinite(loglik)
                 else np.zeros((T, 1), dtype=np.float64))
    else:
        # gamma[t,j] = alpha+beta-loglik; entries for states that are unreachable
        # at time t are -inf in log space and become exact zeros here.
        with np.errstate(invalid="ignore"):
            log_gamma = alpha + beta - loglik
            gamma = np.where(np.isfinite(log_gamma), np.exp(log_gamma), 0.0)

    n_pair = max(S - 1, 0)
    xi_sum = np.zeros((n_pair, 2), dtype=np.float64)
    if n_pair > 0 and T > 1:
        a = alpha[:T - 1]                 # (T-1,S)
        b = beta[1:]                      # (T-1,S)
        e = logB[1:]                      # (T-1,S)
        # log of the joint probability of being in i at t and taking i->i / i->i+1
        log_self = a + self_log + e + b                       # (T-1,S)
        log_next = a[:, :S - 1] + next_log + e[:, 1:] + b[:, 1:]  # (T-1,S-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            xi_sum[:, 0] = np.exp(logsumexp(log_self[:, :S - 1], axis=0) - loglik)
            xi_sum[:, 1] = np.exp(logsumexp(log_next, axis=0) - loglik)
    return loglik, gamma, xi_sum


def viterbi(logB: np.ndarray, self_log: float, next_log: float,
            start_log: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """logB (T,S) -> (log_score, path (T,) int64 state indices); back-pointers."""
    logB = _check_logB(logB)
    T, S = logB.shape
    self_log = _check_logprob("self_log", self_log)
    next_log = _check_logprob("next_log", next_log)
    start = _start_vector(start_log, S)

    if S == 1:
        # degenerate lattice: the only path never takes a transition
        return float(start[0] + logB[:, 0].sum()), np.zeros(T, dtype=np.int64)

    delta = np.empty((T, S), dtype=np.float64)
    psi = np.zeros((T, S), dtype=np.int64)
    delta[0] = start + logB[0]
    if S > 1:
        same = np.arange(1, S, dtype=np.int64)
        prev_idx = np.arange(0, S - 1, dtype=np.int64)
    for t in range(1, T):
        prev = delta[t - 1]
        cur = np.empty(S, dtype=np.float64)
        stay = prev + self_log
        cur[0] = stay[0]
        psi[t, 0] = 0
        if S > 1:
            jump = prev[:-1] + next_log
            take_jump = jump > stay[1:]
            cur[1:] = np.where(take_jump, jump, stay[1:])
            psi[t, 1:] = np.where(take_jump, prev_idx, same)
        cur += logB[t]
        delta[t] = cur

    last = int(np.argmax(delta[T - 1]))
    score = float(delta[T - 1, last])
    path = np.empty(T, dtype=np.int64)
    path[T - 1] = last
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return score, path


def state_entropy(gamma: np.ndarray) -> np.ndarray:
    """gamma (T,S) -> (T,) Shannon entropy in nats, 0*log0 treated as 0."""
    g = np.asarray(gamma, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"gamma must be 2-D (T,S), got shape {g.shape}")
    g = np.clip(g, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(g > 0.0, g * np.log(g), 0.0)
    return -terms.sum(axis=1)
