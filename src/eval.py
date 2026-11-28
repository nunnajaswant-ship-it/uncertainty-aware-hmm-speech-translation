"""Evaluation metrics: WER with an error breakdown, BLEU, chrF, clustered bootstrap.

All metrics are computed on token lists obtained from a single documented
normalisation: ``lower()`` plus whitespace tokenisation. Text is expected to
arrive already normalised by ``src.textnorm`` (punctuation, spelling, quotes);
the case folding here is only a safety net and is a no-op on normalised text,
so the case of the supplied text never influences a reported number.

Metric definitions are imported, not reimplemented:

* WER and the S/D/I breakdown come from ``jiwer`` (tested against 4.0.0),
  computed at corpus level: WER = (S + D + I) / N_ref.
* BLEU and chrF come from ``sacrebleu`` (tested against 2.6.0): corpus BLEU
  with 13a tokenisation, exponential smoothing and ``effective_order=True``,
  and chrF with char order 6, beta 2, ``word_order=0``.

Why ``effective_order=True`` for corpus BLEU: the contract requires identical
hypotheses to score 100.0, but sacrebleu's default corpus BLEU returns 0 for a
corpus with no 3-/4-gram matches (e.g. a single two-word sentence). The flag
only drops n-gram orders that have *zero* matches across the whole corpus, so
any corpus containing a matched 4-gram - every real test set - gets exactly the
default sacrebleu score. The flag is the documented API option, not a
home-made variant of the metric.

``bootstrap_ci`` is a *cluster* bootstrap: speakers are resampled with
replacement and every utterance of a drawn speaker is included, which is the
correct unit for this corpus because a single training speaker contributes
thousands of utterances that are far from independent.

Argument order: ``bootstrap_ci`` calls ``metric_fn(refs, hyps)`` but ``bleu``
and ``chrf`` are ``(hyps, refs)``. Wrap them, never pass them directly:

    bootstrap_ci(lambda r, h: bleu(h, r), refs, hyps, speakers)
    bootstrap_ci(corpus_wer, refs, hyps, speakers)      # dict result is accepted
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jiwer
import numpy as np
import sacrebleu

__all__ = ["wer", "corpus_wer", "bleu", "chrf", "bootstrap_ci"]

_CONFIDENCE = 0.95


def _tokens(text: str) -> list[str]:
    """Normalised token list: ``lower()`` then whitespace split; (n,) list[str]."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return text.lower().split()


def _clean(text: str) -> str:
    """Re-join the normalised tokens with single spaces; str."""
    return " ".join(_tokens(text))


def _check_parallel(refs: Sequence[str], hyps: Sequence[str]) -> None:
    """Raise ValueError unless ``refs`` and ``hyps`` are equal-length."""
    if len(refs) != len(hyps):
        raise ValueError(
            f"refs and hyps must have the same length: {len(refs)} != {len(hyps)}"
        )


# --------------------------------------------------------------------- WER
def wer(ref: str, hyp: str) -> float:
    """Word error rate of one pair, in [0, inf); (S + D + I) / N_ref, 0.0 if ref empty."""
    return float(jiwer.wer([_clean(ref)], [_clean(hyp)]))


def corpus_wer(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level WER with error counts.

    Returns ``{'wer': float, 'sub': int, 'del': int, 'ins': int, 'n_ref': int}``
    where ``n_ref = sub + del + hits`` is the reference word count and
    ``wer = (sub + del + ins) / n_ref`` (0.0 when the reference corpus is empty).
    """
    _check_parallel(refs, hyps)
    out = jiwer.process_words([_clean(r) for r in refs], [_clean(h) for h in hyps])
    sub = int(out.substitutions)
    dels = int(out.deletions)
    ins = int(out.insertions)
    hits = int(out.hits)
    n_ref = sub + dels + hits
    score = (sub + dels + ins) / n_ref if n_ref else 0.0
    return {"wer": float(score), "sub": sub, "del": dels, "ins": ins, "n_ref": n_ref}


# ------------------------------------------------------------- BLEU / chrF
_BLEU_KWARGS = {"tokenize": "13a", "smooth_method": "exp", "effective_order": True}


def bleu(hyps: list[str], refs: list[str]) -> float:
    """Corpus BLEU (sacreBLEU 13a, exp smoothing, effective order); float in [0, 100]."""
    _check_parallel(refs, hyps)
    if not hyps:
        return 0.0
    metric = sacrebleu.BLEU(**_BLEU_KWARGS)
    return float(metric.corpus_score([_clean(h) for h in hyps],
                                     [[_clean(r) for r in refs]]).score)


def chrf(hyps: list[str], refs: list[str]) -> float:
    """Corpus chrF (sacreBLEU defaults: char order 6, beta 2); float in [0, 100]."""
    _check_parallel(refs, hyps)
    if not hyps:
        return 0.0
    score = sacrebleu.corpus_chrf([_clean(h) for h in hyps],
                                 [[_clean(r) for r in refs]]).score
    return float(score)


# ------------------------------------------------------- cluster bootstrap
def _as_score(value: Any) -> float:
    """Coerce a metric result to float, accepting dicts from ``corpus_wer``."""
    if isinstance(value, Mapping):
        for key in ("wer", "score", "bleu", "chrf"):
            if key in value:
                return float(value[key])
        raise TypeError(
            "metric_fn returned a mapping without a 'wer'/'score' key: "
            f"{sorted(value)}"
        )
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    raise TypeError(f"metric_fn must return a number, got {type(value).__name__}")


def bootstrap_ci(metric_fn: Callable[[list[str], list[str]], Any],
                 refs: list[str], hyps: list[str], speakers: list[str],
                 n_boot: int = 1000, seed: int = 13) -> dict:
    """Speaker-clustered bootstrap 95% CI.

    Speakers are drawn with replacement (as many draws as distinct speakers)
    and all utterances of each drawn speaker are scored, so utterances from one
    speaker never act as independent samples. ``metric_fn(refs, hyps)`` returns
    a number or a ``corpus_wer``-style dict - mind the argument order: wrap
    ``bleu``/``chrf`` as ``lambda r, h: bleu(h, r)``. Returns
    ``{'point': float, 'lo': float, 'hi': float, 'n_boot': int}`` where ``point``
    is the metric on the full set and ``[lo, hi]`` the 2.5/97.5 percentiles,
    widened if necessary to contain ``point``. Deterministic for a fixed seed.
    A single speaker cannot be resampled and triggers a ``RuntimeWarning``
    because the interval then collapses to ``lo == hi == point``.
    """
    refs = list(refs)
    hyps = list(hyps)
    speakers = list(speakers)
    if not (len(refs) == len(hyps) == len(speakers)):
        raise ValueError(
            "refs, hyps and speakers must have the same length: "
            f"{len(refs)}, {len(hyps)}, {len(speakers)}"
        )
    if not refs:
        raise ValueError("bootstrap_ci needs at least one utterance")
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")

    clusters: dict[Any, list[int]] = {}
    for i, spk in enumerate(speakers):
        clusters.setdefault(spk, []).append(i)
    cluster_idx = [np.asarray(idx, dtype=np.int64) for idx in clusters.values()]
    n_clusters = len(cluster_idx)
    if n_clusters < 2:
        warnings.warn(
            "bootstrap_ci received a single speaker cluster; resampling cannot "
            "produce variance and the interval collapses to lo == hi == point. "
            "Check that the speakers list is populated.",
            RuntimeWarning,
            stacklevel=2,
        )

    point = _as_score(metric_fn(refs, hyps))

    rng = np.random.default_rng(seed)
    stats = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        pick = np.concatenate([cluster_idx[k] for k in drawn])
        r_sample = [refs[i] for i in pick]
        h_sample = [hyps[i] for i in pick]
        stats[b] = _as_score(metric_fn(r_sample, h_sample))

    alpha = (1.0 - _CONFIDENCE) / 2.0 * 100.0
    lo, hi = (float(x) for x in np.percentile(stats, [alpha, 100.0 - alpha]))
    # A percentile interval can exclude the full-corpus estimate on skewed
    # bootstraps; widening keeps the reported triple self-consistent.
    return {"point": float(point), "lo": min(lo, point), "hi": max(hi, point),
            "n_boot": int(n_boot)}
