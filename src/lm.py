"""Smoothed n-gram language model: the language evidence used by the decoder.

Estimator
---------
Interpolated absolute discounting (absolute discounting with a uniform base
distribution), the estimator named in docs/CONTRACTS.md:

    P(w | h) = max(c(h w) - D, 0) / c(h)
               + D * N1+(h .) / c(h) * P(w | h')

where ``h'`` is ``h`` with its leftmost word dropped and ``N1+(h .)`` is the
number of distinct words seen after ``h``. The unigram level uses the same
formula with a uniform base ``1 / |vocab|``. Because raw counts are integers
and ``0 < D < 1``, every conditional distribution sums to 1 over ``vocab``
exactly (up to float rounding), including contexts that were never observed.

Backoff
-------
* An unobserved context backs off to its longest observed suffix, ending at
  the unigram distribution. Contexts longer than ``order - 1`` are truncated
  from the left, so ``logprob`` also accepts partial contexts.
* A word outside the vocabulary is mapped to ``<unk>``, so an unseen word gets
  the finite probability of ``<unk>`` instead of zero.

Input expectation
-----------------
``fit`` consumes sentences that are ALREADY normalised and tokenised by
``src.textnorm`` (lowercased, punctuation handled, split into words). This
module never re-normalises or re-tokenises: doing it here would diverge from
the text the acoustic model was trained on. Sentences must NOT contain the
``<s>`` or ``</s>`` markers; ``fit`` adds them, and ``sentence_logprob`` adds
them when scoring.

``logprob`` returns natural logarithms.
"""
from __future__ import annotations

import math
from collections import Counter

__all__ = ["NgramLM"]

BOS = "<s>"
EOS = "</s>"


class NgramLM:
    """Absolute-discounting n-gram LM with backoff over a closed vocabulary.

    Attributes:
        vocab: sorted ``list[str]`` of the modelled words; always contains
            ``"<s>"``, ``"</s>"`` and ``self.unk``.
        order: maximum n-gram length (int).
        discount: absolute discount ``D`` in ``(0, 1)``; strictly positive so
            every word (seen, unseen, or ``<unk>``) keeps positive probability.
        unk: the unknown-word token, default ``"<unk>"``.
    """

    def __init__(self, order: int = 2, discount: float = 0.75, unk: str = "<unk>"):
        """Create an unfitted model; ``order`` counts words, so order 2 is a bigram LM."""
        if int(order) != order or order < 1:
            raise ValueError("order must be a positive integer")
        if not 0.0 < float(discount) < 1.0:
            raise ValueError("discount must satisfy 0 < discount < 1")
        self.order = int(order)
        self.discount = float(discount)
        self.unk = str(unk)
        self.vocab: list[str] = []
        self._index: dict[str, int] = {}
        # (context tuple of length 0..order-1) -> {word: count}
        self._counts: dict[tuple[str, ...], dict[str, int]] = {}
        self._ctx_total: dict[tuple[str, ...], int] = {}
        self._ctx_types: dict[tuple[str, ...], int] = {}
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, sentences: list[list[str]], min_count: int = 1) -> "NgramLM":
        """Count n-grams from already-tokenised sentences and return ``self``.

        ``sentences`` is a list of word lists (no ``<s>``/``</s>``; they are
        added here). Words whose total count is below ``min_count`` are folded
        into ``<unk>``. Refitting discards earlier statistics.
        """
        if min_count < 1:
            raise ValueError("min_count must be >= 1")
        if isinstance(sentences, (str, bytes)):
            raise TypeError("sentences must be a list of word lists, not a string")
        sents = [list(s) for s in sentences]

        target_counts: Counter[str] = Counter()
        for sent in sents:
            target_counts.update(sent)

        kept = {w for w, c in target_counts.items() if c >= min_count}
        kept.update((BOS, EOS, self.unk))
        self.vocab = sorted(kept)
        self._index = {w: i for i, w in enumerate(self.vocab)}

        counts: dict[tuple[str, ...], dict[str, int]] = {}
        index = self._index
        unk = self.unk
        order = self.order
        for sent in sents:
            toks = [BOS] + [w if w in index else unk for w in sent] + [EOS]
            for i in range(1, len(toks)):  # toks[0] = <s> is never a prediction target
                word = toks[i]
                for n in range(1, min(order, i + 1) + 1):
                    ctx = tuple(toks[i - n + 1:i])
                    bucket = counts.get(ctx)
                    if bucket is None:
                        bucket = counts[ctx] = {}
                    bucket[word] = bucket.get(word, 0) + 1

        self._counts = counts
        self._recompute_aggregates()
        self._fitted = True
        return self

    def _recompute_aggregates(self) -> None:
        """Derive per-context totals and distinct-continuation counts from ``_counts``."""
        self._ctx_total = {}
        self._ctx_types = {}
        for ctx, bucket in self._counts.items():
            self._ctx_total[ctx] = sum(bucket.values())
            self._ctx_types[ctx] = len(bucket)

    # ------------------------------------------------------------ queries
    def _map_word(self, word: str) -> str:
        """Return ``word`` if it is in the vocabulary, else the unk token."""
        return word if word in self._index else self.unk

    def prob(self, context: tuple[str, ...], word: str) -> float:
        """Conditional probability ``P(word | context)`` in (0, 1]; always finite."""
        ctx = self._truncate(context)
        return self._prob_ctx(ctx, self._map_word(word))

    def logprob(self, context: tuple[str, ...], word: str) -> float:
        """Natural log of ``P(word | context)``; finite for unseen words and contexts."""
        return math.log(self.prob(context, word))

    def _truncate(self, context: tuple[str, ...]) -> tuple[str, ...]:
        """Map a context to the longest usable suffix of length ``order - 1``."""
        if context is None:
            return ()
        ctx = tuple(context)
        if self.order > 1:
            ctx = ctx[-(self.order - 1):]
        else:
            ctx = ()
        return tuple(self._map_word(w) for w in ctx)

    def _prob_ctx(self, ctx: tuple[str, ...], word: str) -> float:
        """Recursive smoothed probability over an already-mapped context."""
        if not ctx:
            return self._unigram(word)
        bucket = self._counts.get(ctx)
        if not bucket:
            return self._prob_ctx(ctx[1:], word)
        total = self._ctx_total[ctx]
        d = self.discount
        count = bucket.get(word, 0)
        discounted = (count - d) / total if count > d else 0.0
        lam = d * self._ctx_types[ctx] / total
        return discounted + lam * self._prob_ctx(ctx[1:], word)

    def _unigram(self, word: str) -> float:
        """Unigram level: discounted counts mixed with a uniform base."""
        n_vocab = len(self.vocab)
        if n_vocab == 0:
            raise RuntimeError("NgramLM is not fitted")
        bucket = self._counts.get(())
        total = self._ctx_total.get((), 0)
        if not bucket or total == 0:
            return 1.0 / n_vocab
        d = self.discount
        count = bucket.get(word, 0)
        discounted = (count - d) / total if count > d else 0.0
        lam = d * self._ctx_types[()] / total
        return discounted + lam / n_vocab

    def sentence_logprob(self, words: list[str]) -> float:
        """Total log probability of ``words`` as a full sentence, ``<s>`` ... ``</s>`` included."""
        hist = [BOS] + [self._map_word(w) for w in words] + [EOS]
        span = self.order - 1
        total = 0.0
        for i in range(1, len(hist)):
            ctx = tuple(hist[max(0, i - span):i]) if span else ()
            total += math.log(self._prob_ctx(ctx, hist[i]))
        return total

    # ------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        """JSON-serialisable snapshot of the model (order, discount, vocab, counts)."""
        self._require_fitted()
        return {
            "order": self.order,
            "discount": self.discount,
            "unk": self.unk,
            "vocab": list(self.vocab),
            "counts": [
                {"ctx": list(ctx), "words": dict(bucket)}
                for ctx, bucket in sorted(self._counts.items())
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NgramLM":
        """Rebuild a model from ``to_dict`` output; probabilities match the original exactly."""
        model = cls(order=int(d["order"]), discount=float(d["discount"]),
                    unk=str(d.get("unk", "<unk>")))
        model.vocab = [str(w) for w in d["vocab"]]
        model._index = {w: i for i, w in enumerate(model.vocab)}
        counts: dict[tuple[str, ...], dict[str, int]] = {}
        for entry in d["counts"]:
            ctx = tuple(str(w) for w in entry["ctx"])
            counts[ctx] = {str(w): int(c) for w, c in entry["words"].items()}
        model._counts = counts
        model._recompute_aggregates()
        model._fitted = True
        return model

    def _require_fitted(self) -> None:
        """Raise if the model has no statistics yet."""
        if not self._fitted:
            raise RuntimeError("NgramLM is not fitted; call fit() or from_dict() first")
