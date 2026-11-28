"""Word-based monotone decoder: English tokens in, German tokens out.

This is the Phase 3 baseline that turns a recognised English word sequence into a
German word sequence so that BLEU can be computed.  It is deliberately the
simplest model that can produce a German string, and three simplifications must
be reported with any number it produces:

* MONOTONE.  Target words are emitted in source order.  Source position ``i`` is
  consumed once, before ``i + 1``; no reordering model is estimated or applied.
  A phrase-based or attention system would learn reordering, so this decoder
  under-states translation quality.
* WORD-BASED.  At most one target word per source word.  There are no phrases,
  no fertility model, and no target-side insertions beyond the option to emit
  nothing for a source position.  A source word with no lexical entry (or whose
  entries are all below ``min_prob``) emits nothing: the decoder never invents a
  German word.
* APPROXIMATE SEARCH.  Beam search whose hypotheses are deduplicated by
  ``(source position, last two target words)``, i.e. by the largest n-gram state
  a trigram LM can distinguish.  Paths sharing a state are merged and only the
  best-scoring one survives.  Search is deterministic: no randomness, and every
  ranking is broken by the target-word tuple.

Scoring
-------
Walking source ``e_1..e_I`` and emitting target words ``f_1..f_n``::

    score = sum_j [ log p(f_j | e_{i(j)}) + lm_weight * log P(f_j | f_<j) ]
            + null_penalty * (# skipped source positions)
            + lm_weight * log P(</s> | f_n)

``p(f|e)`` is the normalised conditional from the table built by
:func:`build_table`.  The LM term conditions on ``<s>`` for the first target word
and is truncated to the LM's own order by ``NgramLM.logprob``.  The closing
``</s>`` term makes a completed sentence comparable to
``NgramLM.sentence_logprob``.

The default score is the RAW SUM - no length normalisation.  On a raw sum the
``null_penalty`` is load-bearing: skipping a source position costs nothing else,
so the penalty must be more negative than the typical cost of emitting one word
(lexical plus weighted LM), or every hypothesis collapses to the empty string.
The default ``-4.0`` is chosen so that content words are emitted at bigram-LM
strengths typical of this corpus; tune it per model rather than trusting it.
``length_norm=alpha`` switches the score used for ranking (beam pruning and the
final choice) to ``raw / n_words ** alpha`` with ``n_words`` floored at 1;
``alpha > 0`` favours longer output.  ``None`` (the default) keeps the raw sum,
and the ``score`` field always reports the raw total.

Input is expected to be ALREADY normalised and tokenised by ``src.textnorm``;
this module never re-normalises, because the LM was trained on that exact token
stream.  Output tokens are drawn from the table, so they are already in German
surface form.

Public API is frozen in ``docs/CONTRACTS.md``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Callable, Sequence

from src.lm import BOS, EOS, NgramLM

__all__ = ["build_table", "TranslationDecoder"]

#: (english sentence, german sentence) -> one source index (or -1) per german word
AlignFn = Callable[[Sequence[str], Sequence[str]], Sequence[int]]

#: A hypothesis while searching: (rank score, raw score, target words).
_Hyp = tuple[float, float, tuple[str, ...]]


# ---------------------------------------------------------------------------
# lexical table
# ---------------------------------------------------------------------------


def _counts(words: Sequence[str]) -> dict[str, int]:
    """Word counts in first-seen order."""
    out: dict[str, int] = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return out


def _add_cooccurrence(counts: dict[str, dict[str, float]],
                      e: Sequence[str], f: Sequence[str]) -> None:
    """Accumulate the IBM1 initialisation on one sentence pair.

    Each target token spreads uniformly over the ``I + 1`` source slots (NULL
    included), so a target word co-occurring with a frequent source word in a
    short sentence gains weight.  This is a proxy for an alignment, not a
    trained one, and it is the documented fast fallback.
    """
    ce = _counts(e)
    cf = _counts(f)
    w = 1.0 / (len(e) + 1)
    for ew, ne in ce.items():
        row = counts.get(ew)
        if row is None:
            row = counts[ew] = {}
        for fw, nf in cf.items():
            row[fw] = row.get(fw, 0.0) + ne * nf * w


def build_table(pairs: list[tuple[list[str], list[str]]],
                align_fn: AlignFn | None = None,
                min_prob: float = 1e-6) -> dict[str, dict[str, float]]:
    """English word -> {German word: p(German | English)}, normalised per source word.

    ``pairs`` are ``(english, german)`` token lists.  ``align_fn(e, f)`` returns
    one entry per german token: the aligned source index, or ``-1`` for the
    empty word.  ``None`` uses co-occurrence counts instead (O(|e| * |f|) per
    pair, so supply ``align_fn`` on a full corpus).

    Entries with ``p < min_prob`` are dropped and the surviving row is
    renormalised; a row with no survivor is dropped entirely, so that source
    word emits nothing.  The returned table iterates in sorted order.
    """
    if min_prob < 0.0:
        raise ValueError(f"min_prob must be >= 0, got {min_prob!r}")

    counts: dict[str, dict[str, float]] = {}
    for pair in pairs:
        e, f = list(pair[0]), list(pair[1])
        if not e or not f:
            continue
        if align_fn is None:
            _add_cooccurrence(counts, e, f)
            continue
        align = list(align_fn(e, f))
        if len(align) != len(f):
            raise ValueError(
                f"align_fn returned {len(align)} indices for {len(f)} target words"
            )
        for j, idx in enumerate(align):
            i = int(idx)
            if i < 0 or i >= len(e):
                continue  # -1 (empty word) and out-of-range links carry no lexicon
            row = counts.get(e[i])
            if row is None:
                row = counts[e[i]] = {}
            row[f[j]] = row.get(f[j], 0.0) + 1.0

    table: dict[str, dict[str, float]] = {}
    for ew, row in counts.items():
        total = float(sum(row.values()))
        if total <= 0.0:
            continue
        kept = {fw: c / total for fw, c in row.items() if c > 0.0 and c / total >= min_prob}
        if not kept:
            continue
        z = float(sum(kept.values()))
        table[ew] = {fw: p / z for fw, p in sorted(kept.items())}
    return dict(sorted(table.items()))


# ---------------------------------------------------------------------------
# decoder
# ---------------------------------------------------------------------------


class TranslationDecoder:
    """Beam-search decoder over a lexical table and an n-gram language model.

    Attributes:
        table: ``{english: {german: p}}`` from :func:`build_table`.
        lm: fitted :class:`src.lm.NgramLM`.
        beam: maximum number of hypotheses kept per source position.
        lm_weight: scale on the language-model log-probabilities.
        max_len: hard cap on emitted target words.
        unk: target-side unknown token; table entries keyed by it are never
            emitted because they carry no surface form.
        n_best: how many of the most probable translations per source word are
            expanded.
        null_penalty: log-space cost added when a source position emits nothing
            (negative).  Must be more negative than the typical lexical + LM cost
            of one emitted word, or a raw-sum score prefers empty output.
        length_norm: exponent ``alpha`` for ``raw / n_words ** alpha``; ``None``
            ranks on the raw sum.
    """

    def __init__(self, table: dict, lm: "NgramLM", beam: int = 20,
                 lm_weight: float = 0.6, max_len: int = 40, unk: str = "<unk>",
                 n_best: int = 5, null_penalty: float = -4.0,
                 length_norm: float | None = None):
        if not isinstance(table, Mapping):
            raise TypeError("table must be a mapping of english word -> {german: p}")
        if lm is None or not hasattr(lm, "logprob"):
            raise TypeError("lm must be an NgramLM-like object with logprob()")
        if int(beam) != beam or beam < 1:
            raise ValueError(f"beam must be a positive integer, got {beam!r}")
        if int(n_best) != n_best or n_best < 1:
            raise ValueError(f"n_best must be a positive integer, got {n_best!r}")
        if int(max_len) != max_len or max_len < 0:
            raise ValueError(f"max_len must be a non-negative integer, got {max_len!r}")
        if not math.isfinite(lm_weight):
            raise ValueError(f"lm_weight must be finite, got {lm_weight!r}")
        if not math.isfinite(null_penalty):
            raise ValueError(f"null_penalty must be finite, got {null_penalty!r}")
        if length_norm is not None and not math.isfinite(length_norm):
            raise ValueError(f"length_norm must be finite or None, got {length_norm!r}")

        self.table = table
        self.lm = lm
        self.beam = int(beam)
        self.lm_weight = float(lm_weight)
        self.max_len = int(max_len)
        self.unk = str(unk)
        self.n_best = int(n_best)
        self.null_penalty = float(null_penalty)
        self.length_norm = None if length_norm is None else float(length_norm)

        order = int(getattr(lm, "order", 2) or 1)
        # The LM state is the last ``order - 1`` target words; fewer are padded
        # with <s>, exactly as NgramLM.sentence_logprob does.
        self._span = max(0, order - 1)
        self._cand_cache: dict[str, tuple[tuple[str, float], ...]] = {}

    # -- helpers ------------------------------------------------------------
    def _context(self, words: tuple[str, ...]) -> tuple[str, ...]:
        """LM context for the next word: the last ``span`` words, <s>-padded."""
        if self._span == 0:
            return ()
        if len(words) >= self._span:
            return words[-self._span:]
        return (BOS,) + words

    def _rank(self, raw: float, words: tuple[str, ...]) -> float:
        """Score used for pruning and the final choice (raw sum by default)."""
        if self.length_norm is None:
            return raw
        return raw / float(max(1, len(words)) ** self.length_norm)

    def _candidates(self, word: str) -> tuple[tuple[str, float], ...]:
        """Top ``n_best`` (german word, log p) pairs for one source word."""
        hit = self._cand_cache.get(word)
        if hit is not None:
            return hit
        row = self.table.get(word)
        out: tuple[tuple[str, float], ...] = ()
        if row:
            items = [(f, float(p)) for f, p in row.items()
                     if f != self.unk and math.isfinite(float(p)) and float(p) > 0.0]
            items.sort(key=lambda it: (-it[1], it[0]))
            out = tuple((f, math.log(p)) for f, p in items[:self.n_best])
        self._cand_cache[word] = out
        return out

    @staticmethod
    def _offer(pool: dict[tuple, _Hyp], key: tuple, rank: float,
               raw: float, words: tuple[str, ...]) -> None:
        """Keep the best hypothesis per dedup key; ties break on the word tuple."""
        cur = pool.get(key)
        if cur is None or rank > cur[0] or (rank == cur[0] and words < cur[2]):
            pool[key] = (rank, raw, words)

    @staticmethod
    def _prune(pool: dict[tuple, _Hyp], beam: int) -> list[tuple[float, tuple[str, ...]]]:
        """Sort by rank then words (deterministic) and keep the best ``beam``."""
        ranked = sorted(pool.values(), key=lambda h: (-h[0], h[2]))
        return [(raw, words) for _rank, raw, words in ranked[:beam]]

    # -- inference ----------------------------------------------------------
    def translate(self, source: list[str]) -> dict:
        """Decode one English token list -> {'words', 'score', 'expansions'}.

        ``expansions`` counts every candidate hypothesis scored (both the
        emit-nothing branch and the expansions of each source word).
        """
        if isinstance(source, (str, bytes)):
            raise TypeError("source must be a list of tokens, not a string")
        tokens = list(source)
        for tok in tokens:
            if not isinstance(tok, str):
                raise TypeError(f"source tokens must be str, got {type(tok).__name__}")

        lm_cache: dict[tuple[tuple[str, ...], str], float] = {}

        def lm_logprob(ctx: tuple[str, ...], word: str) -> float:
            key = (ctx, word)
            val = lm_cache.get(key)
            if val is None:
                val = float(self.lm.logprob(ctx, word))
                lm_cache[key] = val
            return val

        beam: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
        expansions = 0

        for pos, src_word in enumerate(tokens):
            cands = self._candidates(src_word)
            pool: dict[tuple, _Hyp] = {}
            for raw, words in beam:
                # Branch 1: emit nothing for this source position.
                skip_raw = raw + self.null_penalty
                expansions += 1
                self._offer(pool, (pos, words[-2:]), self._rank(skip_raw, words),
                            skip_raw, words)
                if len(words) >= self.max_len:
                    continue  # length cap reached: only skipping remains
                # Branch 2: emit one of the top translations.
                ctx = self._context(words)
                for target, log_lex in cands:
                    emit_raw = raw + log_lex + self.lm_weight * lm_logprob(ctx, target)
                    emit_words = words + (target,)
                    expansions += 1
                    self._offer(pool, (pos, emit_words[-2:]),
                                self._rank(emit_raw, emit_words), emit_raw, emit_words)
            beam = self._prune(pool, self.beam)

        best: tuple[float, float, tuple[str, ...]] | None = None
        for raw, words in beam:
            total = raw + self.lm_weight * lm_logprob(self._context(words), EOS)
            cand = (-self._rank(total, words), total, words)
            if best is None or cand < best:
                best = cand

        if best is None:  # only possible for an empty beam, which cannot occur
            return {"words": [], "score": 0.0, "expansions": expansions}
        _, score, words = best
        return {"words": list(words), "score": float(score), "expansions": expansions}

    def translate_batch(self, sources: list[list[str]]) -> list[dict]:
        """Decode many sentences; the i-th result always belongs to ``sources[i]``."""
        return [self.translate(src) for src in sources]
