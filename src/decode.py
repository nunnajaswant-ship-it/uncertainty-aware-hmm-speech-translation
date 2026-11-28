"""Lexicon-tree Viterbi beam decoder with an n-gram language model.

Search
    Frame-synchronous token passing over a prefix tree of pronunciations.
    A token lives at (tree node, HMM state, last completed word). At each frame a token may
    self-loop or advance one HMM state; at the end of a phone it enters the node's children,
    and if the node completes a word it emits that word, pays the language-model score and a
    per-word penalty, and re-enters the root.

    Score of a path = alpha * sum_t log p(x_t | state) + beta * sum_w log P(w | prev) + gamma * |W|

Recombination
    Tokens with the same (node, state, last word) keep the best score. This is an approximation:
    two paths with the same last word but different earlier words are merged. It is stated here
    and in the paper rather than hidden, and it is the standard unigram-history compromise that
    keeps the search small enough to run on a CPU.

Silence
    SIL is always a root child. Entering it costs emission; leaving it returns to the root
    without emitting a word and without a language-model cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .acoustic import AcousticModel

BOS = "<s>"
EOS = "</s>"


@dataclass
class LexiconTree:
    nodes: list[dict] = field(default_factory=list)

    def __init__(self, lexicon: dict[str, list[str]], model: AcousticModel):
        self.nodes = [{"phone": -1, "children": {}, "word": None}]
        for word, phones in lexicon.items():
            cur = 0
            for ph in phones:
                p = model.index.get(ph)
                if p is None:
                    continue
                nxt = self.nodes[cur]["children"].get(p)
                if nxt is None:
                    nxt = len(self.nodes)
                    self.nodes[cur]["children"][p] = nxt
                    self.nodes.append({"phone": p, "children": {}, "word": None})
                cur = nxt
            self.nodes[cur]["word"] = word
        # silence is always available from the root
        sil = model.index.get("SIL")
        if sil is not None and sil not in self.nodes[0]["children"]:
            n = len(self.nodes)
            self.nodes[0]["children"][sil] = n
            self.nodes.append({"phone": sil, "children": {}, "word": None})

    def root_children(self) -> dict[int, int]:
        return self.nodes[0]["children"]


def _top_k(tokens: dict, k: int) -> dict:
    if len(tokens) <= k:
        return tokens
    items = sorted(tokens.items(), key=lambda kv: kv[1][0], reverse=True)[:k]
    return dict(items)


def decode(feats: np.ndarray, model: AcousticModel, tree: LexiconTree, lm=None,
           alpha: float = 1.0, beta: float = 0.6, gamma: float = 0.0,
           beam: int = 200, max_words: int = 30,
           frame_weight: np.ndarray | None = None) -> dict:
    """Decode one utterance. Returns {'words', 'score', 'n_tokens', 'frames'}.

    frame_weight: optional (T,) array in [0,1] scaling the acoustic evidence per frame.
    This is the hook the reliability model uses: w_t multiplies alpha * emission(t).
    """
    T = feats.shape[0]
    S = model.states_per_phone
    if T == 0:
        return {"words": [], "score": float("-inf"), "n_tokens": 0, "frames": 0}
    if frame_weight is not None:
        frame_weight = np.asarray(frame_weight, dtype=np.float64).reshape(-1)
        if frame_weight.shape[0] != T:
            raise ValueError(f"frame_weight has {frame_weight.shape[0]} entries for {T} frames")
        if not np.isfinite(frame_weight).all():
            raise ValueError("frame_weight contains non-finite values")

    emissions = model.emission_logprob(feats)          # (T, n_states)
    if frame_weight is not None:
        emissions = emissions * frame_weight[:, None]
    sil = model.index.get("SIL", -1)
    nodes = tree.nodes
    roots = tree.root_children()
    root_items = list(roots.items())                   # (phone, node)

    # token: (node, state, last_word) -> (score, words tuple)
    tokens: dict[tuple[int, int, str], tuple[float, tuple[str, ...]]] = {}
    for phone, node in root_items:
        sc = alpha * emissions[0, phone * S]
        key = (node, 0, BOS)
        if key not in tokens or sc > tokens[key][0]:
            tokens[key] = (sc, ())

    for t in range(1, T):
        new: dict[tuple[int, int, str], tuple[float, tuple[str, ...]]] = {}

        def put(key, score, words):
            cur = new.get(key)
            if cur is None or score > cur[0]:
                new[key] = (score, words)

        for (node, state, last), (score, words) in tokens.items():
            info = nodes[node]
            p = info["phone"]
            base = p * S

            # self-loop
            put((node, state, last), score + model.self_log + alpha * emissions[t, base + state], words)

            if state + 1 < S:
                # advance inside the phone
                put((node, state + 1, last),
                    score + model.next_log + alpha * emissions[t, base + state + 1], words)
                continue

            # leaving the phone
            for ch_phone, ch_node in info["children"].items():
                put((ch_node, 0, last),
                    score + model.next_log + alpha * emissions[t, ch_phone * S], words)

            word = info["word"]
            if word is not None and len(words) < max_words:
                lm_score = beta * (lm.logprob((last,), word) if lm is not None else 0.0)
                base_score = score + model.next_log + lm_score + gamma
                for ch_phone, ch_node in root_items:
                    put((ch_node, 0, word),
                        base_score + alpha * emissions[t, ch_phone * S], words + (word,))

            if p == sil and node in roots.values():
                # leave silence: back to the root, no word, no LM charge
                for ch_phone, ch_node in root_items:
                    put((ch_node, 0, last),
                        score + model.next_log + alpha * emissions[t, ch_phone * S], words)

        tokens = _top_k(new, beam)
        if not tokens:                                  # beam collapsed
            return {"words": [], "score": float("-inf"), "n_tokens": 0, "frames": T}

    # finalise: prefer tokens that sit on a completed word
    best_score, best_words = float("-inf"), ()
    for (node, state, last), (score, words) in tokens.items():
        word = nodes[node]["word"]
        cand_words = words
        final = score
        ctx = last
        if word and len(words) < max_words:
            # the final word still has to pay its language-model score: omitting it here
            # would systematically reward whichever word happens to end the utterance
            final += beta * (lm.logprob((last,), word) if lm is not None else 0.0)
            cand_words = words + (word,)
            ctx = word
        if not cand_words:
            continue
        final += beta * (lm.logprob((ctx,), EOS) if lm is not None else 0.0)
        if final > best_score:
            best_score, best_words = final, cand_words
    if best_score == float("-inf"):                     # fall back to any path
        for (node, state, last), (score, words) in tokens.items():
            if words and score > best_score:
                best_score, best_words = score, words

    return {"words": list(best_words), "score": float(best_score),
            "n_tokens": len(tokens), "frames": T}
