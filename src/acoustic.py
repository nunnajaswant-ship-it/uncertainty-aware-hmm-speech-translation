"""Acoustic model: monophone GMM-HMM parameter set, saving, loading, and lattice emission.

Layout
    phones: list[str]                       index 0 is "SIL"
    gmms[p][s]: DiagonalGMM                 phone p, HMM state s (0..states_per_phone-1)
    self_log, next_log: float               transition log-probs for every state

The lattice used by forced alignment and by the decoder is the concatenation of phone HMMs:
each phone contributes `states_per_phone` states, and transitions exist only i->i (self) and
i->i+1 (next). The last lattice state loops on itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import common
from .gmm import DiagonalGMM


class AcousticModel:
    def __init__(self, phones: list[str], states_per_phone: int,
                 n_mixtures: int, dim: int = 39, seed: int = 0):
        self.phones = list(phones)
        self.index = {p: i for i, p in enumerate(self.phones)}
        self.states_per_phone = int(states_per_phone)
        self.n_mixtures = int(n_mixtures)
        self.dim = int(dim)
        self.gmms: list[list[DiagonalGMM]] = [
            [DiagonalGMM(self.n_mixtures, self.dim, seed=seed + 17 * p + s)
             for s in range(self.states_per_phone)]
            for p in range(len(self.phones))
        ]
        self.self_log = float(np.log(0.7))
        self.next_log = float(np.log(0.3))

    # ---------- basics ----------
    @property
    def n_phones(self) -> int:
        return len(self.phones)

    @property
    def n_states(self) -> int:
        return self.n_phones * self.states_per_phone

    def set_transitions(self, self_prob: float) -> None:
        self.self_log = float(np.log(max(1e-6, min(1 - 1e-6, self_prob))))
        self.next_log = float(np.log(max(1e-6, 1 - self_prob)))

    def emission_logprob(self, feats: np.ndarray) -> np.ndarray:
        """(T,39) -> (T, n_phones*states_per_phone) log emission probabilities."""
        T = feats.shape[0]
        out = np.empty((T, self.n_states), dtype=np.float64)
        col = 0
        for p in range(self.n_phones):
            for s in range(self.states_per_phone):
                out[:, col] = self.gmms[p][s].log_prob(feats)
                col += 1
        return out

    def state_ids(self, phones: list[str]) -> np.ndarray:
        """Phone sequence -> lattice column indices, one per (phone,state)."""
        ids = []
        for ph in phones:
            p = self.index.get(ph, self.index.get("SIL", 0))
            base = p * self.states_per_phone
            ids.extend(range(base, base + self.states_per_phone))
        return np.asarray(ids, dtype=np.int64)

    def phones_for_words(self, words: list[str], lexicon: dict[str, list[str]]) -> list[str]:
        """Concatenate word pronunciations; unknown words contribute nothing."""
        out: list[str] = []
        for w in words:
            out.extend(lexicon.get(w, []))
        return out

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        return {
            "phones": self.phones,
            "states_per_phone": self.states_per_phone,
            "n_mixtures": self.n_mixtures,
            "dim": self.dim,
            "self_log": self.self_log,
            "next_log": self.next_log,
            "gmms": [[g.to_dict() for g in row] for row in self.gmms],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AcousticModel":
        m = cls(d["phones"], d["states_per_phone"], d["n_mixtures"], dim=d["dim"])
        m.self_log = float(d["self_log"])
        m.next_log = float(d["next_log"])
        m.gmms = [[DiagonalGMM.from_dict(g) for g in row] for row in d["gmms"]]
        return m

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "AcousticModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def forced_alignment_state_ids(model: AcousticModel, phones: list[str]) -> np.ndarray:
    """Lattice columns for a known pronunciation, with a leading and trailing SIL segment
    so that silence in the recording has somewhere to live."""
    sil = ["SIL"] if "SIL" in model.index else []
    return model.state_ids(sil + list(phones) + sil)
