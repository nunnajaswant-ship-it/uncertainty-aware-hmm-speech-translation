# Module contracts (v1) - fixed before parallel work

Five files are being written in parallel. This document is the only interface authority.
Rules:

1. Import only `numpy`, `scipy`, stdlib, and `src.common`. Never import another src module you
   do not own.
2. Every public function gets a type hint and a one-line docstring stating shapes and dtypes.
3. Arrays are `np.float64` internally unless stated; features are stored `float16`.
4. No file writes outside your own SCOPE. Tests may write to `tempfile`.
5. If you believe an interface is wrong, still implement it as written and note the objection
   in your return envelope. Athena fixes interfaces, not you.

---

## src/common.py  (owned by Athena - read only for everyone else)

```python
ROOT: Path            # project root
DATA: Path            # data/covost2_en_de
PROCESSED: Path       # data/processed
RESULTS: Path         # results
EXPERIMENTS: Path     # experiments

def load_config(path: str = "config.yaml") -> dict
def set_seed(seed: int) -> None
def ensure_dirs() -> None
def save_json(path, obj) -> None
def load_json(path) -> object

def iter_split(split: str, limit: int | None = None,
               columns: list[str] | None = None) -> Iterator[dict]:
    """Yield {'id': str, 'client_id': str, 'sentence': str, 'translation': str,
              'audio': bytes | None}. Columns default to all five."""

def decode_audio(raw: bytes) -> tuple[np.ndarray, int]:
    """MP3 bytes -> (mono float32 waveform at 16 kHz, 16000)."""
```

---

## src/features.py  (T5)

```python
def mfcc39(wav: np.ndarray, sr: int = 16000, cfg: dict | None = None) -> np.ndarray:
    """(T_samples,) float -> (T_frames, 39) float32.
    13 MFCC + 13 delta + 13 delta-delta, 25 ms window, 10 ms hop, 26 mel filters,
    fmin 20 Hz, fmax 7600 Hz, per-utterance CMVN applied last."""

def extract_from_bytes(raw: bytes, cfg: dict | None = None) -> np.ndarray:
    """MP3 bytes -> (T,39) float32. Resamples to 16 kHz first."""

def cache_path(split: str, utt_id: str) -> Path:
    """data/processed/mfcc/<split>/<utt_id>.npy"""

def save_cache(path: Path, feats: np.ndarray) -> None:   # float16 on disk
def load_cache(path: Path) -> np.ndarray:               # returns float32
```

Contract checks: `mfcc39(zeros(16000))` has shape `(101,39)` +-1; CMVN output has per-dimension
mean ~0 and std ~1 (std floored at 1e-8).

---

## src/gmm.py  (T1)

```python
class DiagonalGMM:
    def __init__(self, n_components: int, dim: int, var_floor: float = 1e-3, seed: int = 0)
    # public attributes
    weights: np.ndarray      # (K,)
    means:   np.ndarray      # (K,D)
    variances: np.ndarray    # (K,D), floored at var_floor

    def component_log_prob(self, x: np.ndarray) -> np.ndarray:
        """x (D,) -> (K,) log N(x; mu_k, diag(var_k)) + log w_k."""

    def log_prob(self, X: np.ndarray) -> np.ndarray:
        """X (T,D) -> (T,) log-sum-exp over components."""

    def posteriors(self, X: np.ndarray) -> np.ndarray:
        """X (T,D) -> (T,K) responsibilities, rows sum to 1."""

    def fit(self, X: np.ndarray, resp: np.ndarray | None = None,
            n_iter: int = 1, min_count: float = 1.0) -> float:
        """One or more EM passes. resp (T,K) optional fixed responsibilities.
        Returns mean log-likelihood per frame after the last pass."""

    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, d: dict) -> "DiagonalGMM"
```

Initialisation: k-means++ style on a random subsample, or random assignment. Must be
deterministic given `seed`.

---

## src/hmm.py  (T1)

Left-to-right HMM over a **flat lattice**. A lattice of S states supports exactly two
transitions: `i -> i` (self) and `i -> i+1` (next). No skips, no jumps back.

```python
def log_forward(logB: np.ndarray, self_log: float, next_log: float,
                start_log: np.ndarray | None = None) -> np.ndarray:
    """logB (T,S) emission log-probs. Returns alpha (T,S) in log space,
    alpha[0,j] = start_log[j] + logB[0,j] (start_log defaults to state 0 = 0, rest -inf)."""

def log_backward(logB: np.ndarray, self_log: float, next_log: float) -> np.ndarray:
    """Returns beta (T,S), beta[T-1,j] = 0."""

def forward_backward(logB, self_log, next_log, start_log=None
                     ) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns (loglik, gamma (T,S), xi_sum (S-1,2)) where xi_sum[i,0] is the total
    responsibility of transition i->i and xi_sum[i,1] of i->i+1."""

def viterbi(logB, self_log, next_log, start_log=None) -> tuple[float, np.ndarray]:
    """Returns (log_score, path (T,) state indices)."""

def state_entropy(gamma: np.ndarray) -> np.ndarray:
    """(T,S) posteriors -> (T,) Shannon entropy in nats."""
```

Contract checks: forward == backward likelihood within 1e-6 relative; Viterbi <= forward;
gamma rows sum to 1; for S=1 the score equals `sum_t logB[t,0]`.

---

## src/textnorm.py  (T2)

```python
def normalise_en(s: str) -> str
    """Lowercase, strip punctuation except apostrophes, collapse whitespace,
    map British spellings to US (colour->color, honour->honor, behaviour->behavior,
    favourite->favorite, neighbourhood->neighborhood, criticised->criticized,
    programme->program, maths->math), normalise quotes."""

def normalise_de(s: str) -> str
    """Lowercase, keep umlauts and sharp s, strip punctuation, collapse whitespace."""

def tokenise_en(s: str) -> list[str]
def tokenise_de(s: str) -> list[str]

def is_usable(sentence: str, translation: str) -> bool
    """False if either side has no alphabetic token (the documented filter rule)."""
```

---

## src/lexicon.py  (T2)

```python
PHONES: list[str]        # index 0 must be "SIL", then ARPAbet stress-stripped, sorted
PHONE_INDEX: dict[str,int]

def strip_stress(phone: str) -> str          # "AH0" -> "AH"
def load_cmudict() -> dict[str, list[list[str]]]   # via nltk, cached in memory
def g2p(word: str) -> list[str]
    """Deterministic fallback for OOV: grapheme-to-phoneme by letter rules.
    Must never return an empty list."""

def word_phones(word: str, cmudict=None) -> list[str]
    """US-normalised word -> phone list (stress stripped). Falls back to g2p()."""

def build_lexicon(words: Iterable[str]) -> dict[str, list[str]]
    """word -> phones for every word; reports via returned stats separately."""

def lexicon_stats(words: list[str]) -> dict:
    """{'n_words', 'cmudict_hits', 'g2p_used', 'oov_rate', 'phone_inventory'}"""
```

Contract checks: `word_phones("colour")` returns the same as `word_phones("color")`; every
returned phone is in `PHONE_INDEX`; `g2p("zzzz")` returns a non-empty valid phone list.

---

## src/lm.py  (T3)

```python
class NgramLM:
    def __init__(self, order: int = 2, discount: float = 0.75, unk: str = "<unk>")
    vocab: list[str]                     # sorted, includes "<s>" and "</s>"

    def fit(self, sentences: list[list[str]], min_count: int = 1) -> "NgramLM"
    def logprob(self, context: tuple[str, ...], word: str) -> float
        """Log probability with Witten-Bell or absolute discounting backoff.
        Context may be shorter than order-1; use as much as available."""
    def sentence_logprob(self, words: list[str]) -> float
    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, d: dict) -> "NgramLM"
```

Contract: for a fixed context, `exp(logprob)` over `vocab` sums to 1 +- 1e-6.

---

## src/eval.py  (T3)

```python
def wer(ref: str, hyp: str) -> float
def corpus_wer(refs: list[str], hyps: list[str]) -> dict
    """{'wer', 'sub', 'del', 'ins', 'n_ref'} using jiwer on normalised token lists."""
def bleu(hyps: list[str], refs: list[str]) -> float      # sacrebleu, 0-100
def chrf(hyps: list[str], refs: list[str]) -> float      # sacrebleu, 0-100
def bootstrap_ci(metric_fn, refs, hyps, speakers, n_boot=1000, seed=13) -> dict
    """Cluster bootstrap over speakers. Returns {'point','lo','hi','n_boot'}."""
```

Contract: `wer("a b c","a b c") == 0`; `wer("a b c d","a x c d") == 0.25`;
`bleu(["a b"],[["a b"]]) == 100.0`.

---

## src/align.py  (T4)

```python
def train_ibm1(pairs: list[tuple[list[str], list[str]]], n_iter: int = 5,
               ) -> tuple[dict[tuple[str,str], float], list[float]]
    """Returns (t-table {(f,e): p}, log-likelihood history)."""

def viterbi_ibm1(e: list[str], f: list[str], t: dict) -> list[int]
    """For each target word f[j], the source index argmax_e t[(f_j, e_i)] (may repeat)."""

class HMMAligner:
    def __init__(self, p0: float = 0.2)
    def fit(self, pairs, t_init: dict, n_iter: int = 5) -> list[float]
        """EM over jump-width alignment HMM. Returns log-likelihood history."""
    def viterbi(self, e: list[str], f: list[str]) -> list[int]

def symmetrise(fwd: list[int], bwd: list[int], method: str = "intersection"
               ) -> list[tuple[int,int]]
    """fwd: for each target index, a source index. bwd: reverse direction.
    Returns (source_index, target_index) pairs under intersection/union."""
```

Contract: on identical word sequences, Viterbi aligns index i to i; training log-likelihood is
non-decreasing; `len(viterbi(e,f)) == len(f)`.
