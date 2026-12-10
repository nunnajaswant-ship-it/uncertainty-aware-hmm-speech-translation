"""Compact single-file CoVoST-2 English -> German speech translation pipeline.

Stages: features, train-acoustic, align, decode, translate, evaluate, self-test.
numpy/scipy are imported directly; soundfile and pyarrow are lazy. Nothing is
imported from the project. CLI defaults describe the reported system: 6000 train
utterances, 2 iterations, 8 mixtures, 2000-word vocabulary, 20000 alignment pairs.

Layout: 1 paths/IO, 2 text normalisation, 3 lexicon, 4 MFCC, 5 GMM, 6 HMM,
7 acoustic model, 8 n-gram LM, 9 decoder, 10 reliability, 11 alignment,
12 translation, 13 metrics, 14 cache, 15 training, 16 CLI/self-test.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import shutil
import tempfile
import time
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.signal import get_window, resample_poly, savgol_filter
from scipy.special import logsumexp

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "data").is_dir() else _HERE.parent if (_HERE.parent / "data").is_dir() else Path.cwd()
DATA = ROOT / "data" / "covost2_en_de"
PROCESSED = ROOT / "data" / "processed"
EXPERIMENTS = ROOT / "experiments"
SR = 16000
SPLITS = ("train", "validation", "test")
SEED = 13

def set_seed(seed=SEED):
    random.seed(int(seed))
    np.random.seed(int(seed))

def save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def find_path(path, kind="any", what="path"):
    raw = Path(path)
    cands = [raw] if raw.is_absolute() else [Path.cwd() / raw, ROOT / raw]
    for p in cands:
        if (kind == "file" and p.is_file()) or (kind == "dir" and p.is_dir()) \
                or (kind == "any" and p.exists()):
            return p.resolve()
    raise SystemExit(f"error: {kind} not found for {what}: {path}")

def out_dir(path):
    p = Path(path)
    p = (Path.cwd() / p).resolve() if not p.is_absolute() else p
    p.mkdir(parents=True, exist_ok=True)
    return p

def iter_split(split, limit=None, columns=None, data_dir=DATA):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("error: raw parquet input needs pyarrow") from exc
    cols = list(columns or ["id", "client_id", "sentence", "translation", "audio"])
    shards = sorted((Path(data_dir) / split).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards for split {split}")
    n = 0
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=cols):
            block = batch.to_pydict()
            for i in range(batch.num_rows):
                rec = {}
                for c in cols:
                    v = block[c][i]
                    if c == "audio" and isinstance(v, dict):
                        v = v.get("bytes")
                    rec[c] = v
                for c in ("id", "client_id", "sentence", "translation", "audio"):
                    rec.setdefault(c, None)
                yield rec
                n += 1
                if limit is not None and n >= limit:
                    return

def decode_audio(raw):
    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        wav = resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)
    return wav, SR

# ---------------------------------------------------------------- text format

_BRITISH = dict(p.split(":") for p in """
colour:color honour:honor behaviour:behavior favourite:favorite
neighbourhood:neighborhood criticised:criticized programme:program maths:math
colours:colors coloured:colored colouring:coloring colourful:colorful
honours:honors honoured:honored honourable:honorable behaviours:behaviors
behavioural:behavioral favourites:favorites neighbourhoods:neighborhoods
neighbour:neighbor neighbours:neighbors criticise:criticize criticises:criticizes
criticising:criticizing programmes:programs centre:center centres:centers
theatre:theater metre:meter metres:meters litre:liter litres:liters
flavour:flavor flavours:flavors labour:labor labours:labors favour:favor
favours:favors harbour:harbor rumour:rumor humour:humor realise:realize
realised:realized realises:realizes organise:organize organised:organized
organisation:organization organisations:organizations recognise:recognize
recognised:recognized apologise:apologize emphasise:emphasize summarise:summarize
optimise:optimize analyse:analyze analysed:analyzed practise:practice
defence:defense licence:license travelling:traveling travelled:traveled
cancelled:canceled cancelling:canceling grey:gray aluminium:aluminum
catalogue:catalog dialogue:dialog""".split())

_CHARS = {0x2018: "'", 0x2019: "'", 0x02bc: "'", 0x2032: "'", 0x0060: "'",
          0x00b4: "'", 0x201c: '"', 0x201d: '"', 0x2010: " ", 0x2011: " ",
          0x2012: " ", 0x2013: " ", 0x2014: " ", 0x2015: " ", 0x2212: " ",
          0x2026: " ", 0x00ad: ""}
_EN = re.compile(r"[^a-z0-9']+")
_DE = re.compile(r"[^a-z0-9\u00e4\u00f6\u00fc\u00df']+")

def _prep(s):
    if not isinstance(s, str):
        return ""
    return unicodedata.normalize("NFKC", s).translate(_CHARS).lower()

def _tok(text, pattern):
    out = []
    for raw in pattern.sub(" ", text).split():
        tok = raw.strip("'")
        if tok and any(ch.isalnum() for ch in tok):
            out.append(tok)
    return out

def normalise_en(s):
    return " ".join(_BRITISH.get(t, t) for t in _tok(_prep(s), _EN))

def normalise_de(s):
    return " ".join(_tok(_prep(s), _DE))

def tokenise_en(s):
    return normalise_en(s).split()

def tokenise_de(s):
    return normalise_de(s).split()

def _alpha(tokens):
    return any(ch.isalpha() for t in tokens for ch in t)

def is_usable(sentence, translation):
    return _alpha(tokenise_en(sentence)) and _alpha(tokenise_de(translation))

# ------------------------------------------------------------------- lexicon

PHONES = ["SIL"] + sorted((
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG "
    "OW OY P R S SH T TH UH UW V W Y Z ZH").split())
PHONE_INDEX = {p: i for i, p in enumerate(PHONES)}
_STRESS = re.compile(r"[0-2]$")
_VOWELS = frozenset("aeiou")
_RULES = (
    ("ough", ("AO",)), ("augh", ("AO",)), ("eigh", ("EY",)),
    ("cious", ("SH", "AH", "S")), ("tious", ("SH", "AH", "S")),
    ("tion", ("SH", "AH", "N")), ("sion", ("ZH", "AH", "N")),
    ("ture", ("CH", "ER")), ("igh", ("AY",)), ("tch", ("CH",)),
    ("sch", ("S", "K")), ("dge", ("JH",)), ("ck", ("K",)), ("ch", ("CH",)),
    ("sh", ("SH",)), ("th", ("TH",)), ("ph", ("F",)), ("wh", ("W",)),
    ("gh", ("",)), ("ng", ("NG",)), ("qu", ("K", "W")), ("ee", ("IY",)),
    ("ea", ("IY",)), ("oo", ("UW",)), ("ou", ("AW",)), ("ow", ("OW",)),
    ("oa", ("OW",)), ("oi", ("OY",)), ("oy", ("OY",)), ("ai", ("EY",)),
    ("ay", ("EY",)), ("au", ("AO",)), ("aw", ("AO",)), ("ei", ("EY",)),
    ("ie", ("IY",)), ("ue", ("UW",)), ("ui", ("UW",)))
_SINGLE = dict(zip("abcdefghijklmnopqrstuvwxyz",
                   (("AE",), ("B",), ("K",), ("D",), ("EH",), ("F",), ("G",),
                    ("HH",), ("IH",), ("JH",), ("K",), ("L",), ("M",), ("N",),
                    ("AA",), ("P",), ("K",), ("R",), ("S",), ("T",), ("AH",),
                    ("V",), ("W",), ("K", "S"), ("IH",), ("Z",))))
_RCOL = {"ar": ("AA", "R"), "er": ("ER",), "ir": ("ER",),
         "or": ("AO", "R"), "ur": ("ER",)}

@lru_cache(maxsize=1)
def cmudict():
    """Local CMUdict only; no download. Empty dict when nltk/corpus is absent."""
    try:
        import nltk
        nltk.data.find("corpora/cmudict")
        from nltk.corpus import cmudict as table
        return table.dict()
    except Exception:
        return {}

def _lookup(word, table=None):
    table = cmudict() if table is None else table
    entries = table.get(word)
    if not entries:
        return None
    phones = [re.sub(r"[0-2]$", "", p) for p in entries[0]]
    phones = [p for p in phones if p in PHONE_INDEX]
    return phones or None

def g2p(word):
    s = "".join(ch for ch in "".join(normalise_en(word).split()) if "a" <= ch <= "z")
    if s.startswith(("kn", "wr", "ps")):
        s = {"kn": "n", "wr": "r", "ps": "s"}[s[:2]] + s[2:]
    if s.endswith("mb") and len(s) > 2:
        s = s[:-1]
    if len(s) >= 3 and s.endswith("e") and any(c in _VOWELS for c in s[:-2]):
        s = s[:-1]
    if not s:
        return ["SIL"]
    out, i = [], 0
    while i < len(s):
        hit = next((r for r in _RULES if s.startswith(r[0], i)), None)
        if hit:
            out.extend(hit[1])
            i += len(hit[0])
            continue
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if ch in _VOWELS and nxt == "r" and (i + 2 >= len(s) or s[i + 2] not in _VOWELS):
            out.extend(_RCOL[ch + "r"])
            i += 2
        elif ch == "c" and nxt in "eiy":
            out.append("S")
            i += 1
        elif ch == "g" and nxt in "eiy":
            out.append("JH")
            i += 1
        elif ch == "y":
            out.append("Y" if i == 0 else "IH")
            i += 1
        else:
            out.extend(_SINGLE[ch])
            i += 1
    out = [p for p in out if p in PHONE_INDEX]
    return out or ["SIL"]

def word_phones(word, table=None):
    key = normalise_en(word)
    if not key:
        return ["SIL"]
    return _lookup(key, table) or g2p(key)

def build_lexicon(words):
    table = cmudict()
    lex = {}
    for w in words:
        key = normalise_en(w)
        if key and key not in lex:
            lex[key] = word_phones(key, table)
    return lex

# -------------------------------------------------------------------- MFCC

FEAT = dict(n_mfcc=13, n_mels=26, win_ms=25.0, hop_ms=10.0, fmin=20.0,
            fmax=7600.0, cmvn=True, delta_width=9, std_floor=1e-8)

def feature_params():
    return dict(FEAT, sample_rate=SR)

def _hz_to_mel(f):
    f = np.asanyarray(f, dtype=np.float64)
    f_sp = 200.0 / 3.0
    m = f / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-12) / 1000.0) / logstep, m)

def _mel_to_hz(m):
    m = np.asanyarray(m, dtype=np.float64)
    logstep = math.log(6.4) / 27.0
    return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), m * (200.0 / 3.0))

@lru_cache(maxsize=8)
def mel_bank(sr, n_fft, n_mels, fmin, fmax):
    freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    mf = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    diff = np.diff(mf)
    ramps = mf[:, None] - freqs[None, :]
    w = np.zeros((n_mels, freqs.size))
    for i in range(n_mels):
        w[i] = np.maximum(0.0, np.minimum(-ramps[i] / diff[i], ramps[i + 2] / diff[i + 1]))
    w *= (2.0 / (mf[2:n_mels + 2] - mf[:n_mels]))[:, None]
    w.setflags(write=False)
    return w

def mfcc39(wav, sr=SR):
    p = feature_params()
    win = int(round(p["win_ms"] * p["sample_rate"] / 1000.0))
    hop = int(round(p["hop_ms"] * p["sample_rate"] / 1000.0))
    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    if y.size == 0:
        raise ValueError("empty waveform")
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite waveform")
    if sr != p["sample_rate"]:
        g = math.gcd(int(sr), p["sample_rate"])
        y = resample_poly(y, p["sample_rate"] // g, int(sr) // g)
    ypad = np.pad(y, win // 2)
    frames = np.lib.stride_tricks.sliding_window_view(ypad, win)[::hop]
    frames = frames[:1 + (ypad.size - win) // hop]
    spec = np.fft.rfft(frames * get_window("hann", win, fftbins=True)[None, :], axis=1)
    mel = (spec.real ** 2 + spec.imag ** 2) @ mel_bank(
        p["sample_rate"], win, p["n_mels"], p["fmin"], p["fmax"]).T
    logmel = 10.0 * np.log10(np.maximum(1e-10, mel))
    logmel = np.maximum(logmel, logmel.max() - 80.0)
    base = dct(logmel, type=2, axis=1, norm="ortho")[:, :p["n_mfcc"]].T
    width = min(p["delta_width"], base.shape[1] if base.shape[1] % 2 else base.shape[1] - 1)
    if width >= 3:
        d1 = savgol_filter(base, width, 1, deriv=1, axis=-1, mode="interp")
        d2 = savgol_filter(base, width, 2, deriv=2, axis=-1, mode="interp")
    else:
        d1 = d2 = np.zeros_like(base)
    f = np.vstack([base, d1, d2]).T
    if p["cmvn"]:
        f = (f - f.mean(0)) / np.maximum(f.std(0), p["std_floor"])
    out = f.astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite features")
    return out

def extract_from_bytes(raw):
    if not raw:
        raise ValueError("empty audio")
    wav, sr = decode_audio(raw)
    return mfcc39(wav, sr)

_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}

def _safe_name(name):
    s = _ILLEGAL.sub("_", str(name)).rstrip(" .")
    if not s or s in (".", ".."):
        s = "_"
    if s.split(".")[0].upper() in _RESERVED:
        s = "_" + s
    return s

def cache_path(split, utt_id, root=PROCESSED):
    raw = str(utt_id)
    stem = raw[:-4] if raw.lower().endswith(".npy") else raw
    safe = _safe_name(stem)
    if safe != stem or len(safe) > 120:
        safe = f"{safe[:120]}__{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
    return Path(root) / "feats" / _safe_name(split) / f"{safe}.npy"

def save_cache(path, feats):
    a = np.asarray(feats)
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise ValueError("bad feature array")
    half = a.astype(np.float16)
    if not np.all(np.isfinite(half)):
        raise ValueError("features overflow float16")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, half, allow_pickle=False)

def load_cache(path):
    return np.ascontiguousarray(np.load(Path(path), allow_pickle=False), dtype=np.float32)

# --------------------------------------------------------------------- GMM

LOG2PI = float(np.log(2.0 * np.pi))
BLOCK = 2048

class DiagonalGMM:
    def __init__(self, k, dim, var_floor=1e-3, seed=0):
        self.k, self.dim, self.var_floor, self.seed = int(k), int(dim), float(var_floor), int(seed)
        self.weights = np.full(self.k, 1.0 / self.k)
        self.means = np.zeros((self.k, self.dim))
        self.variances = np.ones((self.k, self.dim))
        self._fitted = False
        self._sync()

    def _sync(self):
        self._log_w = np.log(self.weights)
        self._log_norm = -0.5 * (self.dim * LOG2PI + np.log(self.variances).sum(1))
        self._inv = 1.0 / self.variances

    def _comp(self, X):
        out = np.empty((X.shape[0], self.k))
        for s in range(0, X.shape[0], BLOCK):
            d = X[s:s + BLOCK, None, :] - self.means[None, :, :]
            out[s:s + BLOCK] = self._log_norm - 0.5 * np.einsum(
                "tkd,kd->tk", d * d, self._inv) + self._log_w
        return out

    def _near(self, X, centers):
        lab = np.empty(X.shape[0], dtype=np.int64)
        c2 = (centers * centers).sum(1)[None, :]
        for s in range(0, X.shape[0], BLOCK):
            blk = X[s:s + BLOCK]
            lab[s:s + BLOCK] = np.argmin(
                (blk * blk).sum(1)[:, None] - 2.0 * blk @ centers.T + c2, axis=1)
        return lab

    def _init(self, X):
        rng = np.random.default_rng(self.seed)
        sub = X[np.sort(rng.choice(X.shape[0], min(2000, X.shape[0]), replace=False))]
        centers = np.empty((self.k, self.dim))
        centers[0] = sub[rng.integers(len(sub))]
        closest = ((sub - centers[0]) ** 2).sum(1)
        for j in range(1, self.k):
            total = float(closest.sum())
            centers[j] = (sub[rng.integers(len(sub))] if total <= 0
                          else sub[rng.choice(len(sub), p=closest / total)])
            closest = np.minimum(closest, ((sub - centers[j]) ** 2).sum(1))
        for _ in range(10):
            lab = self._near(sub, centers)
            for j in range(self.k):
                if (lab == j).any():
                    centers[j] = sub[lab == j].mean(0)
        lab = self._near(X, centers)
        resp = np.zeros((X.shape[0], self.k))
        resp[np.arange(X.shape[0]), lab] = 1.0
        self._mstep(X, resp, 1.0)
        self._fitted = True

    def _mstep(self, X, resp, min_count):
        counts = resp.sum(0)
        gmean, gvar = X.mean(0), np.maximum(X.var(0), self.var_floor)
        means, var = np.empty_like(self.means), np.empty_like(self.variances)
        for j in range(self.k):
            nk = float(counts[j]) if np.isfinite(counts[j]) else 0.0
            if nk <= 0.0:
                means[j], var[j] = gmean, gvar
                continue
            mu = np.zeros(self.dim)
            for s in range(0, X.shape[0], BLOCK):
                mu += resp[s:s + BLOCK, j] @ X[s:s + BLOCK]
            mu /= nk
            v = np.zeros(self.dim)
            for s in range(0, X.shape[0], BLOCK):
                d = X[s:s + BLOCK] - mu
                v += resp[s:s + BLOCK, j] @ (d * d)
            means[j], var[j] = mu, np.maximum(v / nk, self.var_floor)
        counts = np.where(np.isfinite(counts), counts, 0.0)
        dead = counts < min_count
        if dead.any():
            means[dead], var[dead], counts[dead] = gmean, gvar, min_count
        if counts.sum() <= 0:
            raise ValueError("responsibilities carry no mass")
        self.weights, self.means, self.variances = counts / counts.sum(), means, var
        self._sync()

    def log_prob(self, X):
        X = self._check(X)
        return logsumexp(self._comp(X), axis=1) if len(X) else np.empty(0)

    def posteriors(self, X):
        X = self._check(X)
        lp = self._comp(X)
        z = logsumexp(lp, axis=1)
        post = np.exp(lp - z[:, None])
        post[~np.isfinite(z)] = 1.0 / self.k
        return post

    def fit(self, X, resp=None, n_iter=1, min_count=1.0):
        X = self._check(X)
        if resp is not None:
            resp = np.asarray(resp, dtype=np.float64)
            if resp.shape != (len(X), self.k) or np.any(resp < 0) or resp.sum() <= 0:
                raise ValueError("bad responsibilities")
        if n_iter == 0:
            return float(self.log_prob(X).mean())
        if not self._fitted and resp is None:
            self._init(X)
        ll = float("-inf")
        for _ in range(int(n_iter)):
            self._mstep(X, resp if resp is not None else self.posteriors(X), min_count)
            self._fitted = True
            ll = float(self.log_prob(X).mean())
        return ll

    def _check(self, X):
        a = np.asarray(X, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.dim or not np.all(np.isfinite(a)):
            raise ValueError(f"expected finite (T,{self.dim})")
        return a

    def to_dict(self):
        return {"n_components": self.k, "dim": self.dim, "var_floor": self.var_floor,
                "seed": self.seed, "weights": self.weights.tolist(),
                "means": self.means.tolist(), "variances": self.variances.tolist()}

    @classmethod
    def from_dict(cls, d):
        g = cls(d["n_components"], d["dim"], d.get("var_floor", 1e-3), d.get("seed", 0))
        g.weights = np.asarray(d["weights"], dtype=np.float64)
        g.means = np.asarray(d["means"], dtype=np.float64).reshape(g.k, g.dim)
        g.variances = np.asarray(d["variances"], dtype=np.float64).reshape(g.k, g.dim)
        if np.any(g.variances < g.var_floor):
            raise ValueError("variances violate var_floor")
        g._fitted = True
        g._sync()
        return g

# --------------------------------------------------------------------- HMM

def _check_logB(logB):
    a = np.asarray(logB, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1 or np.any(np.isnan(a)):
        raise ValueError("logB must be finite 2-D with T,S >= 1")
    return a

def _start(start_log, n):
    if start_log is None:
        s = np.full(n, -np.inf)
        s[0] = 0.0
        return s
    s = np.asarray(start_log, dtype=np.float64).reshape(-1)
    if len(s) != n:
        raise ValueError("bad start_log")
    return s

def log_forward(logB, self_log, next_log, start_log=None):
    logB = _check_logB(logB)
    T, S = logB.shape
    start = _start(start_log, S)
    alpha = np.empty((T, S))
    alpha[0] = start + logB[0]
    if S == 1:
        alpha[:, 0] = start[0] + np.cumsum(logB[:, 0])
        return alpha
    for t in range(1, T):
        cur = np.empty(S)
        cur[0] = alpha[t - 1, 0] + self_log
        cur[1:] = np.logaddexp(alpha[t - 1, 1:] + self_log,
                               alpha[t - 1, :-1] + next_log)
        alpha[t] = cur + logB[t]
    return alpha

def log_backward(logB, self_log, next_log):
    logB = _check_logB(logB)
    T, S = logB.shape
    beta = np.empty((T, S))
    beta[T - 1] = 0.0
    if S == 1:
        beta[:, 0] = 0.0
        return beta
    for t in range(T - 2, -1, -1):
        e, nxt = logB[t + 1], beta[t + 1]
        cur = np.empty(S)
        cur[S - 1] = self_log + e[S - 1] + nxt[S - 1]
        cur[:-1] = np.logaddexp(self_log + e[:-1] + nxt[:-1],
                                next_log + e[1:] + nxt[1:])
        beta[t] = cur
    return beta

def forward_backward(logB, self_log, next_log, start_log=None):
    logB = _check_logB(logB)
    T, S = logB.shape
    alpha = log_forward(logB, self_log, next_log, start_log)
    beta = log_backward(logB, self_log, next_log)
    ll = float(logsumexp(alpha[-1]))
    if S == 1:
        gamma = np.ones((T, 1)) if np.isfinite(ll) else np.zeros((T, 1))
    else:
        with np.errstate(invalid="ignore"):
            lg = alpha + beta - ll
            gamma = np.where(np.isfinite(lg), np.exp(lg), 0.0)
    xi = np.zeros((max(S - 1, 0), 2))
    if S > 1 and T > 1:
        a, b, e = alpha[:-1], beta[1:], logB[1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            xi[:, 0] = np.exp(logsumexp(a + self_log + e + b, axis=0)[:S - 1] - ll)
            xi[:, 1] = np.exp(logsumexp(a[:, :-1] + next_log + e[:, 1:] + b[:, 1:], axis=0) - ll)
    return ll, gamma, xi

def viterbi(logB, self_log, next_log, start_log=None):
    logB = _check_logB(logB)
    T, S = logB.shape
    start = _start(start_log, S)
    if S == 1:
        return float(start[0] + logB[:, 0].sum()), np.zeros(T, dtype=np.int64)
    delta = np.empty((T, S))
    psi = np.zeros((T, S), dtype=np.int64)
    delta[0] = start + logB[0]
    for t in range(1, T):
        stay = delta[t - 1] + self_log
        jump = delta[t - 1, :-1] + next_log
        take = jump > stay[1:]
        delta[t, 0] = stay[0] + logB[t, 0]
        delta[t, 1:] = np.where(take, jump, stay[1:]) + logB[t, 1:]
        psi[t, 1:] = np.where(take, np.arange(S - 1), np.arange(1, S))
    last = int(np.argmax(delta[-1]))
    path = np.empty(T, dtype=np.int64)
    path[-1] = last
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return float(delta[-1, last]), path

# ---------------------------------------------------------------- acoustic

class AcousticModel:
    def __init__(self, phones, states_per_phone, n_mixtures, dim=39, seed=0, var_floor=1e-3):
        self.phones = list(phones)
        self.index = {p: i for i, p in enumerate(self.phones)}
        self.states_per_phone, self.n_mixtures, self.dim = int(states_per_phone), int(n_mixtures), int(dim)
        self.gmms = [[DiagonalGMM(self.n_mixtures, self.dim, var_floor, seed + 17 * p + s)
                      for s in range(self.states_per_phone)] for p in range(len(self.phones))]
        self.self_log, self.next_log = math.log(0.7), math.log(0.3)

    @property
    def n_states(self):
        return len(self.phones) * self.states_per_phone

    def set_transitions(self, p):
        self.self_log = float(np.log(max(1e-6, min(1 - 1e-6, p))))
        self.next_log = float(np.log(max(1e-6, 1 - p)))

    def emission_logprob(self, feats):
        out = np.empty((feats.shape[0], self.n_states))
        for p in range(len(self.phones)):
            for s in range(self.states_per_phone):
                out[:, p * self.states_per_phone + s] = self.gmms[p][s].log_prob(feats)
        return out

    def state_ids(self, phones):
        out = []
        for ph in phones:
            base = self.index.get(ph, self.index.get("SIL", 0)) * self.states_per_phone
            out.extend(range(base, base + self.states_per_phone))
        return np.asarray(out, dtype=np.int64)

    def phones_for_words(self, words, lex):
        out = []
        for w in words:
            out.extend(lex.get(w, []))
        return out

    def to_dict(self):
        return {"phones": self.phones, "states_per_phone": self.states_per_phone,
                "n_mixtures": self.n_mixtures, "dim": self.dim,
                "self_log": self.self_log, "next_log": self.next_log,
                "gmms": [[g.to_dict() for g in row] for row in self.gmms]}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["phones"], d["states_per_phone"], d["n_mixtures"], d["dim"])
        m.self_log, m.next_log = float(d["self_log"]), float(d["next_log"])
        m.gmms = [[DiagonalGMM.from_dict(g) for g in row] for row in d["gmms"]]
        return m

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

def forced_ids(model, phones):
    sil = ["SIL"] if "SIL" in model.index else []
    return model.state_ids(sil + list(phones) + sil)

# ---------------------------------------------------------------------- LM

BOS, EOS = "<s>", "</s>"

class NgramLM:
    def __init__(self, order=2, discount=0.75, unk="<unk>"):
        if int(order) != order or order < 1 or not 0 < float(discount) < 1:
            raise ValueError("bad order/discount")
        self.order, self.discount, self.unk = int(order), float(discount), str(unk)
        self.vocab, self._index, self._counts = [], {}, {}
        self._total, self._types, self._fitted = {}, {}, False

    def fit(self, sentences, min_count=1):
        if isinstance(sentences, (str, bytes)):
            raise TypeError("sentences must be word lists")
        sents = [list(s) for s in sentences]
        counts = Counter()
        for s in sents:
            counts.update(s)
        self.vocab = sorted({w for w, c in counts.items() if c >= min_count} | {BOS, EOS, self.unk})
        self._index = {w: i for i, w in enumerate(self.vocab)}
        self._counts = {}
        for s in sents:
            toks = [BOS] + [w if w in self._index else self.unk for w in s] + [EOS]
            for i in range(1, len(toks)):
                for n in range(1, min(self.order, i + 1) + 1):
                    ctx = tuple(toks[i - n + 1:i])
                    self._counts.setdefault(ctx, {})
                    self._counts[ctx][toks[i]] = self._counts[ctx].get(toks[i], 0) + 1
        self._recount()
        self._fitted = True
        return self

    def _recount(self):
        self._total = {c: sum(b.values()) for c, b in self._counts.items()}
        self._types = {c: len(b) for c, b in self._counts.items()}

    def _map(self, w):
        return w if w in self._index else self.unk

    def _ctx(self, context):
        if self.order <= 1:
            return ()
        return tuple(self._map(w) for w in tuple(context)[-(self.order - 1):])

    def _uni(self, w):
        if not self.vocab:
            raise RuntimeError("LM not fitted")
        n, bucket, total = len(self.vocab), self._counts.get(()), self._total.get((), 0)
        if not bucket or not total:
            return 1.0 / n
        c, d = bucket.get(w, 0), self.discount
        return ((c - d) / total if c > d else 0.0) + d * self._types[()] / total / n

    def _prob(self, ctx, w):
        if not ctx:
            return self._uni(w)
        bucket = self._counts.get(ctx)
        if not bucket:
            return self._prob(ctx[1:], w)
        c, total, d = bucket.get(w, 0), self._total[ctx], self.discount
        return ((c - d) / total if c > d else 0.0) + d * self._types[ctx] / total * self._prob(ctx[1:], w)

    def prob(self, context, word):
        return self._prob(self._ctx(context), self._map(word))

    def logprob(self, context, word):
        return math.log(self.prob(context, word))

    def to_dict(self):
        if not self._fitted:
            raise RuntimeError("LM not fitted")
        return {"order": self.order, "discount": self.discount, "unk": self.unk,
                "vocab": list(self.vocab),
                "counts": [{"ctx": list(c), "words": dict(b)} for c, b in sorted(self._counts.items())]}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["order"], d["discount"], d.get("unk", "<unk>"))
        m.vocab = [str(w) for w in d["vocab"]]
        m._index = {w: i for i, w in enumerate(m.vocab)}
        m._counts = {tuple(e["ctx"]): {str(w): int(c) for w, c in e["words"].items()}
                     for e in d["counts"]}
        m._recount()
        m._fitted = True
        return m

# ----------------------------------------------------------------- decoder

class LexiconTree:
    def __init__(self, lex, model):
        self.nodes = [{"phone": -1, "children": {}, "word": None}]
        for word, phones in lex.items():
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
        sil = model.index.get("SIL")
        if sil is not None and sil not in self.nodes[0]["children"]:
            self.nodes[0]["children"][sil] = len(self.nodes)
            self.nodes.append({"phone": sil, "children": {}, "word": None})

    def roots(self):
        return self.nodes[0]["children"]

def _top_k(tokens, k):
    if len(tokens) <= k:
        return tokens
    return dict(sorted(tokens.items(), key=lambda kv: kv[1][0], reverse=True)[:k])

def decode(feats, model, tree, lm=None, alpha=1.0, beta=0.6, gamma=0.0,
           beam=200, max_words=30, frame_weight=None):
    T, S = feats.shape[0], model.states_per_phone
    if T == 0:
        return {"words": [], "score": float("-inf"), "n_tokens": 0, "frames": 0}
    emissions = model.emission_logprob(feats)
    if frame_weight is not None:
        w = np.asarray(frame_weight, dtype=np.float64).reshape(-1)
        if len(w) != T or not np.isfinite(w).all():
            raise ValueError("bad frame_weight")
        emissions = emissions * w[:, None]
    sil = model.index.get("SIL", -1)
    nodes, roots = tree.nodes, tree.roots()
    root_items = list(roots.items())
    tokens = {}
    for phone, node in root_items:
        tokens[(node, 0, BOS)] = (alpha * emissions[0, phone * S], ())
    for t in range(1, T):
        new = {}

        def put(key, score, words):
            cur = new.get(key)
            if cur is None or score > cur[0]:
                new[key] = (score, words)

        for (node, state, last), (score, words) in tokens.items():
            info = nodes[node]
            p, base = info["phone"], info["phone"] * S
            put((node, state, last), score + model.self_log + alpha * emissions[t, base + state], words)
            if state + 1 < S:
                put((node, state + 1, last),
                    score + model.next_log + alpha * emissions[t, base + state + 1], words)
                continue
            for ch, child in info["children"].items():
                put((child, 0, last),
                    score + model.next_log + alpha * emissions[t, ch * S], words)
            word = info["word"]
            if word is not None and len(words) < max_words:
                lm_score = beta * (lm.logprob((last,), word) if lm is not None else 0.0)
                base_score = score + model.next_log + lm_score + gamma
                for ch, child in root_items:
                    put((child, 0, word),
                        base_score + alpha * emissions[t, ch * S], words + (word,))
            if p == sil and node in roots.values():
                for ch, child in root_items:
                    put((child, 0, last),
                        score + model.next_log + alpha * emissions[t, ch * S], words)
        tokens = _top_k(new, beam)
        if not tokens:
            return {"words": [], "score": float("-inf"), "n_tokens": 0, "frames": T}
    best, best_words = float("-inf"), ()
    for (node, _state, last), (score, words) in tokens.items():
        word = nodes[node]["word"]
        cand, final, ctx = words, score, last
        if word and len(words) < max_words:
            final += beta * (lm.logprob((last,), word) if lm is not None else 0.0)
            cand, ctx = words + (word,), word
        if not cand:
            continue
        final += beta * (lm.logprob((ctx,), EOS) if lm is not None else 0.0)
        if final > best:
            best, best_words = final, cand
    if best == float("-inf"):
        for _key, (score, words) in tokens.items():
            if words and score > best:
                best, best_words = score, words
    return {"words": list(best_words), "score": float(best), "n_tokens": len(tokens), "frames": T}

# ------------------------------------------------------------- reliability

@dataclass
class ReliabilityParams:
    kappa: float
    p_unreliable: float
    self_reliable: float
    self_unreliable: float

    def __post_init__(self):
        for name in ("kappa", "p_unreliable", "self_reliable", "self_unreliable"):
            setattr(self, name, float(getattr(self, name)))
        if self.kappa < 1.0 or not np.isfinite(self.kappa):
            raise ValueError("kappa must be >= 1")
        for name in ("p_unreliable", "self_reliable", "self_unreliable"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")

    def to_dict(self):
        return {"kappa": self.kappa, "p_unreliable": self.p_unreliable,
                "self_reliable": self.self_reliable, "self_unreliable": self.self_unreliable}

    @classmethod
    def from_dict(cls, d):
        return cls(d["kappa"], d["p_unreliable"], d["self_reliable"], d["self_unreliable"])

def _lp(p):
    return float(np.log(p)) if p > 0 else -np.inf

def _log_prior(par):
    return np.array([_lp(1 - par.p_unreliable), _lp(par.p_unreliable)])

def _log_trans(par):
    return np.array([[_lp(par.self_reliable), _lp(1 - par.self_reliable)],
                     [_lp(1 - par.self_unreliable), _lp(par.self_unreliable)]])

def _inflated_gmm(gmm, X, kappa):
    T, D = X.shape[0], gmm.dim
    var, means, lw = gmm.variances, gmm.means, np.log(gmm.weights)
    log_norm = -0.5 * (D * LOG2PI + np.log(var).sum(1)) - 0.5 * D * np.log(kappa)
    comp = np.empty((T, gmm.k))
    for s in range(0, T, BLOCK):
        diff = X[s:s + BLOCK, None, :] - means[None, :, :]
        quad = np.einsum("tkd,kd->tk", diff * diff, 1.0 / var)
        comp[s:s + BLOCK] = log_norm - 0.5 * (quad / kappa) + lw
    return logsumexp(comp, axis=1)

def inflated_emission(model, feats, kappa):
    X = np.asarray(feats, dtype=np.float64)
    out = np.empty((X.shape[0], model.n_states))
    for p in range(len(model.phones)):
        for s in range(model.states_per_phone):
            out[:, p * model.states_per_phone + s] = _inflated_gmm(model.gmms[p][s], X, kappa)
    return out

def _stack(model, X, cols, kappa, cache):
    rel, unrel = np.empty((len(X), len(cols))), np.empty((len(X), len(cols)))
    for i, c in enumerate(cols):
        c = int(c)
        if c not in cache:
            gmm = model.gmms[c // model.states_per_phone][c % model.states_per_phone]
            cache[c] = (gmm.log_prob(X), _inflated_gmm(gmm, X, kappa))
        rel[:, i], unrel[:, i] = cache[c]
    return rel, unrel

def _pfb(logB, self_log, next_log, logR, logpi, want_xi=False):
    T, S, R = logB.shape
    alpha = np.full((T, S, R), -np.inf)
    alpha[0, 0] = logpi + logB[0, 0]
    for t in range(1, T):
        mix = logsumexp(alpha[t - 1][:, :, None] + logR[None, :, :], axis=1)
        cur = np.empty((S, R))
        if S == 1:
            cur[:] = mix
        else:
            cur[0] = self_log + mix[0]
            cur[1:] = np.logaddexp(self_log + mix[1:], next_log + mix[:-1])
        alpha[t] = cur + logB[t]
    ll = float(logsumexp(alpha[-1]))
    beta = np.zeros((T, S, R))
    for t in range(T - 2, -1, -1):
        nxt = logB[t + 1] + beta[t + 1]
        rev = logsumexp(nxt[:, None, :] + logR[None, :, :], axis=2)
        if S == 1:
            beta[t] = rev
        else:
            beta[t, :-1] = np.logaddexp(self_log + rev[:-1], next_log + rev[1:])
            beta[t, -1] = self_log + rev[-1]
    if np.isfinite(ll):
        with np.errstate(invalid="ignore"):
            lg = alpha + beta - ll
        gamma = np.where(np.isfinite(lg), np.exp(lg), 0.0)
    else:
        gamma = np.zeros_like(alpha)
    gr = gamma.sum(1)
    gr /= np.maximum(gr.sum(1, keepdims=True), 1e-300)
    xi = np.zeros((max(T - 1, 0), R, R))
    if want_xi and T > 1:
        A, N = alpha[:-1], logB[1:] + beta[1:]
        pair = logsumexp(A[:, :, :, None] + N[:, :, None, :], axis=1)
        if S > 1:
            pair = np.logaddexp(pair + self_log,
                                logsumexp(A[:, :-1, :, None] + N[:, 1:, None, :], axis=1) + next_log)
        pair += logR[None, :, :]
        if np.isfinite(ll):
            xi = np.exp(pair - ll)
    return ll, gr, xi

def frame_weights(model, feats, state_ids, par):
    X = np.asarray(feats, dtype=np.float64)
    cols = np.asarray(state_ids, dtype=np.int64)
    rel, unrel = _stack(model, X, cols, par.kappa, {})
    logB = np.empty((len(X), len(cols), 2))
    logB[:, :, 0], logB[:, :, 1] = rel, unrel
    ll, gr, _ = _pfb(logB, model.self_log, model.next_log, _log_trans(par), _log_prior(par))
    w = np.ascontiguousarray(gr[:, 0])
    return {"w": w, "gamma_r": gr, "loglik": ll,
            "degenerate": bool(w.mean() < 0.01 or w.mean() > 0.99)}

# -+ alignment

NULL = "<null>"
FLOOR = -745.0

def _lse(a, axis=None):
    a = np.asarray(a, dtype=np.float64)
    if axis is None:
        m = float(np.max(a)) if a.size else -math.inf
        return m if not math.isfinite(m) else m + math.log(float(np.sum(np.exp(a - m))))
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis)

def _slog(x):
    return math.log(x) if x > 0 else FLOOR

def _wcounts(words):
    out = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return out

def _row(log_t, fw, sources):
    row = log_t.get(fw)
    return np.full(len(sources), FLOOR) if row is None else np.fromiter(
        (row.get(w, FLOOR) for w in sources), dtype=np.float64, count=len(sources))

def _mstep_lex(counts):
    norm = {}
    for row in counts.values():
        for e, c in row.items():
            norm[e] = norm.get(e, 0.0) + c
    log_t = {}
    for f, row in counts.items():
        log_t[f] = {e: math.log(c / norm[e]) if c > 0 and norm.get(e, 0) > 0 else FLOOR
                    for e, c in row.items()}
    return log_t, norm

def _flat(log_t):
    return {(f, e): math.exp(v) for f, row in log_t.items()
            for e, v in row.items() if v > FLOOR}

def _normalise(log_t):
    norm = {}
    for row in log_t.values():
        for e, v in row.items():
            norm[e] = norm.get(e, 0.0) + math.exp(v)
    for row in log_t.values():
        for e in row:
            row[e] -= math.log(norm[e])
    return log_t

def _ibm_prepare(e, f):
    uf = _wcounts(f)
    uf_list, mf = list(uf), np.fromiter(uf.values(), dtype=np.float64, count=len(uf))
    ue, me, seen = [NULL], [1.0], {NULL: 0}
    for w in e:
        if w not in seen:
            seen[w] = len(ue)
            ue.append(w)
            me.append(1.0)
        else:
            me[seen[w]] += 1.0
    return uf_list, mf, ue, np.asarray(me), len(f), len(e)

def _ibm_init(prepared):
    log_t = {}
    for uf, _mf, ue, _me, _J, _I in prepared:
        lp = -math.log(len(ue))
        for fw in uf:
            row = log_t.setdefault(fw, {})
            for ew in ue:
                row.setdefault(ew, lp)
    return _normalise(log_t)

def _ibm_estep(prepared, log_t, update):
    counts = {} if update else None
    ll = 0.0
    for uf, mf, ue, me, J, I in prepared:
        if J == 0:
            continue
        L = np.array([_row(log_t, fw, ue) for fw in uf]) + np.log(me)[None, :]
        z = _lse(L, 1)
        ll += float(mf @ z) - J * math.log(I + 1)
        if counts is not None:
            post = np.exp(L - z[:, None]) * mf[:, None]
            for a, fw in enumerate(uf):
                row = counts.setdefault(fw, {})
                for b, ew in enumerate(ue):
                    v = float(post[a, b])
                    if v > 0:
                        row[ew] = row.get(ew, 0.0) + v
    return ll, counts

def train_ibm1(pairs, n_iter=5):
    prepared = [_ibm_prepare(e, f) for e, f in pairs]
    log_t = _ibm_init(prepared) if prepared else {}
    hist = []
    if n_iter <= 0:
        ll, _ = _ibm_estep(prepared, log_t, False)
        return _flat(log_t), [ll]
    for _ in range(int(n_iter)):
        ll, counts = _ibm_estep(prepared, log_t, True)
        hist.append(ll)
        if not counts:
            break
        log_t, _ = _mstep_lex(counts)
    ll, _ = _ibm_estep(prepared, log_t, False)
    hist.append(ll)
    return _flat(log_t), hist

class HMMPair:
    def __init__(self, e, f):
        self.e, self.f, self.I, self.J = list(e), list(f), len(e), len(f)
        self.ue, seen = [NULL], {NULL: 0}
        self.e_idx = np.zeros(self.I + 1, dtype=np.int64)
        for i, w in enumerate(self.e, 1):
            if w not in seen:
                seen[w] = len(self.ue)
                self.ue.append(w)
            self.e_idx[i] = seen[w]
        uf = _wcounts(self.f)
        self.uf = list(uf)
        fmap = {w: i for i, w in enumerate(self.uf)}
        self.f_idx = np.fromiter((fmap[w] for w in self.f), dtype=np.int64, count=self.J)
        self.fmat = np.zeros((self.J, len(self.uf)))
        self.fmat[np.arange(self.J), self.f_idx] = 1.0
        self.emat = np.zeros((self.I + 1, len(self.ue)))
        self.emat[np.arange(self.I + 1), self.e_idx] = 1.0

def _hemis(pair, log_t):
    if pair.J == 0:
        return np.zeros((0, pair.I + 1))
    L = np.empty((len(pair.uf), len(pair.ue)))
    for a, fw in enumerate(pair.uf):
        if fw in log_t:
            L[a] = _row(log_t, fw, pair.ue)
        else:
            L[a] = FLOOR
            L[a, 0] = 0.0
    return L[pair.f_idx[:, None], pair.e_idx[None, :]]

def _htrans(I, c_log, offset, p0):
    if I == 0:
        return np.zeros((1, 1)), np.ones((1, 1))
    idx = np.arange(I + 1)
    raw = idx[None, :] - idx[:, None] + offset
    inb = (raw >= 0) & (raw < len(c_log))
    lc = c_log[np.clip(raw, 0, len(c_log) - 1)]
    lc = np.where(inb, lc, float(np.min(c_log)) - 12.0)
    z = _lse(lc[:, 1:], 1)
    lt = np.empty((I + 1, I + 1))
    lt[:, 0] = _slog(p0)
    lt[:, 1:] = _slog(1 - p0) + lc[:, 1:] - z[:, None]
    return lt, np.exp(lt)

def _hforward(log_b, lt, init):
    J = len(log_b)
    alpha = np.empty_like(log_b)
    if J == 0:
        return 0.0, alpha
    alpha[0] = init + log_b[0]
    for j in range(1, J):
        alpha[j] = log_b[j] + _lse(alpha[j - 1][:, None] + lt, 0)
    return float(_lse(alpha[-1])), alpha

def _hbackward(log_b, lt):
    beta = np.zeros_like(log_b)
    for j in range(len(log_b) - 2, -1, -1):
        beta[j] = _lse(lt + (log_b[j + 1] + beta[j + 1])[None, :], 1)
    return beta

class HMMAligner:
    def __init__(self, p0=0.2):
        self.p0 = float(p0)
        self.t, self.jump_logprobs, self.jump_offset = {}, np.zeros(1), 0
        self.history, self._cache_t = [], None

    def _trans(self, I, cache):
        if I not in cache:
            lt, et = _htrans(I, self.jump_logprobs, self.jump_offset, self.p0)
            cache[I] = (lt, et, lt[0].copy())
        return cache[I]

    def fit(self, pairs, t_init, n_iter=5):
        reps = [HMMPair(e, f) for e, f in pairs]
        max_I = max((p.I for p in reps), default=0)
        self.jump_offset = max_I
        n_d = 2 * max_I + 1
        log_t = HMMAligner._from_probs(t_init)
        if not log_t:
            log_t = HMMAligner._uniform(reps)
        jc = np.ones(n_d)
        for p in reps:
            path = _viterbi_nested(p.e, p.f, log_t)
            prev = path[0] if path else 0
            for cur in path[1:]:
                if prev > 0 and cur > 0:
                    jc[cur - prev + max_I] += 1.0
                prev = cur
        self.jump_logprobs = HMMAligner._norm_jumps(jc)
        if n_iter <= 0:
            self.history = [self._ll(reps, log_t)]
            self.t = _flat(log_t)
            return list(self.history)
        hist = []
        for _ in range(int(n_iter)):
            cache, counts, jc, by_len = {}, {}, np.zeros(n_d), {}
            total = 0.0
            for p in reps:
                ll, c, j, nb = self._estep(p, log_t, cache)
                total += ll
                for fw, row in c.items():
                    if fw not in counts:
                        counts[fw] = row
                    else:
                        for ew, v in row.items():
                            counts[fw][ew] = counts[fw].get(ew, 0.0) + v
                jc += j
                by_len[p.I] = by_len.get(p.I, 0) + nb if p.I in by_len else nb
            hist.append(total)
            log_t, _ = _mstep_lex(counts)
            self.jump_logprobs = self._jump_mstep(jc, by_len, self.jump_logprobs)
        hist.append(self._ll(reps, log_t))
        self.history, self.t = hist, _flat(log_t)
        return list(hist)

    @staticmethod
    def _from_probs(t):
        out = {}
        for (f, e), p in t.items():
            if p > 0:
                out.setdefault(f, {})[e] = math.log(p)
        return out

    @staticmethod
    def _uniform(reps):
        out = {}
        for p in reps:
            lp = -math.log(p.I + 1)
            for fw in p.uf:
                row = out.setdefault(fw, {})
                for ew in p.ue:
                    row.setdefault(ew, lp)
        return _normalise(out)

    def _estep(self, p, log_t, cache):
        if p.J == 0:
            return 0.0, {}, np.zeros_like(self.jump_logprobs), np.zeros(p.I + 1)
        lb = _hemis(p, log_t)
        lt, et, init = self._trans(p.I, cache)
        ll, alpha = _hforward(lb, lt, init)
        beta = _hbackward(lb, lt)
        gamma = np.exp(alpha + beta - ll)
        grouped = (p.fmat.T @ gamma) @ p.emat
        counts = {}
        for a, fw in enumerate(p.uf):
            counts[fw] = {p.ue[b]: float(grouped[a, b]) for b in range(len(p.ue))
                          if grouped[a, b] > 0}
        jumps = np.zeros_like(self.jump_logprobs)
        nby = np.zeros(p.I + 1)
        first = gamma[0, 1:]
        nby[0] += float(first.sum())
        if p.I > 0:
            jumps += np.bincount(np.arange(1, p.I + 1) + self.jump_offset,
                                 weights=first, minlength=len(jumps))
        if p.J > 1:
            wsum = np.zeros((p.I + 1, p.I + 1))
            for t in range(p.J - 1):
                future = np.exp(lb[t + 1] + beta[t + 1] - ll)
                wsum += np.exp(alpha[t])[:, None] * et * future[None, :]
            sub = wsum[:, 1:]
            nby += sub.sum(1)
            if sub.size:
                d = (np.arange(1, p.I + 1)[None, :] - np.arange(p.I + 1)[:, None]).ravel()
                jumps += np.bincount(d + self.jump_offset, weights=sub.ravel(), minlength=len(jumps))
        return ll, counts, jumps, nby

    def _ll(self, reps, log_t):
        cache, total = {}, 0.0
        for p in reps:
            if p.J == 0:
                continue
            lt, _et, init = self._trans(p.I, cache)
            total += _hforward(_hemis(p, log_t), lt, init)[0]
        return total

    @staticmethod
    def _jump_mstep(counts, by_len, old, n_fixed=40):
        total = float(counts.sum())
        if total <= 0:
            return old
        n_d = len(counts)
        offset = (n_d - 1) // 2
        c = np.maximum(counts / total, 1e-15)
        c /= c.sum()
        for _ in range(n_fixed):
            k = np.zeros(n_d)
            for I, nprev in by_len.items():
                if I == 0:
                    continue
                idx = np.arange(I + 1)
                z = c[offset + (idx[None, :] - idx[:, None])][:, 1:].sum(1)
                dest = offset + np.arange(1, I + 1)
                for ip in range(I + 1):
                    if nprev[ip] > 0 and z[ip] > 0:
                        k[dest - ip] += nprev[ip] / z[ip]
            new = np.where((counts > 0) & (k > 0), counts / np.maximum(k, 1e-300), c)
            s = new.sum()
            if s <= 0:
                break
            new = np.maximum(new / s, 1e-12)
            new /= new.sum()
            if np.max(np.abs(new - c)) < 1e-13:
                c = new
                break
            c = new
        with np.errstate(divide="ignore"):
            return np.log(c)

    @staticmethod
    def _norm_jumps(counts):
        total = float(counts.sum())
        if total <= 0:
            return np.zeros_like(counts)
        with np.errstate(divide="ignore"):
            return np.log(np.maximum(counts / total, 1e-12))

    def viterbi(self, e, f):
        p = HMMPair(e, f)
        if p.J == 0:
            return []
        if not self.t:
            return [-1] * p.J
        if self._cache_t is None:
            self._cache_t = HMMAligner._from_probs(self.t)
        lt, _et, init = self._trans(p.I, {})
        lb = _hemis(p, self._cache_t)
        J, S = lb.shape
        delta, back = np.empty_like(lb), np.zeros((J, S), dtype=np.int64)
        delta[0] = init + lb[0]
        for j in range(1, J):
            cand = delta[j - 1][:, None] + lt
            back[j] = np.argmax(cand, axis=0)
            delta[j] = lb[j] + np.max(cand, axis=0)
        path = np.empty(J, dtype=np.int64)
        path[-1] = int(np.argmax(delta[-1]))
        for j in range(J - 1, 0, -1):
            path[j - 1] = back[j, path[j]]
        return [int(x) - 1 if x > 0 else -1 for x in path]

def _viterbi_nested(e, f, log_t):
    src = [NULL, *e]
    out = []
    for fw in f:
        row = log_t.get(fw)
        best_i, best_v = 0, row.get(NULL, FLOOR) if row else FLOOR
        for i, ew in enumerate(src[1:], 1):
            v = row.get(ew, FLOOR) if row else FLOOR
            if v > best_v:
                best_i, best_v = i, v
        out.append(best_i)
    return out

# ------------------------------------------------------------- translation

def build_table(pairs, align_fn=None, min_prob=1e-6):
    counts = {}
    for e, f in pairs:
        e, f = list(e), list(f)
        if not e or not f:
            continue
        if align_fn is None:
            ce, cf = _wcounts(e), _wcounts(f)
            w = 1.0 / (len(e) + 1)
            for ew, ne in ce.items():
                row = counts.setdefault(ew, {})
                for fw, nf in cf.items():
                    row[fw] = row.get(fw, 0.0) + ne * nf * w
            continue
        align = list(align_fn(e, f))
        if len(align) != len(f):
            raise ValueError("align_fn returned the wrong number of indices")
        for j, idx in enumerate(align):
            i = int(idx)
            if 0 <= i < len(e):
                row = counts.setdefault(e[i], {})
                row[f[j]] = row.get(f[j], 0.0) + 1.0
    table = {}
    for ew, row in counts.items():
        total = float(sum(row.values()))
        if total <= 0:
            continue
        kept = {fw: c / total for fw, c in row.items() if c > 0 and c / total >= min_prob}
        if kept:
            z = sum(kept.values())
            table[ew] = {fw: p / z for fw, p in sorted(kept.items())}
    return dict(sorted(table.items()))

class TranslationDecoder:
    def __init__(self, table, lm, beam=20, lm_weight=0.6, max_len=40, unk="<unk>",
                 n_best=5, null_penalty=-4.0, length_norm=None):
        if int(beam) != beam or beam < 1 or int(n_best) != n_best or n_best < 1:
            raise ValueError("bad beam/n_best")
        self.table, self.lm, self.beam = table, lm, int(beam)
        self.lm_weight, self.max_len, self.unk = float(lm_weight), int(max_len), str(unk)
        self.n_best, self.null_penalty = int(n_best), float(null_penalty)
        self.length_norm = length_norm
        self._span = max(0, int(getattr(lm, "order", 2)) - 1)
        self._cand = {}

    def _ctx(self, words):
        if self._span == 0:
            return ()
        return words[-self._span:] if len(words) >= self._span else (BOS,) + words

    def _rank(self, raw, words):
        return raw if self.length_norm is None else raw / max(1, len(words)) ** self.length_norm

    def _candidates(self, word):
        if word not in self._cand:
            row = self.table.get(word, {})
            items = sorted(((f, float(p)) for f, p in row.items()
                            if f != self.unk and p > 0), key=lambda x: (-x[1], x[0]))
            self._cand[word] = tuple((f, math.log(p)) for f, p in items[:self.n_best])
        return self._cand[word]

    @staticmethod
    def _offer(pool, key, rank, raw, words):
        cur = pool.get(key)
        if cur is None or rank > cur[0] or (rank == cur[0] and words < cur[2]):
            pool[key] = (rank, raw, words)

    @staticmethod
    def _prune(pool, beam):
        return [(raw, words) for _rank, raw, words in
                sorted(pool.values(), key=lambda h: (-h[0], h[2]))[:beam]]

    def translate(self, source):
        if isinstance(source, (str, bytes)) or any(not isinstance(t, str) for t in source):
            raise TypeError("source must be a list of tokens")
        lm_cache = {}

        def lm_lp(ctx, word):
            if (ctx, word) not in lm_cache:
                lm_cache[(ctx, word)] = float(self.lm.logprob(ctx, word))
            return lm_cache[(ctx, word)]

        beam, expansions = [(0.0, ())], 0
        for pos, src in enumerate(source):
            cands = self._candidates(src)
            pool = {}
            for raw, words in beam:
                skip = raw + self.null_penalty
                expansions += 1
                self._offer(pool, (pos, words[-2:]), self._rank(skip, words), skip, words)
                if len(words) >= self.max_len:
                    continue
                ctx = self._ctx(words)
                for target, lex in cands:
                    emit = raw + lex + self.lm_weight * lm_lp(ctx, target)
                    out = words + (target,)
                    expansions += 1
                    self._offer(pool, (pos, out[-2:]), self._rank(emit, out), emit, out)
            beam = self._prune(pool, self.beam)
        best = None
        for raw, words in beam:
            total = raw + self.lm_weight * lm_lp(self._ctx(words), EOS)
            cand = (-self._rank(total, words), total, words)
            if best is None or cand < best:
                best = cand
        if best is None:
            return {"words": [], "score": 0.0, "expansions": expansions}
        return {"words": list(best[2]), "score": float(best[1]), "expansions": expansions}

# -+ metrics

BLEU_ORDER = 4
_PUNCT = [(re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
          (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
          (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
          (re.compile(r"([0-9])(-)"), r"\1 \2 ")]

def _mtok(text):
    if not isinstance(text, str):
        raise TypeError("expected str")
    return text.lower().split()

def _clean(text):
    return " ".join(_mtok(text))

def _edit(ref, hyp):
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=np.int64)
    d[:, 0], d[0, :] = np.arange(R + 1), np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, de, ins = R, H, 0, 0, 0
    while i or j:
        if i and d[i, j] == d[i - 1, j] + 1:
            de += 1
            i -= 1
        elif i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i -= 1
            j -= 1
        else:
            ins += 1
            j -= 1
    return s, de, ins

def corpus_wer(refs, hyps):
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    sub = dele = ins = n = 0
    for r, h in zip(refs, hyps):
        rt, ht = _mtok(r), _mtok(h)
        s, d, i = _edit(rt, ht)
        sub, dele, ins, n = sub + s, dele + d, ins + i, n + len(rt)
    return {"wer": (sub + dele + ins) / n if n else 0.0, "sub": sub, "del": dele,
            "ins": ins, "n_ref": n}

def _t13a(line):
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    for pattern, repl in _PUNCT:
        line = pattern.sub(repl, line)
    return " ".join(line.split())

def _ngrams(tokens, n):
    out = {}
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i:i + n])
        out[g] = out.get(g, 0) + 1
    return out

def bleu(hyps, refs):
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    if not hyps:
        return 0.0
    correct, total = [0] * BLEU_ORDER, [0] * BLEU_ORDER
    hl = rl = 0
    for h, r in zip(hyps, refs):
        ht, rt = _t13a(_clean(h)).split(), _t13a(_clean(r)).split()
        hl, rl = hl + len(ht), rl + len(rt)
        for n in range(1, BLEU_ORDER + 1):
            hc, rc = _ngrams(ht, n), _ngrams(rt, n)
            correct[n - 1] += sum(min(c, rc.get(g, 0)) for g, c in hc.items())
            total[n - 1] += max(0, len(ht) - n + 1)
    if hl == 0:
        return 0.0
    smooth, eff = 1.0, BLEU_ORDER
    for n in range(2, BLEU_ORDER + 1):
        if correct[n - 1] == 0:
            smooth *= 2.0
            if total[n - 1]:
                correct[n - 1] = 100.0 / (smooth * total[n - 1])
        if correct[n - 1] == 0:
            eff = n - 1
            break
    if eff == 0:
        return 0.0
    bp = 1.0 if hl >= rl else math.exp(1.0 - rl / hl)
    logp = sum(math.log(correct[n] / total[n]) if total[n] and correct[n] else -9999999.0
               for n in range(eff))
    return float(100.0 * bp * math.exp(logp / eff))

def _cgrams(text, n):
    out = {}
    for i in range(len(text) - n + 1):
        g = text[i:i + n]
        out[g] = out.get(g, 0) + 1
    return out

def chrf(hyps, refs, order=6, beta=2.0):
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    if not hyps:
        return 0.0
    factor, stats = beta ** 2, np.zeros((order, 3))
    for h, r in zip(hyps, refs):
        hs, rs = "".join(_clean(h).split()), "".join(_clean(r).split())
        for n in range(1, order + 1):
            hc, rc = _cgrams(hs, n), _cgrams(rs, n)
            stats[n - 1] += [sum(hc.values()), sum(rc.values()),
                             sum(min(c, rc.get(g, 0)) for g, c in hc.items())]
    score, eff, eps = 0.0, 0, 1e-16
    for nh, nr, nm in stats:
        p = nm / nh if nh else eps
        r = nm / nr if nr else eps
        score += (1 + factor) * p * r / (factor * p + r)
        eff += bool(nh and nr)
    return float(100.0 * score / eff) if eff else 0.0

def _score(value):
    if isinstance(value, dict):
        return float(value["wer"])
    return float(value)

def bootstrap_ci(fn, refs, hyps, speakers, n_boot=1000, seed=SEED):
    if not (len(refs) == len(hyps) == len(speakers)) or not refs:
        raise ValueError("refs, hyps, speakers must be non-empty and aligned")
    groups = {}
    for i, s in enumerate(speakers):
        groups.setdefault(s, []).append(i)
    idx = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    point = _score(fn(refs, hyps))
    rng = np.random.default_rng(seed)
    vals = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        vals[b] = _score(fn([refs[i] for i in pick], [hyps[i] for i in pick]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    if len(idx) < 2:
        warnings.warn("single speaker cluster; interval collapses", RuntimeWarning)
    return {"point": point, "lo": min(float(lo), point), "hi": max(float(hi), point),
            "n_boot": int(n_boot)}

# ------------------------------------------------------------------ cache

def manifest_path(split, cache):
    return Path(cache) / "feats" / _safe_name(split) / "manifest.jsonl"

def read_manifest(split, cache, limit=None):
    path = manifest_path(split, cache)
    if not path.is_file():
        raise SystemExit(f"error: manifest not found: {path}")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows

def row_file(row, cache, split_dir):
    raw = Path(str(row.get("path") or "").replace("\\", "/"))
    cands = [raw] if raw.is_absolute() else [Path(cache) / raw, ROOT / raw, Path(split_dir) / raw.name]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f"cached features missing for {row.get('id')!r}")

def row_feats(row, cache, split_dir):
    return load_cache(row_file(row, cache, split_dir))

# --------------------------------------------------------------- training

def build_vocab(rows, size):
    counts = Counter()
    for r in rows:
        counts.update(tokenise_en(r["sentence"]))
    words = []
    for w, _ in counts.most_common():
        if 1 <= len(word_phones(w)) <= 12:
            words.append(w)
        if len(words) >= size:
            break
    return words

def phone_seq(sentence, lex):
    out = []
    for w in tokenise_en(sentence):
        out.extend(lex.get(w, []))
    return out

def flat_start(model, rows, lex, cache, split_dir):
    buckets = [[] for _ in range(model.n_states)]
    used = 0
    for r in rows:
        phones = phone_seq(r["sentence"], lex)
        if not phones:
            continue
        feats = row_feats(r, cache, split_dir)
        ids = forced_ids(model, phones)
        if len(ids) == 0 or len(feats) < len(ids):
            continue
        edges = np.linspace(0, len(feats), len(ids) + 1).astype(int)
        for i, sid in enumerate(ids):
            if edges[i + 1] > edges[i]:
                buckets[sid].append(feats[edges[i]:edges[i + 1]])
        used += 1
    for sid, chunks in enumerate(buckets):
        if not chunks:
            continue
        X = np.vstack(chunks)
        if len(X) > 20000:
            X = X[np.random.default_rng(sid).choice(len(X), 20000, replace=False)]
        p, s = divmod(sid, model.states_per_phone)
        model.gmms[p][s].fit(X, n_iter=2)
    return used

def collect_aligned(model, rows, lex, cache, split_dir):
    buckets = [[] for _ in range(model.n_states)]
    total, used = 0.0, 0
    for r in rows:
        phones = phone_seq(r["sentence"], lex)
        if not phones:
            continue
        feats = row_feats(r, cache, split_dir)
        ids = forced_ids(model, phones)
        if len(feats) < len(ids):
            continue
        score, path = viterbi(model.emission_logprob(feats)[:, ids],
                              model.self_log, model.next_log)
        total += score
        for t in range(len(feats)):
            buckets[ids[path[t]]].append(feats[t])
        used += 1
    return buckets, total, used

def train_acoustic(args):
    train_utts, iterations = args.train_utts, args.iterations
    mixtures, vocab_size = args.mixtures, args.vocab_size
    spp, loop, var_floor = args.states_per_phone, args.self_loop, args.var_floor
    order, discount, seed = args.lm_order, args.lm_discount, args.seed
    t0 = time.time()
    out = out_dir(args.model_out)
    cache = find_path(args.cache_dir, "dir", "--cache-dir")
    rows = read_manifest(args.split, cache, int(train_utts))
    split_dir = manifest_path(args.split, cache).parent
    print(f"train utterances: {len(rows)}")
    vocab = build_vocab(rows, int(vocab_size))
    lex = build_lexicon(vocab)
    (out / "lexicon.json").write_text(json.dumps(lex), encoding="utf-8")
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    print(f"vocabulary: {len(vocab)} words, {len(lex)} in lexicon, "
          f"{'CMUdict' if cmudict() else 'g2p only'}")
    model = AcousticModel(PHONES, int(spp), int(mixtures), 39, int(seed), float(var_floor))
    model.set_transitions(float(loop))
    print("flat start ...")
    print(f"  initialised from {flat_start(model, rows, lex, cache, split_dir)} utterances")
    model.save(out / "acoustic.json")
    history = []
    for it in range(int(iterations)):
        buckets, ll, used = collect_aligned(model, rows, lex, cache, split_dir)
        for sid, frames in enumerate(buckets):
            if len(frames) < model.n_mixtures * 2:
                continue
            p, s = divmod(sid, model.states_per_phone)
            model.gmms[p][s].fit(np.asarray(frames), n_iter=1)
        entry = {"iteration": it + 1, "loglik": ll / max(1, used), "utterances": used}
        history.append(entry)
        print(f"  iteration {it + 1}: loglik/utt {entry['loglik']:.2f} over {used}")
        model.save(out / "acoustic.json")
    lm = NgramLM(int(order), float(discount)).fit([tokenise_en(r["sentence"]) for r in rows])
    (out / "lm.json").write_text(json.dumps(lm.to_dict()), encoding="utf-8")
    report = {"train_utts": len(rows), "vocab": len(vocab), "iterations": history,
              "wall_seconds": round(time.time() - t0, 1)}
    save_json(out / "train_report.json", report)
    print(f"done in {time.time() - t0:.0f}s, saved to {out}")
    return report

def load_pairs(limit, data_dir):
    pairs = []
    for r in iter_split("train", limit=int(limit) * 2,
                        columns=["sentence", "translation"], data_dir=data_dir):
        if not is_usable(r["sentence"] or "", r["translation"] or ""):
            continue
        e, f = tokenise_en(r["sentence"]), tokenise_de(r["translation"])
        if 1 <= len(e) <= 60 and 1 <= len(f) <= 60:
            pairs.append((e, f))
        if len(pairs) >= limit:
            break
    return pairs

def train_alignment(args):
    t0 = time.time()
    out = out_dir(args.model_out)
    pairs = load_pairs(int(args.pairs), find_path(args.data_dir, "dir", "--data-dir"))
    if not pairs:
        raise SystemExit("error: no usable parallel pairs")
    print(f"pairs: {len(pairs)}  source tokens {sum(len(e) for e, _ in pairs)}  "
          f"target tokens {sum(len(f) for _, f in pairs)}")
    print("IBM1 ...")
    t, ibm = train_ibm1(pairs, int(args.ibm1_iters))
    print(f"  loglik history: {[round(x, 1) for x in ibm]}")
    aligner = HMMAligner(float(args.p0))
    hmm = aligner.fit(pairs, t, int(args.hmm_iters))
    print(f"  loglik history: {[round(x, 1) for x in hmm]}")
    fert = [len(f) / max(1, len(e)) for e, f in pairs[:max(0, int(args.diag_pairs))]]
    coverage = Counter()
    for e, _f in pairs[:1000]:
        coverage.update(e)
    print("translation table ...")
    table = build_table(pairs[:int(args.table_pairs)], aligner.viterbi, 1e-6)
    covered = sum(1 for w in coverage if w in table)
    print(f"  table source words: {len(table)}  covered {covered}/{len(coverage)}")
    lm = NgramLM(int(args.de_lm_order), float(args.de_lm_discount)).fit([f for _, f in pairs])
    print(f"German LM: vocab {len(lm.vocab)}")
    (out / "alignment.json").write_text(json.dumps({
        "t": [[f, e, p] for (f, e), p in t.items()],
        "jump_logprobs": [float(x) for x in aligner.jump_logprobs],
        "jump_offset": int(aligner.jump_offset), "p0": float(args.p0)}), encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    (out / "de_lm.json").write_text(json.dumps(lm.to_dict(), ensure_ascii=False), encoding="utf-8")
    report = {"pairs": len(pairs), "ibm1_history": ibm, "hmm_history": hmm,
              "table_source_words": len(table),
              "table_coverage": round(covered / max(1, len(coverage)), 4),
              "fertility_mean": round(sum(fert) / max(1, len(fert)), 3),
              "de_lm_vocab": len(lm.vocab), "wall_seconds": round(time.time() - t0, 1)}
    save_json(out / "align_report.json", report)
    print(f"saved to {out} in {time.time() - t0:.0f}s")
    return report

# --------------------------------------------------------------------- CLI

def run_features(args):
    cache = out_dir(args.cache_dir)
    data_dir = find_path(args.data_dir, "dir", "--data-dir")
    split_dir = cache / "feats" / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    mpath = split_dir / "manifest.jsonl"
    if mpath.exists() and not args.overwrite:
        raise SystemExit(f"error: {mpath} exists; pass --overwrite to replace it")
    t0 = time.time()
    rows, scanned, skipped, errors, first = [], 0, 0, 0, None
    limit = None if args.limit <= 0 else args.limit
    for rec in iter_split(args.split, limit, data_dir=data_dir):
        scanned += 1
        if not rec.get("audio") or not is_usable(rec.get("sentence") or "", rec.get("translation") or ""):
            skipped += 1
            continue
        try:
            feats = extract_from_bytes(rec["audio"])
        except Exception as exc:
            errors += 1
            first = first or f"{rec.get('id')}: {type(exc).__name__}: {exc}"
            continue
        if len(feats) < 10:
            skipped += 1
            continue
        path = cache_path(args.split, rec["id"], cache)
        save_cache(path, feats)
        rel = str(path.relative_to(cache)) if path.is_relative_to(cache) else str(path)
        rows.append({"id": rec["id"], "client_id": rec.get("client_id"),
                     "sentence": rec.get("sentence"), "translation": rec.get("translation"),
                     "n_frames": int(len(feats)), "path": rel.replace("\\", "/")})
    with open(mpath, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{args.split}: scanned {scanned}, wrote {len(rows)} utterances "
          f"({sum(r['n_frames'] for r in rows) / 360000:.2f} h) in {time.time() - t0:.0f}s")
    print(f"  skipped text/audio {skipped}, extraction errors {errors}")
    if first:
        print(f"  first error: {first}")
    print(f"  manifest: {mpath}")
    return 0

def run_align(args):
    train_alignment(args)
    return 0

def load_model_dir(path):
    d = find_path(path, "dir", "--model")
    need = ("acoustic.json", "lexicon.json", "lm.json", "vocab.json")
    for name in need:
        if not (d / name).is_file():
            raise SystemExit(f"error: missing {d / name}")
    model = AcousticModel.load(d / "acoustic.json")
    lex = json.loads((d / "lexicon.json").read_text(encoding="utf-8"))
    lm = NgramLM.from_dict(json.loads((d / "lm.json").read_text(encoding="utf-8")))
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    return d, model, lex, lm, vocab

def run_decode(args):
    if args.limit <= 0:
        raise SystemExit("error: --limit must be >= 1")
    mdir, model, lex, lm, vocab_list = load_model_dir(args.model)
    vocab = set(vocab_list)
    lex = {w: p for w, p in lex.items() if w in vocab}
    tree = LexiconTree(lex, model)
    print(f"lexicon restricted to {len(lex)} words")
    cache = find_path(args.cache_dir, "dir", "--cache-dir")
    rows = read_manifest(args.split, cache, args.limit)[:args.limit]
    split_dir = manifest_path(args.split, cache).parent
    if not rows:
        raise SystemExit("error: nothing to decode")
    t0 = time.time()
    refs, hyps, ids, speakers = [], [], [], []
    oov = total = 0
    for i, r in enumerate(rows, 1):
        out = decode(row_feats(r, cache, split_dir), model, tree, lm, args.alpha,
                     args.beta, args.gamma, args.beam, args.max_words)
        ref, hyp = normalise_en(r["sentence"]), " ".join(out["words"])
        refs.append(ref)
        hyps.append(hyp)
        ids.append(r["id"])
        speakers.append(r.get("client_id") or "utt")
        toks = tokenise_en(r["sentence"])
        total += len(toks)
        oov += sum(w not in vocab for w in toks)
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - t0:.0f}s")
    m = corpus_wer(refs, hyps)
    result = {"split": args.split, "tag": args.tag, "n": len(rows),
              "params": {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                         "beam": args.beam, "model": str(args.model)},
              "wer": m["wer"], "sub": m["sub"], "del": m["del"], "ins": m["ins"],
              "n_ref": m["n_ref"], "oov_token_rate": round(oov / max(1, total), 4),
              "wall_seconds": round(time.time() - t0, 1),
              "utterances": [{"id": i, "client_id": s, "ref": r, "hyp": h}
                             for i, s, r, h in zip(ids, speakers, refs, hyps)]}
    path = out_dir(args.out) / f"decode_{args.split}_{args.tag}.json"
    save_json(path, result)
    print(f"\nWER {m['wer']:.4f}  (S {m['sub']} D {m['del']} I {m['ins']} / {m['n_ref']})  "
          f"OOV {result['oov_token_rate']:.2%}")
    print(f"  {ids[0]}: {hyps[0]!r}")
    print(f"saved {path}")
    return 0

def run_translate(args):
    if args.limit <= 0:
        raise SystemExit("error: --limit must be >= 1")
    mdir = find_path(args.model, "dir", "--model")
    for name in ("table.json", "de_lm.json"):
        if not (mdir / name).is_file():
            raise SystemExit(f"error: missing {mdir / name}")
    table = json.loads((mdir / "table.json").read_text(encoding="utf-8"))
    lm = NgramLM.from_dict(json.loads((mdir / "de_lm.json").read_text(encoding="utf-8")))
    dec = TranslationDecoder(table, lm, args.beam, args.lm_weight, args.max_len,
                             n_best=args.n_best, null_penalty=args.null_penalty)
    cache = find_path(args.cache_dir, "dir", "--cache-dir")
    rows = read_manifest(args.split, cache, args.limit)
    hyp_map = {}
    if args.source == "hyp":
        if not args.hyp:
            raise SystemExit("error: --source hyp requires --hyp")
        hyp_map = {u["id"]: u.get("hyp", "") for u in
                   load_json(find_path(args.hyp, "file", "--hyp"))["utterances"]}
    t0 = time.time()
    refs, outs, ids, speakers = [], [], [], []
    for r in rows:
        src = tokenise_en(r["sentence"]) if args.source == "gold" else hyp_map.get(r["id"], "").split()
        outs.append(" ".join(dec.translate(src)["words"]))
        refs.append(normalise_de(r["translation"]))
        ids.append(r["id"])
        speakers.append(r.get("client_id") or "utt")
    result = {"split": args.split, "source": args.source, "n": len(rows),
              "params": {"lm_weight": args.lm_weight, "null_penalty": args.null_penalty,
                         "beam": args.beam, "model": str(args.model)},
              "bleu": bleu(outs, refs), "chrf": chrf(outs, refs),
              "mean_target_len": round(sum(len(o.split()) for o in outs) / max(1, len(outs)), 2),
              "mean_ref_len": round(sum(len(r.split()) for r in refs) / max(1, len(refs)), 2),
              "wall_seconds": round(time.time() - t0, 1),
              "utterances": [{"id": i, "client_id": s, "ref": r, "hyp": h}
                             for i, s, r, h in zip(ids, speakers, refs, outs)]}
    path = out_dir(args.out) / f"translate_{args.split}_{args.source}.json"
    save_json(path, result)
    print(f"BLEU {result['bleu']:.2f}  chrF {result['chrf']:.2f}  "
          f"len {result['mean_target_len']} vs ref {result['mean_ref_len']}")
    print(f"saved {path}")
    return 0

def run_evaluate(args):
    data = load_json(find_path(args.hyp, "file", "--hyp"))
    utts = data.get("utterances") if isinstance(data, dict) else None
    if not isinstance(utts, list) or not utts:
        raise SystemExit("error: hypothesis file has no utterances")
    if args.limit > 0:
        utts = utts[:args.limit]
    refs, hyps, speakers, missing = [], [], [], []
    fb = None
    for i, u in enumerate(utts):
        ref = u.get("ref") or ""
        if not ref:
            if fb is None:
                fb = {r["id"]: normalise_en(r["sentence"])
                      for r in read_manifest(args.split, find_path(args.cache_dir, "dir", "--cache-dir"))}
            ref = fb.get(u.get("id", ""), "")
            if not ref:
                missing.append(str(u.get("id", i)))
        refs.append(ref)
        hyps.append(u.get("hyp") or "")
        speakers.append(u.get("client_id") or f"utt{i}")
    if missing:
        raise SystemExit(f"error: {len(missing)} utterances have no reference")
    m = corpus_wer(refs, hyps)
    print(f"n={len(refs)}  WER {m['wer']:.4f}  (S {m['sub']} D {m['del']} I {m['ins']} / {m['n_ref']} ref words)")
    print(f"BLEU {bleu(hyps, refs):.2f}  chrF {chrf(hyps, refs):.2f}")
    if args.bootstrap > 0 and len(refs) > 1:
        ci = bootstrap_ci(corpus_wer, refs, hyps, speakers, args.bootstrap, args.seed)
        print(f"WER 95% CI [{ci['lo']:.4f}, {ci['hi']:.4f}] (speaker-clustered, {ci['n_boot']} draws)")
    return 0

def _chk(cond, msg):
    if not cond:
        raise AssertionError(msg)

def run_self_test(_args):
    rng = np.random.default_rng(20241202)
    checks = []

    def gmm():
        X = rng.normal(size=(400, 3)) + rng.normal(size=3)
        g = DiagonalGMM(3, 3, seed=3)
        g.fit(X, n_iter=3)
        p = g.posteriors(X)
        _chk(np.max(np.abs(p.sum(1) - 1)) < 1e-10, "posterior rows")
        _chk(np.max(np.abs(logsumexp(g._comp(X), 1) - g.log_prob(X))) < 1e-12, "log_prob")

    def fb():
        logB = rng.normal(size=(30, 5)) * 0.7 - 1.0
        sl, nl = math.log(0.7), math.log(0.3)
        ll, gamma, xi = forward_backward(logB, sl, nl)
        a, b = log_forward(logB, sl, nl), log_backward(logB, sl, nl)
        for t in range(len(logB)):
            _chk(abs(float(logsumexp(a[t] + b[t])) - ll) < 1e-9, "alpha+beta")
        _chk(np.max(np.abs(gamma.sum(1) - 1)) < 1e-10, "gamma rows")
        _chk(abs(float(xi.sum()) + float(gamma[:-1, -1].sum()) - (len(logB) - 1)) < 1e-9, "xi mass")

    def vit():
        logB = rng.normal(size=(24, 4)) * 0.8 - 1.0
        sl, nl = math.log(0.7), math.log(0.3)
        ll = forward_backward(logB, sl, nl)[0]
        score, path = viterbi(logB, sl, nl)
        _chk(score <= ll + 1e-9, "Viterbi bound")
        tot = float(logB[0, path[0]])
        for t in range(1, len(path)):
            step = int(path[t] - path[t - 1])
            _chk(step in (0, 1), "illegal step")
            tot += (sl if step == 0 else nl) + float(logB[t, path[t]])
        _chk(abs(tot - score) < 1e-9, "path score")

    def em():
        X = rng.normal(size=(600, 2))
        X[:200] += 3.0
        X[200:400] -= 3.0
        g = DiagonalGMM(3, 2, var_floor=1e-4, seed=11)
        vals = [g.fit(X, n_iter=1) for _ in range(5)]
        _chk(all(vals[i] >= vals[i - 1] - 1e-6 for i in range(1, 5)), "EM decreased")
        _chk(vals[-1] > vals[0], "EM made no progress")

    def kap():
        model = AcousticModel(["SIL", "AA", "AE"], 2, 2, 39, 0)
        par = ReliabilityParams(1.0, 0.2, 0.975, 0.9)
        X = rng.normal(size=(50, 39))
        out = frame_weights(model, X, np.arange(model.n_states), par)
        _chk(np.max(np.abs(out["w"] - 0.8)) < 1e-9, "kappa=1 weights")
        _chk(np.max(np.abs(inflated_emission(model, X, 1.0) - model.emission_logprob(X))) < 1e-9,
             "kappa=1 emission")

    def lm():
        m = NgramLM(2, 0.75).fit([["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat"]])
        for ctx in ((), ("the",), ("cat",), ("never", "seen")):
            _chk(abs(sum(m.prob(ctx, w) for w in m.vocab) - 1) < 1e-9, "LM sum")

    def ibm():
        pairs = [(["a", "b"], ["x", "y"]), (["a", "c"], ["x", "z"]), (["b", "c"], ["y", "z"])]
        t, h = train_ibm1(pairs, 2)
        for e in "abc":
            _chk(abs(sum(p for (_f, s), p in t.items() if s == e) - 1) < 1e-6, "IBM sum")
        _chk(len(h) == 3, "IBM history")

    def hmm():
        pairs = [(["a", "b"], ["x", "y"]), (["a", "c"], ["x", "z"]), (["b", "c"], ["y", "z"])]
        ib, _ = train_ibm1(pairs, 2)
        a = HMMAligner(0.2)
        h = a.fit(pairs, ib, 2)
        _chk(len(h) == 3, "HMM history")
        for e in "abc":
            _chk(abs(sum(p for (_f, s), p in a.t.items() if s == e) - 1) < 1e-6, "HMM sum")
        for e, f in pairs:
            path = a.viterbi(e, f)
            _chk(len(path) == len(f) and all(-1 <= i < len(e) for i in path), "alignment")

    def trans():
        pairs = [(["a", "b"], ["x", "y"]), (["a", "c"], ["x", "z"]), (["b", "c"], ["y", "z"])]
        tab = build_table(pairs, lambda e, f: list(range(min(len(f), len(e)))))
        _chk(all(abs(sum(r.values()) - 1) < 1e-12 for r in tab.values()), "table sum")
        d = TranslationDecoder(tab, NgramLM(2, 0.75).fit([f for _e, f in pairs]), 5, 0.1)
        _chk(d.translate(["a", "b"])["words"], "translation empty")

    def met():
        m = corpus_wer(["a b c"], ["a x c d"])
        _chk((m["sub"], m["del"], m["ins"]) == (1, 0, 1), "S/D/I")
        _chk(abs(bleu(["a b c d"], ["a b c d"]) - 100) < 1e-9, "BLEU 100")
        _chk(abs(chrf(["a b c d"], ["a b c d"]) - 100) < 1e-9, "chrF 100")
        _chk(bleu([""], ["a b c"]) == 0, "BLEU empty")
        _chk(normalise_en("Colour, DON'T stop!") == "color don't stop", "EN normalise")
        _chk(tokenise_de("Gr\u00fc\u00dfe aus M\u00fcnchen") == ["gr\u00fc\u00dfe", "aus", "m\u00fcnchen"], "DE")
        p = g2p("translation")
        _chk(p and all(x in PHONE_INDEX for x in p), "g2p")

    def feat():
        t = np.arange(int(0.4 * SR)) / SR
        f = mfcc39(0.2 * np.sin(2 * np.pi * 440 * t))
        _chk(f.shape == (41, 39) and np.all(np.isfinite(f)), "MFCC shape")
        _chk(np.max(np.abs(f.mean(0))) < 1e-5 and np.max(np.abs(f.std(0) - 1)) < 1e-4, "CMVN")
        tmp = Path(tempfile.mkdtemp(prefix="st_compact_"))
        try:
            save_cache(tmp / "u.npy", f)
            back = load_cache(tmp / "u.npy")
            _chk(back.shape == f.shape and np.max(np.abs(back - f)) < 2e-3, "cache round-trip")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def one():
        logB = rng.normal(size=(10, 1))
        ll, gamma, xi = forward_backward(logB, math.log(0.7), math.log(0.3))
        _chk(abs(ll - float(logB.sum())) < 1e-12 and np.all(gamma == 1) and xi.shape == (0, 2), "S=1")

    for name, fn in [("gmm posteriors", gmm), ("forward/backward", fb), ("viterbi bound", vit),
                     ("em monotonicity", em), ("kappa=1 unidentifiability", kap),
                     ("lm normalisation", lm), ("ibm1 normalisation", ibm),
                     ("hmm alignment", hmm), ("translation table", trans), ("metrics", met),
                     ("mfcc/cache", feat), ("degenerate S=1", one)]:
        checks.append((name, fn))
    print("self-test: synthetic invariants, no corpus access")
    bad = 0
    for name, fn in checks:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            bad += 1
            print(f"  FAIL  {name}: {exc}")
    print(f"self-test: {len(checks) - bad}/{len(checks)} checks passed")
    return 0 if bad == 0 else 1

def build_parser():
    ap = argparse.ArgumentParser(
        prog="speech_translation_compact.py",
        description="CoVoST-2 English -> German speech translation pipeline.")
    sub = ap.add_subparsers(dest="stage", metavar="stage", required=True)

    def add(name, func, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        return p

    f = add("features", run_features, "extract MFCCs and a manifest")
    f.add_argument("--split", default="train", choices=SPLITS)
    f.add_argument("--limit", type=int, default=6000, help="records to scan (0 = all)")
    f.add_argument("--cache-dir", default=str(PROCESSED))
    f.add_argument("--data-dir", default=str(DATA))
    f.add_argument("--overwrite", action="store_true", help="replace an existing manifest")

    t = add("train-acoustic", train_acoustic, "train the GMM-HMM acoustic model")
    t.add_argument("--split", default="train", choices=SPLITS)
    t.add_argument("--train-utts", type=int, default=6000)
    t.add_argument("--iterations", type=int, default=2)
    t.add_argument("--mixtures", type=int, default=8)
    t.add_argument("--vocab-size", type=int, default=2000)
    t.add_argument("--states-per-phone", type=int, default=3)
    t.add_argument("--self-loop", type=float, default=0.7)
    t.add_argument("--var-floor", type=float, default=1e-3)
    t.add_argument("--lm-order", type=int, default=2)
    t.add_argument("--lm-discount", type=float, default=0.75)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--model-out", default=str(PROCESSED / "model"))
    t.add_argument("--cache-dir", default=str(PROCESSED))

    a = add("align", run_align, "train IBM1/HMM alignment and the German LM")
    a.add_argument("--model-out", default=str(PROCESSED / "model"))
    a.add_argument("--data-dir", default=str(DATA))
    for name, typ, default in (("pairs", int, 20000), ("table-pairs", int, 20000),
                               ("ibm1-iters", int, 5), ("hmm-iters", int, 5),
                               ("p0", float, 0.2), ("de-lm-order", int, 3),
                               ("de-lm-discount", float, 0.75), ("diag-pairs", int, 50),
                               ("seed", int, SEED)):
        a.add_argument("--" + name, type=typ, default=default)

    d = add("decode", run_decode, "decode a split")
    d.add_argument("--split", default="validation", choices=SPLITS)
    d.add_argument("--model", default=str(PROCESSED / "model"))
    d.add_argument("--cache-dir", default=str(PROCESSED))
    d.add_argument("--tag", default="baseline")
    d.add_argument("--out", default=str(EXPERIMENTS))
    for name, typ, default in (("limit", int, 100), ("alpha", float, 1.0), ("beta", float, 0.6),
                               ("gamma", float, 0.0), ("beam", int, 200), ("max-words", int, 30)):
        d.add_argument("--" + name, type=typ, default=default)

    tr = add("translate", run_translate, "translate with the monotone decoder")
    tr.add_argument("--split", default="validation", choices=SPLITS)
    tr.add_argument("--source", choices=["gold", "hyp"], default="gold")
    tr.add_argument("--hyp", default=None)
    tr.add_argument("--model", default=str(PROCESSED / "model"))
    tr.add_argument("--cache-dir", default=str(PROCESSED))
    tr.add_argument("--out", default=str(EXPERIMENTS))
    for name, typ, default in (("limit", int, 300), ("lm-weight", float, 0.1),
                               ("null-penalty", float, -4.0), ("beam", int, 20),
                               ("max-len", int, 40), ("n-best", int, 5)):
        tr.add_argument("--" + name, type=typ, default=default)

    e = add("evaluate", run_evaluate, "score a hypothesis file")
    e.add_argument("--hyp", required=True)
    e.add_argument("--split", default="validation", choices=SPLITS)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--bootstrap", type=int, default=1000)
    e.add_argument("--seed", type=int, default=SEED)
    e.add_argument("--cache-dir", default=str(PROCESSED))

    add("self-test", run_self_test, "run synthetic invariant checks")
    return ap

def main(argv=None):
    args = build_parser().parse_args(argv)
    set_seed(getattr(args, "seed", SEED) or SEED)
    rc = args.func(args)
    return rc if isinstance(rc, int) and not isinstance(rc, bool) else 0

if __name__ == "__main__":
    raise SystemExit(main())

