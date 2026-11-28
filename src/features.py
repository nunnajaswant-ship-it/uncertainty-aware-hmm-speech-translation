"""Acoustic feature front end: MP3 bytes -> 16 kHz waveform -> 39-dim MFCC.

One utterance becomes a ``(T_frames, 39)`` float32 matrix:

    columns  0..12   13 static MFCCs
    columns 13..25   13 first-order deltas   (width 9, order 1)
    columns 26..38   13 second-order deltas  (width 9, order 2)

Framing is 25 ms window / 10 ms hop with ``center=True``, so a T-second utterance
yields ``100 * T + 1`` frames (the acceptance contract allows +-1 frame).

Cepstral mean and variance normalisation (CMVN) is applied **last**, over the
whole utterance, independently per dimension, with the standard deviation floored
at 1e-8.  Everything is computed in float64 and returned as float32 so that the
statistics are not degraded before normalisation.

Public API is frozen in docs/CONTRACTS.md.  Parameters come from ``cfg`` (the
``load_config()`` dict) with the documented defaults when a key is missing.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import librosa
import numpy as np

from src.common import PROCESSED, SAMPLE_RATE, decode_audio

# Documented defaults; a cfg dict overrides any of these.
_DEFAULT_FEATURES = {
    "n_mfcc": 13,
    "n_mels": 26,
    "win_ms": 25.0,
    "hop_ms": 10.0,
    "fmin": 20.0,
    "fmax": 7600.0,
    "cmvn": True,
    "delta_width": 9,
    "std_floor": 1e-8,
}

_N_FEATURE_STREAMS = 3  # static + delta + delta-delta

# Windows forbids these characters in a path component; control characters too.
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# Windows reserved device names. A reserved stem stays reserved with an extension.
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_MAX_STEM = 120


def _params(cfg: dict | None) -> dict:
    """Merge cfg over the defaults. Returns a flat dict of feature parameters."""
    p = dict(_DEFAULT_FEATURES)
    if cfg:
        feat = cfg.get("features") or {}
        for k in p:
            if k in feat and feat[k] is not None:
                p[k] = feat[k]
        data = cfg.get("data") or {}
        p["sample_rate"] = int(data.get("sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
    else:
        p["sample_rate"] = SAMPLE_RATE
    p["n_mfcc"] = int(p["n_mfcc"])
    p["n_mels"] = int(p["n_mels"])
    p["delta_width"] = int(p["delta_width"])
    p["sample_rate"] = int(p["sample_rate"])
    p["win_ms"] = float(p["win_ms"])
    p["hop_ms"] = float(p["hop_ms"])
    p["fmin"] = float(p["fmin"])
    p["fmax"] = float(p["fmax"])
    p["cmvn"] = bool(p["cmvn"])
    return p


def _frame_geometry(p: dict) -> tuple[int, int, int]:
    """Return (win_length, hop_length, n_fft) in samples for the target rate."""
    sr = p["sample_rate"]
    win = int(round(p["win_ms"] * sr / 1000.0))
    hop = int(round(p["hop_ms"] * sr / 1000.0))
    if win < 2 or hop < 1:
        raise ValueError(f"degenerate framing: win={win}, hop={hop} samples at {sr} Hz")
    n_fft = win  # no zero padding: a 25 ms window is already the analysis unit
    return win, hop, n_fft


def _delta_width(n_frames: int, width: int) -> int | None:
    """Largest usable odd delta width <= width, or None for degenerate utterances.

    ``librosa.feature.delta`` (Savitzky-Golay) requires an odd window that fits in
    the sequence. Clips shorter than 30 ms cannot support width 3, so the caller
    falls back to zero deltas rather than raising on a pathological input.
    """
    w = min(int(width), n_frames if n_frames % 2 == 1 else n_frames - 1)
    return w if w >= 3 else None


def _cmvn(x: np.ndarray, std_floor: float) -> np.ndarray:
    """Per-dimension mean subtraction and variance scaling over axis 0."""
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd = np.maximum(sd, std_floor)
    return (x - mu) / sd


def mfcc39(wav: np.ndarray, sr: int = SAMPLE_RATE, cfg: dict | None = None) -> np.ndarray:
    """(T_samples,) float waveform -> (T_frames, 39) float32 with per-utterance CMVN."""
    p = _params(cfg)
    target_sr = p["sample_rate"]
    win, hop, n_fft = _frame_geometry(p)

    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    if y.size == 0:
        raise ValueError("cannot featurize an empty waveform")
    if not np.all(np.isfinite(y)):
        raise ValueError(
            f"waveform contains non-finite samples ({int((~np.isfinite(y)).sum())} of {y.size})"
        )
    if sr != target_sr:
        if sr <= 0:
            raise ValueError(f"invalid input sample rate: {sr}")
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
        sr = target_sr

    # librosa returns (n_mfcc, n_frames); keep that orientation for delta-friendly stacking.
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=p["n_mfcc"],
        n_fft=n_fft,
        hop_length=hop,
        win_length=win,
        window="hann",
        center=True,
        pad_mode="constant",
        power=2.0,
        n_mels=p["n_mels"],
        fmin=p["fmin"],
        fmax=p["fmax"],
        htk=False,
        norm="ortho",
        dct_type=2,
        lifter=0,
    ).astype(np.float64, copy=False)

    n_frames = mfcc.shape[1]
    width = _delta_width(n_frames, p["delta_width"])
    if width is None:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        delta = librosa.feature.delta(mfcc, width=width, order=1, axis=-1, mode="interp")
        delta2 = librosa.feature.delta(mfcc, width=width, order=2, axis=-1, mode="interp")

    feats = np.vstack([mfcc, delta, delta2]).T  # (n_frames, 3 * n_mfcc)
    expected_dim = _N_FEATURE_STREAMS * p["n_mfcc"]
    if feats.shape != (n_frames, expected_dim):
        raise RuntimeError(f"unexpected feature shape {feats.shape}, wanted {(n_frames, expected_dim)}")

    if not np.all(np.isfinite(feats)):
        bad = int((~np.isfinite(feats)).sum())
        raise ValueError(f"non-finite MFCC values before CMVN ({bad} of {feats.size})")

    if p["cmvn"]:
        feats = _cmvn(feats, p["std_floor"])

    out = feats.astype(np.float32)
    if not np.all(np.isfinite(out)):
        bad = int((~np.isfinite(out)).sum())
        raise ValueError(
            f"non-finite acoustic features after CMVN ({bad} of {out.size}); "
            "check the input waveform for overflow or NaNs"
        )
    return out


def extract_from_bytes(raw: bytes, cfg: dict | None = None) -> np.ndarray:
    """MP3 bytes -> (T_frames, 39) float32. Decodes and resamples to 16 kHz first."""
    if not raw:
        raise ValueError("cannot featurize empty audio bytes")
    wav, sr = decode_audio(raw)
    return mfcc39(wav, sr=sr, cfg=cfg)


def _sanitise_component(name: str) -> str:
    """Make one path component safe on Windows.

    Replaces characters that are illegal in NTFS path components, drops trailing
    dots and spaces (silently trimmed by Windows, which would alias names), and
    escapes reserved device names by prefixing an underscore.
    """
    s = _ILLEGAL.sub("_", str(name))
    s = s.rstrip(" .")
    if not s or s in (".", ".."):
        s = "_"
    if s.split(".")[0].upper() in _RESERVED:
        s = "_" + s
    return s


def cache_path(split: str, utt_id: str) -> Path:
    """data/processed/mfcc/<split>/<utt_id>.npy, with both components sanitised."""
    raw_id = str(utt_id)
    stem = raw_id[:-4] if raw_id.lower().endswith(".npy") else raw_id
    safe = _sanitise_component(stem)
    if safe != stem or len(safe) > _MAX_STEM:
        # Keep distinct raw ids distinct even after lossy replacement/truncation.
        digest = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe[:_MAX_STEM]}__{digest}"
    return PROCESSED / "mfcc" / _sanitise_component(split) / f"{safe}.npy"


def save_cache(path: Path, feats: np.ndarray) -> None:
    """Write (T, 39) features to ``path`` as float16, creating parent directories."""
    arr = np.asarray(feats)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D features, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("refusing to cache non-finite features")
    half = arr.astype(np.float16)
    if not np.all(np.isfinite(half)):
        raise ValueError(f"features overflow float16 (max |value| = {float(np.abs(arr).max()):.3e})")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, half, allow_pickle=False)


def load_cache(path: Path) -> np.ndarray:
    """Read a cached feature file back as (T, 39) float32."""
    arr = np.load(Path(path), allow_pickle=False)
    return np.ascontiguousarray(arr, dtype=np.float32)
