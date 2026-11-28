"""Contract tests for src/features.py.

Covers the frozen interface in docs/CONTRACTS.md plus the framing, CMVN and cache
guarantees every downstream acoustic experiment relies on:

* 100 frames per second of audio (+-1 frame),
* 39 = 13 static + 13 delta + 13 delta-delta,
* per-utterance CMVN with per-dimension mean 0 and std 1,
* float16 on disk, float32 in memory, and Windows-safe cache paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import common  # noqa: E402
from src.features import (  # noqa: E402
    cache_path,
    extract_from_bytes,
    load_cache,
    mfcc39,
    save_cache,
)

SR = 16000
ILLEGAL = set('<>:"/\\|?*')


def noise(n_samples: int, seed: int = 0, ampl: float = 0.1) -> np.ndarray:
    """Deterministic wideband test signal: white noise stationary enough for CMVN checks."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n_samples) * ampl).astype(np.float32)


def covost_test_clip() -> bytes | None:
    """One real CoVoST 2 clip, or None when the dataset is not present."""
    split_dir = common.DATA / "test"
    if not split_dir.is_dir() or not any(split_dir.glob("*.parquet")):
        return None
    for rec in common.iter_split("test", limit=1):
        raw = rec.get("audio")
        if raw:
            return raw
    return None


# --------------------------------------------------------------------------- shape


def test_one_second_of_zeros_has_101_frames():
    feats = mfcc39(np.zeros(SR, dtype=np.float32))
    assert feats.ndim == 2 and feats.shape[1] == 39
    assert abs(feats.shape[0] - 101) <= 1, f"expected ~101 frames, got {feats.shape[0]}"
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))


@pytest.mark.parametrize("seconds", [0.5, 2.0])
def test_frame_rate_is_100_fps(seconds: float):
    n = int(seconds * SR)
    feats = mfcc39(noise(n, seed=int(seconds * 10)))
    expected = 100.0 * seconds
    assert abs(feats.shape[0] - expected) <= 1.0, (
        f"{seconds}s -> {feats.shape[0]} frames, expected {expected} +-1"
    )


def test_feature_dim_follows_config():
    cfg = {"features": {"n_mfcc": 20}}
    assert mfcc39(noise(SR), cfg=cfg).shape == (101, 60)
    assert mfcc39(noise(SR), cfg={"features": {"cmvn": False}}).shape == (101, 39)


def test_full_config_roundtrip():
    """The shipped config.yaml must produce the contracted frame count and dimension."""
    cfg = common.load_config()
    feats = mfcc39(noise(SR), cfg=cfg)
    assert feats.shape == (101, 39)
    assert np.all(np.isfinite(feats))


# ---------------------------------------------------------------------------- cmvn


def test_cmvn_gives_zero_mean_unit_variance():
    feats = mfcc39(noise(SR * 3, seed=7))
    assert feats.shape[1] == 39
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    assert np.all(np.abs(mean) < 1e-6), f"max |mean| = {np.abs(mean).max():.3e}"
    assert np.all(np.abs(std - 1.0) < 1e-3), f"std range = [{std.min():.6f}, {std.max():.6f}]"


def test_cmvn_is_per_utterance_not_global():
    a = mfcc39(noise(SR, seed=1))
    b = mfcc39(noise(SR, seed=2) * 4.0)
    for feats in (a, b):
        assert np.all(np.abs(feats.mean(axis=0)) < 1e-6)


def test_cmvn_can_be_disabled():
    raw = mfcc39(noise(SR, seed=3), cfg={"features": {"cmvn": False}})
    norm = mfcc39(noise(SR, seed=3))
    assert not np.allclose(raw, norm)
    # Raw MFCC column 0 is a log-energy offset, far from zero-mean.
    assert np.abs(raw[:, 0].mean()) > 1.0


def test_constant_signal_stays_finite():
    """A steady tone collapses the variance; the 1e-8 floor must prevent inf/NaN."""
    t = np.arange(SR, dtype=np.float32) / SR
    feats = mfcc39(0.3 * np.sin(2 * np.pi * 440.0 * t))
    assert np.all(np.isfinite(feats))
    assert np.abs(feats).max() < 1e3


# --------------------------------------------------------------------- cache layer


def test_cache_roundtrip_preserves_shape_and_values(tmp_path: Path):
    feats = mfcc39(noise(SR, seed=11))
    path = tmp_path / "nested" / "dir" / "utt0001.npy"
    save_cache(path, feats)

    assert path.is_file(), "save_cache must create parent directories"
    assert np.load(path).dtype == np.float16, "cache must be float16 on disk"

    loaded = load_cache(path)
    assert loaded.dtype == np.float32
    assert loaded.shape == feats.shape
    np.testing.assert_allclose(loaded, feats, atol=1e-2, rtol=1e-2)


def test_cache_rejects_bad_arrays(tmp_path: Path):
    with pytest.raises(ValueError):
        save_cache(tmp_path / "a.npy", np.zeros((10,), dtype=np.float32))
    bad = np.zeros((10, 39), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        save_cache(tmp_path / "b.npy", bad)
    assert not (tmp_path / "a.npy").exists()


def test_cache_path_layout_and_sanitisation():
    p = cache_path("test", "common_voice_en_19801234")
    assert p.parent == common.PROCESSED / "mfcc" / "test"
    assert p.name == "common_voice_en_19801234.npy"
    assert p.suffix == ".npy"

    weird = cache_path("test", 'spk/1:a*b?c"d<e>f|g\\h\x07i')
    assert not (set(weird.name) & ILLEGAL)
    assert weird.parent == common.PROCESSED / "mfcc" / "test"
    assert weird.name.endswith(".npy")
    assert weird != p
    # Deterministic and stable across calls.
    assert cache_path("test", 'spk/1:a*b?c"d<e>f|g\\h\x07i') == weird


def test_cache_path_cannot_escape_the_cache_directory():
    for utt_id in ("..", "../evil", "../../etc/passwd", "", ".npy", "\\..\\..\\x"):
        p = cache_path("test", utt_id)
        assert p.parent == common.PROCESSED / "mfcc" / "test", utt_id
        assert p.name not in (".npy", "..npy")


def test_cache_path_separates_splits_and_long_ids():
    assert cache_path("train", "u1") != cache_path("test", "u1")
    long_id = "x" * 400
    p = cache_path("train", long_id)
    assert len(p.stem) <= 140
    assert p != cache_path("train", long_id + "y")


# ------------------------------------------------------------------------- rejects


def test_rejects_empty_and_non_finite_input():
    with pytest.raises(ValueError):
        mfcc39(np.array([], dtype=np.float32))
    wav = noise(SR)
    wav[5] = np.nan
    with pytest.raises(ValueError):
        mfcc39(wav)
    with pytest.raises(ValueError):
        extract_from_bytes(b"")


def test_invalid_sample_rate_is_rejected():
    with pytest.raises(ValueError):
        mfcc39(noise(SR), sr=0)


# ----------------------------------------------------------------------- real data


@pytest.mark.skipif(covost_test_clip() is None, reason="CoVoST 2 test split not present")
def test_real_covost_clip_produces_finite_features():
    raw = covost_test_clip()
    assert raw is not None
    feats = extract_from_bytes(raw)
    assert feats.ndim == 2 and feats.shape[1] == 39
    assert feats.shape[0] > 10
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats)), "real-clip features must be finite"
    assert np.all(np.abs(feats.mean(axis=0)) < 1e-6)

    wav, sr = common.decode_audio(raw)
    assert sr == SR
    expected = 100.0 * (len(wav) / SR)
    assert abs(feats.shape[0] - expected) <= 1.0
