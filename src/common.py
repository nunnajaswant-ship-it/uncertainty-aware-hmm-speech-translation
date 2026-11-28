"""Shared paths, config, dataset access and audio decoding.

This module is the only shared dependency between the parallel modules. It is deliberately
small and stable: everything else in src/ imports it and nothing else from src/.

Public API is frozen in docs/CONTRACTS.md.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "covost2_en_de"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
EXPERIMENTS = ROOT / "experiments"

DEFAULT_COLUMNS = ["id", "client_id", "sentence", "translation", "audio"]
SAMPLE_RATE = 16000

_AUDIO_COLUMNS = {"audio"}


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML config. Relative paths resolve against the project root."""
    import yaml

    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    """Seed python and numpy. Call once at the start of every script."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    for d in (PROCESSED, RESULTS, EXPERIMENTS):
        d.mkdir(parents=True, exist_ok=True)


def save_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_split(split: str, limit: int | None = None,
               columns: list[str] | None = None) -> Iterator[dict]:
    """Stream records from a split without materialising the parquet file.

    Yields dicts with keys from ``columns`` (default: id, client_id, sentence,
    translation, audio). The ``audio`` field is raw MP3 bytes or None.
    """
    cols = list(columns) if columns else list(DEFAULT_COLUMNS)
    shards = sorted((DATA / split).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {DATA / split}")
    yielded = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            block = batch.to_pydict()
            for i in range(batch.num_rows):
                rec = {}
                for c in cols:
                    v = block[c][i]
                    if c in _AUDIO_COLUMNS and isinstance(v, dict):
                        v = v.get("bytes")
                    rec[c] = v
                for c in DEFAULT_COLUMNS:
                    rec.setdefault(c, None)
                yield rec
                yielded += 1
                if limit is not None and yielded >= limit:
                    return


def decode_audio(raw: bytes) -> tuple[np.ndarray, int]:
    """MP3 bytes -> (float32 mono waveform resampled to 16 kHz, 16000)."""
    import librosa
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    return wav, SAMPLE_RATE


def subset_ids(split: str, n: int, seed: int = 13) -> list[str]:
    """Deterministic id subset, sampled uniformly across shards.

    Reading only the id column keeps this cheap even for the 289k training split.
    """
    rng = np.random.default_rng(seed)
    ids = [r["id"] for r in iter_split(split, columns=["id"])]
    if n >= len(ids):
        return ids
    pick = rng.choice(len(ids), size=n, replace=False)
    return [ids[i] for i in sorted(pick)]
