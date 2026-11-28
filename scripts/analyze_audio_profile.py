"""Acoustic profile of CoVoST 2 en_de: what the audio actually looks like.

Why this matters for the project
    The proposed contribution is a reliability state inside the HMM. That idea only has room to
    act if the corpus contains frames that are genuinely unreliable. This script measures the
    evidence instead of assuming it: silence, clipping, noise-likeness and speaking rate.

Sampling
    UNIFORM AT RANDOM within each shard, via parquet row groups. The first version of this
    script took the first N rows of every shard and produced a measurable bias (shards are
    ordered by speaker/time), so position-based sampling is not used anywhere below.

Per clip (decoded, resampled to the 16 kHz pipeline rate, 25 ms / 10 ms frames)
      - RMS in dBFS per frame; noise floor = 10th percentile; active = floor + 10 dB
      - active speech fraction, longest silence run, silence runs > 0.3 s
      - clipping fraction (|x| >= 0.99), peak and mean level
      - spectral flatness over active frames (1.0 = noise-like, 0.0 = tonal)
      - speaking rate: words per clip second, and per active-speech second
      - implied MP3 bitrate from payload size

Output
    results/audio_profile.json

Usage
    .venv/Scripts/python.exe scripts/analyze_audio_profile.py --per-split 400 --seed 0
"""
from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import librosa

SPLITS = ["train", "validation", "test"]
WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")
SR = 16000
WIN = int(0.025 * SR)
HOP = int(0.010 * SR)


def describe(wav: np.ndarray, n_tokens: int, payload_bytes: int) -> dict:
    if wav.size < WIN * 2:
        return {}
    rms = librosa.feature.rms(y=wav, frame_length=WIN, hop_length=HOP, center=True)[0]
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    floor = float(np.percentile(db, 10))
    active = db > (floor + 10.0)
    active_frac = float(active.mean())

    runs, cur = [], 0
    for a in active:
        if not a:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    flat = librosa.feature.spectral_flatness(y=wav, n_fft=512, hop_length=HOP)[0]
    flat_active = float(np.mean(flat[active])) if active.any() else float(np.mean(flat))

    dur = wav.size / SR
    speech_sec = max(1e-6, active_frac * dur)
    peak = float(np.max(np.abs(wav)))
    return {
        "seconds": dur,
        "peak_dbfs": float(20 * np.log10(max(peak, 1e-8))),
        "mean_dbfs": float(20 * np.log10(max(float(np.sqrt(np.mean(wav ** 2))), 1e-8))),
        "noise_floor_dbfs": floor,
        "active_fraction": active_frac,
        "long_silence_runs": len([r for r in runs if r >= 30]),
        "max_silence_run_s": (max(runs) * HOP / SR) if runs else 0.0,
        "clipping_frac": float(np.mean(np.abs(wav) >= 0.99)),
        "spectral_flatness_active": flat_active,
        "words_per_sec": n_tokens / dur,
        "words_per_speech_sec": n_tokens / speech_sec,
        "kbps": (payload_bytes * 8 / 1000.0) / dur if dur > 0 else 0.0,
    }


def sample_shard(path: Path, k: int, rng: np.random.Generator) -> list[dict]:
    """Uniform random rows from a shard, reading only the row groups they live in."""
    pf = pq.ParquetFile(path)
    n_rows = pf.metadata.num_rows
    k = min(k, n_rows)
    idx = sorted(rng.choice(n_rows, size=k, replace=False).tolist())

    bounds, acc = [], 0
    for g in range(pf.metadata.num_row_groups):
        cnt = pf.metadata.row_group(g).num_rows
        bounds.append((acc, acc + cnt, g))
        acc += cnt

    by_group: dict[int, list[int]] = {}
    for i in idx:
        for lo, hi, g in bounds:
            if i < hi:
                by_group.setdefault(g, []).append(i - lo)
                break

    out: list[dict] = []
    for g, rows in by_group.items():
        t = pf.read_row_group(g, columns=["audio", "sentence"])
        audio_col = t.column("audio").to_pylist()
        sent_col = t.column("sentence").to_pylist()
        for r in rows:
            if r >= len(audio_col):
                continue
            cell = audio_col[r]
            raw = cell.get("bytes") if isinstance(cell, dict) else cell
            if not raw:
                continue
            n_tok = len(WORD.findall((sent_col[r] or "").lower()))
            if n_tok == 0:
                continue
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if sr != SR:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
            rec = describe(wav, n_tok, len(raw))
            if rec:
                out.append(rec)
    return out


def q(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    data = root / "data" / "covost2_en_de"
    rng = np.random.default_rng(args.seed)

    out: dict = {}
    for split in SPLITS:
        shards = sorted((data / split).glob("*.parquet"))
        if not shards:
            continue
        per_shard = max(1, args.per_split // len(shards))
        recs: list[dict] = []
        for p in shards:
            got = sample_shard(p, per_shard, rng)
            recs.extend(got)
            print(f"  {split}: {p.name} sampled {len(got)}", flush=True)

        def col(key):
            return [r[key] for r in recs if key in r]

        out[split] = {
            "clips": len(recs),
            "sampling": "uniform random within shard, via parquet row groups",
            "active_fraction": {k: q(col("active_fraction"), p) for k, p in
                                (("p10", .1), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9))},
            "mean_dbfs": {k: q(col("mean_dbfs"), p) for k, p in (("p10", .1), ("p50", .5), ("p90", .9))},
            "peak_dbfs_median": q(col("peak_dbfs"), .5),
            "noise_floor_dbfs_median": q(col("noise_floor_dbfs"), .5),
            "clipping_frac_mean": round(float(np.mean(col("clipping_frac"))), 6),
            "clips_with_clipping_gt_1pct": int(sum(1 for v in col("clipping_frac") if v > 0.01)),
            "spectral_flatness_median": q(col("spectral_flatness_active"), .5),
            "words_per_sec": {k: q(col("words_per_sec"), p) for k, p in (("p10", .1), ("p50", .5), ("p90", .9))},
            "words_per_speech_sec_median": q(col("words_per_speech_sec"), .5),
            "long_silence_runs_median": q(col("long_silence_runs"), .5),
            "max_silence_run_s_p90": q(col("max_silence_run_s"), .9),
            "kbps_median": q(col("kbps"), .5),
            "clips_majority_silence": int(sum(1 for v in col("active_fraction") if v < 0.5)),
            "clips_majority_silence_pct": round(100 * np.mean([v < 0.5 for v in col("active_fraction")]), 2),
        }
        print(f"  {split}: n={len(recs)} active_median={q(col('active_fraction'), .5)}", flush=True)

    (root / "results" / "audio_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== ACOUSTIC PROFILE (unbiased sampling) ===")
    for split, v in out.items():
        print(f"{split:<11} n={v['clips']:<5} "
              f"active p25/p50/p75={v['active_fraction']['p25']}/{v['active_fraction']['p50']}/{v['active_fraction']['p75']}  "
              f"level p50={v['mean_dbfs']['p50']}dB  peak={v['peak_dbfs_median']}dB  "
              f"maj_sil={v['clips_majority_silence_pct']}%  flat={v['spectral_flatness_median']}  "
              f"wps={v['words_per_sec']['p50']}  kbps={v['kbps_median']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
