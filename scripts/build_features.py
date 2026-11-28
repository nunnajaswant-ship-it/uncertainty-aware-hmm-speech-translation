"""Extract and cache MFCC features for a split, in parallel, with a manifest.

Output
    data/processed/feats/<split>/<id>.npy         float16 (T,39)
    data/processed/feats/<split>/manifest.jsonl   one JSON object per usable utterance

Usage
    python scripts/build_features.py --split train --limit 4000
    python scripts/build_features.py --split test  --limit 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.features import cache_path, extract_from_bytes, save_cache  # noqa: E402
from src.textnorm import is_usable  # noqa: E402


def _one(rec: dict) -> dict | None:
    if not rec.get("audio"):
        return None
    if not is_usable(rec.get("sentence") or "", rec.get("translation") or ""):
        return None
    try:
        feats = extract_from_bytes(rec["audio"])
    except Exception:
        return None
    if feats.shape[0] < 10 or not np.isfinite(feats).all():
        return None
    return {"id": rec["id"], "client_id": rec["client_id"],
            "sentence": rec["sentence"], "translation": rec["translation"],
            "n_frames": int(feats.shape[0]), "feats": feats.astype(np.float16)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    common.set_seed(13)
    root = common.PROCESSED / "feats" / args.split
    root.mkdir(parents=True, exist_ok=True)

    recs = list(common.iter_split(args.split, limit=args.limit))
    print(f"{args.split}: fetched {len(recs)} records", flush=True)

    manifest = []
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap(_one, recs, chunksize=8), 1):
            if out is None:
                continue
            feats = out.pop("feats")
            np.save(root / f"{out['id']}.npy", feats)
            out["path"] = str((root / f"{out['id']}.npy").relative_to(common.ROOT))
            manifest.append(out)
            if i % 500 == 0:
                print(f"  {i}/{len(recs)} processed, {len(manifest)} usable", flush=True)

    mpath = root / "manifest.jsonl"
    with open(mpath, "w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    hours = sum(r["n_frames"] for r in manifest) / 100.0 / 3600.0
    print(f"wrote {len(manifest)} utterances ({hours:.2f} h) to {root}")
    print(f"manifest: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
