"""Fetch the CoVoST 2 en_de parquet release into data/covost2_en_de.

Source : https://huggingface.co/datasets/fixie-ai/covost2  (ungated mirror of
         facebook/covost2; columns client_id, file, audio, sentence, translation, id;
         splits 289430 / 15531 / 15531 == official CoVoST 2 en_de counts)
Audio  : embedded in the parquet columns as MP3 bytes (16 kHz mono source).

Guarantees
----------
* resumable      : partial files continue via HTTP Range
* verifiable     : every shard is checked against its published byte size
* idempotent     : correct files are skipped, so re-running is safe
* transparent    : writes download.log and dataset_manifest.json next to the data

Usage
-----
    .venv/Scripts/python.exe scripts/fetch_covost2_en_de.py            # everything
    .venv/Scripts/python.exe scripts/fetch_covost2_en_de.py --splits test validation
    .venv/Scripts/python.exe scripts/fetch_covost2_en_de.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/fixie-ai/covost2/resolve/main/en_de"

# (split, filename, exact byte size published by the dataset repository)
SHARDS: list[tuple[str, str, int]] = [
    ("test", "test-00000-of-00008.parquet", 89865794),
    ("test", "test-00001-of-00008.parquet", 88058169),
    ("test", "test-00002-of-00008.parquet", 87632576),
    ("test", "test-00003-of-00008.parquet", 88709616),
    ("test", "test-00004-of-00008.parquet", 86759666),
    ("test", "test-00005-of-00008.parquet", 88842274),
    ("test", "test-00006-of-00008.parquet", 88367537),
    ("test", "test-00007-of-00008.parquet", 89019004),
    ("validation", "validation-00000-of-00008.parquet", 90003776),
    ("validation", "validation-00001-of-00008.parquet", 94350474),
    ("validation", "validation-00002-of-00008.parquet", 94314389),
    ("validation", "validation-00003-of-00008.parquet", 95114386),
    ("validation", "validation-00004-of-00008.parquet", 94742214),
    ("validation", "validation-00005-of-00008.parquet", 95304762),
    ("validation", "validation-00006-of-00008.parquet", 92345604),
    ("validation", "validation-00007-of-00008.parquet", 92955655),
    ("train", "train-00000-of-00008.parquet", 1668388722),
    ("train", "train-00001-of-00008.parquet", 1602079001),
    ("train", "train-00002-of-00008.parquet", 1563145730),
    ("train", "train-00003-of-00008.parquet", 1529044382),
    ("train", "train-00004-of-00008.parquet", 1503286347),
    ("train", "train-00005-of-00008.parquet", 1538609491),
    ("train", "train-00006-of-00008.parquet", 1500646398),
    ("train", "train-00007-of-00008.parquet", 1453517719),
]

CHUNK = 1 << 20
USER_AGENT = "covost2-en-de-fetch/1.0 (academic project)"


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fetch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def download_one(url: str, dest: Path, expected: int, log: logging.Logger, attempts: int = 5) -> str:
    """Download one shard, resuming from a partial file. Returns 'ok' | 'skip' | 'bad'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == expected:
            return "skip"
        if have > expected:          # corrupt oversize file: start over
            dest.unlink()
            have = 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "ab") as fh:
                if have and resp.status == 200:      # server ignored Range
                    fh.seek(0)
                    fh.truncate()
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    fh.write(block)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log.info("  retry %d/%d %s (%s)", attempt, attempts, dest.name, exc)
            time.sleep(3 * attempt)
            continue
        got = dest.stat().st_size if dest.exists() else 0
        if got == expected:
            return "ok"
        log.info("  size mismatch %s: want=%d got=%d", dest.name, expected, got)
        time.sleep(2 * attempt)
    return "bad"


def main() -> int:
    ap = argparse.ArgumentParser(description="Download CoVoST 2 en_de parquet shards")
    ap.add_argument("--root", default=None, help="project root (default: parent of scripts/)")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                    choices=["train", "validation", "test"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "covost2_en_de"
    log = setup_logging(out_dir / "download.log")

    wanted = [s for s in SHARDS if s[0] in args.splits]
    todo = []
    for split, name, size in wanted:
        dest = out_dir / split / name
        have = dest.stat().st_size if dest.exists() else 0
        if have != size:
            todo.append((split, name, size, dest))

    total_gb = sum(s for _, _, s in wanted) / 1e9
    log.info("TARGET %s (%.2f GB, %d shards) -> %s", ",".join(args.splits), total_gb, len(wanted), out_dir)
    if not todo:
        log.info("NOTHING TO DO: every shard present and size-verified")
        return 0
    log.info("FETCHING %d shard(s), %d workers", len(todo), args.workers)

    started = time.time()
    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, f"{BASE_URL}/{name}", dest, size, log): (split, name, size)
            for split, name, size, dest in todo
        }
        done = 0
        for fut in as_completed(futures):
            split, name, size = futures[fut]
            status = fut.result()
            results[name] = status
            done += 1
            elapsed = time.time() - started
            log.info("[%d/%d] %-4s %s (%.0f MB) %.0fs elapsed", done, len(todo), status.upper(), name,
                     size / 1e6, elapsed)

    ok = sum(1 for s in results.values() if s in ("ok", "skip"))
    bad = [n for n, s in results.items() if s == "bad"]
    log.info("FINISHED: %d/%d ok in %.1f min", ok, len(todo), (time.time() - started) / 60)
    if bad:
        log.info("FAILED SHARDS: %s -- re-run to resume", ", ".join(bad))

    # manifest of what actually exists on disk
    manifest = {"dataset": "CoVoST 2 en_de", "source": "huggingface.co/datasets/fixie-ai/covost2",
                "split": {}, "files": []}
    for split, name, size in SHARDS:
        dest = out_dir / split / name
        present = dest.exists()
        actual = dest.stat().st_size if present else 0
        manifest["files"].append({"split": split, "name": name, "expected_bytes": size,
                                  "actual_bytes": actual,
                                  "status": "ok" if actual == size else "incomplete"})
    for split in ("train", "validation", "test"):
        n = sum(1 for f in manifest["files"] if f["split"] == split and f["status"] == "ok")
        manifest["split"][split] = {"shards_ok": n,
                                    "shards_total": sum(1 for f in manifest["files"] if f["split"] == split)}
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("MANIFEST written to %s", out_dir / "dataset_manifest.json")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
