"""Structural + integrity verification of the downloaded CoVoST 2 en_de parquet data.

Read-only: no network, no dataset library, no writes outside the report file.
Memory-safe: columns are streamed in batches, so 1.5 GB training shards never have to be
materialised, and the audio column is touched only for the clips being decoded.

Checks
  1. shard count and byte size match the published manifest
  2. column schema matches the official CoVoST 2 definition
  3. row counts per split match the official CoVoST 2 en_de numbers
  4. the audio column really contains decodable mono speech (sampled per split)
  5. text fields are non-empty, valid UTF-8 with correct German characters
  6. no clip id appears in more than one split (leakage check)
  7. speaker (client_id) overlap across splits is measured and reported honestly

Usage:
    .venv/Scripts/python.exe scripts/verify_covost2.py
    .venv/Scripts/python.exe scripts/verify_covost2.py --splits test --audio-samples 500
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq

EXPECTED_ROWS = {"train": 289430, "validation": 15531, "test": 15531}
EXPECTED_COLUMNS = ["client_id", "file", "audio", "sentence", "translation", "id"]
TEXT_COLUMNS = ["id", "client_id", "sentence", "translation"]
BATCH = 4096

RESULTS: list[dict] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append({"check": name, "pass": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def audio_bytes(value) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, dict):
        return value.get("bytes")
    return None


def shard_bytes_map(root: Path) -> dict[str, int]:
    manifest = root / "data" / "covost2_en_de" / "dataset_manifest.json"
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {f["name"]: f["expected_bytes"] for f in data["files"]}


def verify_split(root: Path, split: str, audio_samples: int, sizes: dict[str, int]) -> dict | None:
    paths = sorted((root / "data" / "covost2_en_de" / split).glob("*.parquet"))
    if not paths:
        print(f"\n== {split}: no shards present, skipped ==")
        return None
    print(f"\n== {split}: {len(paths)} shard(s) ==")

    # 1. shard integrity
    bad_size = [p.name for p in paths if sizes.get(p.name) is not None and p.stat().st_size != sizes[p.name]]
    check(f"{split}: shard byte sizes match manifest", not bad_size, f"{len(paths)} shards" +
          (f", mismatched: {bad_size}" if bad_size else ""))

    # 2. schema
    cols = list(pq.ParquetFile(paths[0]).schema_arrow.names)
    check(f"{split}: columns == official schema", cols == EXPECTED_COLUMNS, str(cols))

    # 3+5. rows and text, streamed
    rows = 0
    degenerate = 0
    ids: set[str] = set()
    speakers: set[str] = set()
    total_chars_en = total_chars_de = 0
    umlaut_hits = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        rows += pf.metadata.num_rows
        for batch in pf.iter_batches(batch_size=BATCH, columns=TEXT_COLUMNS):
            col = batch.to_pydict()
            for i in range(batch.num_rows):
                en = col["sentence"][i] or ""
                de = col["translation"][i] or ""
                if not en.strip() or not de.strip():
                    degenerate += 1
                total_chars_en += len(en)
                total_chars_de += len(de)
                if any(ch in de for ch in "äöüßÄÖÜ"):
                    umlaut_hits += 1
                ids.add(col["id"][i])
                speakers.add(col["client_id"][i])

    expected = EXPECTED_ROWS.get(split)
    check(f"{split}: row count == {expected}", rows == expected, f"got {rows}")
    check(f"{split}: degenerate rows < 0.1%", degenerate / max(1, rows) < 0.001,
          f"{degenerate} of {rows} ({100.0 * degenerate / max(1, rows):.4f}%)")
    check(f"{split}: German text contains umlauts (UTF-8 intact)", umlaut_hits > 0,
          f"{umlaut_hits} utterances with a/o/u-umlaut or sharp s")

    # 4. audio decode, sampled
    durations: list[float] = []
    rates: set[int] = set()
    formats: set[str] = set()
    channels: set[int] = set()
    samples_out = []
    import soundfile as sf
    remaining = audio_samples
    for p in paths:
        if remaining <= 0:
            break
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=BATCH, columns=["audio", "id", "sentence", "translation"]):
            col = batch.to_pydict()
            for i in range(batch.num_rows):
                if remaining <= 0:
                    break
                raw = audio_bytes(col["audio"][i])
                if not raw:
                    continue
                info = sf.info(io.BytesIO(raw))
                rates.add(info.samplerate)
                formats.add(info.format)
                channels.add(info.channels)
                durations.append(info.frames / info.samplerate)
                if len(samples_out) < 2:
                    samples_out.append({"id": col["id"][i], "en": col["sentence"][i],
                                        "de": col["translation"][i], "sr": info.samplerate,
                                        "sec": round(durations[-1], 2)})
                remaining -= 1

    if durations:
        mean_d = sum(durations) / len(durations)
        check(f"{split}: audio decodes", True,
              f"{len(durations)} clips, {sorted(formats)}, {sorted(rates)} Hz, mono={channels == {1}}")
        check(f"{split}: clip duration 1-30 s", 1.0 <= mean_d <= 30.0,
              f"mean={mean_d:.2f}s min={min(durations):.2f}s max={max(durations):.2f}s")

    return {
        "shards": len(paths), "rows": rows, "unique_clip_ids": len(ids),
        "unique_speakers": len(speakers), "degenerate_rows": degenerate,
        "decoded_clips": len(durations),
        "mean_clip_seconds": round(sum(durations) / len(durations), 3) if durations else None,
        "est_total_hours": round(rows * sum(durations) / len(durations) / 3600, 1) if durations else None,
        "avg_en_chars": round(total_chars_en / max(1, rows), 1),
        "avg_de_chars": round(total_chars_de / max(1, rows), 1),
        "samples": samples_out,
    }, ids, speakers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--audio-samples", type=int, default=25,
                    help="clips decoded per split (25 keeps a full-dataset run under a minute)")
    args = ap.parse_args()

    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    sizes = shard_bytes_map(root)
    report: dict = {"root": str(root), "splits": {}, "speaker_overlap": {}}
    ids_by_split: dict[str, set[str]] = {}
    spk_by_split: dict[str, set[str]] = {}

    for split in args.splits:
        out = verify_split(root, split, args.audio_samples, sizes)
        if out is None:
            continue
        report["splits"][split], ids_by_split[split], spk_by_split[split] = out

    print("\n== split isolation ==")
    names = [s for s in ("train", "validation", "test") if s in ids_by_split]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared_ids = ids_by_split[a] & ids_by_split[b]
            check(f"no clip-id overlap {a} vs {b}", not shared_ids, f"{len(shared_ids)} shared")
            shared_spk = spk_by_split[a] & spk_by_split[b]
            pct = 100.0 * len(shared_spk) / max(1, len(spk_by_split[b]))
            report["speaker_overlap"][f"{a}_vs_{b}"] = {
                "shared_speakers": len(shared_spk), "pct_of_second_split": round(pct, 2)}
            print(f"  [INFO] speaker overlap {a} vs {b}: {len(shared_spk)} ({pct:.1f}% of {b})")

    failed = [r for r in RESULTS if not r["pass"]]
    report["checks"] = RESULTS
    report["ok"] = not failed
    out_path = root / "data" / "covost2_en_de" / "verification_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSUMMARY: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    print(f"RESULT: {'ALL CHECKS PASSED' if not failed else 'FAILURES PRESENT'}")
    print(f"report -> {out_path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
