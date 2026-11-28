"""Exact per-utterance durations for CoVoST 2 en_de.

The MP3 payload lives inside the parquet, so exact totals require reading every audio cell.
This is done once and cached; later phases read the cache instead of the 12 GB of parquet.

Outputs
    data/processed/durations.parquet   id, split, client_id, seconds, frames, samplerate
    results/duration_stats.json        exact hours per split, quantiles, total

Usage:
    .venv/Scripts/python.exe scripts/compute_durations.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

SPLITS = ["train", "validation", "test"]
BATCH = 2048


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    data = root / "data" / "covost2_en_de"
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, str, float, int, int]] = []
    for split in SPLITS:
        shards = sorted((data / split).glob("*.parquet"))
        n_split = 0
        secs_split = 0.0
        for si, p in enumerate(shards, 1):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=BATCH,
                                         columns=["id", "client_id", "audio"]):
                col = batch.to_pydict()
                for i in range(batch.num_rows):
                    cell = col["audio"][i]
                    raw = cell.get("bytes") if isinstance(cell, dict) else cell
                    if not raw:
                        continue
                    info = sf.info(io.BytesIO(raw))
                    sec = info.frames / info.samplerate
                    rows.append((col["id"][i], split, col["client_id"][i], sec,
                                 info.frames, info.samplerate))
                    secs_split += sec
                    n_split += 1
            print(f"  {split} shard {si}/{len(shards)}: total so far {secs_split / 3600:.2f} h", flush=True)

    table = pa.table({
        "id": [r[0] for r in rows],
        "split": [r[1] for r in rows],
        "client_id": [r[2] for r in rows],
        "seconds": [r[3] for r in rows],
        "frames": [r[4] for r in rows],
        "samplerate": [r[5] for r in rows],
    })
    pq.write_table(table, out_dir / "durations.parquet", compression="zstd")

    stats = {"total_utterances": len(rows),
             "total_hours": round(sum(r[3] for r in rows) / 3600, 2),
             "splits": {}}
    for split in SPLITS:
        sub = sorted(r[3] for r in rows if r[1] == split)
        if not sub:
            continue
        n = len(sub)
        q = lambda f: round(sub[min(n - 1, int(f * (n - 1)))], 3)  # noqa: E731
        stats["splits"][split] = {
            "utterances": n,
            "hours": round(sum(sub) / 3600, 2),
            "mean_s": round(sum(sub) / n, 3),
            "median_s": q(0.5),
            "p05_s": q(0.05),
            "p95_s": q(0.95),
            "p99_s": q(0.99),
            "min_s": round(sub[0], 3),
            "max_s": round(sub[-1], 3),
            "total_under_1s": sum(1 for x in sub if x < 1.0),
            "total_under_2s": sum(1 for x in sub if x < 2.0),
        }
    (root / "results" / "duration_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== EXACT DURATIONS ===")
    for split, v in stats["splits"].items():
        print(f"{split:<11} utts={v['utterances']:>7}  hours={v['hours']:>7.2f}  "
              f"mean={v['mean_s']:>5.2f}s med={v['median_s']:>5.2f}s p95={v['p95_s']:>5.2f}s "
              f"<1s={v['total_under_1s']}")
    print(f"TOTAL {stats['total_hours']} h over {stats['total_utterances']} utterances")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
