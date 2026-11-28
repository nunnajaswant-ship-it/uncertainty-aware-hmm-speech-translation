"""Detailed statistical characterisation of CoVoST 2 en_de for the project report.

Produces every number the deck and the paper need to describe the data honestly:
scale, duration distribution, lexical statistics, lexicon feasibility for a GMM-HMM
(CMUdict coverage), duplicate-prompt leakage across splits, and the derived cache budget.

Design notes
------------
* Text is streamed in batches: the 1.5 GB training shards are never materialised.
* Durations come from MP3 headers on a stratified sample (first N rows of each shard) and
  are reported as estimates, never as exact totals. Audio bytes are decoded only for the
  header, so this stays fast.
* Duplicate prompts are counted across splits. Common Voice reuses the same prompt sentence
  for many speakers, so identical English text can appear in both train and test with
  different audio. That is a metric-interpretation issue and must be measured, not assumed.

Usage:
    .venv/Scripts/python.exe scripts/analyze_dataset.py
    .venv/Scripts/python.exe scripts/analyze_dataset.py --duration-sample 200
"""
from __future__ import annotations

import argparse
import io
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
SPLITS = ["train", "validation", "test"]


def norm_text(s: str) -> str:
    """Lowercase alphanumeric skeleton used only for duplicate-prompt detection."""
    return " ".join(re.findall(r"[a-z0-9']+", s.lower()))


def tokens(s: str) -> list[str]:
    return WORD_RE.findall(s.lower())


def quantiles(values: list[float], qs=(0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    out = {}
    for q in qs:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        out[f"p{int(q * 100)}"] = round(s[idx], 3)
    out["mean"] = round(statistics.fmean(s), 3)
    out["min"] = round(s[0], 3)
    out["max"] = round(s[-1], 3)
    return out


def load_cmudict() -> set[str] | None:
    """ARPAbet pronunciation dictionary from NLTK, used to test lexicon feasibility."""
    try:
        import nltk
        try:
            from nltk.corpus import cmudict
            cmudict.dict()
        except LookupError:
            nltk.download("cmudict", quiet=True)
            from nltk.corpus import cmudict
            cmudict.dict()
        return set(cmudict.dict().keys())
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] CMUdict unavailable ({exc}); lexicon coverage skipped")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--duration-sample", type=int, default=200,
                    help="clips per shard used for the duration estimate")
    args = ap.parse_args()
    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    data = root / "data" / "covost2_en_de"
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)

    print("loading CMUdict ...")
    lexicon = load_cmudict()
    print(f"  CMUdict entries: {len(lexicon) if lexicon else 'n/a'}")

    report: dict = {"dataset": "CoVoST 2 en_de", "splits": {}}
    en_types_all: Counter = Counter()
    en_type_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    durations: dict[str, list[float]] = {}

    for split in SPLITS:
        shards = sorted((data / split).glob("*.parquet"))
        if not shards:
            print(f"[skip] {split}: no shards")
            continue
        n = 0
        en_tokens = de_tokens = 0
        en_types: Counter = Counter()
        de_types: Counter = Counter()
        en_lens: list[int] = []
        de_lens: list[int] = []
        ratios: list[float] = []
        prompts: set[str] = set()
        prompts_multi: Counter = Counter()
        degenerate = 0
        empty_audio = 0
        speakers: set[str] = set()
        clip_ids: set[str] = set()

        for p in shards:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=4096,
                                         columns=["id", "client_id", "sentence", "translation"]):
                col = batch.to_pydict()
                for i in range(batch.num_rows):
                    en = col["sentence"][i] or ""
                    de = col["translation"][i] or ""
                    toks_en = tokens(en)
                    toks_de = tokens(de)
                    if not toks_en or not toks_de:
                        degenerate += 1
                        continue
                    n += 1
                    en_tokens += len(toks_en)
                    de_tokens += len(toks_de)
                    en_types.update(toks_en)
                    de_types.update(toks_de)
                    en_lens.append(len(toks_en))
                    de_lens.append(len(toks_de))
                    ratios.append(len(toks_de) / len(toks_en))
                    nt = norm_text(en)
                    if nt in prompts:
                        prompts_multi[nt] += 1
                    else:
                        prompts.add(nt)
                    speakers.add(col["client_id"][i])
                    clip_ids.add(col["id"][i])

        en_types_all.update(en_types)
        en_type_sets[split] = set(en_types)
        prompt_sets[split] = prompts

        # duration estimate from MP3 headers, stratified across shards
        durs: list[float] = []
        if args.duration_sample > 0:
            import soundfile as sf
            for p in shards:
                got = 0
                for batch in pq.ParquetFile(p).iter_batches(batch_size=256, columns=["audio"]):
                    col = batch.to_pydict()
                    for i in range(batch.num_rows):
                        cell = col["audio"][i]
                        raw = cell.get("bytes") if isinstance(cell, dict) else cell
                        if not raw:
                            empty_audio += 1
                            continue
                        info = sf.info(io.BytesIO(raw))
                        durs.append(info.frames / info.samplerate)
                        got += 1
                        if got >= args.duration_sample:
                            break
                    if got >= args.duration_sample:
                        break
        # Fall back to the exact duration cache when sampling is disabled
        exact_durations: dict | None = None
        if not durs:
            exact_path = root / "results" / "duration_stats.json"
            if exact_path.exists():
                exact = json.loads(exact_path.read_text(encoding="utf-8"))["splits"].get(split)
                if exact:
                    exact_durations = exact
                    durs = [exact["mean_s"]]
        durations[split] = durs
        mean_d = statistics.fmean(durs) if durs else 0.0

        # lexicon feasibility: how many English word types an ARPAbet lexicon can pronounce
        oov_types = oov_tokens = 0
        if lexicon:
            for w, c in en_types.items():
                if w not in lexicon:
                    oov_types += 1
                    oov_tokens += c

        part = {
            "utterances_scored": n,
            "degenerate_skipped": degenerate,
            "empty_audio_in_sample": empty_audio,
            "unique_speakers": len(speakers),
            "unique_clip_ids": len(clip_ids),
            "duration_sample_n": len(durs),
            "duration_source": "exact cache" if exact_durations else "sampled MP3 headers",
            "duration_seconds": exact_durations or quantiles(durs),
            "estimated_hours": (exact_durations["hours"] if exact_durations
                                else (round(n * mean_d / 3600, 1) if mean_d else None)),
            "en_tokens": en_tokens,
            "de_tokens": de_tokens,
            "en_types": len(en_types),
            "de_types": len(de_types),
            "en_tokens_per_utt": quantiles([float(x) for x in en_lens]),
            "de_tokens_per_utt": quantiles([float(x) for x in de_lens]),
            "de_en_length_ratio": quantiles(ratios),
            "type_token_ratio_en": round(len(en_types) / max(1, en_tokens), 4),
            "repeated_prompts": len(prompts_multi),
            "repeated_prompt_instances": sum(prompts_multi.values()),
            "lexicon_oov_types": oov_types,
            "lexicon_oov_type_rate": round(oov_types / max(1, len(en_types)), 4),
            "lexicon_oov_token_rate": round(oov_tokens / max(1, en_tokens), 4),
        }
        # very frequent prompts = Common Voice reuses the same sentence widely
        part["top_repeated_prompts"] = prompts_multi.most_common(5)
        report["splits"][split] = part
        print(f"[{split}] utts={n} speakers={len(speakers)} hours~{part['estimated_hours']} "
              f"en_types={len(en_types)} oov_type_rate={part['lexicon_oov_type_rate']}")

    # cross-split prompt reuse (the metric-interpretation risk)
    report["prompt_reuse_across_splits"] = {}
    for a in SPLITS:
        for b in SPLITS:
            if a >= b or a not in prompt_sets or b not in prompt_sets:
                continue
            shared = prompt_sets[a] & prompt_sets[b]
            report["prompt_reuse_across_splits"][f"{a}_vs_{b}"] = {
                "shared_prompt_types": len(shared),
                "pct_of_smaller_split": round(100.0 * len(shared) / max(1, min(len(prompt_sets[a]),
                                                                             len(prompt_sets[b]))), 2)}

    # vocabulary coverage of test/val by train vocabulary
    report["vocab_coverage"] = {}
    if "train" in en_type_sets:
        train_vocab = en_type_sets["train"]
        for split in ("validation", "test"):
            if split in en_type_sets:
                oov = en_type_sets[split] - train_vocab
                report["vocab_coverage"][f"train_covers_{split}"] = {
                    "oov_types": len(oov),
                    "oov_type_rate": round(len(oov) / max(1, len(en_type_sets[split])), 4),
                    "examples": sorted(oov)[:15]}

    # derived budget for the feature cache
    total_utt = sum(v["utterances_scored"] for v in report["splits"].values())

    def mean_dur(v: dict) -> float:
        d = v["duration_seconds"] or {}
        return float(d.get("mean_s", d.get("mean", 0.0)) or 0.0)

    total_sec = sum(mean_dur(v) * v["utterances_scored"] for v in report["splits"].values())
    report["derived"] = {
        "total_utterances_scored": total_utt,
        "estimated_total_audio_hours": round(total_sec / 3600, 1),
        "mfcc39_frames_total": int(total_sec * 100),
        "mfcc39_float16_GB": round(total_sec * 100 * 39 * 2 / 1e9, 2),
        "mfcc39_float32_GB": round(total_sec * 100 * 39 * 4 / 1e9, 2),
        "phonetic_hmm_input_note": "100 frames/s, 39 dims, 16 kHz resampled from 48 kHz MP3",
    }

    (out_dir / "dataset_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for split, v in report["splits"].items():
        d = v["duration_seconds"] or {}
        hours = v["estimated_hours"]
        hours_s = f"{hours:.1f}" if hours is not None else "n/a"
        mean_s = d.get("mean_s", d.get("mean"))
        p95 = d.get("p95_s", d.get("p95"))
        print(f"{split:<11} utts={v['utterances_scored']:>7}  hours={hours_s:>7}  "
              f"dur mean={mean_s}s p95={p95}s  "
              f"EN tok/utt={v['en_tokens_per_utt']['mean']:.1f}  "
              f"DE/EN={v['de_en_length_ratio']['mean']:.2f}  "
              f"OOV type={100 * v['lexicon_oov_type_rate']:.1f}% token={100 * v['lexicon_oov_token_rate']:.1f}%")
    print(f"\nvocabulary coverage: {json.dumps(report['vocab_coverage'], ensure_ascii=False)[:400]}")
    print(f"prompt reuse: {report['prompt_reuse_across_splits']}")
    print(f"derived: {report['derived']}")
    print(f"\nreport -> {out_dir / 'dataset_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
