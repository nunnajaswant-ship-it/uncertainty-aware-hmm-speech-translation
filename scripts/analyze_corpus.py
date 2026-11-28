#!/usr/bin/env python
"""Statistical profile of the local CoVoST 2 en-de corpus.

Reads data/covost2_en_de/{train,validation,test}/*.parquet (read-only),
computes every reported statistic from the data, and writes

    data/analysis/corpus_stats.json
    docs/analysis/dataset_stats.md

Deterministic: fixed audio-sampling seed (13), no randomness elsewhere, no
timestamps in the numeric tables. Re-running overwrites both outputs.

Usage:
    $env:PYTHONIOENCODING="utf-8"
    .\\.venv\\Scripts\\python.exe scripts\\analyze_corpus.py
"""

from __future__ import annotations

import collections
import datetime as _dt
import io
import itertools
import json
import math
import string
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "covost2_en_de"
OUT_JSON = ROOT / "data" / "analysis" / "corpus_stats.json"
OUT_MD = ROOT / "docs" / "analysis" / "dataset_stats.md"

SPLITS = ("train", "validation", "test")
TEXT_COLS = ["id", "client_id", "sentence", "translation"]
SEED = 13
N_AUDIO = 3000
MIN_AUDIO_PER_SPLIT = 400  # precision floor for the two small splits
UMLAUTS = "äöüÄÖÜß"
END_PUNCT = (".", "!", "?")
PUNCT_SET = set(string.punctuation)
QUOTE_CHARS = "\"' \t\n\r"

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# numeric helpers
# --------------------------------------------------------------------------
def r(x, nd=6):
    """Round floats for JSON; keep ints as ints; None stays None."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    v = float(x)
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, nd)


def summarize(values) -> dict:
    """Distribution summary. Percentiles use numpy 'linear' (Hyndman-Fan 7)."""
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return {k: None for k in ("n", "sum", "mean", "sd", "min", "p5", "median", "p95", "max")}
    out = {
        "n": int(a.size),
        "sum": r(a.sum()),
        "mean": r(a.mean()),
        "sd": r(a.std(ddof=1)) if a.size > 1 else None,
        "min": r(a.min()),
        "p5": r(np.percentile(a, 5)),
        "median": r(np.percentile(a, 50)),
        "p95": r(np.percentile(a, 95)),
        "max": r(a.max()),
    }
    return out


def frac(num: int, den: int):
    return r(num / den) if den else None


# --------------------------------------------------------------------------
# text loading + analysis
# --------------------------------------------------------------------------
def split_files(split: str):
    return sorted((CORPUS / split).glob("*.parquet"))


def load_text(split: str) -> pd.DataFrame:
    frames = [pq.read_table(p, columns=TEXT_COLS).to_pandas() for p in split_files(split)]
    return pd.concat(frames, ignore_index=True)


def exact_counts(tokens_series) -> collections.Counter:
    return collections.Counter(itertools.chain.from_iterable(tokens_series))


def analyze_text(split: str, train_vocab_lc: set | None) -> tuple[dict, set]:
    log(f"text pass: {split}")
    df = load_text(split)
    rows = len(df)

    s_en = df["sentence"].fillna("").astype(str)
    s_de = df["translation"].fillna("").astype(str)
    en_stripped = s_en.str.strip()
    de_stripped = s_de.str.strip()
    # degenerate = no German target at all, or no English source at all
    deg = (de_stripped == "") | (en_stripped == "")
    keep = ~deg.to_numpy()
    # quote-only placeholder sources, e.g. '""' or '" "'
    quote_only = en_stripped.str.strip(QUOTE_CHARS).eq("")

    tok_en = s_en.str.strip().str.split()
    tok_de = s_de.str.strip().str.split()
    n_en = tok_en.map(len).to_numpy()
    n_de = tok_de.map(len).to_numpy()
    c_en = s_en.str.strip().str.len().to_numpy()
    c_de = s_de.str.strip().str.len().to_numpy()

    # ---- vocabulary (all rows) -----------------------------------------
    cnt_en_cs = exact_counts(tok_en)
    cnt_en_lc = collections.Counter(t.lower() for t in itertools.chain.from_iterable(tok_en))
    cnt_de_cs = exact_counts(tok_de)
    cnt_de_lc = collections.Counter(t.lower() for t in itertools.chain.from_iterable(tok_de))

    # ---- vocabulary (degenerate rows removed) --------------------------
    deg_tok_en = list(itertools.chain.from_iterable(tok_en[deg]))
    deg_tok_de = list(itertools.chain.from_iterable(tok_de[deg]))
    d_en = collections.Counter(deg_tok_en)
    d_en_lc = collections.Counter(t.lower() for t in deg_tok_en)
    d_de = collections.Counter(deg_tok_de)
    d_de_lc = collections.Counter(t.lower() for t in deg_tok_de)

    def minus(counter, drop):
        """vocab of counter minus drop-side tokens, exactly."""
        return {t for t, c in counter.items() if c - drop.get(t, 0) > 0}

    vocab_en_cs_clean = minus(cnt_en_cs, d_en)
    vocab_en_lc_clean = minus(cnt_en_lc, d_en_lc)
    vocab_de_cs_clean = minus(cnt_de_cs, d_de)
    vocab_de_lc_clean = minus(cnt_de_lc, d_de_lc)

    tok_en_total = int(n_en.sum())
    tok_de_total = int(n_de.sum())
    tok_en_clean = tok_en_total - len(deg_tok_en)
    tok_de_clean = tok_de_total - len(deg_tok_de)

    def vocab_block(cnt_all, vocab_clean, tok_all, tok_clean):
        return {
            "all_rows": {
                "types": len(cnt_all),
                "tokens": tok_all,
                "type_token_ratio": frac(len(cnt_all), tok_all),
                "hapax_types": sum(1 for v in cnt_all.values() if v == 1),
            },
            "excl_degenerate": {
                "types": len(vocab_clean),
                "tokens": tok_clean,
                "type_token_ratio": frac(len(vocab_clean), tok_clean),
            },
        }

    vocab = {
        "en_case_sensitive": vocab_block(cnt_en_cs, vocab_en_cs_clean, tok_en_total, tok_en_clean),
        "en_lowercased": vocab_block(cnt_en_lc, vocab_en_lc_clean, tok_en_total, tok_en_clean),
        "de_case_sensitive": vocab_block(cnt_de_cs, vocab_de_cs_clean, tok_de_total, tok_de_clean),
        "de_lowercased": vocab_block(cnt_de_lc, vocab_de_lc_clean, tok_de_total, tok_de_clean),
    }

    # ---- speakers -------------------------------------------------------
    speakers = df["client_id"].astype(str)
    spk_counts = speakers.value_counts()
    utt_per_speaker = {
        "speakers": int(spk_counts.size),
        **summarize(spk_counts.to_numpy()),
        "speakers_with_1_utterance": int((spk_counts == 1).sum()),
        "top5_speakers": [[str(k), int(v)] for k, v in spk_counts.head(5).items()],
    }

    # ---- lengths --------------------------------------------------------
    lengths = {
        "en_tokens": {"all_rows": summarize(n_en), "excl_degenerate": summarize(n_en[keep])},
        "de_tokens": {"all_rows": summarize(n_de), "excl_degenerate": summarize(n_de[keep])},
        "en_chars": {"all_rows": summarize(c_en), "excl_degenerate": summarize(c_en[keep])},
        "de_chars": {"all_rows": summarize(c_de), "excl_degenerate": summarize(c_de[keep])},
    }

    # DE/EN token-length ratio (per utterance, defined where EN tokens > 0)
    pos = n_en > 0
    ratio_all = n_de[pos] / n_en[pos]
    pos_c = pos & keep
    ratio_clean = n_de[pos_c] / n_en[pos_c]
    ratio = {
        "all_rows": {
            **summarize(ratio_all),
            "utterances_undefined_zero_en_tokens": int((~pos).sum()),
        },
        "excl_degenerate": {
            **summarize(ratio_clean),
            "utterances_undefined_zero_en_tokens": int((~pos & keep).sum()),
        },
    }

    # ---- punctuation / casing / digits ---------------------------------
    def punct_counter(series):
        joined = "".join(series.tolist())
        chars = collections.Counter(joined)
        punct = {ch: int(n) for ch, n in chars.items() if ch in PUNCT_SET}
        total = sum(punct.values())
        top = sorted(punct.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        return {
            "total_punctuation_chars": total,
            "distinct_punctuation_chars": len(punct),
            "top20": [[ch, n] for ch, n in top],
            "counts": dict(sorted(punct.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    last_char = en_stripped.str[-1:]
    has_digit = s_en.str.contains(r"\d", regex=True)
    ends_terminal = last_char.isin(list(END_PUNCT))
    casing = {
        "ends_with_period": frac(int((last_char == ".").sum()), rows),
        "ends_with_exclamation": frac(int((last_char == "!").sum()), rows),
        "ends_with_question": frac(int((last_char == "?").sum()), rows),
        "ends_with_any_terminal_punct": frac(int(ends_terminal.sum()), rows),
        "rows_ends_with_any_terminal_punct": int(ends_terminal.sum()),
        "contains_digit": frac(int(has_digit.sum()), rows),
        "rows_containing_digit": int(has_digit.sum()),
        "contains_apostrophe": frac(int(s_en.str.contains("'", regex=False).sum()), rows),
        "rows_containing_apostrophe": int(s_en.str.contains("'", regex=False).sum()),
        "fully_lowercase": frac(int((s_en == s_en.str.lower()).sum()), rows),
        "rows_fully_lowercase": int((s_en == s_en.str.lower()).sum()),
        "en_punctuation": punct_counter(en_stripped),
        "de_punctuation": punct_counter(de_stripped),
    }

    # ---- duplicates -----------------------------------------------------
    def dup_block(en_series, pairs):
        vc_en = en_series.value_counts()
        vc_pair = pd.Series(pairs).value_counts()
        return {
            "en_sentences_total": int(len(en_series)),
            "en_sentences_distinct": int(vc_en.size),
            "en_sentences_repeated_types": int((vc_en > 1).sum()),
            "en_sentences_redundant_rows": int(len(en_series) - vc_en.size),
            "en_max_repeat_count": int(vc_en.max()) if vc_en.size else 0,
            "en_top_repeated": [[str(k), int(v)] for k, v in vc_en.head(5).items()],
            "en_de_pairs_total": int(len(pairs)),
            "en_de_pairs_distinct": int(vc_pair.size),
            "en_de_pairs_repeated_types": int((vc_pair > 1).sum()),
            "en_de_pairs_redundant_rows": int(len(pairs) - vc_pair.size),
            "en_de_max_repeat_count": int(vc_pair.max()) if vc_pair.size else 0,
            "en_de_top_repeated": [
                [str(k).replace("\x00", " ||| "), int(v)] for k, v in vc_pair.head(5).items()
            ],
        }

    pairs_all = (s_en + "\x00" + s_de).tolist()
    pairs_clean = (s_en[keep] + "\x00" + s_de[keep]).tolist()
    duplicates = {
        "all_rows": dup_block(pd.Series(s_en.tolist()), pairs_all),
        "excl_degenerate": dup_block(pd.Series(s_en[keep].tolist()), pairs_clean),
    }

    # ---- umlauts --------------------------------------------------------
    has_umlaut = s_de.str.contains(f"[{UMLAUTS}]", regex=True)
    umlaut_rows = int(has_umlaut.sum())
    char_hits = {ch: int(s_de.str.count(ch).sum()) for ch in UMLAUTS}
    umlauts = {
        "utterances_containing_umlaut_or_eszett": umlaut_rows,
        "fraction_utterances": frac(umlaut_rows, rows),
        "char_counts": char_hits,
        "all_present": all(v > 0 for v in char_hits.values()),
    }

    # ---- OOV against train vocab ---------------------------------------
    oov = None
    if train_vocab_lc is not None:
        def oov_block(tok_series, mask):
            tok_total = 0
            tok_missing = 0
            sent_total = 0
            sent_missing = 0
            miss_counter = collections.Counter()
            for toks in tok_series[mask]:
                if not toks:
                    continue
                sent_total += 1
                bad = 0
                for t in toks:
                    tok_total += 1
                    if t.lower() not in train_vocab_lc:
                        tok_missing += 1
                        bad += 1
                        miss_counter[t.lower()] += 1
                if bad:
                    sent_missing += 1
            return {
                "tokens_scored": tok_total,
                "oov_tokens": tok_missing,
                "oov_token_rate": frac(tok_missing, tok_total),
                "sentences_scored": sent_total,
                "oov_sentences": sent_missing,
                "oov_sentence_rate": frac(sent_missing, sent_total),
                "top10_oov_types": [[t, int(c)] for t, c in miss_counter.most_common(10)],
            }

        oov = {
            "reference_split": "train",
            "reference_vocab": "lowercased whitespace tokens of the train 'sentence' column, all rows",
            "reference_vocab_size": len(train_vocab_lc),
            "all_rows": oov_block(tok_en, np.ones(rows, dtype=bool)),
            "excl_degenerate": oov_block(tok_en, keep),
        }

    # ---- frequent tokens ------------------------------------------------
    top_en = [[t, int(c)] for t, c in cnt_en_lc.most_common(25)]
    top_de = [[t, int(c)] for t, c in cnt_de_lc.most_common(25)]

    block = {
        "rows": rows,
        "unique_ids": int(df["id"].nunique()),
        "duplicate_ids": int(rows - df["id"].nunique()),
        "rows_degenerate": int(deg.sum()),
        "rows_quote_only_sentence": int(quote_only.sum()),
        "rows_excl_degenerate": int(keep.sum()),
        "shards": len(split_files(split)),
        "on_disk_mb": r(sum(p.stat().st_size for p in split_files(split)) / 1e6, 1),
        "tokens": {
            "en_total": tok_en_total,
            "de_total": tok_de_total,
            "en_total_excl_degenerate": tok_en_clean,
            "de_total_excl_degenerate": tok_de_clean,
            "en_mean_per_utterance": frac(tok_en_total, rows),
            "de_mean_per_utterance": frac(tok_de_total, rows),
        },
        "vocab": vocab,
        "speakers": {"unique_client_ids": int(spk_counts.size), "utterances_per_speaker": utt_per_speaker},
        "lengths": lengths,
        "ratio_de_en": ratio,
        "casing_punct": casing,
        "duplicates": duplicates,
        "umlauts": umlauts,
        "oov": oov,
        "top25_en": top_en,
        "top25_de": top_de,
        "degenerate_examples": [
            {"id": str(i), "client_id": str(c), "sentence": str(s), "translation": str(t)}
            for i, c, s, t in df.loc[deg, ["id", "client_id", "sentence", "translation"]]
            .head(5)
            .itertuples(index=False, name=None)
        ],
    }
    return block, set(cnt_en_lc.keys())


# --------------------------------------------------------------------------
# audio analysis (sampled)
# --------------------------------------------------------------------------
def build_audio_index(split: str):
    files = []
    for p in split_files(split):
        md = pq.ParquetFile(p).metadata
        rgs = [(i, md.row_group(i).num_rows) for i in range(md.num_row_groups)]
        files.append({"path": str(p), "n_rows": md.num_rows, "rgs": rgs})
    return files


def allocate(n_total: int, sizes: dict, floor: int) -> dict:
    """Disproportionate stratified allocation: proportional, with a per-split floor."""
    total = sum(sizes.values())
    raw = {k: n_total * v / total for k, v in sizes.items()}
    alloc = {k: max(floor, int(round(raw[k]))) for k in sizes}
    diff = n_total - sum(alloc.values())
    alloc["train"] += diff  # largest stratum absorbs rounding residuals
    return alloc


def sample_audio(split: str, n: int, rng: np.random.Generator):
    files = build_audio_index(split)
    sizes = [f["n_rows"] for f in files]
    total = sum(sizes)

    idx = rng.integers(0, total, size=n)  # with replacement, over the clip stream
    starts = np.concatenate([[0], np.cumsum(sizes)])
    fidx = np.searchsorted(starts, idx, side="right") - 1
    local = idx - starts[fidx]

    rg_end = {i: np.cumsum([c for _, c in f["rgs"]]) for i, f in enumerate(files)}

    order = np.lexsort((local, fidx))
    handles = {}
    records = []
    rg_of = {int(p): int(np.searchsorted(rg_end[int(fidx[p])], local[p], side="right")) for p in order}
    keys = sorted({(int(fidx[p]), rg_of[int(p)]) for p in order})
    by_key = collections.defaultdict(list)
    for p in order:
        by_key[(int(fidx[p]), rg_of[int(p)])].append(int(p))

    for (f_i, rg_i) in keys:
        if f_i not in handles:
            handles[f_i] = pq.ParquetFile(files[f_i]["path"])
        tbl = handles[f_i].read_row_group(rg_i, columns=["audio", "id"])
        rg_first_row = int(rg_end[f_i][rg_i - 1]) if rg_i > 0 else 0
        audio_col = tbl.column("audio")
        id_col = tbl.column("id")
        for p in by_key[(f_i, rg_i)]:
            inner = int(local[p] - rg_first_row)
            cellv = audio_col[inner]
            b = cellv["bytes"].as_py() if (cellv is not None and cellv.is_valid) else None
            records.append(
                {
                    "split": split,
                    "id": id_col[inner].as_py(),
                    "row_group": rg_i,
                    "mp3_bytes": len(b) if b else 0,
                    "bytes": b,
                }
            )
        del tbl, audio_col
    for h in handles.values():
        h.close()
    return records


def audio_stats(records: list, rows_total: int) -> dict:
    durations, srs, chans, nbytes = [], [], [], []
    errors = []
    for rec in records:
        b = rec.pop("bytes", None)
        if not b:
            errors.append({"id": rec["id"], "error": "empty audio bytes"})
            continue
        try:
            data, sr = sf.read(io.BytesIO(b))
        except Exception as exc:  # noqa: BLE001
            errors.append({"id": rec["id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        frames = int(data.shape[0])
        ch = 1 if data.ndim == 1 else int(data.shape[1])
        durations.append(frames / float(sr))
        srs.append(int(sr))
        chans.append(ch)
        nbytes.append(rec["mp3_bytes"])

    dur = np.asarray(durations, dtype=float)
    nb = np.asarray(nbytes, dtype=float)
    n = int(dur.size)
    mean_d = float(dur.mean()) if n else None
    sd_d = float(dur.std(ddof=1)) if n > 1 else None
    ci = 1.96 * sd_d / math.sqrt(n) if (n > 1 and sd_d is not None) else None

    est_hours = (mean_d * rows_total / 3600.0) if mean_d is not None else None
    est_ci = (ci * rows_total / 3600.0) if ci is not None else None

    return {
        "_durations": [float(x) for x in durations],
        "clips_decoded": n,
        "decode_errors": len(errors),
        "decode_error_examples": errors[:5],
        "sample_rates": {str(k): int(v) for k, v in sorted(collections.Counter(srs).items())},
        "channels": {str(k): int(v) for k, v in sorted(collections.Counter(chans).items())},
        "duration_sec": summarize(durations),
        "sampled_total_duration_sec": r(float(dur.sum())) if n else None,
        "mean_duration_sec": r(mean_d),
        "mean_duration_ci95_sec": r(ci),
        "mp3_bytes": {
            "mean": r(nb.mean()) if n else None,
            "median": r(np.percentile(nb, 50)) if n else None,
            "sd": r(nb.std(ddof=1)) if n > 1 else None,
        },
        "rows_in_split": int(rows_total),
        "estimated_total_hours": r(est_hours, 3),
        "estimated_total_hours_ci95": r(est_ci, 3),
        "sampled_coverage_of_split": frac(n, rows_total),
    }


def histogram(durations, buckets):
    a = np.asarray(durations, dtype=float)
    n = a.size
    out = []
    for label, lo, hi in buckets:
        if hi is None:
            cnt = int((a >= lo).sum())
        elif lo == 0:
            cnt = int((a < hi).sum())
        else:
            cnt = int(((a >= lo) & (a < hi)).sum())
        out.append({"bucket": label, "count": cnt, "pct": frac(cnt, n)})
    return out


BUCKETS = [
    ("0-3 s", 0.0, 3.0),
    ("3-6 s", 3.0, 6.0),
    ("6-10 s", 6.0, 10.0),
    ("10-20 s", 10.0, 20.0),
    (">20 s", 20.0, None),
]


# --------------------------------------------------------------------------
# markdown rendering (all numbers pulled from the JSON object)
# --------------------------------------------------------------------------
def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.{nd}f}"


def pct(x, nd=2):
    if x is None:
        return "-"
    return f"{100.0 * x:,.{nd}f}%"


def cell(s, maxlen=90):
    t = str(s).replace("|", "\\|").replace("\n", " ")
    if len(t) > maxlen:
        t = t[: maxlen - 3] + "..."
    return t


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def punct_label(ch):
    if ch == "|":
        return "`\\|` (pipe)"
    if ch == "`":
        return "backtick"
    if ch == " ":
        return "space"
    return f"`{ch}`"


def render_md(J: dict) -> str:
    m = J["meta"]
    S = J["splits"]
    A = J["audio"]
    L = []
    add = L.append

    add("# CoVoST 2 en-de: dataset statistics")
    add("")
    add(f"Generated by `scripts/analyze_corpus.py` on {m['generated_utc']} "
        f"(Python {m['python']}, pandas {m['versions']['pandas']}, "
        f"numpy {m['versions']['numpy']}, pyarrow {m['versions']['pyarrow']}, "
        f"soundfile {m['versions']['soundfile']}).")
    add("")
    add(f"Corpus root: `{m['corpus_root']}` "
        f"({fmt(m['parquet_files'])} parquet shards, {fmt(m['on_disk_gb'])} GB on disk). "
        "Every number below is computed from the parquet files by that script and also "
        "stored in `data/analysis/corpus_stats.json`; the markdown only rounds the JSON "
        "values for display. No row filtering is applied to the row counts.")
    add("")

    add("## 1. Conventions and definitions")
    add("")
    add(md_table(["Term", "Definition"], [[f"**{k}**", v] for k, v in J["definitions"].items()]))
    add("")

    add("## 2. Split sizes")
    add("")
    add(md_table(
        ["Split", "Rows", "Unique ids", "Unique speakers", "Degenerate rows", "Rows excl. degenerate", "Shards", "On disk (MB)"],
        [[sp, fmt(S[sp]["rows"]), fmt(S[sp]["unique_ids"]), fmt(S[sp]["speakers"]["unique_client_ids"]),
          fmt(S[sp]["rows_degenerate"]), fmt(S[sp]["rows_excl_degenerate"]), fmt(S[sp]["shards"]),
          fmt(S[sp]["on_disk_mb"], 1)] for sp in SPLITS] +
        [["**total**", fmt(sum(S[s]["rows"] for s in SPLITS)), fmt(sum(S[s]["unique_ids"] for s in SPLITS)),
          fmt(sum(S[s]["speakers"]["unique_client_ids"] for s in SPLITS)),
          fmt(sum(S[s]["rows_degenerate"] for s in SPLITS)),
          fmt(sum(S[s]["rows_excl_degenerate"] for s in SPLITS)),
          fmt(sum(S[s]["shards"] for s in SPLITS)), fmt(sum(S[s]["on_disk_mb"] for s in SPLITS), 1)]]
    ))
    add("")
    add(f"Degenerate rows (empty `translation` after strip, or empty `sentence` after strip): "
        + ", ".join(f"{sp} {fmt(S[sp]['rows_degenerate'])}" for sp in SPLITS)
        + f" (total {fmt(sum(S[s]['rows_degenerate'] for s in SPLITS))}). Rows whose sentence is only "
        f"quote characters, e.g. `\"\"` or `\" \"`: "
        + ", ".join(f"{sp} {fmt(S[sp]['rows_quote_only_sentence'])}" for sp in SPLITS)
        + ". They are **kept** in every `all_rows` figure and removed only in the columns "
        "explicitly labelled `excl. degenerate`.")
    add("")

    add("## 3. Speakers and utterances per speaker")
    add("")
    rows = []
    for sp in SPLITS:
        u = S[sp]["speakers"]["utterances_per_speaker"]
        rows.append([sp, fmt(S[sp]["speakers"]["unique_client_ids"]), fmt(u["mean"]), fmt(u["median"]),
                     fmt(u["p95"]), fmt(u["max"]), fmt(u["speakers_with_1_utterance"])])
    add(md_table(["Split", "Speakers", "Mean utt/speaker", "Median", "p95", "Max", "Speakers with 1 utt"], rows))
    add("")

    add("## 4. Tokens and vocabulary")
    add("")
    rows = []
    for sp in SPLITS:
        v = S[sp]["vocab"]
        t = S[sp]["tokens"]
        rows.append([
            sp, fmt(t["en_total"]), fmt(t["de_total"]),
            fmt(v["en_case_sensitive"]["all_rows"]["types"]),
            fmt(v["en_lowercased"]["all_rows"]["types"]),
            fmt(v["en_case_sensitive"]["all_rows"]["type_token_ratio"], 4),
            fmt(v["en_lowercased"]["all_rows"]["type_token_ratio"], 4),
            fmt(v["de_case_sensitive"]["all_rows"]["types"]),
            fmt(v["de_lowercased"]["all_rows"]["types"]),
        ])
    add(md_table(["Split", "EN tokens", "DE tokens", "EN types (cs)", "EN types (lc)",
                  "EN TTR (cs)", "EN TTR (lc)", "DE types (cs)", "DE types (lc)"], rows))
    add("")
    add("Excluding degenerate rows (type counts and TTR only change for the degenerate token itself):")
    add("")
    rows = []
    for sp in SPLITS:
        v = S[sp]["vocab"]
        rows.append([sp,
                     fmt(v["en_lowercased"]["excl_degenerate"]["types"]),
                     fmt(v["en_lowercased"]["excl_degenerate"]["tokens"]),
                     fmt(v["en_lowercased"]["excl_degenerate"]["type_token_ratio"], 4),
                     fmt(v["de_lowercased"]["excl_degenerate"]["types"]),
                     fmt(v["de_lowercased"]["excl_degenerate"]["tokens"])])
    add(md_table(["Split", "EN types (lc)", "EN tokens", "EN TTR (lc)", "DE types (lc)", "DE tokens"], rows))
    add("")

    add("## 5. Out-of-vocabulary rate (validation and test vs train)")
    add("")
    rows = []
    for sp in ("validation", "test"):
        o = S[sp]["oov"]
        rows.append([sp,
                     fmt(o["reference_vocab_size"]),
                     fmt(o["all_rows"]["tokens_scored"]),
                     fmt(o["all_rows"]["oov_tokens"]),
                     pct(o["all_rows"]["oov_token_rate"], 3),
                     fmt(o["all_rows"]["sentences_scored"]),
                     fmt(o["all_rows"]["oov_sentences"]),
                     pct(o["all_rows"]["oov_sentence_rate"], 3)])
    add(md_table(["Split", "Train vocab (lc)", "Tokens scored", "OOV tokens", "Token OOV rate",
                  "Sentences scored", "OOV sentences", "Sentence OOV rate"], rows))
    add("")
    add("Most frequent OOV types:")
    add("")
    rows = []
    for sp in ("validation", "test"):
        for tok, c in S[sp]["oov"]["all_rows"]["top10_oov_types"][:10]:
            rows.append([sp, f"`{cell(tok, 40)}`", fmt(c)])
    add(md_table(["Split", "OOV token", "Count"], rows))
    add("")

    add("## 6. Sentence length")
    add("")
    rows = []
    for sp in SPLITS:
        ln = S[sp]["lengths"]
        rows.append([sp,
                     fmt(ln["en_tokens"]["all_rows"]["mean"]), fmt(ln["en_tokens"]["all_rows"]["median"]),
                     fmt(ln["en_tokens"]["all_rows"]["p95"]), fmt(ln["en_tokens"]["all_rows"]["max"]),
                     fmt(ln["de_tokens"]["all_rows"]["mean"]), fmt(ln["de_tokens"]["all_rows"]["median"]),
                     fmt(ln["de_tokens"]["all_rows"]["p95"]), fmt(ln["de_tokens"]["all_rows"]["max"])])
    add(md_table(["Split", "EN tok mean", "EN tok median", "EN tok p95", "EN tok max",
                  "DE tok mean", "DE tok median", "DE tok p95", "DE tok max"], rows))
    add("")
    add("In characters (stripped string length, Unicode code points):")
    add("")
    rows = []
    for sp in SPLITS:
        ln = S[sp]["lengths"]
        rows.append([sp,
                     fmt(ln["en_chars"]["all_rows"]["mean"]), fmt(ln["en_chars"]["all_rows"]["median"]),
                     fmt(ln["en_chars"]["all_rows"]["p95"]), fmt(ln["en_chars"]["all_rows"]["max"]),
                     fmt(ln["de_chars"]["all_rows"]["mean"]), fmt(ln["de_chars"]["all_rows"]["median"]),
                     fmt(ln["de_chars"]["all_rows"]["p95"]), fmt(ln["de_chars"]["all_rows"]["max"])])
    add(md_table(["Split", "EN char mean", "EN char median", "EN char p95", "EN char max",
                  "DE char mean", "DE char median", "DE char p95", "DE char max"], rows))
    add("")

    add("## 7. DE/EN token-length ratio (per utterance)")
    add("")
    rows = []
    for sp in SPLITS:
        rr = S[sp]["ratio_de_en"]["all_rows"]
        rows.append([sp, fmt(rr["mean"], 4), fmt(rr["median"], 4), fmt(rr["p5"], 4), fmt(rr["p95"], 4),
                     fmt(rr["n"]), fmt(rr["utterances_undefined_zero_en_tokens"])])
    add(md_table(["Split", "Mean", "Median", "p5", "p95", "Utterances used", "Undefined (EN tokens = 0)"], rows))
    add("")
    add("Excluding degenerate rows:")
    add("")
    rows = []
    for sp in SPLITS:
        rr = S[sp]["ratio_de_en"]["excl_degenerate"]
        rows.append([sp, fmt(rr["mean"], 4), fmt(rr["median"], 4), fmt(rr["p5"], 4), fmt(rr["p95"], 4), fmt(rr["n"])])
    add(md_table(["Split", "Mean", "Median", "p5", "p95", "Utterances used"], rows))
    add("")

    add("## 8. Punctuation, digits and casing (English side unless stated)")
    add("")
    n_rows_avail = max(len(S[sp]["casing_punct"]["en_punctuation"]["top20"]) for sp in SPLITS)
    rows = []
    for sp in SPLITS:
        c = S[sp]["casing_punct"]
        rows.append([sp, pct(c["ends_with_period"]), pct(c["ends_with_exclamation"]),
                     pct(c["ends_with_question"]), pct(c["ends_with_any_terminal_punct"]),
                     pct(c["contains_digit"]), pct(c["contains_apostrophe"]), pct(c["fully_lowercase"])])
    add(md_table(["Split", "Ends with `.`", "Ends with `!`", "Ends with `?`", "Ends with any of `.!?`",
                  "Contains a digit", "Contains `'`", "Fully lowercase"], rows))
    add("")
    add("Rows containing at least one digit character: " + ", ".join(
        f"{sp} {fmt(S[sp]['casing_punct']['rows_containing_digit'])}" for sp in SPLITS)
        + " (the transcripts are fully verbalised numbers; the `Contains a digit` column above is "
          "therefore exactly zero, not a rounding artefact).")
    add("")
    add(f"Most frequent punctuation characters (share of all punctuation characters; "
        f"{fmt(n_rows_avail)} distinct punctuation characters occur):")
    add("")
    out = ["| Rank | " + " | ".join(f"{sp}: EN punct" for sp in SPLITS) + " |",
           "|" + "|".join(["---"] * (1 + len(SPLITS))) + "|"]
    for i in range(n_rows_avail):
        cells = [fmt(i + 1)]
        for sp in SPLITS:
            p = S[sp]["casing_punct"]["en_punctuation"]
            if i < len(p["top20"]):
                ch, n = p["top20"][i]
                cells.append(f"{punct_label(ch)} {fmt(n)} ({pct(n / p['total_punctuation_chars'], 2)})")
            else:
                cells.append("-")
        out.append("| " + " | ".join(cells) + " |")
    add("\n".join(out))
    add("")
    add("German-side top 10 punctuation characters:")
    add("")
    rows = []
    for i in range(10):
        row = [fmt(i + 1)]
        for sp in SPLITS:
            p = S[sp]["casing_punct"]["de_punctuation"]
            if i < len(p["top20"]):
                ch, n = p["top20"][i]
                row.append(f"{punct_label(ch)} {fmt(n)}")
            else:
                row.append("-")
        rows.append(row)
    add(md_table(["Rank"] + [f"{sp} DE" for sp in SPLITS], rows))
    add("")

    add("## 9. Most frequent tokens (lowercased, all rows)")
    add("")
    header = ["Rank"]
    for sp in SPLITS:
        header += [f"{sp} EN", f"{sp} DE"]
    rows = []
    for i in range(25):
        row = [fmt(i + 1)]
        for sp in SPLITS:
            for key in ("top25_en", "top25_de"):
                lst = S[sp][key]
                row.append(f"`{cell(lst[i][0], 30)}` {fmt(lst[i][1])}" if i < len(lst) else "-")
        rows.append(row)
    add(md_table(header, rows))
    add("")

    add("## 10. Duplicate analysis")
    add("")
    rows = []
    for sp in SPLITS:
        d = S[sp]["duplicates"]["all_rows"]
        rows.append([sp, fmt(d["en_sentences_total"]), fmt(d["en_sentences_distinct"]),
                     fmt(d["en_sentences_repeated_types"]), fmt(d["en_sentences_redundant_rows"]),
                     fmt(d["en_max_repeat_count"]), fmt(d["en_de_pairs_total"]),
                     fmt(d["en_de_pairs_distinct"]), fmt(d["en_de_pairs_redundant_rows"]),
                     fmt(d["en_de_max_repeat_count"])])
    add(md_table(["Split", "EN utts", "EN distinct", "EN repeated types", "EN redundant rows",
                  "EN max repeat", "Pairs", "Pairs distinct", "Pair redundant rows", "Pair max repeat"], rows))
    add("")

    add("## 11. Character set sanity (German side)")
    add("")
    rows = []
    for sp in SPLITS:
        u = S[sp]["umlauts"]
        rows.append([sp, fmt(u["utterances_containing_umlaut_or_eszett"]), pct(u["fraction_utterances"]),
                     fmt(u["char_counts"].get("ä", 0)), fmt(u["char_counts"].get("ö", 0)),
                     fmt(u["char_counts"].get("ü", 0)), fmt(u["char_counts"].get("ß", 0)),
                     fmt(u["char_counts"].get("Ä", 0)), fmt(u["char_counts"].get("Ö", 0)),
                     fmt(u["char_counts"].get("Ü", 0)), "yes" if u["all_present"] else "no"])
    add(md_table(["Split", "Utts with ä/ö/ü/ß", "Fraction", "ä", "ö", "ü", "ß", "Ä", "Ö", "Ü", "All present"], rows))
    add("")

    add("## 12. Aligned sentence pairs (5 evenly spaced test-split rows)")
    add("")
    rows = [[fmt(i + 1), f"`{cell(p['id'], 40)}`", cell(p["en"], 110), cell(p["de"], 110)]
            for i, p in enumerate(J["samples"]["aligned_pairs"])]
    add(md_table(["#", "id", "English", "German"], rows))
    add("")

    add("## 13. Audio (decoded sample)")
    add("")
    add(f"Sampling: {fmt(A['method']['n_total'])} clips, stratified by split with allocation "
        + ", ".join(f"{sp} {fmt(A['allocation'][sp])}" for sp in SPLITS)
        + f" (proportional allocation raised to a per-split floor of {fmt(A['method']['floor_per_split'])}), "
        f"drawn with replacement over the clip stream using numpy default_rng(seed={A['method']['seed']}). "
        f"{fmt(A['method']['clips_scored_total'])} clips decoded successfully, "
        f"{fmt(A['method']['decode_errors_total'])} failed to decode.")
    add("")
    rows = []
    for sp in SPLITS:
        a = A["per_split"][sp]
        rows.append([sp, fmt(a["clips_decoded"]), fmt(a["mean_duration_sec"], 3), fmt(a["median_duration_sec"], 3),
                     fmt(a["p95_duration_sec"], 3), fmt(a["total_sampled_duration_sec"], 1),
                     fmt(a["mp3_bytes"]["mean"], 0), pct(a["sampled_coverage_of_split"], 2),
                     fmt(a["rows_in_split"]), fmt(a["estimated_total_hours"], 2),
                     fmt(a["estimated_total_hours_ci95"], 2)])
    add(md_table(["Split", "Clips decoded", "Mean dur (s)", "Median dur (s)", "p95 dur (s)",
                  "Sampled total (s)", "Mean MP3 bytes", "Coverage of split", "Rows in split",
                  "Est. total hours", "95% CI (h)"], rows))
    add("")
    add(f"Estimated corpus total: **{fmt(A['estimated_total_hours'], 2)} h** "
        f"(sum of the three per-split estimates; 95% CI combines the split CIs in quadrature: "
        f"+/- {fmt(A['estimated_total_hours_ci95_combined'], 2)} h).")
    add("")
    add("Sample rates and channel counts observed:")
    add("")
    rows = []
    for sp in SPLITS:
        a = A["per_split"][sp]
        srs = ", ".join(f"{k} Hz: {fmt(v)}" for k, v in a["sample_rates"].items())
        chs = ", ".join(f"{k} ch: {fmt(v)}" for k, v in a["channels"].items())
        rows.append([sp, srs, chs])
    add(md_table(["Split", "Sample rate distribution", "Channel distribution"], rows))
    add("")

    add("## 14. Duration histogram")
    add("")
    add("Buckets are half-open: `[0,3)`, `[3,6)`, `[6,10)`, `[10,20)`, `[20, inf)` seconds. "
        "Estimated split counts scale the sampled percentage to the split row count.")
    add("")
    header = ["Bucket"]
    for sp in SPLITS:
        header += [f"{sp} n", f"{sp} %", f"{sp} est. count"]
    header.append("pooled %")
    rows = []
    for i, (label, _, _) in enumerate(BUCKETS):
        row = [label]
        for sp in SPLITS:
            b = A["per_split"][sp]["duration_histogram"][i]
            row += [fmt(b["count"]), pct(b["pct"], 2), fmt(round(b["pct"] * A["per_split"][sp]["rows_in_split"]))]
        row.append(pct(A["histogram_pooled"][i]["pct"], 2))
        rows.append(row)
    add(md_table(header, rows))
    add("")

    add("## 15. Degenerate rows")
    add("")
    rows = [[sp, fmt(S[sp]["rows_degenerate"]), pct(S[sp]["rows_degenerate"] / S[sp]["rows"], 4),
             fmt(S[sp]["rows_quote_only_sentence"])] for sp in SPLITS]
    add(md_table(["Split", "Degenerate rows", "Fraction of split", "Quote-only sentence"], rows))
    add("")
    ex = [x for sp in SPLITS for x in S[sp]["degenerate_examples"]][:5]
    if ex:
        add(md_table(["id", "client_id", "sentence", "translation"],
                     [[f"`{cell(x['id'], 40)}`", f"`{cell(x['client_id'], 40)}`", cell(x["sentence"], 20),
                       repr(x["translation"])] for x in ex]))
        add("")

    add("## 16. Reproduction")
    add("")
    add("```")
    add('$env:PYTHONIOENCODING="utf-8"')
    add(r".\.venv\Scripts\python.exe scripts\analyze_corpus.py")
    add("```")
    add("")
    add(f"Wall-clock runtime of the run that produced these numbers: {fmt(m['elapsed_sec'], 1)} s. "
        "The script is idempotent: it only reads `data/covost2_en_de` and overwrites "
        "`data/analysis/corpus_stats.json` and `docs/analysis/dataset_stats.md`.")
    add("")
    return "\n".join(L)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    if not CORPUS.exists():
        print(f"ERROR: corpus not found at {CORPUS}", file=sys.stderr)
        return 2

    parquet_files = [p for sp in SPLITS for p in split_files(sp)]
    if not parquet_files:
        print("ERROR: no parquet shards found", file=sys.stderr)
        return 2

    definitions = collections.OrderedDict([
        ("unit of analysis",
         "One row = one utterance: a single English transcript segment with its German "
         "translation and its MP3 clip. Rows are never aggregated before counting."),
        ("token",
         "Whitespace token: `text.strip().split()`. Punctuation stays attached to the word "
         "(`hello,` is a token distinct from `hello`); no normalisation, no stemming."),
        ("lowercased token",
         "Token with Python `str.lower()` applied before counting types."),
        ("vocabulary (type count)",
         "Number of distinct tokens. `cs` = case-sensitive, `lc` = lowercased."),
        ("type/token ratio (TTR)",
         "distinct types / total tokens, reported per split (not per utterance)."),
        ("OOV token rate",
         "Fraction of validation/test tokens (lowercased) whose lowercase form does not occur "
         "in the train `sentence` vocabulary (lowercased)."),
        ("OOV sentence rate",
         "Fraction of validation/test sentences containing at least one OOV token."),
        ("characters",
         "Number of Unicode code points in the stripped utterance (`len(text.strip())`)."),
        ("DE/EN token-length ratio",
         "Per utterance, DE tokens / EN tokens; undefined when the EN side has zero tokens."),
        ("fully lowercase",
         "Fraction of utterances where the raw string equals `str.lower()` of itself."),
        ("repeated EN sentence",
         "An utterance whose `sentence` string also occurs in another row of the same split."),
        ("repeated EN-DE pair",
         "An utterance whose (sentence, translation) pair also occurs in another row of the same split."),
        ("percentiles",
         "Linear interpolation (numpy `linear`, Hyndman-Fan type 7) over the relevant unit "
         "(utterances for lengths/ratios, clips for durations, speakers for utterances/speaker)."),
        ("duration",
         "Decoded duration in seconds from `soundfile.read` on the parquet MP3 bytes: "
         "frames / sample rate. Not the container header duration."),
        ("estimated total hours",
         "mean decoded duration of the split's audio sample x number of rows in the split / 3600. "
         "CI95 = 1.96 x sd / sqrt(n) x rows / 3600 (normal approximation, no finite-population correction)."),
        ("duration buckets",
         "Half-open intervals in seconds: [0,3), [3,6), [6,10), [10,20), [20, inf)."),
        ("audio sample",
         "Row indices drawn uniformly with replacement over the split's concatenated clip stream, "
         "so a clip can be drawn more than once; duplicates are counted but not de-duplicated."),
        ("degenerate row",
         "A row with an empty German `translation` after strip, or an empty English `sentence` "
         "after strip. In this corpus both such rows also carry a quote-only placeholder source "
         "(the literal `\"\"` in test and the literal `\" \"` in train). Kept in every `all_rows` "
         "statistic; removed only in statistics labelled `excl. degenerate`."),
    ])

    splits = {}
    train_vocab_lc = None
    for sp in SPLITS:
        block, vocab_lc = analyze_text(sp, train_vocab_lc if sp != "train" else None)
        splits[sp] = block
        if sp == "train":
            train_vocab_lc = vocab_lc
        log(f"{sp}: rows={block['rows']:,} tokens_en={block['tokens']['en_total']:,} "
            f"vocab_lc={block['vocab']['en_lowercased']['all_rows']['types']:,}")

    # ---- aligned pair sample -------------------------------------------
    test_df = load_text("test")
    n_test = len(test_df)
    pick = [int(n_test * (i + 1) / 6) for i in range(5)]
    aligned = [
        {"split": "test", "row_index": int(i), "id": str(test_df.at[i, "id"]),
         "en": str(test_df.at[i, "sentence"]), "de": str(test_df.at[i, "translation"])}
        for i in pick
    ]
    del test_df

    # ---- audio ---------------------------------------------------------
    log("audio sampling")
    sizes = {sp: splits[sp]["rows"] for sp in SPLITS}
    alloc = allocate(N_AUDIO, sizes, MIN_AUDIO_PER_SPLIT)
    rng = np.random.default_rng(SEED)

    per_split_audio = {}
    durations_by_split = {}
    errors_total = 0
    scored_total = 0
    for sp in SPLITS:
        recs = sample_audio(sp, alloc[sp], rng)
        n_distinct = len({(r["row_group"], r["id"]) for r in recs})
        a = audio_stats(recs, sizes[sp])
        durs = a.pop("_durations")
        durations_by_split[sp] = durs
        errors_total += a["decode_errors"]
        scored_total += a["clips_decoded"]
        per_split_audio[sp] = {
            "clips_requested": alloc[sp],
            "clips_distinct": n_distinct,
            "duplicate_draws": alloc[sp] - n_distinct,
            "clips_decoded": a["clips_decoded"],
            "decode_errors": a["decode_errors"],
            "decode_error_examples": a["decode_error_examples"],
            "sample_rates": a["sample_rates"],
            "channels": a["channels"],
            "duration_sec": a["duration_sec"],
            "mean_duration_sec": a["mean_duration_sec"],
            "median_duration_sec": a["duration_sec"]["median"],
            "p95_duration_sec": a["duration_sec"]["p95"],
            "total_sampled_duration_sec": a["sampled_total_duration_sec"],
            "mean_duration_ci95_sec": a["mean_duration_ci95_sec"],
            "mp3_bytes": a["mp3_bytes"],
            "rows_in_split": a["rows_in_split"],
            "sampled_coverage_of_split": a["sampled_coverage_of_split"],
            "estimated_total_hours": a["estimated_total_hours"],
            "estimated_total_hours_ci95": a["estimated_total_hours_ci95"],
            "duration_histogram": histogram(durs, BUCKETS),
        }
        log(f"audio {sp}: n={a['clips_decoded']} mean={a['mean_duration_sec']:.3f}s "
            f"est_hours={a['estimated_total_hours']:.2f}")

    pooled = [d for sp in SPLITS for d in durations_by_split[sp]]
    est_hours_total = sum(per_split_audio[sp]["estimated_total_hours"] for sp in SPLITS)
    est_ci_total = math.sqrt(sum(per_split_audio[sp]["estimated_total_hours_ci95"] ** 2 for sp in SPLITS))

    audio = {
        "method": {
            "n_total": N_AUDIO,
            "seed": SEED,
            "floor_per_split": MIN_AUDIO_PER_SPLIT,
            "allocation": alloc,
            "draw": "numpy default_rng(13).integers(0, rows_in_split, size=n), with replacement over the clip stream",
            "decoder": "soundfile.read on the parquet `audio.bytes` field, one full decode per draw",
            "clips_scored_total": scored_total,
            "decode_errors_total": errors_total,
            "pooled_clips": len(pooled),
        },
        "allocation": alloc,
        "per_split": per_split_audio,
        "pooled_duration_sec": summarize(pooled),
        "pooled_total_sampled_duration_sec": r(float(sum(pooled))),
        "histogram_pooled": histogram(pooled, BUCKETS),
        "estimated_total_hours": r(est_hours_total, 3),
        "estimated_total_hours_ci95_combined": r(est_ci_total, 3),
    }

    meta = {
        "script": "scripts/analyze_corpus.py",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "corpus_root": str(CORPUS.relative_to(ROOT)).replace("\\", "/"),
        "parquet_files": len(parquet_files),
        "on_disk_gb": r(sum(p.stat().st_size for p in parquet_files) / 1e9, 3),
        "python": sys.version.split()[0],
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "soundfile": sf.__version__,
        },
        "seed_audio": SEED,
        "row_counts": {sp: splits[sp]["rows"] for sp in SPLITS},
        "row_counts_total": sum(splits[sp]["rows"] for sp in SPLITS),
        "degenerate_rows_total": sum(splits[sp]["rows_degenerate"] for sp in SPLITS),
        "filters_applied": "none: row counts are raw parquet row counts",
    }

    J = {
        "meta": meta,
        "definitions": definitions,
        "splits": splits,
        "samples": {"aligned_pairs": aligned},
        "audio": audio,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    meta["elapsed_sec"] = r(time.time() - T0, 1)

    OUT_JSON.write_text(json.dumps(J, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_md(J), encoding="utf-8")

    # ---- console summary ------------------------------------------------
    print("")
    print("CoVoST 2 en-de corpus profile")
    print("-" * 78)
    print(f"{'split':<12}{'rows':>9}{'EN tokens':>12}{'EN vocab(lc)':>14}{'mean dur(s)':>13}{'est hours':>11}")
    for sp in SPLITS:
        print(f"{sp:<12}{splits[sp]['rows']:>9,}{splits[sp]['tokens']['en_total']:>12,}"
              f"{splits[sp]['vocab']['en_lowercased']['all_rows']['types']:>14,}"
              f"{per_split_audio[sp]['mean_duration_sec']:>13.3f}{per_split_audio[sp]['estimated_total_hours']:>11.2f}")
    print("-" * 78)
    print(f"total rows {meta['row_counts_total']:,} | degenerate {meta['degenerate_rows_total']} | "
          f"est total {audio['estimated_total_hours']:.2f} h +/- {audio['estimated_total_hours_ci95_combined']:.2f}")
    for sp in ("validation", "test"):
        o = splits[sp]["oov"]["all_rows"]
        print(f"{sp} OOV: {100 * o['oov_token_rate']:.3f}% of tokens, {100 * o['oov_sentence_rate']:.2f}% of sentences")
    print(f"runtime {meta['elapsed_sec']:.1f}s")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"wrote {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
