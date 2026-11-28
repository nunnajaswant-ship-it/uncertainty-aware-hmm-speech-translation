"""Train the English-German alignment model and the translation table.

Steps
    1. Read parallel sentence pairs (CoVoST 2 train), normalise and filter.
    2. IBM Model 1 by EM, then the first-order HMM alignment model (Och & Ney 2003),
       initialised from the IBM1 table.
    3. Build the lexical translation table p(german | english) from Viterbi alignments.
    4. Train the German n-gram language model.
    5. Save everything plus diagnostics (coverage, fertility, symmetry agreement).

Outputs (data/processed/model/)
    alignment.json, table.json, de_lm.json, align_report.json

Usage
    python scripts/train_alignment.py --pairs 20000 --table-pairs 20000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.align import HMMAligner, symmetrise, train_ibm1  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import is_usable, tokenise_de, tokenise_en  # noqa: E402
from src.translate import build_table  # noqa: E402


def load_pairs(limit: int) -> list[tuple[list[str], list[str]]]:
    pairs = []
    for r in common.iter_split("train", limit=limit * 2, columns=["sentence", "translation"]):
        if not is_usable(r["sentence"] or "", r["translation"] or ""):
            continue
        e, f = tokenise_en(r["sentence"]), tokenise_de(r["translation"])
        if 1 <= len(e) <= 60 and 1 <= len(f) <= 60:
            pairs.append((e, f))
        if len(pairs) >= limit:
            break
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--table-pairs", type=int, default=20000)
    ap.add_argument("--ibm1-iters", type=int, default=5)
    ap.add_argument("--hmm-iters", type=int, default=5)
    ap.add_argument("--diag-pairs", type=int, default=50)
    ap.add_argument("--out", default="data/processed/model")
    args = ap.parse_args()

    common.set_seed(13)
    cfg = common.load_config()
    out = common.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pairs = load_pairs(args.pairs)
    n_src = sum(len(e) for e, _ in pairs)
    n_tgt = sum(len(f) for _, f in pairs)
    print(f"pairs: {len(pairs)}  source tokens {n_src}  target tokens {n_tgt}", flush=True)

    print("IBM1 ...", flush=True)
    t_table, ibm_hist = train_ibm1(pairs, n_iter=args.ibm1_iters)
    print(f"  loglik history: {[round(x,1) for x in ibm_hist]}", flush=True)

    print("HMM alignment ...", flush=True)
    aligner = HMMAligner(p0=float(cfg["alignment"]["p0"]))
    hmm_hist = aligner.fit(pairs, t_table, n_iter=args.hmm_iters)
    print(f"  loglik history: {[round(x,1) for x in hmm_hist]}", flush=True)

    # diagnostics on a sample
    print(f"diagnostics on {args.diag_pairs} pairs ...", flush=True)
    sample = pairs[: args.diag_pairs]
    fert = []
    agree = 0
    for e, f in sample:
        fwd = aligner.viterbi(e, f)
        bwd = aligner.viterbi(f, e)
        fert.append(len(f) / max(1, len(e)))
        inter = symmetrise(fwd, bwd, method="intersection")
        union = symmetrise(fwd, bwd, method="union")
        if inter and len(inter) / max(1, len(union)) > 0.0:
            agree += 1
    coverage = Counter()
    for e, f in pairs[:1000]:
        for w in e:
            coverage[w] += 1

    import time as _t
    print(f"diagnostics done at {_t.time()-t0:.1f}s", flush=True)
    print("translation table ...", flush=True)
    sub = pairs[: args.table_pairs]
    table = build_table(sub, align_fn=aligner.viterbi, min_prob=1e-6)
    covered = sum(1 for w in coverage if w in table)
    print(f"  table source words: {len(table)}  covered {covered}/{len(coverage)}", flush=True)

    print(f"table done at {time.time()-t0:.1f}s", flush=True)
    print("German LM ...", flush=True)
    lm = NgramLM(order=3, discount=0.75)
    lm.fit([f for _, f in pairs], min_count=1)
    print(f"  vocab {len(lm.vocab)}", flush=True)

    # save
    t_ser = [[f, e, p] for (f, e), p in t_table.items()]
    (out / "alignment.json").write_text(json.dumps({
        "t": t_ser,
        "jump_logprobs": list(map(float, aligner.jump_logprobs)),
        "jump_offset": int(aligner.jump_offset),
        "p0": float(cfg["alignment"]["p0"]),
    }), encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    (out / "de_lm.json").write_text(json.dumps(lm.to_dict(), ensure_ascii=False), encoding="utf-8")
    common.save_json(out / "align_report.json", {
        "pairs": len(pairs), "ibm1_history": ibm_hist, "hmm_history": hmm_hist,
        "table_source_words": len(table), "table_coverage": round(covered / max(1, len(coverage)), 4),
        "fertility_mean": round(sum(fert) / max(1, len(fert)), 3),
        "symmetry_agreement": round(agree / max(1, len(sample)), 3),
        "de_lm_vocab": len(lm.vocab), "wall_seconds": round(time.time() - t0, 1),
    })
    print(f"saved to {out} in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
