"""Translate English sentences to German and score the output.

Two modes, which is the point of the experiment:
    --source gold    translate the reference English transcripts (translation-only upper bound)
    --source hyp     translate the recogniser's hypotheses (full cascade)

Usage
    python scripts/translate_eval.py --split validation --limit 300 --source gold
    python scripts/translate_eval.py --split validation --limit 300 --source hyp \
        --hyp experiments/decode_validation_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.eval import bleu, chrf, corpus_wer  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import normalise_de, normalise_en, tokenise_en  # noqa: E402
from src.translate import TranslationDecoder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--source", choices=["gold", "hyp"], default="gold")
    ap.add_argument("--hyp", default=None, help="decode_*.json when --source hyp")
    ap.add_argument("--model", default="data/processed/model")
    ap.add_argument("--lm-weight", type=float, default=0.1)
    ap.add_argument("--null-penalty", type=float, default=-4.0)
    ap.add_argument("--beam", type=int, default=20)
    args = ap.parse_args()

    common.set_seed(13)
    mdir = common.ROOT / args.model
    table = json.loads((mdir / "table.json").read_text(encoding="utf-8"))
    lm = NgramLM.from_dict(json.loads((mdir / "de_lm.json").read_text(encoding="utf-8")))
    dec = TranslationDecoder(table, lm, beam=args.beam, lm_weight=args.lm_weight,
                             null_penalty=args.null_penalty)

    rows = []
    with open(common.PROCESSED / "feats" / args.split / "manifest.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= args.limit:
                break

    hyp_map = {}
    if args.source == "hyp":
        if not args.hyp:
            raise SystemExit("--source hyp requires --hyp")
        data = common.load_json(common.ROOT / args.hyp)
        hyp_map = {u["id"]: u["hyp"] for u in data["utterances"]}

    refs, outs, ids, speakers = [], [], [], []
    t0 = time.time()
    for r in rows:
        if args.source == "gold":
            source = tokenise_en(r["sentence"])
        else:
            source = hyp_map.get(r["id"], "").split()
        out = dec.translate(source)
        outs.append(" ".join(out["words"]))
        refs.append(normalise_de(r["translation"]))
        ids.append(r["id"])
        speakers.append(r["client_id"])

    result = {
        "split": args.split, "source": args.source, "n": len(rows),
        "params": {"lm_weight": args.lm_weight, "null_penalty": args.null_penalty,
                    "beam": args.beam, "model": args.model},
        "bleu": bleu(outs, refs), "chrf": chrf(outs, refs),
        "mean_target_len": round(sum(len(o.split()) for o in outs) / max(1, len(outs)), 2),
        "mean_ref_len": round(sum(len(r.split()) for r in refs) / max(1, len(refs)), 2),
        "wall_seconds": round(time.time() - t0, 1),
        "utterances": [{"id": i, "client_id": s, "ref": r, "hyp": h}
                       for i, s, r, h in zip(ids, speakers, refs, outs)],
    }
    path = common.EXPERIMENTS / f"translate_{args.split}_{args.source}.json"
    common.save_json(path, result)
    print(f"BLEU {result['bleu']:.2f}  chrF {result['chrf']:.2f}  "
          f"len {result['mean_target_len']} vs ref {result['mean_ref_len']}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
