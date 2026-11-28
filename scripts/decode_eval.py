"""Decode a split and score it.

Usage
    python scripts/decode_eval.py --split validation --limit 200 --alpha 1.0 --beta 0.6

Writes experiments/decode_<split>_<tag>.json with per-utterance hypotheses, WER, and the
out-of-vocabulary rate of the references.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.acoustic import AcousticModel  # noqa: E402
from src.decode import LexiconTree, decode  # noqa: E402
from src.eval import corpus_wer  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import normalise_en, tokenise_en  # noqa: E402


def read_manifest(split: str, limit: int | None) -> list[dict]:
    path = common.PROCESSED / "feats" / split / "manifest.jsonl"
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--model", default="data/processed/model")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--vocab-limit", type=int, default=0,
                    help="restrict the decoding lexicon to the N most frequent words (0 = all)")
    ap.add_argument("--only-covered", action="store_true",
                    help="keep only utterances whose reference tokens are all in the lexicon")
    args = ap.parse_args()

    common.set_seed(13)
    mdir = common.ROOT / args.model
    model = AcousticModel.load(mdir / "acoustic.json")
    lexicon = json.loads((mdir / "lexicon.json").read_text(encoding="utf-8"))
    lm = NgramLM.from_dict(json.loads((mdir / "lm.json").read_text(encoding="utf-8")))
    vocab_list = json.loads((mdir / "vocab.json").read_text(encoding="utf-8"))
    if args.vocab_limit:
        vocab_list = vocab_list[: args.vocab_limit]
    vocab = set(vocab_list)
    lexicon = {w: p for w, p in lexicon.items() if w in vocab}
    tree = LexiconTree(lexicon, model)
    print(f"lexicon restricted to {len(lexicon)} words")

    rows = read_manifest(args.split, None if args.only_covered else args.limit)
    if args.only_covered:
        kept = []
        for r in rows:
            toks = tokenise_en(r["sentence"])
            if toks and all(t in vocab for t in toks):
                kept.append(r)
            if len(kept) >= args.limit:
                break
        rows = kept
        print(f"covered utterances: {len(rows)}")
    else:
        rows = rows[: args.limit]
    t0 = time.time()
    refs, hyps, ids, speakers = [], [], [], []
    oov_tokens = total_tokens = 0
    for i, r in enumerate(rows, 1):
        feats = np.load(common.ROOT / r["path"]).astype(np.float32)
        out = decode(feats, model, tree, lm=lm, alpha=args.alpha, beta=args.beta,
                     gamma=args.gamma, beam=args.beam)
        hyp = " ".join(out["words"])
        ref = normalise_en(r["sentence"])
        refs.append(ref)
        hyps.append(hyp)
        ids.append(r["id"])
        speakers.append(r["client_id"])
        toks = tokenise_en(r["sentence"])
        total_tokens += len(toks)
        oov_tokens += sum(1 for w in toks if w not in vocab)
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)

    metrics = corpus_wer(refs, hyps)
    result = {
        "split": args.split, "tag": args.tag, "n": len(rows),
        "params": {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                   "beam": args.beam, "model": args.model},
        "wer": metrics["wer"], "sub": metrics["sub"], "del": metrics["del"],
        "ins": metrics["ins"], "n_ref": metrics["n_ref"],
        "oov_token_rate": round(oov_tokens / max(1, total_tokens), 4),
        "wall_seconds": round(time.time() - t0, 1),
        "utterances": [{"id": i, "client_id": s, "ref": r, "hyp": h}
                       for i, s, r, h in zip(ids, speakers, refs, hyps)],
    }
    path = common.EXPERIMENTS / f"decode_{args.split}_{args.tag}.json"
    common.save_json(path, result)
    print(f"\nWER {metrics['wer']:.4f}  (S {metrics['sub']} D {metrics['del']} I {metrics['ins']}"
          f" / {metrics['n_ref']})  OOV {result['oov_token_rate']:.2%}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
