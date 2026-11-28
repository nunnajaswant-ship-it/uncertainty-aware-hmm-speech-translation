"""The reliability ablation grid.

For each utterance:
    1. decode with the fixed acoustic scale (baseline),
    2. force-align that hypothesis, run forward-backward, and take the normalised state
       entropy per frame,
    3. build four weightings:
         fixed      w_t = 1                                  (baseline)
         entropy    w_t = floor + (1-floor)*(1 - H_t/H_max)**gamma
         smoothed   the same, with a first-order recursive filter (Heckmann-style)
         ra-hmm     w_t = P(reliable | X) from the product-state reliability chain
    4. re-decode with each weighting and score WER.

This is the experiment the paper is built on. The two-pass protocol is an approximation and is
labelled as such: weights are computed from the baseline hypothesis, not jointly re-estimated.

Usage
    python scripts/run_reliability.py --split validation --limit 150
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
from src.acoustic import AcousticModel, forced_alignment_state_ids  # noqa: E402
from src.decode import LexiconTree, decode  # noqa: E402
from src.eval import corpus_wer  # noqa: E402
from src.hmm import forward_backward, state_entropy  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.reliability import ReliabilityParams, frame_weights  # noqa: E402
from src.textnorm import normalise_en  # noqa: E402


def entropy_weights(h: np.ndarray, w_min: float, gamma: float) -> np.ndarray:
    """Map normalised entropy in [0,1] to a weight in [w_min, 1]."""
    hmax = max(1e-8, float(h.max())) if h.size else 1.0
    norm = np.clip(h / max(hmax, 1e-8), 0.0, 1.0)
    return w_min + (1.0 - w_min) * np.power(1.0 - norm, gamma)


def smooth(w: np.ndarray, rho: float = 0.7) -> np.ndarray:
    out = np.empty_like(w)
    acc = w[0]
    for t in range(len(w)):
        acc = rho * acc + (1.0 - rho) * w[t]
        out[t] = acc
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--model", default="data/processed/model")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--gamma", type=float, default=-10.0)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--w-min", type=float, default=0.2)
    ap.add_argument("--ramp-gamma", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--tag", default="abl")
    args = ap.parse_args()

    common.set_seed(13)
    mdir = common.ROOT / args.model
    model = AcousticModel.load(mdir / "acoustic.json")
    lexicon = json.loads((mdir / "lexicon.json").read_text(encoding="utf-8"))
    lm = NgramLM.from_dict(json.loads((mdir / "lm.json").read_text(encoding="utf-8")))
    tree = LexiconTree(lexicon, model)
    params = ReliabilityParams(kappa=args.kappa, p_unreliable=0.15,
                               self_reliable=0.95, self_unreliable=0.8)

    rows = []
    with open(common.PROCESSED / "feats" / args.split / "manifest.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= args.limit:
                break

    variants = ["fixed", "entropy", "smoothed", "ra-hmm"]
    hyps = {v: [] for v in variants}
    refs = []
    w_stats = {v: [] for v in variants}
    t0 = time.time()

    for i, r in enumerate(rows, 1):
        feats = np.load(common.ROOT / r["path"]).astype(np.float32)
        refs.append(normalise_en(r["sentence"]))

        base = decode(feats, model, tree, lm=lm, alpha=args.alpha, beta=args.beta,
                      gamma=args.gamma, beam=args.beam)
        hyps["fixed"].append(" ".join(base["words"]))
        w_stats["fixed"].append(1.0)

        phones = model.phones_for_words(base["words"], lexicon)
        if phones:
            ids = forced_alignment_state_ids(model, phones)
            full = model.emission_logprob(feats)[:, ids]
            _ll, gamma_s, _xi = forward_backward(full, model.self_log, model.next_log)
            ent = state_entropy(gamma_s)
            w_ent = entropy_weights(ent, args.w_min, args.ramp_gamma)
            w_smo = smooth(w_ent)
            try:
                w_ra = frame_weights(model, feats, ids, params)["w"]
            except Exception:
                w_ra = w_ent
        else:
            w_ent = w_smo = w_ra = np.ones(feats.shape[0])

        for name, w in (("entropy", w_ent), ("smoothed", w_smo), ("ra-hmm", w_ra)):
            out = decode(feats, model, tree, lm=lm, alpha=args.alpha, beta=args.beta,
                         gamma=args.gamma, beam=args.beam, frame_weight=w)
            hyps[name].append(" ".join(out["words"]))
            w_stats[name].append(float(np.mean(w)))

        if i % 25 == 0:
            print(f"  {i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)

    result = {"split": args.split, "n": len(rows),
              "params": {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                         "beam": args.beam, "w_min": args.w_min,
                         "ramp_gamma": args.ramp_gamma, "kappa": args.kappa},
              "variants": {}, "wall_seconds": round(time.time() - t0, 1)}
    for v in variants:
        m = corpus_wer(refs, hyps[v])
        result["variants"][v] = {"wer": m["wer"], "sub": m["sub"], "del": m["del"],
                                 "ins": m["ins"], "mean_weight": round(float(np.mean(w_stats[v])), 4)}
    result["utterances"] = [{"id": r["id"], "ref": refs[k],
                             **{v: hyps[v][k] for v in variants}}
                            for k, r in enumerate(rows)]
    path = common.EXPERIMENTS / f"reliability_{args.split}_{args.tag}.json"
    common.save_json(path, result)

    print("\nvariant    WER      mean_w")
    for v in variants:
        print(f"{v:<10} {result['variants'][v]['wer']:.4f}   {result['variants'][v]['mean_weight']}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
