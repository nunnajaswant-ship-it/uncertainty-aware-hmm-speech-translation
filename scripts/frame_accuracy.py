"""Measure frame-level phone-state accuracy on a forced alignment.

For each utterance:
  - normalise the transcript and look up its phone sequence in the model lexicon;
  - build the linear phone-state lattice implied by the true transcript, with a
    leading and trailing SIL segment;
  - run a constrained Viterbi pass over that lattice to choose one state per frame;
  - compare it with the best-scoring state at that frame (argmax emission).

This is the diagnostic reported as 24.5 % against 0.8 % chance for the baseline
model. It is a correctness/diagnosis metric, not a decoding result.

Usage
    python scripts/frame_accuracy.py --model data/processed/model --split train --limit 50 --tag before
    python scripts/frame_accuracy.py --model data/processed/model_v2 --split train --limit 50 --tag after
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
from src.textnorm import tokenise_en  # noqa: E402


def read_manifest(split: str, limit: int) -> list[dict]:
    path = common.PROCESSED / "feats" / split / "manifest.jsonl"
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def forced_path(log_b: np.ndarray, ids: np.ndarray,
                self_log: float, next_log: float) -> np.ndarray | None:
    """Best state per frame that visits every state of the known sequence in order."""
    T = log_b.shape[0]
    L = len(ids)
    if T < L:
        return None
    neg = -1e300
    delta = np.full((T, L), neg, dtype=np.float64)
    back = np.zeros((T, L), dtype=np.int8)
    delta[0, 0] = log_b[0, ids[0]]
    for t in range(1, T):
        delta[t, 0] = delta[t - 1, 0] + self_log + log_b[t, ids[0]]
        for j in range(1, L):
            stay = delta[t - 1, j] + self_log
            advance = delta[t - 1, j - 1] + next_log
            if stay >= advance:
                delta[t, j] = stay
                back[t, j] = 0
            else:
                delta[t, j] = advance
                back[t, j] = 1
            delta[t, j] += log_b[t, ids[j]]
    path = np.zeros(T, dtype=np.int64)
    j = L - 1
    path[T - 1] = j
    for t in range(T - 1, 0, -1):
        if back[t, j] == 1:
            j -= 1
        path[t - 1] = j
    return ids[path]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/processed/model")
    ap.add_argument("--lexicon-model", default=None,
                    help="take lexicon.json and vocab.json from this model directory")
    ap.add_argument("--vocab-limit", type=int, default=0,
                    help="restrict the lexicon to the first N vocabulary entries")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--tag", default="before")
    args = ap.parse_args()

    common.set_seed(13)
    mdir = common.ROOT / args.model
    model = AcousticModel.load(mdir / "acoustic.json")
    lexdir = common.ROOT / (args.lexicon_model or args.model)
    lexicon = json.loads((lexdir / "lexicon.json").read_text(encoding="utf-8"))
    if args.vocab_limit:
        vocab = json.loads((lexdir / "vocab.json").read_text(encoding="utf-8"))
        keep = set(vocab[: args.vocab_limit])
        lexicon = {w: p for w, p in lexicon.items() if w in keep}

    rows = read_manifest(args.split, args.limit)
    correct = total = 0
    total_ll = 0.0
    margins: list[float] = []
    per_utt = []
    skipped = 0
    t0 = time.time()
    for n, r in enumerate(rows, 1):
        words = tokenise_en(r["sentence"])
        phones = model.phones_for_words(words, lexicon)
        if not phones:
            skipped += 1
            continue
        feats = np.load(common.ROOT / r["path"]).astype(np.float32)
        log_b = model.emission_logprob(feats)
        ids = forced_alignment_state_ids(model, phones)
        path = forced_path(log_b, ids, model.self_log, model.next_log)
        if path is None:
            skipped += 1
            continue
        pred = np.argmax(log_b, axis=1)
        hits = int((pred == path).sum())
        total_ll += float(log_b[np.arange(len(path)), path].sum())
        top2 = np.partition(log_b, -2, axis=1)[:, -2:]
        margins.extend((top2[:, 1] - top2[:, 0]).tolist())
        per_utt.append({"id": r["id"], "frames": int(len(path)),
                        "correct": hits, "accuracy": round(hits / len(path), 4)})
        correct += hits
        total += len(path)

    result = {
        "split": args.split, "tag": args.tag, "model": args.model,
        "n": len(per_utt), "skipped": skipped, "frames": total,
        "frame_accuracy": round(correct / max(1, total), 4),
        "chance": round(1.0 / model.n_states, 4),
        "n_states": model.n_states,
        "mean_emission_loglik": round(total_ll / max(1, total), 4),
        "mean_margin_nats": round(float(np.mean(margins)), 4) if margins else None,
        "wall_seconds": round(time.time() - t0, 1),
        "utterances": per_utt,
    }
    path = common.EXPERIMENTS / f"frame_accuracy_{args.tag}.json"
    common.save_json(path, result)
    print(f"frame accuracy {result['frame_accuracy']:.4f} "
          f"({result['frames']} frames, {result['n']} utts) "
          f"chance {result['chance']:.4f} margin {result['mean_margin_nats']}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
