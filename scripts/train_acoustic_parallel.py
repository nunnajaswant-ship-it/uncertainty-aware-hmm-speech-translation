"""Parallel re-estimation of the acoustic model: 20k utterances, 16 mixtures, 4 passes.

Why this exists
    Single-threaded re-estimation costs ~0.38 s per utterance, so 20,000 x 4 would be ~8.5 hours.
    The M-step is embarrassingly parallel over utterances, so this version batches utterances to
    14 workers and accumulates sufficient statistics instead of returning frames.

Method
    Hard mixture assignment: for each frame, the Viterbi alignment picks the state, then the
    frame is assigned to the best-scoring component of that state. Statistics accumulate as
    counts, sums and sums-of-squares per (state, component); the parent applies the M-step.
    This is the standard segmental variant - fast, parallel, and monotone in practice.

Initialisation
    Taken from the existing 6,000-utterance model: each 8-component mixture is split into 16 by
    duplicating every component with a small mean jitter. This is better than flat start and
    costs seconds.

Usage
    python scripts/train_acoustic_parallel.py --iterations 4 --workers 14
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.acoustic import AcousticModel, forced_alignment_state_ids  # noqa: E402
from src.hmm import viterbi  # noqa: E402
from src.lexicon import PHONES, build_lexicon, word_phones  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import tokenise_en  # noqa: E402

_MODEL: AcousticModel | None = None


def _init(model_path: str) -> None:
    global _MODEL
    _MODEL = AcousticModel.load(model_path)


def _accumulate(chunk: list[tuple[str, list[int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One worker: Viterbi-align a batch, assign frames to components, return statistics."""
    m = _MODEL
    P, S = m.n_phones, m.states_per_phone
    K = m.n_mixtures
    D = m.dim
    N = np.zeros((P * S, K), dtype=np.float64)
    S1 = np.zeros((P * S, K, D), dtype=np.float64)
    S2 = np.zeros((P * S, K, D), dtype=np.float64)

    for rel_path, ids_list in chunk:
        X = np.load(common.ROOT / rel_path).astype(np.float64)
        ids = np.asarray(ids_list, dtype=np.int64)
        if X.shape[0] < len(ids) or len(ids) == 0:
            continue
        E = m.emission_logprob(X)[:, ids]
        _score, path = viterbi(E, m.self_log, m.next_log)
        states = ids[path]                      # (T,) state-column index per frame
        for t in range(X.shape[0]):
            sid = int(states[t])
            p, s = divmod(sid, S)
            g = m.gmms[p][s]
            # component log-probability of this frame
            d = X[t] - g.means                       # (K, D)
            lp = -0.5 * (np.sum(np.log(2 * np.pi * g.variances), axis=1)
                         + np.sum(d * d / g.variances, axis=1)) + np.log(g.weights + 1e-300)
            k = int(np.argmax(lp))
            N[sid, k] += 1.0
            S1[sid, k] += X[t]
            S2[sid, k] += X[t] * X[t]
    return N, S1, S2


def expand_mixtures(model: AcousticModel, new_k: int) -> AcousticModel:
    """Split every mixture into new_k components by duplicating with a small mean jitter."""
    rng = np.random.default_rng(13)
    out = AcousticModel(model.phones, model.states_per_phone, new_k, dim=model.dim, seed=13)
    out.self_log, out.next_log = model.self_log, model.next_log
    for p in range(model.n_phones):
        for s in range(model.states_per_phone):
            g_old, g_new = model.gmms[p][s], out.gmms[p][s]
            k_old = g_old.weights.shape[0]
            for k in range(new_k):
                src = k % k_old
                g_new.weights[k] = 1.0 / new_k
                g_new.means[k] = g_old.means[src] + rng.normal(0, 0.05, size=model.dim)
                g_new.variances[k] = g_old.variances[src]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--base", default="data/processed/model/acoustic.json")
    ap.add_argument("--out", default="data/processed/model_v2")
    args = ap.parse_args()

    common.set_seed(13)
    t0 = time.time()
    cfg = common.load_config()
    out = common.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(common.PROCESSED / "feats" / "train" / "manifest.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= args.train:
                break
    print(f"utterances: {len(rows)}", flush=True)

    # vocabulary, lexicon, English LM
    counts: Counter[str] = Counter()
    for r in rows:
        counts.update(tokenise_en(r["sentence"]))
    vocab = []
    for w, _ in counts.most_common():
        ph = word_phones(w)
        if 1 <= len(ph) <= 12:
            vocab.append(w)
        if len(vocab) >= int(cfg["lexicon"]["vocab_size"]):
            break
    lexicon = build_lexicon(vocab)
    (out / "lexicon.json").write_text(json.dumps(lexicon), encoding="utf-8")
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    lm = NgramLM(order=2, discount=0.75)
    lm.fit([tokenise_en(r["sentence"]) for r in rows])
    (out / "lm.json").write_text(json.dumps(lm.to_dict()), encoding="utf-8")
    print(f"vocab {len(vocab)} words, lexicon {len(lexicon)}, LM {len(lm.vocab)}", flush=True)

    base = AcousticModel.load(common.ROOT / args.base)
    model = expand_mixtures(base, int(cfg["acoustic"]["n_mixtures"]))
    model.save(out / "acoustic.json")
    print(f"initialised from {args.base}, {model.n_mixtures} mixtures", flush=True)

    # precompute state ids per utterance
    items = []
    for r in rows:
        phones = [p for w in tokenise_en(r["sentence"]) for p in lexicon.get(w, [])]
        if not phones:
            continue
        ids = forced_alignment_state_ids(model, phones).tolist()
        items.append((r["path"], ids))
    print(f"aligned sequences prepared: {len(items)}", flush=True)

    chunks = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    history = []
    with Pool(args.workers, initializer=_init, initargs=(str(out / "acoustic.json"),)) as pool:
        for it in range(args.iterations):
            t1 = time.time()
            N = np.zeros((model.n_states, model.n_mixtures))
            S1 = np.zeros((model.n_states, model.n_mixtures, model.dim))
            S2 = np.zeros((model.n_states, model.n_mixtures, model.dim))
            for n_b, s1_b, s2_b in pool.imap_unordered(_accumulate, chunks):
                N += n_b; S1 += s1_b; S2 += s2_b
            total = N.sum()
            for sid in range(model.n_states):
                p, s = divmod(sid, model.states_per_phone)
                g = model.gmms[p][s]
                n = N[sid]
                if n.sum() < model.n_mixtures:
                    continue
                w = n / n.sum()
                mu = S1[sid] / np.maximum(n, 1e-9)[:, None]
                var = S2[sid] / np.maximum(n, 1e-9)[:, None] - mu * mu
                g.weights = np.maximum(w, 1e-6); g.weights /= g.weights.sum()
                g.means = mu
                g.variances = np.maximum(var, float(cfg["acoustic"]["var_floor"]))
            model.save(out / "acoustic.json")
            dt = time.time() - t1
            entry = {"iteration": it + 1, "frames": float(total), "seconds": round(dt, 1)}
            history.append(entry)
            print(f"  iteration {it+1}: {total/1e6:.2f}M frames in {dt:.0f}s", flush=True)
            (out / "train_state.json").write_text(json.dumps(
                {"train_utts": len(rows), "iterations_done": it + 1, "history": history}), encoding="utf-8")

    common.save_json(out / "train_report.json", {
        "train_utts": len(rows), "vocab": len(vocab), "mixtures": model.n_mixtures,
        "iterations": history, "wall_seconds": round(time.time() - t0, 1),
        "initialised_from": args.base,
    })
    print(f"done in {time.time()-t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
