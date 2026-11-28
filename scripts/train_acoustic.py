"""Train the monophone GMM-HMM acoustic model - resumable.

Pipeline
    1. Read the cached feature manifest.
    2. Build the closed vocabulary and the pronunciation lexicon.
    3. Flat start: spread each utterance's frames evenly over its phone-state sequence and fit
       one GMM per state from those frames.
    4. Re-estimate: Viterbi (hard) forced alignment with the current model, then refit the GMMs
       from the aligned frames. This is the segmental-k-means variant of Baum-Welch; exact soft
       EM is implemented and unit-tested in src/hmm.py and can be selected with --soft 1.

Resumability
    The model and a training state file are written after every iteration. If the process dies,
    re-running with the same arguments continues from the last completed iteration instead of
    starting over. This machine restarted once already during a 40-minute run.

Usage
    python scripts/train_acoustic.py --train 6000 --iterations 3
    python scripts/train_acoustic.py --train 6000 --iterations 3 --no-resume
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402
from src.acoustic import AcousticModel, forced_alignment_state_ids  # noqa: E402
from src.hmm import forward_backward, viterbi  # noqa: E402
from src.lexicon import PHONES, build_lexicon, word_phones  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import tokenise_de, tokenise_en  # noqa: E402


def read_manifest(split: str, limit: int | None = None) -> list[dict]:
    path = common.PROCESSED / "feats" / split / "manifest.jsonl"
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_feats(row: dict) -> np.ndarray:
    return np.load(common.ROOT / row["path"]).astype(np.float32)


def build_vocab(rows: list[dict], size: int) -> list[str]:
    counts: Counter[str] = Counter()
    for r in rows:
        counts.update(tokenise_en(r["sentence"]))
    words = []
    for w, _ in counts.most_common():
        ph = word_phones(w)
        if 1 <= len(ph) <= 12:
            words.append(w)
        if len(words) >= size:
            break
    return words


def phone_sequence(sentence: str, lexicon: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    for w in tokenise_en(sentence):
        out.extend(lexicon.get(w, []))
    return out


def flat_start(model: AcousticModel, rows: list[dict], lexicon: dict[str, list[str]]) -> int:
    buckets: list[list[np.ndarray]] = [[] for _ in range(model.n_states)]
    used = 0
    for r in rows:
        phones = phone_sequence(r["sentence"], lexicon)
        if not phones:
            continue
        feats = load_feats(r)
        ids = forced_alignment_state_ids(model, phones)
        if len(ids) == 0 or feats.shape[0] < len(ids):
            continue
        edges = np.linspace(0, feats.shape[0], len(ids) + 1).astype(int)
        for i, sid in enumerate(ids):
            if edges[i + 1] > edges[i]:
                buckets[sid].append(feats[edges[i]:edges[i + 1]])
        used += 1
    for sid, chunks in enumerate(buckets):
        p, s = divmod(sid, model.states_per_phone)
        if not chunks:
            continue
        X = np.vstack(chunks)
        if X.shape[0] > 20000:
            idx = np.random.default_rng(sid).choice(X.shape[0], 20000, replace=False)
            X = X[idx]
        model.gmms[p][s].fit(X, n_iter=2)
    return used


def collect_aligned(model: AcousticModel, rows: list[dict], lexicon: dict[str, list[str]],
                    soft: bool = False):
    buckets: list[list[np.ndarray]] = [[] for _ in range(model.n_states)]
    total_loglik = 0.0
    used = 0
    for r in rows:
        phones = phone_sequence(r["sentence"], lexicon)
        if not phones:
            continue
        feats = load_feats(r)
        ids = forced_alignment_state_ids(model, phones)
        if feats.shape[0] < len(ids):
            continue
        full = model.emission_logprob(feats)[:, ids]
        if soft:
            loglik_scalar, _gamma, _xi = forward_backward(
                full, model.self_log, model.next_log)
            total_loglik += float(loglik_scalar)
        else:
            score, path = viterbi(full, model.self_log, model.next_log)
            total_loglik += score
            for t in range(feats.shape[0]):
                buckets[ids[path[t]]].append(feats[t])
        used += 1
    return buckets, total_loglik, used


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--soft", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out", default="data/processed/model")
    args = ap.parse_args()

    common.set_seed(13)
    t0 = time.time()
    cfg = common.load_config()
    out = common.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "train_state.json"

    rows = read_manifest("train", args.train)
    print(f"train utterances: {len(rows)}", flush=True)

    vocab = build_vocab(rows, int(cfg["lexicon"]["vocab_size"]))
    lexicon = build_lexicon(vocab)
    (out / "lexicon.json").write_text(json.dumps(lexicon), encoding="utf-8")
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    print(f"vocabulary: {len(vocab)} words, {len(lexicon)} in lexicon", flush=True)

    history: list[dict] = []
    start_it = 0
    model: AcousticModel | None = None

    if not args.no_resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if st.get("train_utts") == len(rows) and st.get("iterations_done", 0) > 0:
            model = AcousticModel.load(out / "acoustic.json")
            history = st.get("history", [])
            start_it = int(st["iterations_done"])
            print(f"resuming from iteration {start_it} (state found)", flush=True)

    if model is None:
        model = AcousticModel(PHONES, int(cfg["acoustic"]["states_per_phone"]),
                              int(cfg["acoustic"]["n_mixtures"]), dim=39, seed=13)
        model.set_transitions(float(cfg["acoustic"]["self_loop"]))
        print("flat start ...", flush=True)
        used = flat_start(model, rows, lexicon)
        print(f"  initialised from {used} utterances", flush=True)
        model.save(out / "acoustic.json")

    for it in range(start_it, args.iterations):
        buckets, loglik, used = collect_aligned(model, rows, lexicon, soft=bool(args.soft))
        for sid, frames in enumerate(buckets):
            if len(frames) < model.n_mixtures * 2:
                continue
            p, s = divmod(sid, model.states_per_phone)
            X = np.asarray(frames, dtype=np.float64)
            model.gmms[p][s].fit(X, n_iter=1)
        entry = {"iteration": it + 1, "loglik": loglik / max(1, used), "utterances": used}
        history.append(entry)
        print(f"  iteration {it+1}: loglik/utt {entry['loglik']:.2f} over {used}", flush=True)
        model.save(out / "acoustic.json")
        state_path.write_text(json.dumps({
            "train_utts": len(rows), "iterations_done": it + 1, "history": history,
        }), encoding="utf-8")

    # English language model for decoding. The German model lives in de_lm.json and is
    # produced by scripts/train_alignment.py; confusing the two silently ruins decoding.
    lm = NgramLM(order=int(cfg["lm"]["order"]), discount=float(cfg["lm"]["discount"]))
    lm.fit([tokenise_en(r["sentence"]) for r in rows])
    (out / "lm.json").write_text(json.dumps(lm.to_dict()), encoding="utf-8")
    common.save_json(out / "train_report.json", {
        "train_utts": len(rows), "vocab": len(vocab), "iterations": history,
        "wall_seconds": round(time.time() - t0, 1), "soft_em": bool(args.soft),
    })
    print(f"done in {time.time()-t0:.0f}s, saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
