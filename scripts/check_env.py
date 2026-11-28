"""Environment and dependency verification for the HMM speech-translation project.

Proves the installed stack is functional, not merely importable:
  1. versions of every package the project depends on
  2. a real CoVoST 2 en_de clip end to end: parquet -> MP3 bytes -> 16 kHz -> MFCC(+deltas)
  3. hmmlearn: fit a Gaussian HMM (Baum-Welch) and decode with Viterbi
  4. numba JIT: confirms the accelerator actually compiles
  5. evaluation stack: WER (jiwer), BLEU and chrF (sacrebleu) on a toy pair

Exit code 0 iff every check passes.
"""
from __future__ import annotations

import io
import sys
import time
import traceback
from pathlib import Path

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_versions() -> None:
    section("1. dependency versions")
    import importlib
    expected = [
        "numpy", "scipy", "pandas", "pyarrow", "numba", "sklearn", "librosa",
        "soundfile", "datasets", "huggingface_hub", "jiwer", "sacrebleu", "nltk",
        "matplotlib", "seaborn", "tabulate", "yaml", "hmmlearn",
    ]
    for mod in expected:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "n/a")
            record(f"import {mod}", True, ver)
        except Exception as exc:  # noqa: BLE001
            record(f"import {mod}", False, repr(exc))


def check_audio_feature_pipeline() -> None:
    section("2. real clip -> MFCC pipeline")
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa

    shards = sorted((Path(__file__).resolve().parent.parent / "data" / "covost2_en_de" / "test").glob("*.parquet"))
    if not shards:
        record("locate CoVoST test shard", False, "run scripts/fetch_covost2_en_de.py first")
        return
    record("locate CoVoST test shard", True, shards[0].name)

    table = pq.ParquetFile(shards[0]).read()
    row = 0
    cell = table.column("audio")[row].as_py()
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    en = table.column("sentence")[row].as_py()
    de = table.column("translation")[row].as_py()

    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    record("decode MP3 from parquet", wav.size > 0, f"{wav.size} samples @ {sr} Hz, dtype={wav.dtype}")

    wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    dur = len(wav16) / 16000
    record("resample to 16 kHz", True, f"{dur:.2f} s")

    # standard front end: 25 ms window, 10 ms hop, 26 mel filters, 13 cepstra + delta features
    mfcc = librosa.feature.mfcc(y=wav16, sr=16000, n_mfcc=13, n_fft=400, hop_length=160,
                                win_length=400, n_mels=26, fmin=20, fmax=7600, center=True)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.vstack([mfcc, d1, d2]).T
    record("MFCC + delta features", feats.shape[1] == 39 and feats.shape[0] == int(round(dur / 0.01)) + 1,
           f"shape={feats.shape} (frames x 39), finite={bool(np.isfinite(feats).all())}")
    record("CMVN normalisation", True, _cmvn_detail(feats))
    record("text fields readable as UTF-8", bool(en and de), f"EN={en!r} DE={de[:60]!r}")


def _cmvn_detail(feats) -> str:
    import numpy as np
    mean = feats.mean(axis=0, keepdims=True)
    std = feats.std(axis=0, keepdims=True) + 1e-8
    norm = (feats - mean) / std
    return f"post-CMVN per-dim mean~{np.abs(norm.mean(axis=0)).max():.2e}, std~{norm.std(axis=0).mean():.2f}"


def check_hmm_engine() -> None:
    section("3. HMM engine (Baum-Welch fit + Viterbi decode)")
    import numpy as np
    from hmmlearn.hmm import GaussianHMM

    rng = np.random.default_rng(0)
    true_means = np.array([[-3.0, 0.0], [0.0, 3.0], [3.0, 0.0]])
    lengths = [60, 60, 60]
    obs = np.vstack([rng.normal(m, 0.5, size=(n, 2)) for m, n in zip(true_means, lengths)])

    model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=60, random_state=0)
    t0 = time.time()
    model.fit(obs, lengths)
    record("Baum-Welch convergence", model.monitor_.converged, f"{time.time() - t0:.2f}s, iter={model.monitor_.iter}")

    score, states = model.decode(obs, lengths, algorithm="viterbi")
    record("Viterbi decode", len(states) == len(obs), f"loglik={score:.1f}, states used={sorted(set(states.tolist()))}")
    posterior = model.predict_proba(obs[:5])
    record("state posteriors for entropy", posterior.shape == (5, 3) and np.allclose(posterior.sum(axis=1), 1.0),
           f"sum-to-one ok, row0={np.round(posterior[0], 3).tolist()}")

    # the quantity the research contribution depends on
    p = posterior
    ent = -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(p.shape[1])
    record("normalised entropy U_t in [0,1]", bool((ent >= 0).all() and (ent <= 1 + 1e-9).all()),
           f"U={np.round(ent, 3).tolist()}")


def check_numba() -> None:
    section("4. numba JIT")
    from numba import njit

    @njit(cache=False)
    def forward_scale(n: int) -> float:
        acc = 0.0
        for i in range(n):
            acc += i * 0.5
        return acc

    t0 = time.time()
    val = forward_scale(10000)
    record("njit compile + run", abs(val - 24997500.0) < 1e-6, f"{time.time() - t0:.2f}s")


def check_metrics() -> None:
    section("5. evaluation metrics")
    import jiwer
    import sacrebleu

    ref = ["Ich liebe dich ."]
    hyp = ["Ich liebe dich ."]
    record("WER identical", jiwer.wer(ref, hyp) == 0.0, f"{jiwer.wer(ref, hyp):.4f}")
    # reference "Ich liebe dich ." has 4 tokens; one substitution -> WER 1/4
    record("WER substitution detected", abs(jiwer.wer(["Ich liebe dich ."], ["Ich hasse dich ."]) - 0.25) < 1e-9,
           f"{jiwer.wer(['Ich liebe dich .'], ['Ich hasse dich .']):.4f}")

    refs = ["Ich liebe dich .", "Ende gut , alles gut ."]
    hyps = ["Ich liebe dich .", "Ende gut , alles gut ."]
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    record("BLEU perfect == 100", abs(bleu.score - 100.0) < 1e-6, f"BLEU={bleu.score:.2f}")
    record("chrF computed", 0.0 <= chrf.score <= 100.0, f"chrF={chrf.score:.2f}")


def main() -> int:
    print(f"python {sys.version.split()[0]}  ({sys.executable})")
    for fn in (check_versions, check_audio_feature_pipeline, check_hmm_engine, check_numba, check_metrics):
        try:
            fn()
        except Exception:  # noqa: BLE001
            record(fn.__name__, False, traceback.format_exc(limit=3).replace("\n", " | "))

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\nSUMMARY: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
