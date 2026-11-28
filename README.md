# Uncertainty-Aware HMM for English-to-German Speech Translation

**A complete, tested, reproducible research prototype — including a negative result reported honestly.**

English speech in, German text out, built from two hidden Markov models: a GMM-HMM recogniser and
an HMM word-alignment translator. The research question is whether **frame reliability can be a
latent state inside the HMM** rather than a weight computed beside it — and whether that buys
anything over the cheapest published heuristic.

> **Headline finding:** the formulation is sound and the implementation is verified, but on clean
> read speech at this model scale it **does not beat a smoothed entropy ramp**. That is reported as
> a negative result, with the diagnostics that explain why. See [Results](#results).

---

## 1. What this project is

A cascaded speech translation pipeline, implemented from scratch in numpy/scipy on a CPU — no
Kaldi, no PyTorch, no pretrained models.

```
 English audio
      |
      v
 [1] Features        39-dim MFCC (13 + deltas + delta-deltas), 100 fps, per-utterance CMVN
      |
      v
 [2] Acoustic        monophone GMM-HMM, 3 states/phone, diagonal-covariance mixtures,
                     flat start -> re-estimation (resumable)
      |
      v
 [3] Decoder         Viterbi beam search over a lexicon prefix tree + English bigram LM,
                     with recombination, pruning, and a per-frame acoustic weight hook
      |
      v
 English text
      |
      v
 [4] Alignment       IBM Model 1 -> HMM alignment (Och & Ney), jump-width transitions,
                     explicit empty word, symmetrisation
      |
      v
 [5] Translation     lexical table p(german|english) + German trigram LM + monotone beam decoder
      |
      v
 German text
```

On top of [3] sits the contribution:

```
 [6] RA-HMM          hidden state becomes (phone, reliability);
                     P(x | s, unreliable) = N(x; mu_s, kappa * Sigma_s), kappa > 1
                     reliability has its own Markov chain, estimated by EM jointly with the phone states
                     per-frame weight  w_t = P(r_t = reliable | X)   <- a posterior, not a dial
```

## 2. Results

All numbers below are produced by actual runs and stored in [`experiments/`](experiments/). They are
regenerated into [`docs/paper/tables.md`](docs/paper/tables.md) by `scripts/make_tables.py` — none is
typed by hand.

### Recognition (word error rate)

| Split | n | WER | Sub | Del | Ins | OOV token rate |
|---|---|---|---|---|---|---|
| validation, full 2k lexicon | 100 | **115.6 %** | 855 | 54 | 195 | 29.1 % |
| validation, zero-OOV subset | 60 | **110.2 %** | 329 | 31 | 84 | 0 % |
| test, full lexicon | 300 | **121.4 %** | 2507 | 112 | 734 | 24.3 % |

**WER above 100 % is not a typo and not hidden.** The cause was measured, not inferred:
frame-level state classification accuracy is **24.5 %** (chance = 0.8 % for 120 states). The model
discriminates, but far below what a 2,000-word closed-vocabulary recogniser needs.

### Translation

| Condition | n | BLEU | chrF | output len / reference len |
|---|---|---|---|---|
| from gold English transcripts | 150 | **7.46** | **34.65** | 8.99 / 10.30 |
| through the full cascade | 60 | **0.00** | **0.27** | 0.20 / 10.12 |

Translation in isolation works (correct length, non-trivial chrF). Through the cascade it collapses —
which is exactly the cascade error-propagation phenomenon the literature describes, reproduced in
our own pipeline.

### The ablation that decides the claim

Four decodings of the same 60 utterances, identical acoustic model, identical search settings:

| Condition | WER | mean weight | verdict |
|---|---|---|---|
| fixed scale (baseline) | 127.7 % | 1.000 | — |
| entropy ramp | 123.1 % | 0.871 | cheap heuristic |
| **smoothed entropy ramp** | **120.3 %** | 0.871 | **strongest cheap competitor** |
| RA-HMM (our model) | 125.3 % | 0.872 | **does not beat it** |

**Hypothesis H2 fails.** The proposed model loses to the smoothed heuristic. Every weighting beats
the fixed scale — but for an uninteresting reason: when the acoustic model is this weak, suppressing
it lets a better language prior win. Reporting that as support for uncertainty-aware decoding would
be dishonest.

Two further measurements that constrain how the mechanism may be described:

- **`kappa` saturates rather than discriminates.** Mean weight is 0.861 at `kappa=2`, 0.964 at
  `kappa=4`, 0.987 at `kappa=8`: inflating the variance is penalised by the density normalisation, so
  large `kappa` makes almost every frame look reliable.
- **The posterior tracks frame fit, not state ambiguity.** Correlation between `w_t` and state
  entropy is only +0.03 to +0.07. That is a different (arguably better) signal — but on clean audio
  almost nothing is an outlier, so there is little for it to do.

## 3. What is and is not claimed

**Claimed.** A model-level formulation in which reliability is a latent Markov state inferred
jointly with the phonetic state sequence by EM, so the per-frame acoustic weight is a posterior and
the decoder still maximises a likelihood; plus an evaluation protocol with a pre-registered ablation
grid that includes the strongest cheap competitor and an oracle bound.

**Not claimed.** That we are first to use entropy, uncertainty or reliability in HMM decoding — all
three are published (see `docs/problem_statement.md`, which lists exactly what each prior result
occupies). That this is competitive recognition. That it improves noisy speech — our corpus is clean.

## 4. Repository map

| Path | What it is |
|---|---|
| `src/` | 14 modules, the whole system (see `CODE_MAP.md` for a file-by-file guide) |
| `tests/` | 11 files, **244 unit tests** (`pytest -q`) |
| `scripts/` | 17 scripts: data fetch/verify, feature build, training, decoding, evaluation, tables, paper |
| `config.yaml` | every hyperparameter in one place |
| `experiments/` | 11 result files — the evidence behind every table above |
| `results/` | dataset analysis and duration statistics |
| `docs/paper/` | paper draft (`paper.md`, `paper.pdf`), generated tables |
| `docs/` | problem statement, literature matrix (30 verified works), contracts, explainer PDFs |
| `deck.html` / `deck.pdf` | phase-1 presentation |
| `CODE_MAP.md` | **start here** — every file explained |
| `docs/CONTRACTS.md` | the module interfaces the build was parallelised against |

## 5. Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. dataset (13.8 GB, resumable, integrity-checked)
.\.venv\Scripts\python.exe scripts\fetch_covost2_en_de.py
.\.venv\Scripts\python.exe scripts\verify_covost2.py

# 2. environment sanity
.\.venv\Scripts\python.exe scripts\check_env.py

# 3. unit tests
.\.venv\Scripts\python.exe -m pytest -q

# 4. the whole study, in dependency order (resumable at every stage)
.\.venv\Scripts\python.exe scripts\run_all.py
```

`run_all.py` stages: `features -> acoustic -> alignment -> baseline -> reliability -> translation ->
test -> tables`. Each stage is idempotent; acoustic training checkpoints after every iteration, so an
interrupted run resumes rather than restarting.

**Not in the repo on purpose:** the 12.9 GB dataset, the 234 MB feature cache, and the trained models
(up to 51 MB each). All are derived artefacts, all are regenerated by the commands above.

## 6. How each stage works (short version)

- **Features** — 25 ms Hamming windows at a 10 ms hop, 512-point FFT, 26 mel filters (20 Hz–7.6 kHz),
  13 cepstra + first and second deltas = 39 dims, per-utterance CMVN. CMVN is mandatory: the test
  partition is 2.6 dB quieter and 12 % slower than training, a shift we measured.
- **Acoustic model** — monophone HMMs, 3 states per phone, self-loop and forward transitions only,
  diagonal-covariance GMMs. Flat start spreads each utterance's frames evenly over its phone-state
  lattice; re-estimation hard-aligns (segmental k-means). Exact soft EM is implemented and tested in
  `src/hmm.py` and can be selected with `--soft 1`.
- **Decoder** — frame-synchronous token passing over a pronunciation prefix tree. Tokens recombine on
  (node, state, last word); the beam prunes the rest. This recombination is an approximation and is
  documented as one.
- **Alignment** — IBM1 by EM, then the first-order HMM alignment model with jump-width transitions
  and an explicit empty word (`p0 = 0.2`), initialised from IBM1. Viterbi alignments are symmetrised
  by intersection/union.
- **Translation** — lexical table normalised per source word + German trigram LM, decoded
  monotonically with a beam. A word-based baseline, not phrase-based.
- **RA-HMM** — product state `(phone, reliability)`; reliability emission is the phone's own mixture
  with variances scaled by `kappa`; exact EM over the product chain; decoding marginalises `r_t`.

## 7. Verification

- **244 unit tests** pass (`pytest -q`), covering GMM EM, the HMM recursions against brute-force path
  enumeration, the LM normalisation, WER/BLEU/chrF, alignment, decoding and the reliability chain.
- **Six Rabiner invariants** are asserted as tests: posterior normalisation, forward/backward
  agreement, the Viterbi bound, EM monotonicity, recognition above a uniform baseline, and scale
  invariance at `alpha = 1`.
- **The reliability chain** is checked against exhaustive enumeration of every (state, reliability)
  path: log-likelihood matches at 2.8e-14.
- **The dataset** passed 24/24 integrity checks: exact official split sizes, shard byte sizes,
  speaker-disjoint splits (zero shared speakers and zero shared clip ids), MP3 decode, UTF-8 text.

## 8. Defects found by integration testing (all fixed)

| Symptom | Cause | Fix |
|---|---|---|
| decoder biased toward its last word | final word's LM score never applied | charge it before the end-of-sentence score |
| `max_words` ignored | finalisation bypassed the cap | guard added |
| soft-EM log-likelihood wrong | read the wrong row of the forward matrix | use `forward_backward` |
| aligner crashed on long sentences | jump index out of range | clamp with a distance penalty |
| alignment took hours | log table rebuilt on every Viterbi call | cache per model (hours -> 96 s for 5k pairs) |
| 40-minute training lost to a restart | no checkpointing | model + state saved every iteration |
| German LM loaded as the English LM | `train_acoustic` wrote the wrong corpus | English LM from transcripts |
| reliability weights saturated | `kappa` too large | swept; reported as a finding |

## 9. Honest limitations

1. **Acoustic model**: monophone, 6,000 utterances, 2 iterations, 24.5 % frame accuracy. One iteration
   costs ~2 h on this CPU. This is the binding constraint on every number above.
2. **Vocabulary**: 2,000 words, 29 % test OOV.
3. **Translation**: monotone, word-based; BLEU 7.5 in isolation, 0 through the cascade.
4. **Two-pass weighting**: reliability weights are computed from the baseline hypothesis, not
   re-estimated jointly. Labelled as an approximation in the paper.
5. **Single corpus, single language pair.**

What would fix 1–3 is stated in `.opencode/company/ledger.md`: context-dependent phones, 20k+
utterances, 10k vocabulary, phrase-based decoding — all defined, all hours of compute.

## 10. Documentation index

| Document | Why read it |
|---|---|
| `CODE_MAP.md` | file-by-file guide to the whole repository |
| `docs/paper/paper.pdf` | the paper draft, with results and the negative result written up |
| `docs/problem_statement.md` | the novelty argument, clause by clause, and what prior art occupies |
| `docs/literature_matrix.md` | 30 verified works with DOIs and derived quartiles |
| `docs/CONTRACTS.md` | module interfaces the parallel build was written against |
| `docs/project_explained.pdf` | the whole project explained from scratch, for a non-specialist |
| `docs/paper_explainer.pdf` | the four selected papers explained in depth |
| `docs/slide_guide.pdf` | presenter's guide: every line of the deck explained |
| `.opencode/company/ledger.md` | append-only build log: what ran, what broke, what was measured |

## 11. Selected papers implemented

| | Paper | Role |
|---|---|---|
| P1 | Rabiner 1989, *Proc. IEEE* 77(2):257–286 | HMM and the three exact recursions |
| P2A | Ney & Ortmanns 1999, *IEEE SPM* 16(5):64–83 | decoder objective and one-pass beam search |
| P2B | Novoa et al. 2018, *Comput. Speech Lang.* 47:30–46 | per-frame uncertainty weighting (the baseline to beat) |
| P3 | Och & Ney 2003, *Comput. Linguistics* 29(1):19–51 | HMM word alignment |

Bibliographic fields were fetched from Crossref; quartiles are derived from the official SCImago
panel (method stated in `docs/literature_matrix.md`).

## 12. Data and licence

CoVoST 2 en_de is derived from Common Voice and is released under **CC BY-NC 4.0**: non-commercial
use, attribution required. The code in this repository is provided for academic review; no licence is
asserted over the corpus, which is downloaded, not redistributed.

## 13. Status

Phase 1 (dataset, literature, problem statement, presentation): **complete**.
Phase 2 (implementation, experiments, paper draft): **complete**, with a **negative empirical result**
on the proposed mechanism. Not submitted anywhere; not claimed to be competitive.
