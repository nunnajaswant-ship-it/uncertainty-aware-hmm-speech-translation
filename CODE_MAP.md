# Code map — every file, and why it exists

Start with `README.md`, then read this, then `docs/paper/paper.pdf`.
This file exists so a reviewer can navigate the repository without reading all 244 tests.

---

## `src/` — the system (14 modules)

All modules import only numpy/scipy/stdlib plus `src.common`. Interfaces are frozen in
`docs/CONTRACTS.md`.

| File | Role | Key entry points |
|---|---|---|
| `common.py` | Shared paths, config, streaming dataset access, MP3 decode. **The only shared dependency.** | `load_config`, `iter_split`, `decode_audio`, `save_json` |
| `features.py` | Acoustic front end. | `mfcc39` (T,39 float32), `extract_from_bytes`, `cache_path` |
| `textnorm.py` | English/German normalisation; British→US mapping; the documented filter rule. | `normalise_en`, `normalise_de`, `tokenise_en`, `is_usable` |
| `lexicon.py` | Pronunciation layer over CMUdict with a total G2P fallback. | `PHONES` (40, index 0 = SIL), `word_phones`, `build_lexicon`, `g2p` |
| `gmm.py` | Diagonal-covariance Gaussian mixture, EM, variance floor, deterministic init. | `DiagonalGMM.log_prob`, `.posteriors`, `.fit`, `.to_dict` |
| `hmm.py` | Log-space lattices: forward, backward, Viterbi, posteriors, entropy. | `forward_backward`, `viterbi`, `state_entropy` |
| `acoustic.py` | Model container: phones × states × GMM, save/load, lattice emissions. | `AcousticModel.emission_logprob`, `state_ids`, `save/load` |
| `decode.py` | Lexicon-tree token-passing beam decoder with a per-frame weight hook. | `LexiconTree`, `decode(..., frame_weight=)` |
| `lm.py` | Smoothed n-gram LM (absolute discounting + backoff, `<unk>`). | `NgramLM.fit`, `.logprob`, `.from_dict` |
| `align.py` | IBM1 + HMM word alignment, Viterbi extraction, symmetrisation. | `train_ibm1`, `HMMAligner.fit/.viterbi`, `symmetrise` |
| `translate.py` | Monotone word-based target decoder (table + LM). | `build_table`, `TranslationDecoder.translate` |
| `reliability.py` | **The contribution.** Product-state reliability chain, EM, posterior weights. | `ReliabilityParams`, `inflated_emission`, `frame_weights`, `fit_params` |
| `eval.py` | Metrics. | `wer`, `corpus_wer` (S/D/I), `bleu`, `chrf`, `bootstrap_ci` |
| `__init__.py` | Package marker. | — |

### How the pieces connect

```
common.iter_split ──> features.mfcc39 ──> cache (.npy float16)
                                             │
                     train_acoustic.py ──────┴──> acoustic.json  (GMM-HMM)
                                             │
textnorm + lexicon ──> lexicon.json ─────────┤
                     decode.py  <─────────────┘  + lm.json (English bigram)
                         │
                         ├──> hypotheses ──> eval.corpus_wer
                         │
reliability.frame_weights ──> decode(frame_weight=...)   [the ablation]
                         │
                         v
                 textnorm.tokenise_en ──> translate.py <── table.json + de_lm.json
                                             │
                                             v
                                      eval.bleu / chrf
```

---

## `tests/` — 244 tests

| File | Covers |
|---|---|
| `test_gmm.py` | EM, cluster recovery, variance floor, dict round-trip |
| `test_hmm.py` | forward/backward agreement, Viterbi bound, posteriors, brute-force oracle |
| `test_features.py` | shape, 100 fps, CMVN, cache round-trip, a real clip |
| `test_textnorm.py` | British→US, apostrophes, umlauts, `is_usable` |
| `test_lexicon.py` | phone inventory, `colour == color`, G2P totality |
| `test_lm.py` | normalisation over vocab, backoff, `<unk>`, serialisation |
| `test_eval.py` | WER cases, S/D/I counts, BLEU/chrF, bootstrap determinism |
| `test_align.py` | monotone likelihood, diagonal alignment, NULL handling, brute-force forward |
| `test_decode.py` | correct words on synthetic acoustics, beam monotonicity, LM effect, frame weights |
| `test_reliability.py` | `w ∈ [0,1]`, `kappa=1` unidentifiability, degenerate detection, EM |

Run: `.\.venv\Scripts\python.exe -m pytest -q`

---

## `scripts/` — everything runnable

| Script | What it does | Typical runtime |
|---|---|---|
| `fetch_covost2_en_de.py` | Resumable, byte-verified download of the parquet dataset | ~55 min (13.8 GB) |
| `verify_covost2.py` | 24 integrity checks: schema, counts, audio decode, speaker-disjointness | ~2 min |
| `check_env.py` | Environment and functional probe (33 checks) | ~30 s |
| `analyze_dataset.py` | Lexical and duration statistics for the report | ~3 min |
| `compute_durations.py` | Exact per-utterance durations (reads every MP3 header) | ~10 min |
| `analyze_audio_profile.py` | Level, silence, clipping, spectral flatness (unbiased sampling) | ~4 min |
| `build_literature.py` | Builds the verified literature matrix from Crossref + SCImago | ~1 min |
| `journal_quartile_lookup.py` | Derived quartile for any ISSN from the SCImago panel | seconds |
| `build_features.py` | Parallel MFCC extraction + manifest | ~8 min / 6k utts |
| `train_acoustic.py` | Flat start + re-estimation, **resumable** | ~2 h / iteration |
| `train_alignment.py` | IBM1 → HMM alignment → table → German LM | ~7 min / 20k pairs |
| `decode_eval.py` | Decode a split, score WER, save per-utterance hypotheses | ~1.7 s / utt |
| `frame_accuracy.py` | Forced-alignment frame-state accuracy diagnostic (before/after comparison) | ~1 min / 50 utts |
| `run_reliability.py` | The four-condition ablation | ~7 min / 60 utts |
| `translate_eval.py` | German from gold or recognised transcripts | ~10 s / 150 |
| `run_all.py` | The whole study in dependency order | hours |
| `make_tables.py` | Regenerates every paper table from `experiments/*.json` | seconds |
| `build_paper.py` | Markdown -> HTML -> PDF, no external toolchain | ~5 s |
| `build_guide.py` | Builds `docs/project_guide.html` and `.pdf` from the complete guide markdown | ~5 s |
| `demo.py` | Live 3-utterance pipeline demo; writes `demo/demo_report.html` and audio | ~3 s |
| `build_pptx.py` | Builds `GreenGhost_Probabilistic_Translation.pptx` from the template | ~2 s |

---

## `config.yaml` — every hyperparameter

Groups: `subset` (how much data), `features`, `acoustic`, `lexicon`, `decode`, `lm`, `alignment`,
`translate`, `reliability`, `eval`. Scripts read from here; nothing is hard-coded.

---

## `experiments/` — the evidence

Each file is a complete run: parameters, aggregate metrics, and per-utterance output.

| File | Run |
|---|---|
| `decode_validation_base3_enlm.json` | validation, 100 utts, full lexicon — WER 115.6 % |
| `decode_validation_covered.json` | validation, 60 utts, zero OOV — WER 110.2 % |
| `decode_test_final.json` | test, 300 utts — WER 121.4 % |
| `decode_validation_smallvocab.json` | 200-word lexicon (only 3 utterances qualify) |
| `decode_train_trainsanity.json` | training-set sanity decode (diagnostic) |
| `decode_validation_baseline.json`, `_base2.json` | earlier models, kept to show the trajectory |
| `reliability_validation_kappa2.json` | the four-condition ablation — the decisive result |
| `reliability_validation_smoke.json` | 3-utterance plumbing check |
| `translate_validation_gold.json` | translation in isolation — BLEU 7.46 |
| `translate_validation_hyp.json` | through the cascade — BLEU 0.00 |

`scripts/make_tables.py` turns these into `docs/paper/tables.md`.

---

## `docs/` — the study around the code

| File | Purpose |
|---|---|
| `paper/paper.md`, `paper.pdf` | The paper draft: abstract, related work, method, protocol, results (including the negative result), limitations |
| `paper/tables.md` | Generated tables (never hand-edited) |
| `CONTRACTS.md` | Module interfaces the parallel build was written against |
| `problem_statement.md` | The novelty argument clause by clause; what each prior result occupies; the falsification rules |
| `literature_matrix.md` / `.csv` | 30 verified works: Crossref fields, derived quartiles, relevance |
| `context_sources.md` | Conference/context sources and the declared search gaps |
| `project_explained.pdf` | The whole project explained from scratch, two layers per chapter (plain / precise) |
| `paper_explainer.pdf` | The four selected papers: problem, solution, maths, method, flaws, results |
| `slide_guide.pdf` | Presenter's guide: every line of the deck explained, with viva answers |

---

## `.opencode/company/` — the build record

| File | Purpose |
|---|---|
| `mission.md` | Outcome, non-goals, acceptance criteria, risks, decisions |
| `tasks.json` | Task graph with owners and acceptance checks |
| `ledger.md` | Append-only log: what ran, what broke, what was measured, what remains |

This is the honest audit trail. If you want to know why a number is what it is, start here.

---

## Reading order for a reviewer

1. `README.md` — results and limitations.
2. `docs/paper/paper.pdf` — the argument.
3. `docs/problem_statement.md` — why the claim is narrow.
4. `src/reliability.py` — the contribution (≈250 lines).
5. `experiments/reliability_validation_kappa2.json` — the decisive measurement.
6. `.opencode/company/ledger.md` — the build history, including the defects.
