# Ledger - append only

## Wave 1 - foundation (2026-11-24)
Dispatched 5 specialists on disjoint file sets after freezing interfaces in docs/CONTRACTS.md.

| Task | Owner | Result | Verified by Athena |
|---|---|---|---|
| T1 gmm + hmm core | hephaestus | COMPLETE | `pytest tests/test_gmm.py tests/test_hmm.py` -> 47 passed; full suite 195 passed |
| T2 textnorm + lexicon | hephaestus | COMPLETE | 80 passed; CMUdict 123,455 words, 40 phones, colour==color proven |
| T3 lm + eval | hephaestus | COMPLETE | 51 passed; probs sum to 1 within 1e-9; WER 0.25 on one substitution in four |
| T4 align | tensor | PARTIAL -> COMPLETE on re-dispatch | first pass: no tests; second pass: 8 passed; 210 total |
| T5 features | hephaestus | COMPLETE | 17 passed; real clip (219,39), 100.27 fps, CMVN mean 1.7e-8 |

Notes: T4 exposed two interface defects in its own code (NULL index convention, 1-based
symmetrise) and fixed them. No cross-scope edits occurred.

## Wave 2 - integration (2026-11-24)
Athena built the pieces that cross module boundaries.

| Item | File | Verification |
|---|---|---|
| Acoustic model container | src/acoustic.py | used by training and decoding |
| Lexicon-tree beam decoder | src/decode.py | 10 tests pass |
| Feature build script | scripts/build_features.py | 1,200 train + 300 val utterances cached |
| Acoustic training script | scripts/train_acoustic.py | 1,200 utts, 2 iterations: loglik/utt -28,679.67 -> -27,755.14 |
| Decode/eval script | scripts/decode_eval.py | produces experiments/*.json |

### Defects found and fixed by integration testing
1. Decoder omitted the final word's language-model score at finalisation, biasing every
   decode toward its last word. Fixed; the LM-ablation test now flips the hypothesis.
2. Decoder ignored `max_words` at finalisation. Fixed.
3. `train_acoustic.py` soft-EM branch read the wrong row of the forward matrix. Fixed to call
   `forward_backward` and use its log-likelihood.

## Wave 3 - remaining modules (2026-11-24)
| Task | Owner | Result |
|---|---|---|
| T8 reliability (the contribution) | tensor | COMPLETE, 13 tests; brute-force product-chain check at 1e-14; kappa=1 posterior == prior |
| T9 translation decoder | vulcan | COMPLETE, 18 tests; toy + real-aligner smoke |
| Decoder frame weighting | Athena | added `frame_weight` parameter + 3 tests |

## Measurement log
| Run | Setting | Result |
|---|---|---|
| Baseline decode v1 | model trained on 1,200 utts, 2 iters, vocab 2,000 | WER 158% (val, n=40); WER 158% on TRAIN (n=20) |
| Diagnostic | forced alignment | true phone sequence beats random by 524 nats over 665 frames = 0.8 nats/frame |
| Diagnostic | gamma/beta sweep | best 104% WER at gamma=-15, beta=1.0 |
| Conclusion | - | The failure is model capacity, not a bug: train and test WER coincide, and the acoustic model is weakly discriminative. Escalated to 6,000 utterances x 3 iterations. |

## Open risks
- R2 stands: reliability may show no gain on clean audio. Pre-declared as a reportable negative.
- Attribute `p_unreliable` from the reliability model is weakly identified; report the stationary
  rate instead (flagged by the implementing specialist).
- Translation decoder is monotone and word-based; must be described as such.

## Wave 4 - full pipeline and evaluation (2026-11-25)

| Item | Result | Verified |
|---|---|---|
| acoustic training | 6,000 utts, 2 iterations (iteration 3 stopped to save 2 h) | loglik/utt -28,524.69 -> -27,477.04; checkpointed |
| alignment | 20,000 pairs | IBM1 -893,163 -> -641,292; HMM -594,414 -> -499,613, monotone |
| translation table | 25,792 source words, coverage 3,841/3,844 | from symmetrised Viterbi alignments |
| German LM | 36,579 words, order 3 | trained on 20k references |
| baseline WER | 115.6 % (val 100), 110.2 % (zero-OOV 60), 121.4 % (test 300) | experiments/*.json |
| frame state accuracy | 24.5 % vs 0.8 % chance | measured, 50 train utts |
| translation gold | BLEU 7.46, chrF 34.65 (150) | experiments/translate_validation_gold.json |
| translation cascade | BLEU 0.00, chrF 0.27 (60) | experiments/translate_validation_hyp.json |
| ablation | fixed 1.277 / entropy 1.231 / smoothed 1.203 / ra-hmm 1.253 | experiments/reliability_validation_kappa2.json |
| paper | 7 pages, results written, tables generated | docs/paper/paper.pdf |

### Decisions
- Iteration 3 was stopped deliberately: each iteration costs ~2 h at this scale and the
  marginal gain does not change the conclusion.
- The ablation was run at kappa = 2 because kappa = 4 and 8 push the posterior to saturation
  (mean weight 0.96 and 0.99).
- H2 (beat the strongest heuristic) FAILED. Reported as a negative result, as pre-declared.

### Defect caught at the last stage
train_acoustic.py saved a GERMAN LM as lm.json, and the decoder loaded it as the English LM. Fixed;
the English LM is now built from the transcripts in train_acoustic.py. Effect on WER was small
(114.9 -> 115.6 %), which is itself evidence that the acoustic model, not the LM, is the bottleneck.

### Remaining blockers for a Q1 submission
1. Acoustic model: monophone, 6k utterances, 2 iterations, 24.5 % frame accuracy. Needs
   context-dependent phones, more data and more iterations - hours of CPU per run.
2. Vocabulary: 2,000 words with 29 % test OOV. Needs 10k+.
3. Translation: monotone word-based decoder. Needs a phrase-based or neural decoder for a
   competitive BLEU.
4. The controlled corruption experiment (Option 2 framing) was not run.

## Deck revision wave - slides 1, 3, 4, 5, 6, 7-12 (client-requested)

- Slide 1: added student names with roll numbers, guide Dr.Nagesh Subbanna, course 22AIE301;
  enlarged the three argument texts (11.8/10.8 -> 14/13 px).
- Slide 3: removed Phase 1/2/3 pipeline; added relevance paragraph and three survey gaps;
  added an inline SVG frame/weight figure (28 frames, 5-frame burst, fixed alpha vs inferred w_t).
- Slide 4: rebuilt as a 2x2 grid; added a real duration histogram from dataset_stats.md
  (3,000-clip sample: 56.8 / 37.0 / 5.1 / 1.1 / 0.0 percent).
- Slide 5: added three narrow novelty points (derived not tuned; still a likelihood;
  pre-registered and falsified); raised body type to 14.5 px, formula to 13.5 px, legend to 11 px.
- Slide 6: replaced the five narrow blocks with five full-width 84 px flow rows and arrows;
  removed all paper labels from the architecture.
- Slides 7-12: rebuilt to one template - WHAT IT IS, PROBABILITY CONCEPT,
  FORMULA AND LEGEND, HOW IT IS APPLIED - for Blocks 1, 2, 3, 3b, 4, 5.
- Corrected two technical statements: frame count (T/160, not T/100) and the alignment
  marginal (P(f|e) sums over a; P(f,a|e) is the joint for a fixed alignment).
- Removed all remaining Phase references from slides 2 and 14.

Verification: 17 slides; no panel overflow and no clipped equation at 1600x900;
PDF 17 pages at print zoom 0.72; zero Phase strings in HTML and PDF.

## Complete project guide (client-requested)

- Wrote docs/project_guide.md: 16,000+ words, four parts.
  Part A: project end to end, dataset, pipeline, claims, numbers, repair status.
  Part B: 20 probability concepts, each with a kid-level picture, precise definition,
  worked example, and where it appears in the code.
  Part C: 17 slide-by-slide scripts with timings, numbers to point at, Q&A and bridges.
  Part D: 35 viva questions, a numbered source appendix, timing plans, checklist.
- Built docs/project_guide.html and docs/project_guide.pdf (47 pages) with
  scripts/build_guide.py; no external toolchain.
- Slide 16 guidance is conditional: the improved run is at iteration 3 of 4, so the
  guide gives both a filled-results script and an honest run-in-progress script,
  plus the exact decode/translate/make_tables commands.
- Corrected the slide-14 source note: most numbers are in experiments/*.json, but the
  24.5 % frame-accuracy diagnostic is recorded in the ledger.
- README and CODE_MAP now point at the new guide.

## After-run results and guide update (2026-11-30)

The 20,000-utterance / 4-iteration / 16-mixture run finished in 9,604 s.
It did NOT improve recognition:
- frame accuracy 24.1 % vs 24.5 % (same 2k lexicon; 25.7 % with 5k, not comparable)
- validation WER 148.3 % vs 115.6 %; 2k-vocab ablation 152.9 %
- test WER 145.4 % vs 121.4 %
- OOV val/test 17.4 / 13.7 % vs 29.1 / 24.3 %
- gold BLEU/chrF unchanged 7.46 / 34.65
- cascade BLEU/chrF 0.23 / 18.73, but output length 14.55 vs 10.12 (length artefact)
- mean margin 2.63 -> 2.90 nats; true-path emission loglik -43.01 -> -42.22

Diagnosis: more confident, not more correct. The four-lever repair is a measured
negative result. Triphones and a controlled mixture ablation are the next steps.

Added scripts/frame_accuracy.py (reproduces 24.42 % baseline) and
scripts/build_guide.py. Rewrote deck slide 16 and conclusion, and the guide's
Part A/C/D, to report the regression honestly. Deck remains 17 pages; guide is
49 pages, 17,050 words.

## Live demo (client-requested)

Added scripts/demo.py: runs 3 validation utterances through the real pipeline,
prints every stage, saves audio, and writes demo/demo_report.html.
- Model by default: data/processed/model (6k utts, 2 iters, 8 mixtures, 2k vocab).
- Shows features (T,39), emissions (T,120), best-state strip, decoded English,
  WER, forced-alignment frame accuracy, gold/cascade German, chrF, phrasebook.
- Honest framing: the recogniser is the bottleneck; corpus validation WER 115.6 %
  on 100 utts is stated next to the 3-utterance sample.
- Runtime ~3 s. Output: demo/demo_report.html + demo/audio/*.wav.
- Added demo/README.md with a 60-second presentation script and the after-model
  command (model_v2 is worse, as slide 16 says).
- README and CODE_MAP now point at the demo.

## Template-styled PPTX (client-requested)

Built GreenGhost_Probabilistic_Translation.pptx from GreenGhost_Review2.pptx.
- Kept the template title slide, footer strip, logo and 16:9 canvas.
- Used the template palette: Times New Roman, E00000 titles, B8114F accents,
  AA022A table headers, white/FDF2F6 cards, E6C9D6 borders.
- Mapped all 15 deck sections to 17 content slides plus a closing slide.
- Added speaker notes to 17 slides.
- Rendered to PDF: 18 pages, zero line overlaps, all key content present.
- Files: project root and Downloads (pptx + pdf), plus scripts/build_pptx.py.

## 17-slide template PPTX (client-requested)

Rebuilt GreenGhost_Probabilistic_Translation.pptx as exactly 17 slides, one per
deck_final.html slide, in the GreenGhost_Review2 template.
- Removed every "HOW IT IS APPLIED" panel, as requested.
- Kept all formulas, legends, what/probability panels, dataset tables, results,
  repair and conclusion content.
- Restored exact wording for dataset details, block definitions, legends and
  conclusion citations.
- Template style: 16:9, Times New Roman, E00000 titles, B8114F accents, AA022A
  table headers, white/FDF2F6 cards, footer strip/logo.
- Rendered PDF: 17 pages, zero line overlaps, no "HOW IT IS APPLIED" strings.
- Files in project root and Downloads (pptx + pdf).

## 17-slide readable PPTX (14 pt body)

Rebuilt GreenGhost_Probabilistic_Translation.pptx at 17 slides with 14 pt body
text, per client request.
- Body paragraphs and bullets: 14 pt.
- Main slide titles: unchanged (18-27 pt template titles).
- Tables and symbol legends: 10.2-10.5 pt (14 pt would not fit 7-8 row legends
  on a 17-slide deck).
- Removed every "HOW IT IS APPLIED" panel.
- Reflowed cards, tables and formulas; rendered PDF has 0 line overlaps and 0
  text-containment failures.
- 17 pages; no "HOW IT IS APPLIED" strings.
- Files in project root and Downloads (pptx + pdf).

## Final submission package (3 items)

Built and verified the client-requested zip with exactly three items:
- Project_Presentation.pptx: copy of the approved 17-slide deck; SHA256 matches
  the Downloads source byte for byte. Not modified.
- Project_Report_IEEE.docx: 4-page IEEE two-column report built from
  docs/paper/paper.md; initial results only, no repair section, no after-repair
  values. 4 tables, 3 figures, 5 references. Headline numbers audited against
  experiments/*.json and data/processed/model/train_report.json.
- speech_translation.py: one self-contained 3.9k-line file covering features,
  GMM-HMM training, forward-backward/Viterbi, decoding, IBM1/HMM alignment,
  translation, evaluation and self-test. No src/ imports.

Verification:
- Zip entries exactly the three files; archive 370,292 bytes.
- Extracted copy: DOCX opens with 4 tables/3 figures/2 sections; PPTX 17 slides;
  code py_compile passes; self-test 14/14; evaluate reproduces validation WER
  1.156, gold BLEU 7.46 and chrF 34.65; test WER 1.214; decode and features
  real-data smoke pass; tiny train/align smoke pass.
- Report rendered to a 4-page PDF with two columns; no repair or after-repair
  strings; decoder gamma values (-10 validation baseline, -6 zero-OOV/test)
  recorded accurately.

Files: Project_Submission.zip in the project root, plus the three source files
under submission/.

## Final package correction: features overwrite guard

The code agent added one late safety delta after the first archive: a
eatures --overwrite guard. Reviewed the exact diff (5 lines in run_features,
2 lines in the parser); no other changes.

- Current speech_translation.py: 188,564 bytes, sha256
  79ab8525f5a519869a95c131b0ea42cb5e792d7275a111d465c156c7f09d11bd.
- Guard verified on a live existing manifest: without --overwrite exits 1 with
  a clear message and leaves the file intact; with --overwrite rewrites it.
- Rebuilt Project_Submission.zip from the guarded file: 370,394 bytes, exactly
  3 entries. Extracted copy: py_compile pass, self-test 14/14, evaluate WER
  1.156, DOCX 4 pages, PPTX 17 slides, features --overwrite present.

## Expanded final submission: 7-page report + compact code

Client asked for a 6-7 page report with more charts and a smaller code file.

Report:
- Project_Report_IEEE.docx is 7 pages, 5,067 words, 7 tables, 8 figures.
- Added measured figures: frame-accuracy distribution; test WER by reference
  length; translation output-vs-reference length; per-utterance reliability
  win/tie/loss; alignment learning curves; audio-profile table.
- Still initial results only: no repair section and no after-repair values.
- Confirmed 7-page PDF render, two columns, no missing captions.

Code:
- speech_translation.py is now 2,189 lines / 91,196 bytes, down from 4,532
  lines / 188,564 bytes (52% smaller).
- Single file, no src imports, seven CLI stages, features/training/decoding/
  alignment/translation/reliability/evaluation/self-test.
- Verified: py_compile; self-test 12/12; validation WER 1.156 (855/54/195);
  gold BLEU 7.46 / chrF 34.65; exact decode utterance 0 with gamma -10;
  features --overwrite guard; train-acoustic and align exit 0.
- Fixed a late exit-code defect: report dicts returned by stages are mapped to
  exit 0 in main; train-acoustic now exits 0.

Package:
- Project_Submission.zip: 538,921 bytes, exactly three entries.
- Hashes: PPTX 0480a5ea...; DOCX bd74e530...; code ddaa1ab4...
- Extracted copy rechecked: DOCX 7 pages/7 tables/8 figures; PPTX 17 slides;
  code compiles, self-test 12/12, WER 1.156, BLEU 7.46, chrF 34.65.

## Humanized report reformatted; final package rebuilt

Source: humanized-2026-12-02T08-25-02-459Z.docx.
Output: submission/Project_Report_IEEE.docx, 7 pages, 5,391 words, 7 tables,
8 figures, two columns.

- Preserved the humanized wording. Reconstructed the flattened table rows as
  real tables and replaced every figure caption with the measured chart.
- Inserted all eight figures: pipeline, duration, frame accuracy, WER by
  length, translation length, reliability win/tie/loss, ablation WER, and
  alignment curves.
- Corrected only clear slips in the humanized text: the kappa=1 sentence,
  the WER ordering, the OOV "unchanged" claim, monotonicity wording, and a
  missing space.
- Confirmed no repair section and no after-repair values.
- Restored the known-good compact code after a late corrupted edit was
  detected: speech_translation.py is 2,189 lines / 91,196 bytes, sha256
  ddaa1ab4977ec457e9820dde17385bd67c41b01491135a9d57053a6d603d5907.
- Project_Submission.zip is 539,757 bytes with exactly three entries:
  Project_Presentation.pptx, Project_Report_IEEE.docx, speech_translation.py.
  TEAM_19_AIE_D.zip is an identical copy.
- Extracted copy rechecked: report 7 pages/7 tables/8 figures; PPTX 17 slides;
  code compiles, self-test 12/12, WER 1.156, BLEU 7.46, chrF 34.65.

## GitHub repository + friend archives

Remote: https://github.com/nunnajaswant-ship-it/uncertainty-aware-hmm-speech-translation
Visibility: public. Branch: master. Final commits: 1d820c5, fd2560c, fcaa366.

Repository contents:
- 151 tracked files: source, tests, scripts, docs, experiments, submission,
  results, demo, final report/deck, and the 68 MB pretrained model.
- Excluded by .gitignore: 12.9 GB raw corpus, 1.0 GB feature cache, .venv,
  caches, unrelated .nii/.odt files.
- README.md and RESUME.md document setup, data download, reproduction, and the
  reported configuration. config.reported.yaml records the 6k/2/8/2k run.

Friend archives:
- dist/TEAM_19_AIE_D_Submission.zip  539,757 bytes (three final files)
- dist/TEAM_19_AIE_D_Code_Model.zip  25,893,083 bytes (code + model + docs)
- dist/TEAM_19_AIE_D_Resume.zip      970,778,056 bytes (adds the 1.0 GB feature cache)
- dist/SHA256SUMS.txt records all three.

Verification:
- 244 pytest tests pass.
- Repository LF blob of speech_translation.py compiles, self-test 12/12,
  WER 1.1560.
- Extracted code/model zip evaluates WER 1.1560 and BLEU 7.46/chrF 34.65.
- Extracted full resume zip decodes one utterance exactly and translates one
  sentence; self-test 12/12.
- GitHub accepted the 51.38 MB alignment.json with a >50 MB advisory warning.
