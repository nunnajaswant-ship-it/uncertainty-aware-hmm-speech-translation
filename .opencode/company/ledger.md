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
