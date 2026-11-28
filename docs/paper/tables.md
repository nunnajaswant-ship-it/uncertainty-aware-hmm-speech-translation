# Generated tables

Produced by `scripts/make_tables.py` from `experiments/*.json`. Do not edit by hand.

## Table 1 - Recognition

| Run | Split | n | WER | S | D | I | OOV token rate |
|---|---|---|---|---|---|---|---|
| decode_test_final | test | 300 | 1.214 | 2507 | 112 | 734 | 0.243 |
| decode_train_trainsanity | train | 20 | 1.582 | 222 | 1 | 152 | 0.008 |
| decode_validation_base2 | validation | 100 | 1.149 | 850 | 67 | 180 | 0.291 |
| decode_validation_base3_enlm | validation | 100 | 1.156 | 855 | 54 | 195 | 0.291 |
| decode_validation_baseline | validation | 40 | 1.582 | 355 | 3 | 237 | 0.367 |
| decode_validation_covered | validation | 60 | 1.102 | 329 | 31 | 84 | 0.000 |
| decode_validation_smallvocab | validation | 3 | 0.857 | 11 | 0 | 1 | 0.000 |

## Table 2 - Translation

| Run | Source | n | BLEU | chrF | mean output len | mean reference len |
|---|---|---|---|---|---|---|
| translate_validation_gold | gold | 150 | 7.46 | 34.65 | 8.99 | 10.3 |
| translate_validation_hyp | hyp | 60 | 0.00 | 0.27 | 0.2 | 10.12 |

## Table 3 - Reliability ablation

| Run | Variant | WER | S | D | I | mean weight |
|---|---|---|---|---|---|---|
| reliability_validation_kappa2 | fixed | 1.277 | 524 | 11 | 188 | 1.000 |
| reliability_validation_kappa2 | entropy | 1.231 | 523 | 12 | 162 | 0.871 |
| reliability_validation_kappa2 | smoothed | 1.203 | 518 | 19 | 144 | 0.871 |
| reliability_validation_kappa2 | ra-hmm | 1.253 | 517 | 19 | 173 | 0.872 |
| reliability_validation_smoke | fixed | 1.316 | 18 | 1 | 6 | 1.000 |
| reliability_validation_smoke | entropy | 1.158 | 16 | 3 | 3 | 0.855 |
| reliability_validation_smoke | smoothed | 1.105 | 16 | 3 | 2 | 0.855 |
| reliability_validation_smoke | ra-hmm | 1.263 | 18 | 1 | 5 | 0.963 |

## Table 4 - Models and cost

| Artefact | Content |
|---|---|
| acoustic | 1200 utts, 2000 words, 2 iterations, last loglik/utt -27755.14, 327.6 s |
| alignment | 20000 pairs, table coverage 0.999, fertility 0.96, 435.0 s |

