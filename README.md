# Uncertainty-Aware HMM for English-to-German Speech Translation

**Course:** 22AIE301 Probabilistic Reasoning, Amrita School of Computing, Bengaluru  
**Team:** N. Jaswanth Sriram, P. Yeshwanth, M. Vijay Bhanu  
**Guide:** Dr. Nagesh Subbanna

A complete English-to-German speech translation cascade built from scratch with two hidden
Markov models: a monophone GMM-HMM recogniser and an HMM word-alignment translator. The
project asks whether frame reliability can be a latent Markov state inside the recogniser
rather than a weight computed beside it.

**Headline result:** the formulation is correct and verified, but the empirical result is
negative. At 24.5% frame accuracy the proposed reliability-augmented HMM loses to a
smoothed entropy ramp (125.3% versus 120.3% WER). The report explains where the cascade
fails and why the negative result is the useful finding.

---

## Final deliverables

| Item | Path |
|---|---|
| IEEE two-column report (7 pages, 7 tables, 8 figures) | `submission/Project_Report_IEEE.docx` |
| Final presentation (17 slides) | `submission/Project_Presentation.pptx` |
| Compact single-file pipeline (2,189 lines) | `submission/speech_translation.py` |
| Three-file submission zip | `dist/TEAM_19_AIE_D_Submission.zip` |

The report uses only the initial measured result. It does not include the later training
changes or any after-repair numbers.

## Headline measurements

| Metric | Value |
|---|---|
| Frame state accuracy | 24.5% (chance 0.8% for 120 states) |
| Validation WER, 100 utterances | 115.6% (S 855 / D 54 / I 195) |
| Validation WER, zero-OOV, 60 utterances | 110.2% |
| Test WER, 300 utterances | 121.4% |
| Translation from gold English | BLEU 7.46, chrF 34.65 |
| Full cascade translation | BLEU 0.00, chrF 0.27 |
| Reliability ablation | fixed 127.7%, entropy 123.1%, smoothed 120.3%, RA-HMM 125.3% |

All numbers are stored in `experiments/*.json` and are generated from actual runs.

## Repository layout

```
src/                      14 implementation modules (features, GMM, HMM, decode, align, translate, ...)
scripts/                  data download, feature extraction, training, evaluation, report/deck builders
tests/                    244 pytest tests
docs/                     paper source, paper PDF, guides, literature notes
experiments/              measured JSON results and archived initial-run outputs
submission/               final report, final deck, compact pipeline, report figures
data/processed/model/     pretrained model JSONs used by the reported runs (tracked)
data/analysis/            corpus statistics JSON (tracked)
results/                  audio-profile and duration measurements
demo/                     small demo entry point
config.yaml               development configuration used by the later exploratory run
config.reported.yaml      configuration of the reported initial system
dist/                     three-file submission zip
```

## Quick start: inspect the final pipeline

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python submission\speech_translation.py --help
python submission\speech_translation.py self-test
```

The self-test is synthetic and does not need the corpus. It currently reports 12/12 checks.

## Reproduce the reported evaluation

The pretrained model is tracked at `data/processed/model/`, but the feature cache is not.
To rebuild the cache, first download the corpus:

```bat
python scripts\fetch_covost2_en_de.py
```

Then extract features and run the stages:

```bat
python submission\speech_translation.py features --split validation --limit 800
python submission\speech_translation.py features --split test --limit 2000
python submission\speech_translation.py decode --split validation --limit 100 --gamma -10
python submission\speech_translation.py evaluate --hyp experiments\decode_validation_base3_enlm.json --split validation
python submission\speech_translation.py translate --split validation --limit 150 --source gold
python submission\speech_translation.py evaluate --hyp experiments\translate_validation_gold.json --split validation
```

To retrain the acoustic model from scratch (6,000 utterances, 2 iterations, 8 mixtures,
2,000-word vocabulary):

```bat
python submission\speech_translation.py features --split train --limit 6000
python submission\speech_translation.py train-acoustic --train-utts 6000 --iterations 2 --mixtures 8 --vocab-size 2000
python submission\speech_translation.py align --pairs 20000
```

The modular research pipeline is under `src/` and `scripts/`. The single-file pipeline is
the compact reference used for the final submission.

## Tests

```bat
python -m pytest -q
```

Expected: `244 passed`.

The single-file pipeline also has its own checks:

```bat
python submission\speech_translation.py self-test
```

Expected: `self-test: 12/12 checks passed`.

## Data and large files

The repository intentionally excludes the 12.9 GB raw corpus and the 1.0 GB feature cache.
They are generated, not source:

```bat
python scripts\fetch_covost2_en_de.py
python scripts\build_features.py --split train --limit 6000
```

The pretrained model (`data/processed/model`, about 68 MB) is tracked so the reported
results can be inspected without retraining. Feature files are ignored by `.gitignore`.

If you received `TEAM_19_AIE_D_Resume.zip`, it contains the code, the pretrained
model, the feature cache, experiments, docs, and the final submission. It does not
contain the raw parquet corpus.

If you received `TEAM_19_AIE_D_Code_Model.zip`, it contains the same source,
model, experiments, docs, and submission, but not the feature cache. Download the
corpus and rebuild the features with the commands above before decoding.

Both archives are generated locally and are not tracked in Git.

## Reported configuration

The reported initial system uses 6,000 training utterances, two re-estimation iterations,
eight mixtures per state, a 2,000-word vocabulary, and 20,000 alignment pairs. The decoder
uses alpha 1.0, beta 0.6, and gamma -10.0 for the validation baseline or -6.0 for the
zero-OOV and test runs. `config.reported.yaml` records this configuration. The modular
scripts read `config.yaml`, which records the later exploratory run; use the single-file
CLI arguments above to reproduce the reported system.

## What is not claimed

- Not the first use of entropy, uncertainty, or reliability in HMM decoding.
- Not noise robustness on this corpus: the audio is clean read speech.
- Not an alignment error rate on CoVoST 2: the corpus has no human word alignments.
- Not a positive result for the reliability model at this model scale.

## References

1. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," Proc. IEEE, 77(2), 1989.
2. H. Ney and S. Ortmanns, "Dynamic programming search for continuous speech recognition," IEEE Signal Processing Magazine, 16(5), 1999.
3. J. Novoa, J. Fredes, V. Poblete, and N. B. Yoma, "Uncertainty weighting and propagation in DNN-HMM-based speech recognition," Computer Speech & Language, 47, 2018.
4. F. J. Och and H. Ney, "A systematic comparison of various statistical alignment models," Computational Linguistics, 29(1), 2003.
5. C. Wang, A. Wu, and J. Pino, "CoVoST 2 and massively multilingual speech-to-text translation," Interspeech, 2021.
