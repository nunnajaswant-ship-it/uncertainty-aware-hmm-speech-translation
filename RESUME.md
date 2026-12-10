# Resume Guide

This file is for anyone continuing the project after the semester.

## If you received the resume zip

There may be two archives:

- `TEAM_19_AIE_D_Resume.zip` - full archive with the 1.0 GB feature cache.
- `TEAM_19_AIE_D_Code_Model.zip` - smaller archive without the feature cache.

1. Unzip the archive you received.
2. Open a terminal in the unzipped folder.
3. Create and activate a Python 3.12 environment:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

4. Check the compact pipeline:

```bat
python submission\speech_translation.py self-test
```

Expected: `self-test: 12/12 checks passed`.

5. Inspect the final report and deck:

```
submission/Project_Report_IEEE.docx
submission/Project_Presentation.pptx
```

6. Run the stored evaluation without decoding:

```bat
python submission\speech_translation.py evaluate --hyp experiments\decode_validation_base3_enlm.json --split validation
python submission\speech_translation.py evaluate --hyp experiments\translate_validation_gold.json --split validation
```

Expected: WER 1.1560, BLEU 7.46, chrF 34.65.

7. Decode one validation utterance from the included feature cache:

```bat
python submission\speech_translation.py decode --split validation --limit 1 --gamma -10
```

8. Retrain the acoustic model from the included feature cache:

```bat
python submission\speech_translation.py train-acoustic --train-utts 6000 --iterations 2 --mixtures 8 --vocab-size 2000
```

The alignment stage needs the raw parquet text. If `data/covost2_en_de` is absent, run:

```bat
python scripts\fetch_covost2_en_de.py
python submission\speech_translation.py align --pairs 20000
```

## If you cloned from GitHub

The repository tracks the code, docs, experiments, submission, and pretrained model, but
not the raw corpus or feature cache. Do this once:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\fetch_covost2_en_de.py
python submission\speech_translation.py features --split validation --limit 800
python submission\speech_translation.py features --split test --limit 2000
python submission\speech_translation.py features --split train --limit 6000
```

Then follow the commands in `README.md`.

## What to read first

1. `README.md` - project summary and measured results.
2. `submission/Project_Report_IEEE.docx` - final 7-page report.
3. `src/` - the original modular implementation.
4. `submission/speech_translation.py` - the compact single-file reference.
5. `experiments/` - the JSON evidence behind every reported number.

## Important constraints

- Do not report the later exploratory training changes as part of the reported result.
  The final report deliberately stops at the initial negative result.
- The reported model uses 6,000 training utterances, 2 iterations, 8 mixtures, and a
  2,000-word vocabulary.
- The decoder uses gamma -10.0 for the validation baseline and -6.0 for zero-OOV/test.
- WER above 100% is expected here: emitting nothing gives 100%, and insertions push above.
- The corpus is clean read speech; do not describe it as a noisy corpus.

## Repository

https://github.com/nunnajaswant-ship-it/uncertainty-aware-hmm-speech-translation
