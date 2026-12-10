# Live demo - English audio to German text

This is a real, runnable demo of the pipeline. It selects three validation
utterances, pushes each one through every block, prints the intermediate shapes
and scores, saves the audio, and writes a presentation-ready HTML report.

No outputs are hard-coded. Every text, number, and shape in the report is
produced by the model at run time.

## Run it

```powershell
.\.venv\Scripts\python.exe scripts\demo.py --n 3 --open
```

The run takes about 3-5 seconds. It writes:

- `demo/demo_report.html` - open this in a browser for the presentation.
- `demo/audio/*.wav` - the three utterances, playable inside the report.

## What the professor sees

For each utterance:

1. **Reference English** - the truth from the corpus.
2. **Audio player** - the actual English clip.
3. **Features** - the `(frames, 39)` matrix.
4. **Acoustic emissions** - the `(frames, 120)` matrix.
5. **Best-state strip** - the phone-state path the HMM chose. Colour = phone;
   hover to see the state name.
6. **Decoded English** - what the recogniser produced.
7. **WER and frame accuracy** - how wrong it is.
8. **German reference**, **German from gold English**, and **German from the
   decoded English** - the cascade in one view.
9. **chrF** for gold and cascade translation.

At the bottom: aggregate WER, frame accuracy, gold BLEU/chrF, cascade BLEU/chrF,
and the honest note that the recogniser is the bottleneck.

## The one-minute presentation script

> This is the live pipeline, not a slide. The reference English is the truth.
> The decoded English is what the recogniser heard. The German from gold English
> shows what the translator can do with perfect input; the German from decoded
> English shows what survives the cascade. The gap is the recogniser, not the
> translator. The numbers are low because the acoustic model is weak: frame
> accuracy is around 16 percent here against 0.8 percent chance, and corpus
> validation WER is 115.6 percent. The demo is intentionally showing the errors,
> not a cherry-picked success.

## Which model is used?

By default the demo uses the **before-repair model**:

```text
data/processed/model   6,000 utterances, 2 iterations, 8 mixtures, 2,000 words
```

That is the model that produced the deck's before numbers. The after-repair
model is available but worse:

```powershell
.\.venv\Scripts\python.exe scripts\demo.py --n 3 --model data/processed/model_v2 --translation-model data/processed/model
```

The report will then show the after-repair recognition numbers. The deck's slide
16 explains why they are worse.

## Notes

- The three utterances are the first three validation rows, not hand-picked.
- The corpus validation WER is 115.6 percent on 100 utterances. The demo sample
  is only three utterances, so its WER can be higher; the report says this.
- Audio extraction is optional. If `soundfile` is missing, the report still
  works and the audio player is replaced by a note.
- To use a different number of utterances:

```powershell
.\.venv\Scripts\python.exe scripts\demo.py --n 5
```
