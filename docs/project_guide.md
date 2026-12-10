# The Complete Project Guide and Speaker Script

**Project:** Uncertainty-Aware HMM English-to-German Speech Translation
**Dataset:** CoVoST 2 en_de
**Deck:** deck_final.html / deck_final.pdf, 17 slides
**Guide version:** 30 November 2026

This guide explains the whole project, then gives you a spoken script for every
slide. It is written so that you can read Part A once, study Part B with a pen,
and rehearse Part C the night before the review.

The guide has four parts:

- **Part A - The project end to end.** What we built, why, what the data is,
  what the numbers are, what is claimed, and what is not.
- **Part B - Probability from zero.** Every probability idea used in the project,
  explained with a child-level picture first, then the precise definition, then a
  tiny worked example, then where it appears in our code.
- **Part C - Slide by slide.** For each of the 17 slides: the purpose, what is on
  screen, a word-for-word script, the numbers to point at, two likely questions,
  and the bridge to the next slide.
- **Part D - Questions, numbers, and delivery.** A viva question bank, a table of
  every number with its source file, a timing plan, and a checklist.

**Important note on slide 16.** The improved run finished. It did **not** fix
recognition: frame accuracy 24.1 percent and validation WER 148.3 percent,
against 24.5 percent and 115.6 percent before. Slide 16 reports that failed
repair. Section C16 explains the numbers and answers the obvious questions.

---

# Part A - The project end to end

## A1. The one-paragraph version

We built an English-speech-to-German-text system from scratch with two hidden
Markov models. The first HMM recognises English speech: it turns 39-dimensional
acoustic frames into a sequence of English words. The second HMM aligns English
and German words so that a translation table can be learned. A final beam decoder
turns the recognised English into German. Everything is written in numpy and
scipy on a CPU; there is no Kaldi, no PyTorch, and no pretrained model.

On top of the recogniser we added one research idea: instead of using a single
acoustic scale `alpha` for the whole utterance, treat frame reliability as a
second hidden state `r_t` with its own Markov chain. Decoding marginalises that
state, so the per-frame weight becomes a posterior `w_t = P(r_t = reliable | X)`
instead of a hand-tuned number. The formulation is correct and unit-tested. The
empirical answer is negative: on this clean corpus and at this model scale it
does not beat a smoothed entropy ramp. We report that as a pre-registered
negative result, diagnose why, and then test four standard levers on the
acoustic model. They did not fix it: frame accuracy stayed at 24.1 percent and
validation WER rose to 148.3 percent. That failed repair is reported in the same
way.

## A2. The problem in plain language

A speech translator is a cascade. Audio goes into a recogniser, the recogniser
produces English words, and a translator turns those words into German. The
second stage can only work with what the first stage gives it. If the recogniser
drops or confuses a word, the translator cannot recover it.

Inside the recogniser, the decoder chooses the most likely word sequence by
maximising a score with three terms:

```
score(W) = alpha * log P(X | W) + beta * log P(W) + gamma * |W|
```

`X` is the audio, `W` is a candidate English sentence, `P(X|W)` is how well the
audio matches the words, `P(W)` is how likely the sentence is in English, and
`|W|` is its length. `alpha`, `beta`, and `gamma` are weights.

The problem is `alpha`. It is one constant for the whole utterance. A clean vowel
and a frame buried under a cough are trusted exactly the same. The decoder has no
way to say "this frame is probably noise, do not listen to it so much".

Published work has tried to fix this by computing a per-frame weight from
outside the model: from the entropy of the state posterior, from a noise mask,
or from a variance estimate. Those methods can help, but our literature survey
found three structural problems:

1. **The objective stops being a probability.** Once the weight varies per frame
   and comes from an external statistic, the decoder is no longer maximising the
   likelihood of one generative model. The usual MAP guarantee is lost, and the
   weight has to be tuned on a development set.
2. **The reliability signal is circular or unvalidated.** Entropy-based weights
   read uncertainty from the same posteriors they are correcting, so an
   over-confident model reports low entropy exactly where it is wrong. Imported
   masks avoid that loop, but they are only as good as the external estimator,
   and they fail silently when it is wrong.
3. **Temporal structure is absent or heuristic.** A noise burst lasts tens of
   frames, but per-frame statistics treat each frame independently. Where
   smoothing is used, it is a filter with a hand-set time constant, not a state
   with estimated transitions and a posterior.

This is the gap the project addresses.

## A3. The research question and the honest claim

The question is:

> Can frame reliability be a latent state inside the HMM itself, inferred jointly
> with the phone sequence, so that the per-frame acoustic weight is a posterior
> produced by inference rather than a heuristic imposed on the search?

Our proposed model is called the reliability-augmented HMM, or RA-HMM. The hidden
state becomes a pair `(s_t, r_t)`, where `s_t` is the phone state and `r_t` is a
binary reliability state. The pair is a product Markov chain. The emission for an
unreliable frame is the same Gaussian mixture with every variance multiplied by
`kappa > 1`, so a frame that disagrees with the state is penalised less.

The claim is narrow and deliberately so:

- **Claimed:** reliability as a latent Markov state, inferred jointly with the
  phone sequence by exact EM, whose posterior is the decoder's acoustic weight;
  plus a pre-registered ablation that includes the strongest cheap competitor.
- **Not claimed:** that we are first to use entropy, uncertainty, or reliability
  in HMM decoding - all three are published. Not claimed: competitive
  recognition. Not claimed: improvement on noisy speech, because our corpus is
  clean. Not claimed: novelty. The components are known; the composition is a
  formulation, not a discovery.

The decisive hypothesis, written before the experiment, was H2:

> H2: the RA-HMM beats the smoothed entropy ramp in word error rate.

H2 failed. The RA-HMM scored 125.3 percent WER; the smoothed ramp scored 120.3.
The guide and the deck present that as the result, not as a footnote.

## A4. The dataset, verified

We use CoVoST 2 en_de. We downloaded it ourselves and ran 24 integrity checks.
The numbers below are from our own scripts, not quoted from the corpus paper.

| Split | Utterances | Audio | Speakers | Mean clip |
|---|---:|---:|---:|---:|
| train | 289,430 | 430.1 h | 10,049 | 5.35 s |
| validation | 15,531 | 26.1 h | 4,373 | 6.06 s |
| test | 15,531 | 24.7 h | 9,472 | 5.72 s |
| total | 320,492 | 480.9 h | 23,894 | - |

Key properties:

- **Speaker-disjoint.** There are zero shared speakers and zero shared clip ids
  across every split pair. More than half of the test speakers contribute exactly
  one utterance. A high score cannot come from remembering a voice.
- **Audio format.** 64 kbps mono MPEG-1 Layer III stored at 48 kHz; our front end
  resamples to 16 kHz. Spectral flatness is 0.015, which indicates tonal speech
  rather than noise. No clip in the sample showed heavy distortion.
- **A real shift.** Test audio is 2.6 dB quieter and 12 percent slower than
  training audio. Per-utterance CMVN is therefore mandatory, not decorative.
- **About 30 percent of frames are non-speech.** This matters for the
  reliability story: on clean read speech, most of the audio is easy, so there is
  little for a reliability model to do.
- **Text.** 3.2 percent of running English tokens are absent from CMUdict; these
  are mostly British spellings and neologisms. German is 1.08 times the English
  token count, so alignment is not stretched. Two rows of 320,492 are degenerate
  (0.0006 percent); one documented filter rule handles them.
- **Durations.** From our 3,000-clip stratified sample: 3-6 s 56.8 percent,
  6-10 s 37.0 percent, 0-3 s 5.1 percent, 10-20 s 1.1 percent, above 20 s 0.0
  percent. Median is 5.3-5.8 s and p95 is 8.3-9.7 s, so a clip is under about
  1,000 frames. That sets the size of every lattice.

One technical note: the per-split audio hours in the deck (430.1 / 26.1 / 24.7)
come from the corpus estimate used throughout the project. A separate
3,000-clip decode sample estimates 484.9 plus or minus 5.6 hours for the whole
corpus, about 0.8 percent higher. The difference is sampling noise, not a data
problem, and the deck uses the conservative project numbers consistently.

Why this slide matters: because the corpus is clean and speaker-disjoint, any
failure we see is ours. It is not noise, not speaker leakage, and not a corpus
design artefact.

## A5. The pipeline, block by block

### Block 1 - Features (deterministic)

- 25 ms Hamming window, 10 ms hop, so 100 frames per second.
- 512-point FFT; 26 mel filters from 20 Hz to 7.6 kHz; 13 cepstral coefficients.
- First and second deltas: 13 + 13 + 13 = 39 dimensions.
- Per-utterance cepstral mean and variance normalisation (CMVN).
- Output: a `(T, 39)` float32 array, where `T` is the number of frames.
- Cost: the full corpus caches to about 13.5 GB in float16.

There is no probability in this block. The same audio always produces the same 39
numbers. That is exactly why Block 1 cannot supply an uncertainty signal: there
is no hidden variable and no distribution. The first probability enters in Block
2's emission model.

### Block 2 - Acoustic model (GMM-HMM)

- Monophone HMM: three states per phone, self-loop and forward transitions only.
- 40 phones including silence; 120 phone states in total.
- Emissions: diagonal-covariance Gaussian mixtures, 8 components before the
  repair and 16 after.
- Inference: forward-backward for likelihood and state posteriors; Viterbi for
  the best state path.
- Learning: Baum-Welch / EM. In the reported large runs we used the segmental
  k-means (Viterbi) variant for speed; the exact soft-EM recursions are
  implemented and unit-tested.
- Output: a log-probability for every (frame, state) pair.

### Block 3 - Decoder

- Token passing over a prefix tree of pronunciations.
- A token is a tree node, an HMM state, and the last completed word.
- At each frame: extend one state, score the emission, recombine identical
  histories, prune tokens behind the beam.
- Score: `alpha * acoustic + beta * LM + gamma * word count`.
- Beam width 200 in the log domain; `alpha = 1.0`, `beta = 0.6`, `gamma = 0.0`
  in the baseline configuration.
- Output: an English word sequence.

### Block 3b - Reliability-augmented HMM (our contribution)

- Hidden state becomes `(s_t, r_t)`, with `r_t` in `{reliable, unreliable}`.
- Reliability has its own transition matrix, with high self-transition
  probability, so a burst persists across frames.
- Emission when unreliable: `N(x; mu_s, kappa * Sigma_s)`, with `kappa > 1`.
- Decoding marginalises `r_t`; the effective per-frame weight is
  `w_t = P(r_t = reliable | X)`, computed by forward-backward over the product
  chain.
- Training: EM over the product state space, with acoustic parameters held fixed
  in the reported ablation; the reliability prior and transitions are updated
  from soft counts.
- Weight computed in a two-pass protocol: weights come from the baseline
  hypothesis, then the decoder is rerun with those weights. This is an
  approximation and is labelled as such.

### Block 4 - Alignment HMM

- A second HMM, but the random variables are words, not audio.
- State: the current English position. Observation: a German word. Emission:
  a lexical translation probability.
- Length model `P(J|I)`, jump-width transitions `P(a_j | a_{j-1}, I)`, and an
  explicit empty word with `p0 = 0.2`.
- Training: IBM Model 1 first, then the HMM, six iterations, Viterbi extraction,
  symmetrisation by intersection and union.
- Output: a lexical table `p(german | english)` and a set of alignments.

### Block 5 - Translation decoder

- Input: English words. Output: German words.
- Score: sum of log lexical probabilities plus `lambda` times the German trigram
  log-probability.
- Search: monotone beam over source positions; at each position emit nothing
  (null penalty) or one of the top translations.
- Tuned on validation only: `lambda = 0.1`, null penalty `-4`.
- Structural limits: monotone (no reordering) and word-based (no phrases). Both
  cap quality independently of recognition.

## A6. The reliability model in one page

The generative model is:

```
P(X, S, R) = pi(s_1) P(r_1) * prod_t [ P(s_t | s_{t-1}) P(r_t | r_{t-1}) P(x_t | s_t, r_t) ]

P(x | s, reliable)   = N(x ; mu_s, Sigma_s)
P(x | s, unreliable) = N(x ; mu_s, kappa * Sigma_s),   kappa > 1
```

Three properties make this a model rather than a decoder patch:

1. **The weight is derived.** Decoding marginalises `r_t`; the effective weight
   is `w_t = P(r_t = reliable | X)`. There is no `alpha_t` to grid-search.
2. **Training is exact EM.** Baum-Welch runs over the product state space, so the
   likelihood is monotonically non-decreasing and the objective remains a genuine
   probability.
3. **Reliability is temporally coherent.** The chain `P(r_t | r_{t-1})` expresses
   burst structure, which per-frame entropy cannot represent.

Two honest caveats:

- **Identification.** With `kappa = 1` the two reliability values are
  indistinguishable and the posterior equals the prior. `kappa` is a modelling
  choice fixed in advance, not an estimated quantity.
- **Saturation.** Inflating a variance is penalised by the density
  normalisation, so large `kappa` makes almost every frame look reliable. Mean
  weight is 0.861 at `kappa = 2`, 0.964 at 4, and 0.987 at 8. The model does not
  behave like a sharp detector at this scale.

## A7. What was measured

### Recognition before the repair

| Run | n | WER | Substitutions | Deletions | Insertions | OOV |
|---|---:|---:|---:|---:|---:|---:|
| validation, full lexicon | 100 | 115.6 % | 855 | 54 | 195 | 29.1 % |
| validation, zero-OOV subset | 60 | 110.2 % | 329 | 31 | 84 | 0 % |
| test, full lexicon | 300 | 121.4 % | 2,507 | 112 | 734 | 24.3 % |

WER above 100 percent is not a typo. Emitting nothing gives exactly 100 percent
(all deletions); insertions push above that.

### Translation

| Condition | n | BLEU | chrF | Output length | Reference length |
|---|---:|---:|---:|---:|---:|
| from gold English transcripts | 150 | 7.46 | 34.65 | 8.99 | 10.30 |
| through the full cascade | 60 | 0.00 | 0.27 | 0.20 | 10.12 |

Translation in isolation works: the length is right and chrF is non-trivial.
Through the cascade it collapses, because the recogniser's output is too broken
to translate.

### The ablation that decides the claim

Four decodings of the same 60 utterances, identical acoustic model and search
settings:

| Condition | WER | Mean weight | Verdict |
|---|---:|---:|---|
| fixed scale | 127.7 % | 1.000 | baseline |
| entropy ramp | 123.1 % | 0.871 | cheap heuristic |
| smoothed entropy ramp | 120.3 % | 0.871 | strongest cheap competitor |
| RA-HMM (ours) | 125.3 % | 0.872 | does not beat it |

Every weighting beats the fixed scale. That sounds like support for weighting,
but it is not: when the acoustic model is weak, suppressing acoustic evidence
lets a better language prior win. The gain measures how bad the acoustics are,
not how good the weighting is. Our model loses to a five-line smoothed heuristic.
H2 fails, as pre-registered.

### Diagnostics

- **Frame state accuracy:** 24.5 percent against 0.8 percent chance for 120
  states. The model discriminates, but far below what recognition needs.
- **Mean margin** between best and second-best state: 2.62 nats.
- **Training likelihood:** -28,524.69 to -27,477.04 over two iterations.
- **Train WER equals test WER** at 158 percent: underfitting, not overfitting.
- **Kappa saturation:** mean weight 0.861 / 0.964 / 0.987 at kappa 2 / 4 / 8.
- **Posterior vs entropy correlation:** +0.06 / +0.07 / +0.03. The posterior
  tracks frame fit, not state ambiguity.
- **Alignment:** IBM1 log-likelihood -893,163 to -641,292; HMM -594,414 to
  -499,613 over six iterations, monotone at every step. Table coverage
  3,841 of 3,844. German LM vocabulary 36,579.

## A8. What is claimed and what is not

| Claimed | Not claimed |
|---|---|
| Reliability as a latent Markov state, inferred jointly with phones by exact EM | That we are first to use entropy, uncertainty, or reliability in HMM decoding |
| The per-frame weight is a posterior, not a tuned dial | That this system is competitive recognition |
| The objective remains a likelihood, with monotonic EM | That it improves noisy speech (our corpus is clean) |
| A pre-registered ablation including the strongest cheap competitor | That the RA-HMM beats that competitor - it does not |
| Two reproducible negative results plus a diagnosis | Novelty of the components |

The one-sentence honest claim: **we built the full cascade, proved where it
fails, proposed a model-level fix, measured that it is not enough on its own,
tested the standard levers, and reported that they did not fix it.**

## A9. The repair attempt and its result

The diagnosis said the acoustic model is the bottleneck. We pulled four standard
levers, all aimed at frame accuracy:

| Lever | Before | After | Why it should help |
|---|---|---|---|
| Training data | 6,000 utts (8.8 h) | 20,000 utts (32.4 h) | more frames per state, so each Gaussian is estimated from more evidence |
| Re-estimation | 2 iterations | 4 iterations | each pass sharpens the alignment |
| Mixtures | 8 per state | 16 per state | more capacity for the spread of a phone's acoustics |
| Vocabulary | 2,000 words | 5,000 words | measured OOV fell from 29.1 % to 17.4 % on validation |
| Parallel training | single core, about 2 h per iteration | 14 workers | makes the run affordable in hours, not days |

Everything else is held constant: same features, same decoder, same search
settings, same test set, same metrics. That is what makes the comparison
attributable. The run completed in **9,604 seconds**.

The result was a regression:

| Metric | Before | After |
|---|---:|---:|
| Frame accuracy, same 2k lexicon | 24.5 % | 24.1 % |
| Validation WER | 115.6 % | 148.3 % |
| Test WER | 121.4 % | 145.4 % |
| OOV, validation | 29.1 % | 17.4 % |
| OOV, test | 24.3 % | 13.7 % |
| Gold BLEU / chrF | 7.46 / 34.65 | 7.46 / 34.65 |
| Cascade BLEU / chrF | 0.00 / 0.27 | 0.23 / 18.73 |
| Cascade output length | 0.20 / 10.12 | 14.55 / 10.12 |

The model is **more confident, not more correct**. The mean margin between the
best and second-best state rose from 2.63 to 2.90 nats, and the mean emission
log-likelihood of the true path improved from -43.01 to -42.22 per frame, but
frame accuracy fell. With the old 2,000-word lexicon, validation WER was
**152.9 percent**, so the acoustic model itself regressed, not just the
vocabulary. In the configured 5k run, insertions rose from 195 to 522 on
validation and from 734 to 1,393 on test.

The cascade chrF rise is a length artefact: the output is 14.55 words against a
reference of 10.12, 44 percent too long. BLEU stays at 0.23.

**What is not in this run:** triphones with decision-tree tying. They are the
largest single lever (the literature reports 20-30 points of frame accuracy),
but they require expanding the decoder from phone nodes to context-dependent
states. They are named as the next step, not claimed as done.

The honest conclusion: the diagnosis localised the block, but **these four
levers did not fix it**. The next step is triphones and a controlled mixture
ablation to find out why 16 mixtures did not raise frame accuracy.

## A10. Repository map and reproduction

| Path | What it contains |
|---|---|
| `src/` | 14 modules: features, text normalisation, lexicon, GMM, HMM, acoustic model, decoder, language model, alignment, translation, reliability, metrics, shared utilities |
| `tests/` | 11 files, 244 unit tests |
| `scripts/` | 21 scripts: fetch, verify, analyse, extract features, train, decode, evaluate, diagnose, tables, paper, guide |
| `experiments/` | 19 result files; every number in the deck comes from here |
| `docs/paper/` | paper draft, generated tables, PDF |
| `docs/problem_statement.md` | the novelty argument clause by clause |
| `docs/literature_matrix.md` | 30 verified works with quartiles and relevance |
| `config.yaml` | every hyperparameter in one place |
| `CODE_MAP.md` | file-by-file navigation |

Reproduction commands:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\fetch_covost2_en_de.py
.\.venv\Scripts\python.exe scripts\verify_covost2.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_all.py
```

`run_all.py` stages: features -> acoustic -> alignment -> baseline -> reliability
-> translation -> test -> tables. Each stage is idempotent, and acoustic training
checkpoints after every iteration.

## A11. The six invariants

These are correctness checks, not results. They are asserted as unit tests:

1. **Posterior normalisation:** state posteriors sum to one at every frame.
2. **Forward/backward agreement:** the total likelihood computed from the
   forward pass equals the one computed from the backward pass.
3. **Viterbi bound:** the best single path is never more likely than the sum over
   all paths.
4. **EM monotonicity:** the likelihood does not decrease from one iteration to
   the next.
5. **Recognition beats guessing:** on synthetic acoustics, the decoder recovers
   the known word sequence.
6. **Scale invariance at alpha = 1:** multiplying all acoustic scores by one
   changes nothing.

The reliability chain has its own check: the posterior weights are compared
against brute-force enumeration of all `(state, reliability)` paths. That is how
we know the implementation is correct even though the empirical result is
negative.

## A12. Threats to validity

State these before an examiner does. It builds credibility.

- **Small training subset.** 20,000 of 289,430 training utterances. The repair
  regressed; this may mean 16 mixtures and four passes are too much for this
  subset, not that more data is useless.
- **Monophone model.** No triphones, so coarticulation is not modelled. This is
  the largest known gap.
- **Clean read speech.** The corpus is not noisy, so a reliability model has
  little to detect.
- **Two-pass weights.** The ablation computes weights from the baseline
  hypothesis rather than jointly re-estimating them. This is an approximation.
- **Monotone, word-based translation.** No reordering and no phrases, so BLEU is
  capped independently of recognition.
- **No AER.** The corpus has no human word alignments; we report the alignment
  learning curve instead of an invented score.
- **WER above 100 percent.** This is a real property of a bad recogniser, not a
  scoring bug.
- **One test decode.** The test split was decoded once, after tuning on
  validation. That is deliberate, but it also means the test number is a single
  sample.
- **Speaker clustering.** Confidence intervals resample speakers, not utterances,
  because utterances from one speaker are correlated.

# Part B - Probability from zero

## B0. How to read this part

Each concept has four layers:

1. **The kid picture.** A story or everyday object. No symbols.
2. **The precise idea.** The definition and the formula.
3. **A tiny example.** Small enough to check by hand.
4. **Where it appears here.** The exact module or slide.

If you can explain the kid picture and the tiny example, you understand the
concept well enough to survive a viva. The formulas are there so you can point at
the deck and name each symbol.

## B1. Probability

### The kid picture

Imagine a bag with 10 balls: 4 red and 6 blue. If you close your eyes and pull
one ball, the chance of red is 4 out of 10. Probability is just a way to write
"how much of the bag is red" as a number between 0 and 1.

- 0 means impossible.
- 1 means certain.
- 0.5 means a fair coin.

### The precise idea

A probability is a number `P(A)` assigned to an event `A`, with three rules:

1. `P(A) >= 0` for every event.
2. `P(everything that can happen) = 1`.
3. If two events cannot happen together, the probability of either is the sum of
   their probabilities.

For equally likely outcomes, `P(A) = (number of outcomes in A) / (total number
of outcomes)`.

There are two philosophical readings. The **frequentist** reading says
probability is long-run frequency: flip the coin a million times. The
**Bayesian** reading says probability is a degree of belief that gets updated by
evidence. This project uses both: frequencies to estimate models, and Bayes to
update beliefs about hidden states.

### A tiny example

A fair die has six outcomes. The event "even" is `{2, 4, 6}`, so
`P(even) = 3/6 = 0.5`. The event "greater than 4" is `{5, 6}`, so
`P(>4) = 2/6 = 0.333`.

### Where it appears here

Every probability in the deck is a number like this:

- `P(W)` - how likely an English sentence is.
- `P(X|W)` - how likely the audio is, given the sentence.
- `P(r_t = reliable | X)` - how likely a frame is trustworthy, given all audio.
- `P(f_j | e_i)` - how likely a German word is for an English word.

## B2. Random variables

### The kid picture

A random variable is a labelled box whose value is not fixed until you look. "The
top face of the die" is a random variable. "The weather tomorrow" is a random
variable. "The number of red balls you pull" is a random variable.

### The precise idea

A random variable `X` is a function from outcomes to values. It can be:

- **Discrete:** values you can list, like `{1,2,3,4,5,6}` or
  `{reliable, unreliable}`.
- **Continuous:** values on a continuous scale, like a 39-dimensional acoustic
  vector.

A **realisation** is one observed value, written lowercase `x`. A **sequence**
is several realisations, written `x_1, ..., x_T`.

### A tiny example

Let `S` be the phone state at one frame. It might be one of 120 values. Let `X`
be the 39 numbers extracted from that frame. `S` is discrete; `X` is continuous.
We never observe `S` directly in training, which is why it is called hidden.

### Where it appears here

| Symbol | Type | Meaning |
|---|---|---|
| `X` | continuous sequence | all acoustic frames of an utterance |
| `x_t` | continuous vector | the 39 features at frame `t` |
| `S` | discrete sequence | the hidden phone-state sequence |
| `s_t` | discrete | the phone state at frame `t` |
| `R` | binary sequence | the hidden reliability sequence |
| `r_t` | binary | reliable or unreliable at frame `t` |
| `W` | discrete sequence | an English word sequence |
| `a` | discrete sequence | an alignment, one source position per target word |

## B3. Distributions

### The kid picture

A distribution is how the probability is spread across the possible values. A
fair die spreads 1/6 on each face. A loaded die puts more on 6 and less on 1.
Same box, different spread.

### The precise idea

For a discrete variable, a probability mass function `p(x)` gives the probability
of each value, and the values sum to 1. For a continuous variable, a probability
density function `p(x)` gives density, and the integral over all values is 1.
Density is not probability: a single exact value has probability zero, but a
small interval has probability approximately density times width.

### A tiny example

A loaded die: `P(1)=0.05`, `P(2)=0.05`, `P(3)=0.10`, `P(4)=0.10`, `P(5)=0.20`,
`P(6)=0.50`. The sum is 1.00. The distribution is skewed toward 6.

### Where it appears here

- The **transition matrix** is a discrete distribution for the next state, one
  row per current state; each row sums to 1.
- The **emission model** is a continuous distribution over 39-dimensional
  frames; we use a Gaussian mixture.
- The **language model** is a discrete distribution over the next word; each
  conditional distribution sums to 1 over the vocabulary.

## B4. Conditional probability

### The kid picture

You have 100 days. It rains on 30 of them. On 20 of the rainy days you carry an
umbrella. If I tell you "it is raining", the world shrinks to those 30 days. The
chance you have an umbrella is now 20 out of 30, not 20 out of 100.

### The precise idea

```
P(A | B) = P(A and B) / P(B),   provided P(B) > 0
```

`P(A|B)` is "the probability of A given that B is true". The vertical bar means
"given". Conditioning shrinks the sample space from all outcomes to the outcomes
where `B` holds.

### A tiny example

100 days: 30 rainy, 20 rainy-and-umbrella, 10 rainy-and-no-umbrella. Then
`P(umbrella | rain) = 20/30 = 0.667`. But
`P(umbrella and rain) = 20/100 = 0.20`. The conditional probability is larger
because the denominator is smaller.

### Where it appears here

| Conditional | Reads as |
|---|---|
| `P(x_t given s_t)` | how likely this frame is, if the hidden state is `s_t` |
| `P(s_t given s_{t-1})` | how likely this state is, given the previous state |
| `P(W given X)` | how likely this sentence is, given the audio |
| `P(r_t = reliable given X)` | how likely this frame is trustworthy, given all audio |
| `P(f_j given e_i)` | how likely this German word is for that English word |

## B5. Independence

### The kid picture

Two coin flips are independent: the first does not change the second. Rain today
and rain tomorrow are not independent: wet ground makes more rain more likely.
Speech frames are not independent either: the mouth moves continuously.

### The precise idea

`A` and `B` are independent if

```
P(A and B) = P(A) * P(B)
```

Equivalently, `P(A|B) = P(A)`. Independence makes big products easy, but it is a
strong assumption. Hidden Markov models make a controlled compromise: given the
hidden state, the observation at time `t` is assumed independent of everything
else. That is the **conditional independence** assumption.

### A tiny example

Two fair coins: `P(heads and heads) = 0.5 * 0.5 = 0.25`. But if the coins are
glued together, the probability is 0.5, not 0.25. The independence assumption
would be wrong.

### Where it appears here

The HMM assumes that, given the state sequence, the frames are conditionally
independent:

```
P(X | S) = product_t P(x_t | s_t)
```

This is false in reality - neighbouring frames are correlated - but it makes the
lattice tractable. The Markov chain on the states carries the temporal structure
that the independence assumption removes from the observations. This is an
assumption to state openly in a viva, not a truth to defend.

## B6. Bayes' rule

### The kid picture

A smoke alarm goes off. Is there a fire? The alarm is evidence, but alarms also
go off when someone burns toast. Bayes' rule tells you how to combine:

- how common fires are (the prior),
- how often the alarm rings when there is a fire (the likelihood),
- how often it rings when there is no fire (the false alarm rate).

The answer is a probability, not a yes or no.

### The precise idea

```
P(H | E) = P(E | H) * P(H) / P(E)
```

`H` is the hypothesis, `E` is the evidence. `P(H)` is the prior, `P(E|H)` is the
likelihood, `P(H|E)` is the posterior. The denominator `P(E)` is the probability
of the evidence under all hypotheses:

```
P(E) = sum_h P(E | h) * P(h)
```

### A tiny example

Suppose 1 percent of days have a fire: `P(F)=0.01`. The alarm rings on 90 percent
of fire days: `P(A|F)=0.90`. It rings on 5 percent of no-fire days:
`P(A|not F)=0.05`.

```
P(A) = 0.01*0.90 + 0.99*0.05 = 0.009 + 0.0495 = 0.0585
P(F|A) = 0.009 / 0.0585 = 0.1538
```

So when the alarm rings, there is only a 15.4 percent chance of fire. The base
rate matters. This is exactly the trap an over-confident acoustic model falls
into when it reads uncertainty from its own posteriors.

### Where it appears here

The decoder's objective is Bayes applied to sentences:

```
P(W | X) = P(X | W) * P(W) / P(X)
```

`P(X)` does not depend on `W`, so choosing the `W` that maximises `P(W|X)` is the
same as choosing the one that maximises `P(X|W) * P(W)`. In logs, that becomes
`log P(X|W) + log P(W)`, which is the decoder score with `alpha` and `beta` as
scales.

The reliability weight is also a Bayes posterior:

```
w_t = P(r_t = reliable | X)
```

It combines the prior belief about reliability, the transition from the previous
frame, and how well the frame fits each version of the emission.

## B7. Markov chains

### The kid picture

A goldfish swims between two bowls. Where it goes next depends only on which bowl
it is in now, not on the whole history of bowls. That is the Markov property:
the present is enough; the past is summarised by the current state.

### The precise idea

A Markov chain has:

- a set of states,
- a start distribution `pi`,
- a transition matrix `A`, where `a_ij = P(state j at t | state i at t-1)`.

Each row of `A` sums to 1. The chain is **first-order** because the next state
depends only on the current one:

```
P(s_t | s_{t-1}, s_{t-2}, ...) = P(s_t | s_{t-1})
```

### A tiny example

Two states: Sunny and Rainy.

```
A = [ 0.8  0.2 ]   from Sunny
    [ 0.3  0.7 ]   from Rainy
```

Start Sunny. The chance of Rainy on day 2 is 0.2. The chance of Rainy on day 3
is:

```
P(day2 Sunny)*P(Sunny->Rainy) + P(day2 Rainy)*P(Rainy->Rainy)
= 0.8*0.2 + 0.2*0.7
= 0.16 + 0.14
= 0.30
```

The chain mixes over time. The long-run fraction of rainy days is determined by
the transition matrix, not by the start.

### Where it appears here

- **Phone states:** transition matrix `A`, with a high self-loop probability
  (initialised at 0.7) so a phone tends to stay in the same state for several
  frames.
- **Reliability:** a second two-state chain, self-loop 0.95 when reliable and 0.8
  when unreliable, so a burst persists.
- **Alignment:** a first-order chain over English positions, with jump-width
  transitions.

## B8. Hidden Markov models

### The kid picture

You are in a room and cannot see a frog in the next room. You hear splashes. The
frog is either on the left lily pad or the right lily pad. Each pad makes a
different kind of splash. You hear a sequence of splashes and want to know where
the frog was, or how likely the whole sound is. The frog is the hidden state; the
splash is the observation.

### The precise idea

An HMM has:

- hidden states `s_t`,
- observations `x_t`,
- start probabilities `pi(s_1)`,
- transitions `P(s_t | s_{t-1})`,
- emissions `P(x_t | s_t)`.

The joint probability of a state sequence and an observation sequence is:

```
P(X, S) = pi(s_1) * product_{t=2..T} P(s_t | s_{t-1}) * product_{t=1..T} P(x_t | s_t)
```

The observation likelihood is the sum over all possible state sequences:

```
P(X) = sum_S P(X, S)
```

That sum is over exponentially many paths, which is why we need the forward
algorithm.

### A tiny example

Two states `S1`, `S2`; two observations `A`, `B`.

```
start:       pi = [0.6, 0.4]
transitions: S1->S1 0.7, S1->S2 0.3
             S2->S1 0.4, S2->S2 0.6
emissions:   S1: A 0.9, B 0.1
             S2: A 0.2, B 0.8
```

Observe `A` then `B`. There are four possible state paths:

| Path | Probability |
|---|---:|
| S1, S1 | 0.6*0.9 * 0.7*0.1 = 0.0378 |
| S1, S2 | 0.6*0.9 * 0.3*0.8 = 0.1296 |
| S2, S1 | 0.4*0.2 * 0.4*0.1 = 0.0032 |
| S2, S2 | 0.4*0.2 * 0.6*0.8 = 0.0384 |

The total likelihood is `0.0378 + 0.1296 + 0.0032 + 0.0384 = 0.2090`. The most
likely path is `S1, S2` with probability 0.1296.

### Where it appears here

- **Block 2:** hidden phone states, observed acoustic frames. 120 states, 3
  states per phone, Gaussian-mixture emissions.
- **Block 4:** hidden English positions, observed German words. The same
  first-order machinery, but the emissions are lexical probabilities and there is
  no audio.

## B9. The forward algorithm

### The kid picture

Instead of listing every possible secret path and adding them up, you walk
forward one frame at a time and keep a running total for each state. When you
reach the end, the totals contain the sum over all paths, without ever listing
them.

### The precise idea

Define the forward variable:

```
alpha_1(i) = pi_i * b_i(x_1)
alpha_t(j) = [ sum_i alpha_{t-1}(i) * a_ij ] * b_j(x_t)
P(X) = sum_i alpha_T(i)
```

`b_j(x_t)` is the emission probability of observation `x_t` in state `j`.
Each step costs `N^2` for `N` states, so the whole sequence costs `O(N^2 T)`
instead of `O(N^T)`.

### A tiny example

Using the HMM above:

```
alpha_1(1) = 0.6 * 0.9 = 0.54
alpha_1(2) = 0.4 * 0.2 = 0.08

alpha_2(1) = (0.54*0.7 + 0.08*0.4) * 0.1 = 0.0410
alpha_2(2) = (0.54*0.3 + 0.08*0.6) * 0.8 = 0.1680

P(X) = 0.0410 + 0.1680 = 0.2090
```

This matches the enumeration, but we never listed the four paths.

### Where it appears here

- `src/hmm.py`, function `forward_backward`.
- Used for the utterance likelihood in training diagnostics.
- Used for state posteriors, which produce frame accuracy.
- Used inside the reliability model over the product state `(s, r)`.

## B10. Viterbi decoding

### The kid picture

Forward asks "how likely is this sound under any secret path?" Viterbi asks "what
is the single most likely secret path?" It is the difference between adding all
routes on a map and choosing the shortest one.

### The precise idea

Replace the sum in the forward recursion with a maximum, and keep a back-pointer:

```
delta_1(i) = pi_i * b_i(x_1)
delta_t(j) = max_i [ delta_{t-1}(i) * a_ij ] * b_j(x_t)
psi_t(j) = argmax_i [ delta_{t-1}(i) * a_ij ]
```

At the end, take the best final state and follow the back-pointers to recover the
path.

### A tiny example

Using the same HMM:

```
delta_1(1) = 0.54, delta_1(2) = 0.08
delta_2(1) = max(0.54*0.7, 0.08*0.4) * 0.1 = 0.0378
delta_2(2) = max(0.54*0.3, 0.08*0.6) * 0.8 = 0.1296
```

The best final score is 0.1296, and the path is `S1, S2`. Notice that the
Viterbi score (0.1296) is smaller than the total likelihood (0.2090). That is
always true: the best single path cannot be more probable than the sum of all
paths. This is one of our unit-test invariants.

### Where it appears here

- `src/hmm.py`, function `viterbi`.
- Used to extract the best phone-state path for diagnostics.
- Used in alignment to extract the best word alignment.
- Used in segmental k-means training to hard-align utterances.

## B11. EM and Baum-Welch

### The kid picture

You have two coins, but you do not know which coin produced each flip. You also
do not know the coins' biases. Chicken and egg: to know the coins you need to know
which coin was used; to know which coin was used you need the coins.

EM solves this by taking turns. Guess the biases, compute the probability that
each flip came from each coin, use those soft counts to update the biases, and
repeat. Each round improves the likelihood.

### The precise idea

The **E-step** computes the posterior probability of the hidden variables given
the current parameters. For an HMM:

```
gamma_t(i) = alpha_t(i) * beta_t(i) / P(X)
xi_t(i,j) = alpha_t(i) * a_ij * b_j(x_{t+1}) * beta_{t+1}(j) / P(X)
```

`gamma_t(i)` is the probability of being in state `i` at frame `t`.
`xi_t(i,j)` is the probability of the transition `i -> j` at frame `t`.

The **M-step** re-estimates the parameters from those soft counts:

```
a_ij = sum_t xi_t(i,j) / sum_t gamma_t(i)
mu_j = sum_t gamma_t(j) * x_t / sum_t gamma_t(j)
```

EM guarantees that the likelihood never decreases. It can stop at a local
maximum, which is why initialisation matters. We use a flat start: frames are
distributed uniformly over the phone-state lattice implied by the transcript.

### A tiny example

Suppose a state is occupied with probability 0.8 at frame 1 and 0.2 at frame 2.
Its mean is a weighted average of the two frames: `0.8*x_1 + 0.2*x_2`, divided by
`0.8+0.2`. Soft counts are just weighted averages. Hard assignment would pick one
frame and ignore the other; EM keeps both, weighted by belief.

### Where it appears here

- `src/gmm.py`, `DiagonalGMM.fit` - mixture weights, means, variances.
- `src/hmm.py`, `forward_backward` - gamma and xi.
- `src/align.py` - EM over word alignments.
- `src/reliability.py` - EM over the product state `(s, r)`.

## B12. Gaussians and Gaussian mixtures

### The kid picture

A bell curve is a hill of beliefs: most values near the middle, fewer far away.
If one hill is not enough - for example, heights of children and adults in one
room - use several hills and give each a weight. That is a Gaussian mixture.

### The precise idea

A one-dimensional Gaussian is:

```
N(x; mu, sigma^2) = 1/(sqrt(2*pi*sigma^2)) * exp(-(x-mu)^2 / (2*sigma^2))
```

`mu` is the centre, `sigma^2` is the spread. In 39 dimensions, `mu` is a vector
and `Sigma` is a covariance matrix. A diagonal covariance assumes the dimensions
are uncorrelated, which reduces the parameters from about 780 to 39 per
component.

A Gaussian mixture with `K` components is:

```
p(x) = sum_{k=1..K} w_k * N(x; mu_k, Sigma_k),   sum_k w_k = 1
```

### A tiny example

One dimension. Component A: `mu=0`, `sigma=1`, weight 0.7. Component B:
`mu=3`, `sigma=0.5`, weight 0.3. At `x=0`, the density is mostly A. At `x=3`, it
is mostly B. The mixture can represent a two-humped distribution that a single
Gaussian cannot.

### Where it appears here

- `src/gmm.py` implements diagonal-covariance GMMs with EM, variance floors, and
  deterministic initialisation.
- The acoustic model has one GMM per phone state: 8 components before the
  repair, 16 after.
- The reliability model uses the same mixture with variances multiplied by
  `kappa` when the frame is unreliable.

## B13. Log probabilities

### The kid picture

Multiplying many small probabilities is like multiplying many tiny fractions. The
result becomes so small that the computer rounds it to zero. Adding logarithms is
the same comparison without the underflow: `log(a*b) = log(a) + log(b)`.

### The precise idea

Probabilities are in `[0,1]`; logs are in `(-infinity, 0]`. A product becomes a
sum. A sum of probabilities becomes a `logsumexp`:

```
log(sum_i p_i) = max_i log p_i + log(sum_i exp(log p_i - max_i log p_i))
```

The max subtraction keeps the exponentials from overflowing. All our lattices
run in log space, and the beam is a log-domain margin.

### A tiny example

`0.1 * 0.1 = 0.01`. In logs: `log(0.1) = -2.3026`, so the sum is `-4.6052`, which
is `log(0.01)`. For 1,000 frames, the product underflows; the sum of logs does
not.

### Where it appears here

- `src/hmm.py` and `src/decode.py` work in natural-log space.
- `src/lm.py` returns log-probabilities.
- The decoder beam is `200` in log space.

## B14. MAP decision

### The kid picture

You hear "recognize speech" but it could be "wreck a nice beach". You pick the
sentence that is most probable given the sound and the language. That is a
maximum a posteriori decision: choose the hypothesis with the highest posterior.

### The precise idea

```
W_hat = argmax_W P(W | X)
      = argmax_W [ P(X | W) * P(W) ]
```

In logs and with scales:

```
W_hat = argmax_W [ alpha * log P(X|W) + beta * log P(W) + gamma * |W| ]
```

`alpha` controls how much we trust the acoustics, `beta` how much we trust the
language model, and `gamma` charges a penalty per word (which controls length).

### A tiny example

Two candidate sentences:

- A: acoustic log-prob -10, language log-prob -8.
- B: acoustic log-prob -12, language log-prob -3.

With `alpha=1`, `beta=1`, `gamma=0`, A scores -18 and B scores -15, so B wins
even though its acoustics are worse. The language model changed the decision.
This is exactly why a weak acoustic model plus a strong language model can look
"better" when you suppress the acoustics - the uninteresting effect in our
ablation.

### Where it appears here

- `src/decode.py` implements the objective and the search.
- Slide 9 shows the formula and the legend.
- The reliability model changes `alpha` into `w_t`, a per-frame weight.

## B15. Beam search

### The kid picture

You are exploring a maze and cannot try every corridor. Keep a shortlist of the
best partial routes. At each step, extend every route on the shortlist, score the
new routes, keep the best `K`, and throw the rest away. The shortlist is the beam.

### The precise idea

Token passing:

1. **Extend:** each token advances one HMM state, or starts a new word.
2. **Score:** add the acoustic score; at a word boundary add the language-model
   score and the word penalty.
3. **Recombine:** tokens with the same `(tree node, HMM state, last word)` are
   merged, keeping the better score.
4. **Prune:** drop tokens whose score is more than `beam` behind the best.

Recombination is exact when two paths share the same future. Pruning is not: a
discarded token cannot come back, even if later audio would prove it right. That
is a search error, and it is one reason a decoder can fail even with good
acoustics.

### A tiny example

Scores after one frame: -5, -8, -12, -20. With a beam of 6, the best is -5, so
anything below -11 is pruned. The -20 token is gone. If the true word needed that
path, the decoder can never recover it.

### Where it appears here

- `src/decode.py`, `decode(...)` with `beam=200`.
- The ablation uses the same beam for all four conditions, so differences are
  due to the weights, not the search.

## B16. Alignment and IBM models

### The kid picture

You have an English sentence and its German translation. Draw arrows from each
German word to the English word it came from. Some German words need an arrow to
"nothing" because German uses articles or particles that English does not.
Alignment is the set of arrows. We do not observe the arrows, so they are hidden
variables.

### The precise idea

IBM Model 1 assumes every alignment is equally likely and every English word can
produce any German word:

```
P(f, a | e) = (1/(I+1)^J) * product_j P(f_j | e_{a_j})
```

The HMM alignment model adds a first-order transition on the arrows:

```
P(f, a | e) = P(J|I) * product_j P(a_j | a_{j-1}, I) * P(f_j | e_{a_j})
```

`P(a_j | a_{j-1}, I)` is a jump-width distribution: neighbouring arrows are more
likely than far jumps. The empty word handles insertions. `P(f|e)` sums over all
alignments; EM does the sum, Viterbi extracts the best one.

### A tiny example

English: `the cat`. German: `die Katze`.

```
the  -> die
cat  -> Katze
```

If the German were `die Katze schläft`, the extra word `schläft` would align to
the empty word, or to `cat` if the model prefers. The alignment is a hidden
choice; the model assigns a probability to each choice.

### Where it appears here

- `src/align.py`: `train_ibm1`, `HMMAligner`, `symmetrise`.
- Block 4 on slide 11.
- The lexical table built from symmetrised alignments feeds Block 5.

## B17. The reliability-augmented HMM

### The kid picture

Imagine every frame has a little light switch: "trust me" or "do not trust me".
The switch is hidden. It tends to stay in the same position for several frames,
because a cough or a noise burst lasts longer than one frame. When the switch says
"do not trust me", the model is allowed to be less surprised by a strange sound.
The probability that the switch says "trust me" is the weight we put on that
frame.

### The precise idea

The hidden state becomes `(s_t, r_t)`, with `r_t` in `{reliable, unreliable}`.
The joint model is:

```
P(X, S, R) = pi(s_1) P(r_1) * product_t [
    P(s_t | s_{t-1}) P(r_t | r_{t-1}) P(x_t | s_t, r_t)
]

P(x | s, reliable)   = N(x; mu_s, Sigma_s)
P(x | s, unreliable) = N(x; mu_s, kappa * Sigma_s),   kappa > 1
```

Decoding marginalises `r_t`:

```
w_t = P(r_t = reliable | X)
```

computed by forward-backward over the product chain. This is the posterior
probability of the switch, not a hand-set number. Training is EM over the product
state space.

### A tiny example

One dimension. Reliable: `N(0,1)`. Unreliable: `N(0,4)`, so the variance is four
times larger. Prior: 0.85 reliable, 0.15 unreliable.

At `x=0`, the frame is exactly where the reliable model expects it:

```
density reliable   = 0.3989
density unreliable = 0.1995
posterior reliable = 0.85*0.3989 / (0.85*0.3989 + 0.15*0.1995) = 0.919
```

At `x=3`, the frame is far from the expected value:

```
density reliable   = 0.00443
density unreliable = 0.06476
posterior reliable = 0.85*0.00443 / (0.85*0.00443 + 0.15*0.06476) = 0.279
```

So a strange frame drops the trust from 0.919 to 0.279. That is the behaviour we
want. In the real model the emission is a mixture and `kappa` multiplies the
covariance; the arithmetic principle is the same.

### Why it does not automatically win

Two reasons, both measured:

1. **Saturation.** Inflating a variance lowers the peak density through the
   normalisation term, so at large `kappa` almost every frame looks reliable. Mean
   weight is 0.861 at `kappa=2`, 0.964 at 4, 0.987 at 8. The switch loses its
   discrimination.
2. **Clean audio.** On clean read speech, most frames really are reliable, so
   there is little to detect. The strongest cheap competitor, a smoothed entropy
   ramp, is already good at this scale. Our model loses 125.3 to 120.3.

### Where it appears here

- `src/reliability.py`: `ReliabilityParams`, `inflated_emission`,
  `frame_weights`, `fit_params`.
- Slide 5 (model), slide 10 (measurement), slide 14 (ablation).

## B18. Evaluation metrics

### Word error rate (WER)

**Kid picture.** Line up the reference sentence and the hypothesis. Every wrong
word, missing word, or extra word is a mistake. Divide mistakes by reference
length.

**Precise idea.**

```
WER = (S + D + I) / N_ref
```

`S` substitutions, `D` deletions, `I` insertions, `N_ref` reference words. The
alignment is a minimum edit distance, so order matters.

**Tiny example.** Reference: `the cat sat` (3 words). Hypothesis: `the cat sit`.
One substitution, so `WER = 1/3 = 33.3 %`. Emitting nothing gives 3 deletions,
`WER = 100 %`. Four insertions with no other errors gives `4/3 = 133 %`, which is
how WER exceeds 100.

**Where it appears.** `src/eval.py`, `corpus_wer`; slides 13 and 14.

### Frame state accuracy

**Kid picture.** For every frame, ask: did the model's best guess about the
hidden phone state match the state chosen by the true transcript? Count the
matches.

**Precise idea.** Fraction of frames where `argmax_i P(s_t=i | X)` equals the
state on the forced alignment of the true transcript. Chance is `1/120 = 0.83 %`.

**Tiny example.** 1,000 frames, 245 correct: `24.5 %`. That is about 30 times
chance, which sounds impressive until you remember that recognition needs most
frames correct, not one in four.

**Where it appears.** The diagnostic that localises the failure. Slide 13
explains it; slide 14 uses it.

### BLEU

**Kid picture.** Compare the hypothesis and the reference in chunks of one, two,
three, and four words. If the chunks match, reward it. If the hypothesis is too
short, punish it.

**Precise idea.**

```
BLEU = BP * exp( sum_{n=1..4} w_n * log p_n )
```

`p_n` is the fraction of hypothesis n-grams that appear in the reference, `w_n`
is usually 1/4, and `BP` is the brevity penalty. If any `p_n` is zero, BLEU is
zero because of the geometric mean.

**Tiny example.** Reference: `the cat sat on the mat`. Hypothesis:
`the cat is on the mat`. Unigram matches are strong, bigrams are moderate, but
there is no matching 4-gram, so BLEU collapses to 0.00. That is exactly what
happened through the cascade.

**Where it appears.** `src/eval.py`; slide 13; results on slide 14.

### chrF

**Kid picture.** Instead of whole words, compare character chunks. German builds
long compound words, so character overlap is more forgiving than word overlap.

**Precise idea.** Character n-gram precision and recall, combined as an F-score:

```
chrF = (1+beta^2) * P * R / (beta^2 * P + R)
```

**Tiny example.** `Kinderzimmer` and `Kinderzimmern` share most character
n-grams, so chrF gives partial credit even though the words differ.

**Where it appears.** Slide 13; gold 34.65, cascade 0.27.

### OOV rate and length ratio

- **OOV rate:** percentage of reference tokens not in the closed vocabulary. It
  is a ceiling: 29.1 percent OOV means those words can never be produced. It is
  not a model score.
- **Length ratio:** mean output length divided by mean reference length. It
  catches a decoder that collapses: 8.99/10.30 is healthy, 0.20/10.12 is a
  collapse.

## B19. Confidence intervals by bootstrap

### The kid picture

You have 100 speakers, not 100 independent utterances. To know how uncertain a
score is, pretend to re-run the experiment by drawing speakers from a hat, with
replacement, and compute the score each time. The spread of those scores is the
uncertainty.

### The precise idea

Resample speakers with replacement `B` times (we use 1,000), compute the metric on
each resample, and take the 2.5 and 97.5 percentiles. This is a percentile
bootstrap. Clustering by speaker is essential because utterances from one speaker
are correlated; resampling utterances would make the interval too narrow.

### A tiny example

Five speakers with WER 0.8, 1.0, 1.2, 1.4, 1.6. Resampling might give
1.0, 1.0, 1.2, 1.6, 1.6; the mean moves. Repeating this 1,000 times gives a
distribution of means, and the middle 95 percent is the interval.

### Where it appears here

- `src/eval.py`, `bootstrap_ci`.
- Every confidence interval in the paper is speaker-clustered.

## B20. Concept map: where each idea lives

| Concept | Slide | Module |
|---|---|---|
| Probability, distributions | 3, 5 | everywhere |
| Conditional probability, Bayes | 5, 9 | `decode.py`, `reliability.py` |
| Markov chain | 8, 10, 11 | `hmm.py`, `reliability.py`, `align.py` |
| HMM joint likelihood | 8 | `hmm.py`, `acoustic.py` |
| Forward algorithm | 8, 10 | `hmm.py` |
| Viterbi | 8, 11 | `hmm.py`, `align.py` |
| Baum-Welch / EM | 8, 11 | `gmm.py`, `hmm.py`, `align.py` |
| Gaussian mixture | 8 | `gmm.py` |
| Log probabilities | 8, 9 | `hmm.py`, `decode.py`, `lm.py` |
| MAP decision | 9 | `decode.py` |
| Beam search | 9, 12 | `decode.py`, `translate.py` |
| Alignment / IBM1 | 11 | `align.py` |
| Product-state HMM | 5, 10 | `reliability.py` |
| WER, BLEU, chrF | 13, 14 | `eval.py` |
| Bootstrap | 13 | `eval.py` |

# Part C - Slide by slide

The scripts below are written to be spoken, not read. They are about 60 to 90
seconds per slide; the whole deck runs 20 to 25 minutes if you keep to them.
Bold text marks the words to stress. Square brackets mark a place where you
should point at the screen.

If you are nervous, learn only the first sentence and the last sentence of each
script. The middle can be reconstructed from the slide.

---

## C1. Slide 1 - Title

**Time:** 40 seconds.
**Purpose:** Say who you are, what the system does, and what the honest headline
is. Do not explain the method yet.

**On screen:** Title, course, names, guide, four stats, three claims, thesis.

**Script.**

Good morning. We are **N. Jaswanth Sriram**, **P. Yeshwanth**, and
**M. Vijay Bhanu**. Our guide is **Dr. Nagesh Subbanna**, and this is our final
review for **22AIE301, Probabilistic Reasoning**.

Our project is an **English-to-German speech translation system built from
scratch** with probabilistic models. English audio goes in; German text comes
out. The pipeline has two hidden Markov models: one recognises English speech,
and one aligns English and German words so that translation can be learned.
Everything is numpy and scipy on a CPU - **no Kaldi, no PyTorch, no pretrained
model**.

The headline is honest. We built the full cascade and found **where** it fails.
The deck contains **two negative results**, both measured and reported. The
reliability model did not beat a smoothed heuristic, and the four-lever repair
did not fix recognition: frame accuracy stayed at 24.1 percent and validation WER
rose to 148.3. [Point at the four stats.] Two hundred and forty-four unit tests,
four foundational papers implemented, 24.5 percent frame accuracy before, 24.1
percent after the repair.

**Bridge:** Let me show you the map.

---

## C2. Slide 2 - Index

**Time:** 35 seconds.
**Purpose:** Give the audience the structure so they can follow the detail.

**On screen:** Three columns: Part A, Part B, Part C.

**Script.**

The talk has three parts. **Part A** is the problem and the plan: the problem
statement, the dataset, the proposed solution, and the system architecture.
**Part B** walks through each block and the probability model inside it:
features, the acoustic model, the decoder, our reliability extension, alignment,
and translation. **Part C** is measurement: the metrics, the results before the
repair, the repair itself, the results after, and the conclusion.

The rule at the bottom is the one we hold ourselves to. **Every formula in this
deck is followed by a legend naming each symbol, and every number is generated
from a result file, not typed by hand.** If you see a number, there is a JSON
file behind it.

**Bridge:** Part A. What exactly is the problem?

---

## C3. Slide 3 - Problem statement

**Time:** 100 seconds.
**Purpose:** Make the audience feel the modelling problem before any solution.

**On screen:** A paragraph, a 28-frame figure, three gap cards, a question line.

**Script.**

Conventional HMM decoding uses **one acoustic scale, alpha, for the whole
utterance**. A clean vowel and a frame buried under a cough are trusted exactly
the same. In a cascade this matters more than it looks: the recogniser is the
first stage, and **a frame it misreads cannot be recovered by the German
translator**.

[Point at the figure.] This is one utterance, 28 frames. Five consecutive frames
are a noise burst. The blue line is the baseline: every frame gets the same
weight. The green line is what we are asking for: a weight that drops over the
burst, inferred per frame.

The literature has attacked this, but our survey found **three structural
gaps**. First, once the weight varies per frame and is computed outside the
model, **the objective stops being a probability**; the MAP guarantee is lost and
the weight has to be hand-tuned. Second, **the reliability signal is circular or
unvalidated**: entropy is read from the same posteriors being corrected, or a
mask is imported from an estimator that can fail silently. Third, **temporal
structure is absent**: a burst lasts tens of frames, but per-frame statistics
treat each frame alone; smoothing with a hand-set time constant is not a
probabilistic state.

**Bridge:** Before any model, the data.

---

## C4. Slide 4 - Dataset

**Time:** 90 seconds.
**Purpose:** Establish that the data is clean and speaker-disjoint, so failures
are ours.

**On screen:** Four panels: splits table, acoustic profile, duration histogram,
text profile.

**Script.**

We use **CoVoST 2 en_de**, and we verified it ourselves: **320,492 rows, 480.9
hours**. The split is 289,430 training utterances, 15,531 validation, and 15,531
test. The important property is **speaker-disjoint**: zero shared speakers and
zero shared clip ids across every split pair. More than half of the test speakers
appear exactly once. A good score cannot come from remembering a voice.

[Point at the acoustic panel.] The corpus is clean: 64 kbps mono MP3 stored at
48 kHz, resampled to 16 kHz by our front end; spectral flatness 0.015; no heavily
distorted clips. But there is a real shift: **test is 2.6 dB quieter and 12
percent slower than training**. That is why per-utterance CMVN is mandatory, not
optional.

[Point at the histogram.] This is our own 3,000-clip sample. **56.8 percent of
clips are 3 to 6 seconds, 37 percent are 6 to 10**, and the tail is tiny. That is
under about 1,000 frames per clip, which sets the size of every lattice.

Text side: **3.2 percent** of English tokens are out of vocabulary against
CMUdict, and German is **1.08 times** the English token count, so alignment is
not stretched. The point of the slide: the corpus is clean and speaker-disjoint,
so **any failure we see is ours** - not noise, not speaker leakage, not a corpus
design artefact.

**Bridge:** So what do we propose?

---

## C5. Slide 5 - Proposed solution and novelty

**Time:** 110 seconds.
**Purpose:** Explain the model and state the novelty claim narrowly and
honestly.

**On screen:** Left: model equations and seven-row legend. Right: six novelty
points and an honesty note.

**Script.**

We make reliability a **hidden state**. The state becomes a pair: the phone state
`s_t` and a binary reliability state `r_t`. The pair is a **product Markov
chain**. When `r_t` is unreliable, the emission is the same Gaussian mixture with
every variance multiplied by **kappa**, so a frame that disagrees with the state
is penalised less. Decoding marginalises `r_t`; the effective weight is
**`w_t = P(r_t = reliable | X)`**, computed by forward-backward. There is no
`alpha_t` to grid-search: **the weight is an output of inference**. Training is
exact EM over the product state space, so **the objective stays a likelihood**.

The novelty claim is narrow. **Claimed:** reliability as a latent Markov state,
inferred jointly with the phone sequence, whose posterior is the decoder weight.
**Not claimed:** first use of entropy, uncertainty, or reliability in HMM
decoding - all of that is published. **Not claimed:** that it beats the
heuristics; later we measure that it does not.

[Point at the right panel.] Three points make the claim precise. The weight is
**derived, not tuned**. The objective is **still a likelihood**. And the
hypothesis was **pre-registered and falsified**: H2 predicted a win over the
smoothed entropy ramp, and it lost 125.3 to 120.3 percent WER. We report that as
the result.

**Bridge:** Here is how the pieces fit together.

---

## C6. Slide 6 - System architecture

**Time:** 75 seconds.
**Purpose:** Give the audience the full pipeline and the data contract.

**On screen:** Five full-width flow rows, each with block number, operation,
method, and probability type; two footer callouts.

**Script.**

Five blocks, top to bottom. **Block 1** turns the waveform into 39-dimensional
frames, 100 per second: MFCC and CMVN, deterministic. **Block 2** is the acoustic
model: a GMM-HMM with 120 phone states, forward-backward for likelihood and
posteriors, Viterbi for the best state path, Baum-Welch to train. **Block 3** is
the decoder: token passing over a pronunciation tree, combining acoustic score,
language model, and word penalty. **Block 4** is the second HMM: word alignment,
where states are English positions and emissions are lexical probabilities.
**Block 5** is translation: a lexical table plus a German trigram model and a
monotone beam.

[Point at the data contract.] The numbers to remember: 16 kHz samples, `T/160`
frames, 39 numbers per frame, then state posteriors, English words, one source
index per German word, German words. Only Blocks 2 to 5 are probabilistic.
**Block 1 is arithmetic**; it cannot supply an uncertainty signal.

**Bridge:** Let us take the blocks one at a time, starting with the only
deterministic one.

---

## C7. Slide 7 - Block 1, features

**Time:** 70 seconds.
**Purpose:** Explain MFCC and why this block cannot provide uncertainty.

**On screen:** Four panels: what it is, probability concept, formula and legend,
how it is applied.

**Script.**

Block 1 is **deterministic**. A 25-millisecond Hamming window every 10
milliseconds gives 100 frames per second. We take a 512-point FFT, apply 26 mel
filters, keep 13 cepstra, add first and second deltas, and get **39 dimensions**.
Then per-utterance CMVN removes the channel and loudness shift.

[Point at the probability panel.] There is **no probability here**: the same
audio always produces the same 39 numbers. That is exactly why this block cannot
supply an uncertainty signal. The first probability enters in Block 2's emission
model.

Two implementation notes. CMVN is mandatory because test is 2.6 dB quieter. And
39 dimensions are chosen so **diagonal-covariance Gaussians** in Block 2 are
adequate. The corpus caches to about **13.5 gigabytes** in float16, which is why
feature extraction is a separate stage.

**Bridge:** Now the first probabilistic block.

---

## C8. Slide 8 - Block 2, acoustic model

**Time:** 100 seconds.
**Purpose:** Explain the HMM and the three exact recursions; introduce the
diagnostic that finds the root cause.

**On screen:** What it is, probability concept, two formula columns with legends,
how it is applied.

**Script.**

The acoustic model is a **hidden Markov chain**. The hidden state is the phone
state; we never observe it in training. The model has a start distribution `pi`,
a transition matrix `A`, and emission densities `B`, which are
diagonal-covariance Gaussian mixtures. The joint probability is `pi` of the first
state times the product of transitions and emissions.

[Point at the formula panel.] There are **three questions**, and each has an
exact recursion on the same lattice. **Likelihood:** the forward variable sums
over all paths; because it reuses the previous frame, it costs `N^2 T` instead of
`N^T`. **Best path:** Viterbi replaces sum with max and keeps back-pointers.
**Learning:** Baum-Welch computes `gamma` and `xi`, the posterior state and
transition occupancies, and re-estimates `A` and `B`.

We verify **six invariants** as unit tests: posteriors sum to one, forward equals
backward, Viterbi is at most forward, EM is monotone, recognition beats guessing,
and scale invariance at `alpha = 1`.

[Point at the diagnostic.] The number that matters: **frame state accuracy was
24.5 percent against 0.8 percent chance**. The model discriminates, but far too
weakly for recognition.

**Bridge:** Given those frame scores, how do we choose words?

---

## C9. Slide 9 - Block 3, decoder

**Time:** 85 seconds.
**Purpose:** Explain the objective and the search, and set up the one factor we
change.

**On screen:** What it is, probability concept, objective and legend, token
passing.

**Script.**

The decoder turns frame scores into a word sequence. It maximises **alpha times
the acoustic log-likelihood, plus beta times the language-model log-probability,
plus gamma times the word count**. That is a **MAP decision over sequences**: by
Bayes, `P(W|X)` is proportional to `P(X|W) P(W)`; `alpha` and `beta` are scales on
the two terms.

[Point at the search panel.] The search is **token passing** over a pronunciation
tree. Each token is a tree node, an HMM state, and the last completed word. At
every frame it extends, scores the emission, **recombines** with any token in the
same state with the same last word, and **prunes** tokens behind the beam.
Recombination is exact when two paths share the same future; pruning is not,
because a discarded token cannot return. That is a real search error, but the
ablation shows it is not our bottleneck.

Our contribution changes **exactly one factor** here: `alpha` becomes `w_t`, a
per-frame posterior.

**Bridge:** That change is the next slide.

---

## C10. Slide 10 - Block 3b, reliability

**Time:** 100 seconds.
**Purpose:** Present the contribution and its measured behaviour without
overselling it.

**On screen:** What it is, probability concept, formula with legend, kappa table,
and the four-condition callout.

**Script.**

This is the contribution in one slide. The baseline uses **one alpha for the
whole utterance**. Ours uses **`w_t`, the posterior probability that frame `t` is
reliable**. To get it, we add a second hidden chain `r_t` with two values and its
own transition matrix. The emission for an unreliable frame is the same mixture
with variances multiplied by **kappa**. Decoding marginalises `r_t`, so `w_t`
comes out of forward-backward over the product chain.

[Point at the formula.] The first two lines are the two versions of the weight.
The last line is the marginalisation that produces the emission.

[Point at the table.] The measured behaviour is important and not flattering.
As kappa grows, the mean weight **saturates**: 0.861 at kappa 2, 0.964 at 4,
0.987 at 8. Inflating a variance is penalised by the density normalisation, so
almost every frame looks reliable. The posterior also correlates only weakly with
state entropy - plus 0.03 to plus 0.07 - because it tracks **frame fit**, not
state ambiguity.

[Point at the red callout.] And in the four-condition test, ours **loses** to the
smoothed entropy ramp: 125.3 versus 120.3 percent WER. That is the pre-registered
H2 failing, and we report it.

**Bridge:** The second HMM is the alignment model.

---

## C11. Slide 11 - Block 4, alignment

**Time:** 90 seconds.
**Purpose:** Show that the same HMM machinery applies to words, and explain the
alignment learning curve.

**On screen:** What it is, probability concept, formula and legend, how it is
applied.

**Script.**

Block 4 is a **second HMM**, but the random variables are different. The state is
the current **English position**; the observation is a **German word**; the
emission is a **lexical translation probability**. For a fixed alignment,
`P(f,a|e)` factorises into a length term, the jump-width transitions
`P(a_j | a_{j-1}, I)`, and the emissions `P(f_j | e_{a_j})`. The alignment is
hidden, so `P(f|e)` sums over all alignments. EM does that sum, and Viterbi
extracts the single best alignment.

[Point at the applied panel.] We warm-start with **IBM Model 1**, then train the
HMM for six iterations, symmetrise forward and backward alignments by
intersection and union, and build the lexical table. On 20,000 pairs, the IBM1
log-likelihood goes from **minus 893,163 to minus 641,292**; the HMM from
**minus 594,414 to minus 499,613**, monotone at every step. Table coverage is
**99.9 percent**.

We cannot report AER because the corpus has **no human alignments**. We report
the learning curve instead of inventing a score.

**Bridge:** With alignments, we can translate.

---

## C12. Slide 12 - Block 5, translation

**Time:** 85 seconds.
**Purpose:** Explain the translation decoder and the cascade collapse.

**On screen:** What it is, probability concept, formula and legend, search limits.

**Script.**

Block 5 is the translation decoder. Given English words, it chooses German words
**monotonically**. The score is the sum of log lexical probabilities from the
alignment table plus **lambda** times the German trigram log-probability. Lambda
is tuned on validation only: **0.1**, with a null penalty of **minus 4**.

The search is a beam over source positions; at each position it can emit nothing
or one of the top translations. Two limits are **structural, not bugs**:
**monotone**, so no reordering, and **word-based**, so no phrases. Both cap
quality independently of recognition.

[Point at the measured note.] From gold English, BLEU is **7.46** and chrF
**34.65**, with output length 8.99 against reference 10.30 - the length is right,
the wording is not. Through the cascade, BLEU is **0.00** and chrF **0.27**: with
110 percent WER the source is too broken to translate. The lesson: fixing
recognition alone will not produce good German, but without it nothing else can.

**Bridge:** Now, how do we measure all of this?

---

## C13. Slide 13 - Evaluation metrics

**Time:** 80 seconds.
**Purpose:** Define the metrics so the results cannot be misread.

**On screen:** Two formula panels with legends, three callouts.

**Script.**

Four metrics plus one diagnostic.

**WER** is the edit distance: substitutions plus deletions plus insertions,
divided by reference words. It **can exceed 100 percent**: emitting nothing is
exactly 100 percent, and insertions push above.

**BLEU** is n-gram precision with a brevity penalty; it collapses if no 4-gram
matches. **chrF** is character n-gram F-score, which survives German compounding
and inflection. Those two say whether the translation is good.

[Point at the callouts.] The diagnostic is **frame state accuracy**: the fraction
of frames where the best-scoring state matches the state chosen on the **true
transcript**. Chance is 1 over 120, **0.8 percent**. That is the metric that
separates acoustic quality from search quality, and it is the one that found our
root cause. We also report **OOV rate** as a ceiling and **length ratio** to catch
a decoder that collapses.

**Bridge:** Here is what those metrics said before the repair.

---

## C14. Slide 14 - Results before the fix

**Time:** 110 seconds.
**Purpose:** Present the bad numbers, the ablation, and the diagnosis. This is the
evidential centre of the talk.

**On screen:** Four red stats, recognition table, ablation table, diagnosis note.

**Script.**

These are the **before** numbers, and they are bad.

[Point at the stats.] Frame accuracy **24.5 percent** - thirty times chance, but
nowhere near usable. Validation WER **115.6 percent**; test **121.4 percent**.
Translation from gold English is **7.46 BLEU**; through the cascade it is
**0.00**, with output length 0.20 against 10.12 - the translation decoder
collapses because the recogniser gives it almost nothing to work with.

[Point at the recognition table.] Substitutions dominate: the decoder knows
roughly how many words, but picks the wrong one. Removing OOV entirely only moves
WER to **110.2**, so vocabulary is **not** the cause.

[Point at the ablation.] This is the decisive table. Fixed scale 127.7, entropy
123.1, smoothed 120.3, ours 125.3. **Every weighting beats fixed**, but for an
uninteresting reason: when the acoustics are weak, suppressing them lets a better
language prior win. Our model **loses to a five-line smoothed heuristic**. H2
fails, as pre-registered.

[Point at the diagnosis.] And the diagnosis is clean: train WER equals test WER
at **158 percent**, so it is **underfitting**, not overfitting; frame accuracy
names the acoustic model.

**Bridge:** So we tested the standard levers on the acoustic model.

---

## C15. Slide 15 - The repair

**Time:** 75 seconds.
**Purpose:** Explain the four changes, why the comparison is attributable, and
that the expectation was wrong.

**On screen:** A five-row changes table and two callouts.

**Script.**

We changed four things, all standard, all aimed at the quantity that failed.

**Training data**: 6,000 to **20,000 utterances**, 8.8 to 32.4 hours.
**Re-estimation**: 2 to **4 iterations**. **Mixtures**: 8 to **16 per state**.
**Vocabulary**: 2,000 to **5,000 words**. We expected the OOV rate to fall from
29 percent to about 10; the measured value is **17.4 percent**, better but not as
good as hoped. To make the run affordable we wrote a **parallel trainer with 14
workers**, because single-core training is about two hours per iteration.

Everything else is held fixed: **same features, same decoder, same search
settings, same test set, same metrics**. That is what makes the comparison
attributable.

[Point at the red callout.] We expected a real gain: frame accuracy was the
quantity that failed, and all four levers act directly on it. **The expectation
was wrong.** Frame accuracy did not move, and WER rose. The next slide reports
the numbers.

[Point at the amber callout.] What is **not** in this run: **triphones with
decision-tree tying**. They are the largest single lever, but they require
expanding the decoder from phone nodes to context-dependent states, so they are
named as the next step, not claimed as done.

**Bridge:** Here is what happened.

---

## C16. Slide 16 - Results after the repair

**Time:** 90 seconds.
**Purpose:** Report a failed repair. This is the most important honesty slide in
the deck.

**On screen:** Four stats and a before/after table. The stats are red because the
result is worse, not because the slide is unfinished.

**Script.**

Same pipeline, same test set, more data and capacity - and **worse recognition**.

[Point at the first stat.] With the **same 2,000-word lexicon**, frame accuracy
moved from **24.5 to 24.1 percent**. It did not improve. With the new 5,000-word
lexicon it reads 25.7 percent, but that is not comparable: the larger lexicon
covers more words and changes the phone sequence, so we do not use it for the
before/after claim.

[Point at the WER stats.] Validation WER rose from **115.6 to 148.3 percent**.
Test WER rose from **121.4 to 145.4 percent**. The 5,000-word vocabulary did what
we wanted on coverage - OOV fell from **29.1 to 17.4 percent** on validation and
from **24.3 to 13.7 percent** on test - but the decoder inserted far more words:
522 insertions on validation against 195 before, and 1,393 on test against 734.
The vocabulary gain did not survive into WER.

[Point at the table.] Gold BLEU is unchanged at **7.46** and chrF at **34.65**,
because the translation table and language model are untouched. Through the
cascade, BLEU is **0.23** and chrF **18.73**, slightly above the before values of
0.00 and 0.27 - but look at the output length: **14.55 words against a reference
of 10.12**. The cascade now produces 44 percent too many words. The chrF rise is
a length artefact, not a translation win.

[Point at the takeaway.] **The repair did not fix recognition.** The diagnosis
was right about **where** the failure is - the acoustic model - but these four
levers were not enough at this scale. The next step is triphones with
decision-tree tying, and a controlled training investigation to explain why 16
mixtures did not raise frame accuracy.

**If asked: "Was it only the vocabulary?"**
No. We reran the new model with the old 2,000-word lexicon: validation WER was
**152.9 percent**, worse than the 5,000-word run. The acoustic model itself
regressed.

**If asked: "Why did the model get worse?"**
We can describe the behaviour, not yet prove the cause. The mean margin between
the best and second-best state rose from **2.63 to 2.90 nats**, and the mean
emission log-likelihood of the true path improved slightly from **-43.01 to
-42.22** per frame, but frame accuracy fell. The model is **more confident, not
more correct**. More mixtures and four segmental-k-means passes on 20,000
utterances appear to sharpen the scores without improving the alignment. A
controlled mixture ablation is the next measurement, not a guess.

**If asked: "Why is cascade chrF higher if WER is worse?"**
Because the recogniser emits more words, so the translator has more source
positions and produces a longer German string. chrF rewards character overlap, so
a longer string gets partial credit. The output length shows the problem:
14.55 words against 10.12. BLEU stays near zero.

**If asked: "Does this mean more data is useless?"**
No. It means this particular combination - 16 mixtures, four passes, segmental
k-means, monophone states - did not help. The experiment does not isolate which
lever caused the regression. Triphones are the larger, better-understood lever,
and they are not in this run.

### How these numbers were produced

The training run used 20,000 utterances, 4 iterations, 16 mixtures and 14
workers:

```powershell
.\.venv\Scripts\python.exe scripts\train_acoustic_parallel.py --train 20000 --iterations 4 --workers 14
```

The run completed in 9,604 seconds. Decoding:

```powershell
.\.venv\Scripts\python.exe scripts\decode_eval.py --model data/processed/model_v2 --split validation --limit 100 --tag v2
.\.venv\Scripts\python.exe scripts\decode_eval.py --model data/processed/model_v2 --split validation --limit 100 --vocab-limit 2000 --tag v2_2k
.\.venv\Scripts\python.exe scripts\decode_eval.py --model data/processed/model_v2 --split test --limit 300 --tag v2_final
```

Frame accuracy, with the same 2k lexicon for both models:

```powershell
.\.venv\Scripts\python.exe scripts\frame_accuracy.py --model data/processed/model --split train --limit 50 --tag before
.\.venv\Scripts\python.exe scripts\frame_accuracy.py --model data/processed/model_v2 --lexicon-model data/processed/model --vocab-limit 2000 --split train --limit 50 --tag after_2klex
```

The script reproduces the baseline at **24.42 percent**, which matches the 24.5
percent reported earlier, so the metric is the same one used before the repair.

Translation:

```powershell
.\.venv\Scripts\python.exe scripts\translate_eval.py --model data/processed/model --split validation --limit 150 --source gold
.\.venv\Scripts\python.exe scripts\translate_eval.py --model data/processed/model --split validation --limit 60 --source hyp --hyp experiments/decode_validation_v2.json
```

Result files: `experiments/decode_validation_v2.json`,
`decode_validation_v2_2k.json`, `decode_test_v2_final.json`,
`translate_validation_hyp.json`, and `frame_accuracy_after_2klex.json`.

---

## C17. Slide 17 - Conclusion

**Time:** 100 seconds.
**Purpose:** Land five checkable findings, state what exists, and name the next
steps without overselling.

**On screen:** Five findings, a "what we do not claim" note, a delivered panel,
and a next-steps callout.

**Script.**

Five findings.

**One: the cascade is limited by its first block.** Translation from gold English
scores 7.46 BLEU; through the cascade, 0.23 even after the repair. The recogniser, not the translator,
decides the outcome.

**Two: the failure was diagnosable, not mysterious.** Frame accuracy 24.5 percent
against 0.8 percent chance, with train WER equal to test WER. That is
underfitting, and it points at the acoustic model.

**Three: uncertainty weighting does not fix a weak model.** Every weighting beat
the fixed scale for an uninteresting reason, and our model lost to a smoothed
heuristic. H2 failed, as pre-registered.

**Four: the standard repair did not work at this scale.** With the same lexicon,
frame accuracy moved from 24.5 to 24.1 percent; validation WER rose from 115.6 to
148.3, and test WER from 121.4 to 145.4. The diagnosis found the block, but four
levers were not enough.

**Five: the formulation is still sound.** Reliability as a latent state gives a
posterior weight and keeps the objective a likelihood - verified against
brute-force path enumeration. It needs a competent acoustic model to be judged.

[Point at the honesty note.] What we do **not** claim is novelty. The components
are published; the composition is a formulation, not a discovery.

[Point at the delivered panel.] What exists: **14 modules, 244 unit tests**, four
papers implemented, 24 of 24 dataset checks, one-command reproduction, and **two
measured negative results** - the reliability model and the repair.

[Point at the next steps.] If continued: **triphones with decision-tree tying**,
a **controlled mixture ablation** to explain the regression, a **phrase-based
translation decoder**, and the **controlled-corruption condition** - each
defined, each measured the same way.

Closing line:

> We found the broken block, proved it with a metric, tested the standard levers,
> and reported that they did not fix it. Thank you. We are happy to take
> questions.

---

# Part D - Questions, numbers, and delivery

## D1. Viva question bank

The answers are short on purpose. Say the first sentence, then stop; let the
examiner ask a follow-up.

**1. Why is WER above 100 percent?**
Because WER counts insertions as well as substitutions and deletions. Emitting
nothing is exactly 100 percent; extra words push it above. It is a real property
of a bad recogniser, not a scoring bug.

**2. Is 24.5 percent frame accuracy good?**
No. It is about 30 times chance (0.8 percent), so the model discriminates, but
recognition needs most frames correct, not one in four. It is the diagnostic that
localised the failure, not a result to celebrate.

**3. Why not use a neural model?**
The project is about the probabilistic formulation and the diagnosis, not about
chasing a benchmark. A from-scratch GMM-HMM makes every probability visible and
every failure attributable. A neural model would add engineering and hide the
mechanism we are studying.

**4. What exactly is new?**
The composition, not the components: reliability as a latent Markov state,
inferred jointly with the phone sequence, whose posterior is the decoder weight.
We explicitly do not claim first use of entropy or uncertainty in HMM decoding.

**5. Why did H2 fail?**
Because the acoustic model is too weak. On clean audio at this scale, suppressing
acoustic evidence lets a better language prior win; a smoothed entropy ramp
captures that effect more cheaply than our product-state model. The model is
correct but not useful at this scale.

**6. Why did all weighting methods beat the fixed scale?**
Because the fixed scale trusts a bad acoustic model. Down-weighting the acoustics
lets the language model dominate, and the language model is better than the
acoustics here. The gain measures how bad the acoustics are, not how good the
weighting is.

**7. Why does kappa saturate?**
Because inflating a variance is penalised by the Gaussian normalisation term.
At large kappa, almost every frame looks more likely under the unreliable
component, so the posterior mean weight goes to one and the model stops
discriminating. We measured 0.861, 0.964, 0.987 at kappa 2, 4, 8.

**8. Why is the translation decoder monotone?**
It is a word-based baseline, deliberately simple, so that the recognition
variable is isolated. Reordering would add a second source of error and make the
cascade attribution ambiguous. It is named as a limitation, not hidden.

**9. Why no AER?**
AER needs human word alignments, and CoVoST 2 en_de does not provide them. We
report the alignment learning curve, monotonicity, and table coverage instead of
inventing a score.

**10. Why does speaker-disjointness matter?**
Because utterances from one speaker share accent, channel, and recording
conditions. If the same speaker appeared in train and test, a model could score
well by remembering the voice. Zero shared speakers and zero shared clip ids
makes the evaluation speaker-independent.

**11. Why 39 dimensions?**
Thirteen cepstra plus thirteen first deltas plus thirteen second deltas. That
captures the spectral envelope and its dynamics while keeping the diagonal
Gaussian model small enough to estimate from our subset.

**12. Why diagonal covariance?**
A full 39 by 39 covariance has about 780 parameters per component. With 120 states
and limited data, that is too many. Diagonal covariance assumes dimensions are
uncorrelated, which is wrong but tractable, and it is a standard baseline choice.

**13. Why is CMVN mandatory?**
Because test audio is 2.6 dB quieter and 12 percent slower than training. Without
per-utterance normalisation, the acoustic model sees a systematic shift it was
never trained on. CMVN removes the shift before the model sees the frames.

**14. Why work in log space?**
Multiplying hundreds of probabilities underflows to zero. Adding logs is
numerically stable, and the beam becomes a simple log-domain margin. Sums of
probabilities use logsumexp.

**15. Can beam pruning hurt?**
Yes. A pruned token cannot return, even if later audio would prove it right. That
is a search error. We keep the beam fixed across all ablation conditions, so the
comparison is not confounded by search.

**16. What is the difference between forward and Viterbi?**
Forward sums over all state paths and gives the likelihood. Viterbi takes the
single best path and gives the most likely state sequence. The Viterbi score is
always less than or equal to the forward likelihood.

**17. What is EM monotonicity?**
Each EM iteration increases the likelihood or leaves it unchanged; it never
decreases. That is a guarantee, not a hope. It can still stop at a local maximum,
which is why initialisation matters.

**18. How do you know the implementation is correct?**
Six invariants are asserted as unit tests: posterior normalisation, forward equals
backward, Viterbi bound, EM monotonicity, recognition beats guessing, and scale
invariance at alpha one. The reliability chain is checked against brute-force
enumeration of all product-state paths.

**19. Why is test WER worse than validation?**
Test is 2.6 dB quieter and 12 percent slower, and it has a different speaker mix.
The gap is consistent with the acoustic shift, not with overfitting; train WER
equals test WER at 158 percent.

**20. What would you do with more compute?**
Triphones with decision-tree tying first, because they attack frame accuracy
directly. Then a controlled mixture ablation to explain why 16 mixtures regressed,
then a phrase-based or neural translation decoder. The order is set by the
diagnosis.

**21. Is a negative result a failure?**
It is a failure of the hypothesis, not of the project. We now have two: the
reliability model and the four-lever repair. Both were pre-registered, both are
measured, and both are actionable. Reporting them is more valuable than hiding
them.

**22. Why 20,000 utterances and not all 289,430?**
Because the point is to test the direction of the repair, not to train a
production model. 20,000 is enough to move frame accuracy and is affordable on a
CPU. The remaining data is a scaling step, not a new idea.

**23. Why 5,000 vocabulary words and not 10,000?**
Five thousand cuts the OOV ceiling from 29 percent to 17.4 percent while
keeping the decoder and the language model manageable. Ten thousand is the next
step, but it would add another variable to the comparison.

**24. How is the after result attributable?**
There was no improvement to attribute; it is a regression. The features, decoder,
beam, test set and metrics are unchanged. The acoustic configuration changed, and
vocabulary is a separate lever. The 2,000-vocabulary rerun gives 152.9 percent
validation WER, so the acoustic model itself regressed, not just the vocabulary.

**25. What is the reliability transition matrix?**
A two-by-two matrix with a high self-transition probability: 0.95 when reliable
and 0.8 when unreliable in the initial configuration. That expresses persistence:
a burst lasts several frames, not one.

**26. How is RA-HMM different from entropy weighting?**
Entropy weighting computes a weight from the model's own posterior entropy and
inserts it into the decoder. RA-HMM makes reliability a hidden state with its own
Markov chain and marginalises it, so the weight is a posterior from a generative
model. The objective stays a likelihood.

**27. Why is the correlation with entropy so weak?**
Because the reliability posterior tracks **frame fit** - how far the observation
is from the state's expected distribution - not **state ambiguity**. They are
different signals. On clean audio, both are quiet.

**28. How would you handle noisy speech?**
Add controlled corruption to the corpus, rerun the same ablation, and report
whether the reliability posterior now discriminates. That experiment is defined
but not run; we do not claim noisy-speech improvement.

**29. What are the main threats to validity?**
Small training subset, monophone model, clean speech, two-pass weights, monotone
word-based translation, no AER, and a single test decode. Each is stated on the
slides or in the paper.

**30. What is the one-sentence takeaway?**
We built the cascade, proved with a metric that the acoustic model was the broken
block, showed that a model-level reliability fix is not enough on its own, tested
four standard levers, and reported that they did not fix it.

**31. Why two HMMs?**
Because there are two different hidden sequences: the phone state behind each
frame, and the word alignment behind each translation pair. Both are first-order
Markov chains, but their states, transitions, and emissions are different.

**32. What is the difference between an HMM and a GMM?**
A GMM models the distribution of a single observation vector. An HMM models a
sequence: it has hidden states, transitions between them, and an emission
distribution (here a GMM) for each state. The GMM answers "what does this frame
look like?"; the HMM answers "which state sequence produced these frames?".

**33. Why is the decoder's recombination an approximation?**
Because two paths that share the same tree node, HMM state, and last word may
still have different histories. Keeping only the better score is exact only when
the future depends on that summary. We state this as an approximation.

**34. What does the language model add?**
It supplies `P(W)`, the prior over English sentences. With a weak acoustic model,
the language prior can dominate; that is why all weighting methods improved WER
for an uninteresting reason.

**35. If you presented again, what would you change?**
I would show the cascade BLEU next to the gold BLEU more prominently, and I would
run the controlled-corruption condition so the reliability model has something to
detect.

**36. Why did the repair make recognition worse?**
We can describe it, not fully prove it yet. The model became more confident - the
mean margin rose from 2.63 to 2.90 nats - and the true-path emission
log-likelihood improved slightly, but frame accuracy fell and insertions rose
sharply. More mixtures and four segmental-k-means passes on this subset appear to
sharpen scores without improving alignment. The controlled mixture ablation is
the next measurement.

**37. Why is cascade chrF higher when WER is worse?**
The recogniser emits more words, so the translator produces a longer German
string: 14.55 words against a reference of 10.12. chrF gives partial credit for
character overlap, so a longer string scores higher. BLEU stays at 0.23. It is a
length artefact, not a translation win.

---

## D2. Numbers appendix

Every number in the deck and this guide, with its source. If an examiner asks
"where does that come from?", open the source file.

| Number | Meaning | Source |
|---|---|---|
| 320,492 | total rows | `docs/analysis/dataset_stats.md` |
| 480.9 h | total audio (project estimate) | deck / `docs/analysis/dataset_stats.md` |
| 289,430 / 15,531 / 15,531 | train / validation / test utterances | `docs/analysis/dataset_stats.md` |
| 430.1 / 26.1 / 24.7 h | audio per split (project estimate) | deck / paper |
| 10,049 / 4,373 / 9,472 | speakers per split | `docs/analysis/dataset_stats.md` |
| 5.35 / 6.06 / 5.72 s | mean clip duration | `docs/analysis/dataset_stats.md` |
| 56.8 / 37.0 / 5.1 / 1.1 / 0.0 % | duration buckets | `docs/analysis/dataset_stats.md` section 14 |
| 3.2 % | English OOV token rate against CMUdict | `docs/analysis/dataset_stats.md` |
| 1.08x | German / English token ratio | `docs/analysis/dataset_stats.md` |
| 2.6 dB | test quieter than train | `docs/analysis/dataset_stats.md` |
| 12 % | test slower than train | `docs/analysis/dataset_stats.md` |
| 30 % | non-speech frames | `docs/analysis/dataset_stats.md` |
| 0.015 | spectral flatness | `docs/analysis/dataset_stats.md` |
| 24 / 24 | integrity checks passed | `scripts/verify_covost2.py` |
| 244 | unit tests | `pytest -q` |
| 39 | feature dimensions | `config.yaml` / `src/features.py` |
| 100 | frames per second | `config.yaml` |
| 120 | phone states | `src/acoustic.py` |
| 8 / 16 | mixtures before / after | `config.yaml` / `model_v2` |
| 2 / 4 | EM iterations before / after | `config.yaml` / `model_v2` |
| 6,000 / 20,000 | training utterances before / after | deck / `config.yaml` |
| 2,000 / 5,000 | vocabulary before / after | deck / `config.yaml` |
| 24.5 % | frame state accuracy before | `experiments/frame_accuracy_before.json` (24.42 %) |
| 0.8 % | chance frame accuracy (1/120) | paper |
| 2.62 nats | mean margin best vs second state | paper |
| 115.6 % | validation WER before | `experiments/decode_validation_base3_enlm.json` |
| 110.2 % | zero-OOV validation WER | `experiments/decode_validation_covered.json` |
| 121.4 % | test WER before | `experiments/decode_test_final.json` |
| 29.1 % / 0 % / 24.3 % | OOV rates | result files above |
| 7.46 / 34.65 | gold BLEU / chrF | `experiments/translate_validation_gold.json` |
| 0.00 / 0.27 | cascade BLEU / chrF before | `experiments/archive/translate_validation_hyp_before.json` |
| 8.99 / 10.30 | gold output / reference length | `translate_validation_gold.json` |
| 24.1 % | frame accuracy after, same 2k lexicon | `experiments/frame_accuracy_after_2klex.json` |
| 25.7 % | frame accuracy after, 5k lexicon (not comparable) | `experiments/frame_accuracy_after.json` |
| 148.3 % | validation WER after, 5k vocabulary | `experiments/decode_validation_v2.json` |
| 152.9 % | validation WER after, 2k vocabulary ablation | `experiments/decode_validation_v2_2k.json` |
| 145.4 % | test WER after | `experiments/decode_test_v2_final.json` |
| 17.4 % / 13.7 % | OOV after, validation / test | result files above |
| 0.23 / 18.73 | cascade BLEU / chrF after | `experiments/translate_validation_hyp.json` |
| 14.55 / 10.12 | cascade output / reference length after | `translate_validation_hyp.json` |
| 2.90 nats | mean margin after | `frame_accuracy_after_2klex.json` |
| -42.22 vs -43.01 | mean emission loglik per frame, after vs before | frame accuracy files |
| 0.20 / 10.12 | cascade output / reference length before | `translate_validation_hyp_before.json` |
| 127.7 / 123.1 / 120.3 / 125.3 | ablation WER: fixed / entropy / smoothed / RA-HMM | `experiments/reliability_validation_kappa2.json` |
| 1.000 / 0.871 / 0.871 / 0.872 | mean weights | same file |
| 0.861 / 0.964 / 0.987 | mean weight at kappa 2 / 4 / 8 | paper / result file |
| +0.06 / +0.07 / +0.03 | correlation w_t with -entropy | paper |
| -28,524.69 -> -27,477.04 | training log-likelihood over 2 iterations | paper / ledger |
| -893,163 -> -641,292 | IBM1 alignment log-likelihood | paper / ledger |
| -594,414 -> -499,613 | HMM alignment log-likelihood | paper / ledger |
| 3,841 / 3,844 | alignment table coverage | paper / ledger |
| 36,579 | German LM vocabulary | paper / ledger |
| 13.5 GB | feature cache in float16 | ledger |
| alpha 1.0 / beta 0.6 / gamma 0.0 | decoder baseline weights | `config.yaml` |
| beam 200 | decoder beam | `config.yaml` |
| lambda 0.1 / null -4 | translation weights | deck / paper |
| p0 0.2 | empty-word probability | `config.yaml` |
| kappa 4 | initial variance inflation | `config.yaml` |
| 0.95 / 0.8 | reliability self-transitions | `config.yaml` |
| 1,000 | bootstrap resamples | `config.yaml` |

Note: the frame-accuracy diagnostic is now reproducible with `scripts/frame_accuracy.py` and is stored in `frame_accuracy_before.json` and `frame_accuracy_after_2klex.json`. It is a diagnostic, not a decoding result. Every number in this table now comes from a result file.

Note on the after row: the improved run completed in 9,604 seconds and did not
improve recognition. All after numbers are in the listed result files. The deck's
slide 16 uses the same-lexicon frame accuracy (24.1 percent) for the before/after
comparison; the 5k-lexicon value is reported but not used for the claim.

---

## D3. Timing plans

### Full review, 22 minutes

| Slides | Content | Minutes |
|---|---|---:|
| 1-2 | Title and map | 1.5 |
| 3 | Problem statement | 2.0 |
| 4 | Dataset | 1.5 |
| 5 | Solution and novelty | 2.0 |
| 6 | Architecture | 1.5 |
| 7-8 | Features and acoustic model | 2.5 |
| 9-10 | Decoder and reliability | 3.0 |
| 11-12 | Alignment and translation | 2.5 |
| 13 | Metrics | 1.5 |
| 14 | Results before | 2.0 |
| 15-16 | Repair and after | 2.0 |
| 17 | Conclusion | 1.5 |

### Ten-minute version

Keep slides **1, 3, 4, 5, 6, 10, 14, 15, 17**. Skip the detailed block pages
(7, 8, 9, 11, 12) and the metrics slide (13); mention them as "the backup
slides explain each block and its probability model". Keep the negative result
and the diagnosis; they are the contribution.

### Five-minute version

Keep slides **1, 3, 5, 14, 17**. One sentence each: the problem, the model, the
negative result, the diagnosis.

---

## D4. Presentation checklist

Before the review:

- Open `deck_final.html` in a browser and press F11 for full screen.
- Test the arrow keys, Page Up, Page Down, Home, and End.
- Keep `deck_final.pdf` open as a backup in case the browser or fonts misbehave.
- Check that the projector resolution is at least 1600 by 900. The deck was
  measured at that size; the auto-fit will scale down if needed.
- Slide 16 is filled from the measured after run. Check the five after numbers
  against the result files listed in D2 before you present.
- Have the numbers appendix open on a second screen or phone, in case an
  examiner asks for a source.
- Rehearse the first 30 seconds and the closing line. Those are the two moments
  people remember.

During the review:

- Point at the panel you are talking about. The deck has a lot of structure; the
  audience needs help.
- Say "we measured" only when you can name the file or the script.
- Say "we do not claim" before an examiner says it for you. It builds trust.
- If a number is challenged, open the result file rather than arguing.
- If an after number is challenged, open the result file and show it.

After the review:

- Write down every question you could not answer.
- Add the answers to this guide.
- If you rerun the repair, update slide 16 and this guide from the new result files.

---

## D5. Phrases to use and phrases to avoid

**Use:**

- "We measured this; the number is in this result file."
- "The result is negative, and we report it as a negative result."
- "We do not claim novelty; the components are published."
- "The diagnosis, not the tuning, is the contribution."
- "This is a limitation, and here is what it would take to fix it."
- "The repair did not work, and we report that too."

**Avoid:**

- "State of the art." Not true and not claimed.
- "Novel." Use "narrow claim" or "formulation" instead.
- "We fixed the system." The repair regressed; say "we tested the repair and it regressed."
- "The model works" when the WER is above 100 percent. Say "the implementation
  is correct; the empirical result is negative."
- "Trust me." Show the file instead.

---

## D6. One-page cheat sheet

If you remember nothing else, remember these ten things:

1. English audio in, German text out, built from scratch in numpy and scipy.
2. Two HMMs: phone states for recognition, word positions for alignment.
3. The decoder uses one acoustic scale `alpha` for the whole utterance.
4. Our fix: a second hidden chain `r_t`, variance inflation `kappa`, posterior
   weight `w_t = P(reliable | X)`.
5. The objective stays a likelihood because decoding marginalises `r_t`.
6. Frame accuracy was 24.5 percent against 0.8 percent chance: the acoustic model
   is the bottleneck.
7. WER was 115.6 percent validation and 121.4 percent test; WER above 100 percent
   means the recogniser is worse than silence.
8. The ablation: fixed 127.7, entropy 123.1, smoothed 120.3, ours 125.3. H2
   failed.
9. The repair regressed: 24.1 percent frame accuracy, 148.3 percent validation
   WER, 145.4 percent test WER. The 5k vocabulary cut OOV to 17.4 percent but
   insertions exploded.
10. The honest claim: formulation plus diagnosis plus two negative results -
    reliability weighting and the four-lever repair - not novelty.

---

**End of guide.**
