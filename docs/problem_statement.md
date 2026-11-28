# Problem statement and novelty analysis

Phase 1 deliverable, supporting the deck. Every prior-art claim below is traceable to a
row in `docs/literature_matrix.md`, whose bibliographic fields were fetched from Crossref
at build time and whose quartiles were derived from the official SCImago panel.

---

## 1. What is already published (and therefore cannot be claimed)

| Prior art | What it establishes | Why it blocks a naive claim |
|---|---|---|
| Heckmann, Berthommier & Kroschel 2002, EURASIP JASP 2002(11):1260-1273 | Posterior entropy mapped through a monotone function to a **frame-dependent** weight inside HMM decoding, with temporal smoothing. -27.5% / -26.3% relative WER. | "Entropy drives a frame-level weight in HMM decoding" is published. The *shape* of the map (floor/ceiling, monotone) is prior art. |
| Sun et al. 2010, IEICE Trans. Inf. Syst. E93-D(9):2431-2439 | Per-frame entropy of **HMM state posteriors**, normalised by log of the unit count, i.e. `1 - H/log(N)`. | "Normalised state-posterior entropy" is published, though only as a confidence feature for OOV rejection, never as a decoding weight. |
| Novoa, Fredes, Poblete & Yoma 2018, Comput. Speech Lang. 47:30-46 | Per-frame **uncertainty-driven reweighting of the acoustic score** inside the decoder objective; up to 21% WER reduction on Aurora-4. | "Per-frame uncertainty sets the acoustic weight" is published. This is the single most dangerous reference for our project and must be reproduced, not ignored. |
| Gong, Saito & Minematsu 2022, Applied Sciences 12(19):9690 | Entropy ratio sets the acoustic-vs-LM weight `lambda = 1 - H_LM/(H_E2E+H_LM)`. | The slot "entropy chooses how much to trust acoustics versus the LM" is already occupied, though at token level in E2E rescoring. |
| Papandreou et al. 2009, IEEE TASLP 17(3):423-435 | Uncertainty compensation in GMM/HMM classification **derives** frame-level adaptive fusion weights analytically. | "Uncertainty-derived adaptive weighting with a probabilistic derivation" exists. |
| Liao & Gales 2008, Speech Commun. 50(4):265-277; Maas et al. 2015, EURASIP JASP 2015:103 | Front-end uncertainty decoding has a provable low-SNR limit; adaptation, missing-feature and uncertainty decoding are one Bayesian rule. | The *theory* of uncertainty in HMM likelihood evaluation is settled; our contribution cannot be "apply Bayes to uncertain features". |

**Consequence.** Any claim of the form "we introduce entropy-based, frame-level, uncertainty-adaptive
acoustic weighting for HMM decoding" is false as a novelty claim. It is a re-implementation of
Heckmann 2002 and Novoa 2018 with a different mixer.

Section 6 adds three further findings (Cooke 2001, Stouten 2006, Cho 2006) that close the remaining
weaker phrasings; this table lists what was known before that second search.

## 2. The actual gap

All of the above share one structural property: the per-frame weight is **imposed from outside
the model**. It is a function of a statistic (entropy, variance) computed from the same forward
pass, then inserted into the decoder objective. Three consequences follow, and none of them has
been addressed in the journal literature found:

1. **The objective stops being a probability.** Once `alpha` varies per frame, the decoder is no
   longer maximising any single generative model's likelihood. The score is a path integral of a
   time-inhomogeneous weighting, so the usual guarantees (the decoded path is the MAP state
   sequence of a model) no longer hold, and `alpha_t`'s parameters are unidentifiable - they can
   only be tuned on a development set, as both Heckmann and Novoa do (grid search / dev set).
2. **Either the evidence of unreliability is circular, or it is unvalidated.** One family derives
   `U_t` from the posteriors of the very parameters being corrected (entropy-based: Heckmann 2002,
   Sun 2010). A systematically over-confident model then reports low entropy exactly where it is
   wrong - the failure mode documented since Wessel et al. 2001. The other family imports
   reliability from outside the model (a noise mask in Cooke 2001, a variance estimate in Novoa
   2018, a feature-enhancement posterior in Stouten 2006). That avoids the circularity but inherits
   a different dependency: if the external estimator is wrong, the weights are wrong, and the error
   is silent. Neither family lets the decoder discover reliability from the data it is decoding.
3. **Temporal structure is at best a post-hoc filter, not a state.** Frame-level entropy is computed
   independently per frame, although acoustic degradation (a noise burst, a clipped syllable, a
   breath) is *correlated* over tens of frames. Heckmann 2002 does apply a first-order recursive
   smoothing filter to its weights, so "nobody smooths" would be false - but a filter with a
   hand-set time constant is not a probabilistic state: its parameter cannot be estimated from data,
   it carries no uncertainty across the segment, and it contributes nothing to a likelihood. What is
   missing is a reliability variable with its own transition probabilities and a joint posterior.

## 3. Clear problem statement

> Conventional HMM decoding applies a single acoustic scale to every frame, and published
> remedies reweight frames by a statistic computed outside the model - which destroys the
> probabilistic interpretation of the objective, cannot distinguish reliable from unreliable
> evidence in a temporally coherent way, and must have its parameters hand-tuned. The problem
> this project addresses is whether **frame reliability can be treated as a latent variable
> inside the HMM itself**, so that the per-frame acoustic weight is a *posterior probability
> derived by inference* rather than a heuristic function imposed on the search, and whether
> doing so improves English recognition and, through the cascade, English-to-German translation
> on CoVoST 2 en_de.

## 4. Proposed contribution: the reliability-augmented HMM (RA-HMM)

Augment the hidden state from `s_t` to the pair `(s_t, r_t)` where `r_t` in {reliable, unreliable}
is a second, slowly-switching Markov chain. The generative model becomes

```
P(X, S, R) = pi(s_1) P(r_1) * prod_t [ P(s_t | s_{t-1}) P(r_t | r_{t-1}) P(x_t | s_t, r_t) ]

P(x_t | s_t, r_t = reliable)   = N(x_t ; mu_s, Sigma_s)
P(x_t | s_t, r_t = unreliable) = N(x_t ; mu_s, kappa * Sigma_s),   kappa > 1
```

Three properties make this a model, not a decoder patch:

1. **The weight is derived.** Decoding marginalises `r_t`; the effective per-frame acoustic
   weight is `w_t = P(r_t = reliable | X)`, a posterior computed by forward-backward over the
   product chain. There is no `alpha` to tune: `alpha_t` becomes an *output* of inference.
2. **Training is exact EM.** Baum-Welch runs over the product state space `(s, r)` with the
   standard re-estimation formulas, so the likelihood is monotonically non-decreasing and the
   objective remains a genuine probability. This directly repairs the violated property in
   Section 2, item 1.
3. **Reliability is temporally coherent.** The chain `P(r_t | r_{t-1})` with a high self-transition
   probability expresses burst structure, which per-frame entropy cannot represent
   (Section 2, item 3). The self-transition probability is estimated, not fixed.

Optional second application, only if time allows: the same word-level posterior reliability is
used as a pruning criterion in Stage B's alignment beam, so one reliability signal serves both
stages. This is an extension, **not** the novelty claim.

## 5. Hypotheses and the experiments that could falsify them

| # | Hypothesis | Metric | Decision rule |
|---|---|---|---|
| H1 | RA-HMM decoding lowers English WER versus fixed-scale Viterbi decoding | WER on CoVoST 2 test, greedy + LM | Improvement with a paired bootstrap CI excluding zero over >= 3 seeds |
| H2 | RA-HMM beats the *published* heuristics it replaces, not just the baseline | WER vs (a) Heckmann-style sigmoid of entropy, (b) Novoa-style variance weighting, (c) per-utterance entropy | RA-HMM must win or tie on (a)-(c); a tie is a negative result and will be reported as such |
| H3 | Reliability is temporally coherent, not per-frame noise | Estimated `P(r_t|r_{t-1})`; autocorrelation of `w_t`; agreement with oracle reliability on synthetically corrupted clips | Self-transition materially above chance; `w_t` tracks injected corruption segments |
| H4 | Better recognition propagates to translation | BLEU / chrF of Stage B on RA-HMM transcripts vs baseline transcripts, with gold-transcript control | Gain must exceed the BLEU spread induced by an equal-sized random WER change |

**Ablations fixed in advance:** fixed alpha; entropy ramp with the same floor/ceiling; **the same
ramp with Heckmann-style first-order smoothing - the strongest cheap competitor, and the one whose
success would falsify H3**; per-utterance (not per-frame) reliability; `r_t` frozen at run time;
oracle `r_t` from known corruptions as an upper bound.

**Falsification.** If H2 fails (a heuristic matches RA-HMM), the contribution is reported as
negative: "modelling reliability inside the HMM gives no gain over cheap heuristics on this
corpus". That is a legitimate finding and will not be hidden by tuning on test.

## 6. Prior-art risk: searched, and the claim is now narrower

The four searches listed as "not yet run" in the first version of this document have now been
run. Three of them returned real hits, and two of those are Q1:

| Found | Venue | What it already does | Effect on our claim |
|---|---|---|---|
| Cooke, Green, Josifovski & Vizinho 2001 | Speech Communication 34(3):267-285 (Q1) | Reliability mask over spectro-temporal cells; **HMM likelihood marginalised over unreliable dimensions** | "Reliability-aware HMM likelihood evaluation" is not new |
| Stouten, Van hamme & Wambacq 2006 | Speech Communication 48(11):1502-1514 (Q1) | Per-frame **posterior over clean features**; acoustic likelihood replaced by its expectation | "Per-frame posterior-weighted acoustic likelihood" is not new |
| Cho 2006 | Electronics Letters 42(25):1487-1488 (Q3) | **Per-frame scalar reliability weight** from frame-to-state bias, used in a modified Viterbi | The bare construct - a derived per-frame weight on the acoustic score - exists in a journal |
| Novoa et al. 2018 | Computer Speech & Language 47:30-46 (Q2) | Per-frame uncertainty variance weighting the acoustic score; 21% WER | Same, with a tuned weight |

**What still survives, stated as narrowly as the evidence allows:**

1. In Cooke 2001 the reliability mask is **supplied from outside** (a noise estimate or a
   spectrographic mask); in Stouten 2006 the posterior comes from a **feature-enhancement model**;
   in Cho 2006 the weight is a **bias heuristic**; in Novoa 2018 it is a **tuned function of
   variance**. In none of them is reliability a **latent state inside the HMM, with its own Markov
   chain, inferred jointly with the phone sequence and trained by exact EM**.
2. None of the four makes the weight a function that is **both** a posterior derived by inference
   **and** the modulator of the acoustic-versus-language-model balance. Cooke and Stouten modify
   the likelihood; they do not touch the LM weight. Cho and Novoa weight the acoustic score without
   a temporal state model.
3. None propagates a reliability estimate into a downstream alignment stage.

So the defensible novelty is now: **reliability as a latent Markov state, estimated by EM jointly
with the phonetic state sequence, whose posterior both weights the acoustic evidence and sets the
acoustic-versus-LM balance per frame - and whose estimate is carried into the translation stage.**
Every weaker phrasing ("entropy-based", "uncertainty-aware", "reliability-weighted") is now
occupied, and writing it that way would be a factual error rather than an overstatement.

Searches still open: `noise state HMM garbage model`, `variance mixture HMM robust speech EM`,
`latent quality variable HMM decoding`, and patent literature.

## 7. What is nonetheless defensible today

1. A **model-level** formulation (latent reliability, exact EM, derived weights) instead of the
   published decoder-level heuristics - a genuine structural difference from Heckmann 2002 and
   Novoa 2018, and one that survives a "that is just a decoder hack" objection.
2. Per-frame reliability that is **temporally correlated by construction**, which per-frame
   entropy weighting provably cannot represent.
3. Evaluation on **speech translation**, not only WER: the reliability signal is carried into
   Stage B, and the cascade is decomposed with an oracle-transcript control (Sperber et al. 2019).
4. A **pre-registered ablation grid** including reproduction of the two closest heuristic
   baselines, so a null result is still a publishable-shaped finding rather than a failure.
