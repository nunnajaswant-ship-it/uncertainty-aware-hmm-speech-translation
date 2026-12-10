

===== SLIDE 1 =====
Probabilistic reasoning · final review · CoVoST 2 en_de
Uncertainty-Aware HMM English-to-German Speech Translation
Two hidden Markov models turn English speech into German text. We implement four foundational papers, measure where the cascade actually fails, report the failure rather than hide it, then test the standard levers - and report that they did not fix it.
244
unit tests, all passing
4
papers implemented
24.5 %
frame accuracy - before
24.1 %
frame accuracy - after the repair (no gain)
Built from scratch
MFCC, GMM-HMM, beam decoder, HMM alignment, translation decoder - numpy and scipy, no toolkit.
Diagnosed, not guessed
Frame-level state accuracy localised the failure to the acoustic model before any tuning.
Fixed by measurement
More data, more iterations, more mixtures, larger vocabulary - each change measured.
BL.SC.U4AIE24029N. Jaswanth Sriram
BL.SC.U4AIE24032P. Yeshwanth
BL.SC.U4AIE24024M. Vijay Bhanu
GuideDr.Nagesh Subbanna
Course22AIE301 Probabilistic Reasoning
ThesisA cascade is only as good as its first stage. We prove that with numbers - and then show that moving the first stage is harder than it looks.


===== SLIDE 2 =====
Index
What this presentation covers
PART AThe problem and the plan
| 1 | Problem statement
| 2 | Dataset and what we measured in it
| 3 | Proposed solution and the novelty claim
| 4 | System architecture, input to output
PART BEach block, with its probability model
| 5 | Features: MFCC (deterministic, no probability)
| 6 | Acoustic model: forward-backward, Viterbi, Baum-Welch
| 7 | Decoder: the objective and beam search
| 8 | Reliability state - our contribution
| 9 | Alignment HMM (word-level model)
| 10 | Translation decoder
PART CMeasurement and repair
| 11 | Evaluation metrics, and what each one means
| 12 | Results before the fix
| 13 | What we changed, and why
| 14 | Results after the fix
| 15 | Conclusion and honest limitations
RuleEvery formula in this deck is followed by a legend naming each symbol. Every number is generated from a result file, not typed.


===== SLIDE 3 =====
1 · problem statement
Frame reliability is a heuristic, not a state
One modelling choice in the decoder decides how much every frame of speech is trusted.
The problemConventional HMM decoding applies one fixed acoustic scale to every frame, so a clear frame and a frame buried under a cough contribute equally. This matters: the recogniser is the first stage of the cascade, and a frame it misreads cannot be recovered in German. We ask whether reliability can be inferred inside the HMM itself, not imposed on the search from outside.
One utterance, 28 frames - a burst lasts many frames, not one
noise burst: 5 consecutive frames
fixed alpha
w_t inferred
GAP 1The objective stops being a probability
Ŵ = argmaxW [ αt log p(X|W) + β log P(W) ]
- Once αt comes from a statistic outside the model, the score is no longer the likelihood of any single generative model.
- The MAP guarantee is lost; the weight can only be tuned by hand.
GAP 2The reliability signal is circular or unvalidated
- Entropy weights read uncertainty from the same posteriors being corrected: an over-confident model reports low entropy exactly where it is wrong.
- Imported masks avoid that loop but fail silently if the estimator is wrong.
GAP 3Temporal structure is absent or heuristic
- Noise bursts and clipped syllables last tens of frames, yet per-frame statistics treat each frame alone.
- Smoothing, where used, is a filter with a hand-set time constant, not an estimated state.
QuestionCan frame reliability be a state of the model - a posterior inferred by forward-backward - rather than a number beside it?


===== SLIDE 4 =====
2 · dataset
CoVoST 2 en_de: what is actually on disk
Every number measured on the downloaded corpus by our own scripts - not taken on trust from the corpus documentation.
SPLITSScale and structure
| Split | Utterances | Audio | Speakers | Mean clip
| train | 289,430 | 430.1 h | 10,049 | 5.35 s
| validation | 15,531 | 26.1 h | 4,373 | 6.06 s
| test | 15,531 | 24.7 h | 9,472 | 5.72 s
- Speaker-disjoint: zero shared speakers and zero shared clip ids across every split pair.
- One training speaker contributes 6,577 utterances (2.3 %) - confidence intervals must cluster by speaker.
24/24 integrity checks passed
ACOUSTICClean, but shifted into test
- 64 kbps mono MP3 stored at 48 kHz; resampled to 16 kHz by our front end.
- Spectral flatness 0.015 - tonal speech, not noise.
- Test is 2.6 dB quieter and 12 % slower than train: CMVN is mandatory.
- About 30 % of frames are non-speech.
DURATIONWhere the clips actually sit
3-6 s56.8 %
6-10 s37.0 %
0-3 s5.1 %
10-20 s1.1 %
>20 s0.0 %
- Pooled sample: 3,000 clips, 0 failed to decode. Median 5.3-5.8 s, p95 8.3-9.7 s - under 1,000 frames per clip.
docs/analysis/dataset_stats.md section 14
TEXTLexicon and length
- 3.2 % of running English tokens are absent from CMUdict: British spellings and neologisms.
- German is 1.08x the English token count - alignment is not stretched.
- Text carries original punctuation; one documented filter rule handles degenerate rows.
two degenerate rows of 320,492 (0.0006 %)
Why it mattersThe corpus is clean and speaker-disjoint, so any failure we see is ours - not noise, not speaker leakage, not vocabulary in the corpus design.


===== SLIDE 5 =====
3 · proposed solution and novelty
Make reliability a hidden state, not a dial
The hidden state becomes a pair. Reliability gets its own Markov chain, is estimated jointly with the phone states by EM, and its posterior becomes the weight.
MODELReliability-augmented HMM
P(xt|st) = Σr P(rt|rt-1) · P(xt|st, rt)
r = reliable : N(x ; μs, Σs)
r = unreliable: N(x ; μs, κΣs), κ > 1
wt = P(rt = reliable | X) derived, not tuned
| Symbol | Meaning
| xt | the 39-dim acoustic feature vector at frame t
| st | hidden phone state at frame t (which sound)
| rt | hidden reliability state: can this frame be believed
| P(rt|rt-1) | transition of the reliability chain (persistence of a burst)
| N(x; μ, Σ) | Gaussian density with mean μ and covariance Σ
| κ | variance inflation: how much less a bad frame is trusted
| wt | posterior reliability - the per-frame acoustic weight
Three claims, and one they do not makeWeight is a posterior; objective stays a likelihood; reliability has memory. All three repair defects of published heuristics - but we do not claim it beats them, and later we measure that it does not.
NOVELTYWhat is actually new, stated narrowly
- Claimed: reliability as a latent Markov state, inferred jointly with the phone sequence by exact EM, whose posterior is the decoder's acoustic weight.
- Not claimed: first use of entropy, uncertainty or reliability in HMM decoding - all published (Cooke 2001, Heckmann 2002, Stouten 2006, Cho 2006, Novoa 2018).
- Measured: the posterior tracks frame fit, not state ambiguity; kappa saturates at 0.86/0.96/0.99 for kappa 2/4/8.
- Derived, not tuned: wt is an output of forward-backward; there is no αt to grid-search on a development set.
- Still a likelihood: Baum-Welch runs over the product state space, so the objective and its monotonicity survive.
- Pre-registered and falsified: H2 predicted a win over the smoothed entropy ramp; it lost (125.3 % vs 120.3 % WER) and is reported as a negative result.
HonestyThis is a composition of known parts. The contribution is the formulation plus the measurement that it is not enough on its own.
TakeawayThe idea is sound and testable, and it is not the thing that fixes the pipeline - the acoustic model is. Both statements appear in the results.


===== SLIDE 6 =====
4 · system architecture
Every step, from the waveform to the German sentence
Five blocks. Each one has a defined input, a defined output, and an explicit probability model where one is used.
Block 1
Waveform → 39-dim frames
MFCC, 26 mel filters, per-utterance CMVN
deterministic
↓
Block 2
Frames → state posteriors
GMM-HMM: forward-backward, Viterbi, Baum-Welch
latent Markov chain
↓
Block 3
Posteriors → English words
Viterbi beam search with a word-level language model
MAP over sequences
↓
Block 4
English + German → alignment
IBM1 warm start, then first-order HMM alignment
latent alignments
↓
Block 5
Aligned English → German text
lexical table + German trigram model + beam decoder
conditional model
Data contract48 kHz MP3 → float32 16 kHz → (T/160, 39) → (frames, states) → English words → one source index per German word → German words.
Where the probability isBlock 1: none. Blocks 2-3: hidden phone states, transitions, emissions, search. Block 4: hidden alignments. Block 5: lexical and language probabilities.
Result of the full chainEnglish audio → recognised English → German, measured end to end. Where it breaks, we show on slides 12 and 14.


===== SLIDE 7 =====
5 · block 1
Block 1 - Features: sound becomes numbers
The only deterministic block. It converts pressure samples into the 39 numbers that every later probability is conditioned on.
WHAT IT ISWaveform to feature frames
Converts the waveform into 100 feature frames per second. Each frame is a 25 ms Hamming window taken every 10 ms; 26 mel filters turn the spectrum into 13 cepstra, and deltas plus delta-deltas raise that to 39 dimensions. Per-utterance CMVN removes channel and loudness shifts.
PROBABILITY CONCEPTNone - deterministic arithmetic
The same audio always yields the same 39 numbers. There is no hidden variable and no distribution here, which is why Block 1 cannot supply an uncertainty signal - the first probability enters in Block 2 emission model.
FORMULA AND LEGENDWhat a frame actually is
X(t,k) = Σn=0..N-1 x(t·H + n) · w(n) · e-2πikn/N STFT, N=400, H=160
M(t,m) = Σk |X(t,k)|² · Hm(k) 26 mel bands
c(t,j) = Σm log M(t,m) · cos(πj(m-0.5)/26) DCT, j=0..12
x̂(t,j) = (c(t,j) - μj) / σj CMVN, per utterance
| Symbol | Meaning
| x(n) | the waveform sample at index n
| w(n) | Hamming window of length N = 400 samples (25 ms)
| H | hop: 160 samples = 10 ms, so 100 frames per second
| X(t,k) | complex spectrum of frame t at frequency bin k
| Hm(k) | mel filter m, 26 triangular filters from 20 Hz to 7.6 kHz
| c(t,j) | cepstral coefficient j of frame t (13 of them)
| μj, σj | per-utterance mean and std of coefficient j (CMVN)
| x̂ | the 39-dim vector the acoustic model consumes
HOW IT IS APPLIEDChoices that later blocks depend on
- CMVN is mandatory: test audio is 2.6 dB quieter than train, and normalisation removes that shift before the acoustic model sees it.
- 39 dimensions are chosen so diagonal-covariance Gaussians in Block 2 are adequate; full covariances would need far more data.
- Cost: 100 frames/s x 39 floats; the full corpus caches to 13.5 GB in float16.
BoundaryThis block produces numbers, not beliefs. Every probability in the deck is downstream of it.
TakeawayDeterministic but not arbitrary: 39 dimensions are chosen so that diagonal-covariance Gaussians in Block 2 are adequate.


===== SLIDE 8 =====
6 · block 2
Block 2 - Acoustic model: three questions, three recursions
A hidden Markov chain over phone states with Gaussian-mixture emissions. Likelihood, best path and learning are solved exactly on the same lattice.
WHAT IT ISStates, transitions, emissions
Maps feature frames to a distribution over hidden phone states. The model is three objects: a start distribution, a transition matrix, and diagonal-covariance Gaussian-mixture emissions. The state sequence is never observed; only the audio is.
PROBABILITY CONCEPTA latent Markov chain
The joint model is P(X,S) = pi(s1) ∏t P(st|st-1) P(xt|st). Inference sums over all state paths; Viterbi takes the best one; Baum-Welch maximises the likelihood by EM. The forward recursion makes that sum O(N²T) instead of NT.
FORMULA AND LEGENDLikelihood, best path, learning
λ = (A, B, π)
α1(i) = πi bi(x1)
αt(j) = [ Σi αt-1(i) aij ] bj(xt)
P(X|λ) = Σi αT(i) cost N²T
| Symbol | Meaning
| λ | the whole model: (A, B, π)
| A = {aij} | probability of moving from state i to state j
| B = {bj(x)} | probability that state j emits observation x (a Gaussian mixture)
| πi | probability of starting in state i
| αt(i) | forward variable: state i at frame t having seen x1..t
| N, T | number of states; number of frames
| P(X|λ) | total likelihood of the observation sequence
δt(j) = maxi[δt-1(i) aij] bj(xt)
ψt(j) = argmaxi[δt-1(i) aij]
γt(i) = αt(i)βt(i) / P(X)
âij = Σtξt(i,j) / Σtγt(i)
| Symbol | Meaning
| δt(j) | Viterbi: best score of any path ending in j at t
| ψt(j) | back-pointer: which state won, used to retrace the path
| βt(i) | backward variable: probability of the future given state i now
| γt(i) | posterior probability of state i at frame t
| ξt(i,j) | posterior probability of the transition i→j at frame t
| â | re-estimated transition probability (the M-step)
HOW IT IS APPLIEDTraining, inference, verification
- 120 phone states, diagonal covariances; 8 mixtures before the repair, 16 after.
- Forward-backward gives state posteriors for the frame-accuracy diagnostic; Viterbi gives the state path.
- Six invariants are unit tests: posteriors sum to 1, forward = backward, Viterbi ≤ forward, EM monotone.
DiagnosticFrame state accuracy was 24.5 % against 0.8 % chance - the measurement that localised the failure in this block.
VerifiedSix invariants are unit tests: posteriors sum to 1, forward = backward, Viterbi ≤ forward, EM monotone, recognition beats guessing, scale invariance at α = 1.


===== SLIDE 9 =====
7 · block 3
Block 3 - Decoder: one objective, one pass, one shortlist
Recognition is not scoring one sequence - it is choosing among all word sequences. The search is token passing over a pronunciation tree.
WHAT IT ISFrom frame scores to a word sequence
Turns frame-level acoustic scores into English words. It combines three terms: acoustic likelihood of the audio given the words, language-model probability of the words, and a per-word insertion penalty. The search space is every path through every pronunciation in the lexicon.
PROBABILITY CONCEPTMAP decision over sequences
The decoder chooses W maximising P(W|X), which by Bayes is proportional to P(X|W) P(W). The terms are scaled by α and β, so the implemented objective is a log-linear score rather than a pure posterior. Beam pruning makes the search approximate.
FORMULA AND LEGENDWhat the decoder maximises
Ŵ = argmaxW [ α log p(X|W) + β log P(W) + γ|W| ]
| Symbol | Meaning
| W | a candidate word sequence; Ŵ is the winning one
| p(X|W) | acoustic likelihood of the audio given those words
| α | acoustic scale - how much to trust the ears
| P(W) | language-model probability of the word sequence
| β | LM weight - how much to trust the language
| |W| | number of words in W
| γ | word insertion penalty - a charge per word
HOW IT IS APPLIEDExtend, recombine, prune
- Token passing: extend one HMM state, score the emission, recombine identical (state, last word) histories, prune tokens behind the beam.
- Recombination is exact when two paths share the same future; pruning is not - a discarded token cannot return.
- Our contribution changes exactly one factor: α becomes wt, a per-frame posterior.
Search error is real but boundedThe ablation shows the acoustic model, not pruning, is the bottleneck.
Why this block is the targetα is one number for the whole utterance. Our contribution changes exactly that one factor to wt, per frame.


===== SLIDE 10 =====
8 · block 3b · our contribution
Block 3b - Reliability: replacing the constant with a posterior
The acoustic weight stops being a tuned number and becomes a probability computed by inference over a second hidden chain.
WHAT IT ISOne extra hidden state per frame
Augments each hidden phone state st with a binary reliability state rt. The pair (st, rt) is a product Markov chain. Emission variance is inflated when rt = unreliable, so a bad frame can be explained instead of forced.
PROBABILITY CONCEPTMarginalisation, not reweighting
The effective acoustic weight is the posterior wt = P(rt = reliable | X), computed by forward-backward over the product chain. Because wt comes from a generative model, the decoder still maximises a likelihood; nothing is tuned on a development set.
FORMULA AND LEGENDOne factor, two versions
baseline: α · log p(xt|st)
ours: wt · log p(xt|st)
wt = P(rt = reliable | X)
marginalisation:
p(xt|st) = Σr∈{0,1} P(rt|rt-1) p(xt|st, r)
| Symbol | Meaning
| wt | posterior probability that frame t is trustworthy
| rt | hidden reliability state at frame t (0 = unreliable, 1 = reliable)
| P(rt|rt-1) | persistence: if a frame is bad, its neighbour probably is too
| p(xt|st, r) | emission conditional on both hidden variables
| Σr | sum over the two reliability values (marginalisation)
HOW IT IS APPLIEDWhat the posterior actually does
| κ | mean wt | corr(w, -H)
| 2 | 0.861 | +0.06
| 4 | 0.964 | +0.07
| 8 | 0.987 | +0.03
- Larger κ saturates: inflating a variance is penalised by the density normalisation, so almost every frame looks reliable.
- Weak link to entropy: the posterior tracks frame fit, not state ambiguity - a different signal, and on clean audio a quiet one.
The test that decides itFour decodings, same utterances: fixed, entropy ramp, smoothed ramp, ours. If ours does not win, that is the result - and we report it.
OutcomeThe formulation is correct and verified; empirically it loses to a smoothed heuristic (120.3 % vs 125.3 % WER). Reported, not buried.


===== SLIDE 11 =====
9 · block 4
Block 4 - Alignment: the second HMM, over words
Same first-order machinery, different random variables: states are source positions, emissions are lexical probabilities, and there is no audio.
WHAT IT ISWhich English word produced which German word
Finds, for each German word, the English position it came from. The model is a first-order HMM whose state is the current English position. A length model, a jump-width transition and a lexical emission define the joint probability of a German sentence and an alignment.
PROBABILITY CONCEPTA latent alignment variable
For a fixed alignment, P(f,a|e) factorises into a length term, the transition probabilities P(aj|aj-1,I), and the emissions P(fj|eaj). The alignment is hidden, so P(f|e) sums over all alignments; EM does that sum, and Viterbi extracts the single best one.
FORMULA AND LEGENDAlignment decomposition
P(f|e) = P(J|I) · Σa ∏j P(aj|aj-1,I) · P(fj|eaj)
P(i|i',I) = c(i-i') / Σi'' c(i''-i') jump width
empty word: p0 = 0.2
| Symbol | Meaning
| e, f | English source sentence, German target sentence
| I, J | number of words in e and in f
| aj | the English position that German word j is aligned to
| P(aj|aj-1,I) | transition: where this arrow points depends on the previous arrow
| P(fj|eaj) | emission: how likely this German word is for that English word
| c(i-i') | weight of a jump of distance i−i', normalised per position
| p0 | probability of jumping to an empty word (an inserted German word)
HOW IT IS APPLIEDTraining, extraction, symmetrisation
- IBM1 first to warm-start the lexical table, then the HMM.
- EM over alignments; the E-step is exact because the chain is first-order. Viterbi extraction in O(I²J) per sentence pair.
- Symmetrisation: forward and backward alignments combined by intersection and union.
Measured20,000 pairs: IBM1 −893,163 → −641,292; HMM −594,414 → −499,613 over 6 iterations, monotone at every step. Table coverage 99.9 %. AER needs human alignments, which this corpus does not have, so we report the learning curve instead of an invented score.
SeparationTwo HMMs, two jobs: Block 2 states are phones with acoustic emissions; Block 4 states are positions with lexical emissions.


===== SLIDE 12 =====
10 · block 5
Block 5 - Translation: table, language model, beam
Given English words, choose German words monotonically, scored by lexical probability and a German trigram model.
WHAT IT ISEnglish words in, German words out
Consumes the recognised English sentence and emits German. It looks up lexical probabilities from the alignment table and scores word order with a German trigram model. The search is a beam over source positions.
PROBABILITY CONCEPTA conditional model with a monotone alignment
The score is a weighted sum of log lexical probability and log language-model probability; λ balances the two. The model is word-based, so it defines a distribution over German word sequences conditioned on English words and a fixed monotone alignment.
FORMULA AND LEGENDWhat the decoder maximises
f̂ = argmaxf Σj log p(fj|ei(j)) + λ Σj log P(fj|fj-2,fj-1)
| Symbol | Meaning
| f̂ | the German sentence we output
| fj | the j-th German word
| ei(j) | the English word that position j is aligned to
| p(fj|ei) | lexical translation probability from the alignment table
| λ | language-model weight
| P(fj|fj-2,fj-1) | German trigram probability
HOW IT IS APPLIEDSearch and its limits
- Beam search over source positions; at each position emit nothing (null penalty) or one of the top translations.
- Monotone: no reordering. Word-based: no phrases. Both cap quality independently of recognition.
- Tuned on validation only: λ = 0.1, null penalty −4.
MeasuredFrom gold English: BLEU 7.46, chrF 34.65, output length 8.99 vs reference 10.30 - the length is right, the wording is not.
ConsequenceBlock 5 is not "just search": with monotone word-based decoding its ceiling is low even with perfect English. Fixing recognition alone will not produce good German.


===== SLIDE 13 =====
11 · evaluation
Four metrics, and exactly what each one measures
Two for recognition, two for translation, and one diagnostic that tells us where the failure lives.
RECOGNITIONWER and its decomposition
WER = (S + D + I) / Nref
| Symbol | Meaning
| S | substitutions: wrong word in the right place
| D | deletions: a reference word missing from the hypothesis
| I | insertions: an extra word not in the reference
| Nref | number of words in the reference
- Errors come from a minimum edit-distance alignment, so order matters.
- Can exceed 100 %: emitting nothing gives exactly 100 % (all deletions); insertions push above that.
TRANSLATIONBLEU and chrF
BLEU = BP · exp( Σn=1..4 wn log pn )
chrF = (1+β²) · P·R / (β²·P + R)
| Symbol | Meaning
| pn | fraction of hypothesis n-grams also present in the reference
| wn | weight of order n (uniform: 1/4)
| BP | brevity penalty: 1 if the hypothesis is long enough, smaller if it is short
| P, R | character n-gram precision and recall
| β | weight balancing precision against recall
- BLEU rewards exact wording and collapses if no 4-gram matches. chrF works on characters, so it survives German compounding and inflection - which is why we report both.
OOV ratePercentage of reference tokens absent from the closed vocabulary. It is a ceiling, not a model score: 29 % OOV means 29 % of words are unattainable.
Frame accuracy (diagnostic)Fraction of frames where the best-scoring state matches the state chosen on the true transcript. Chance is 1/120 = 0.8 %. This separates acoustic quality from search quality.
Length ratioMean output length over mean reference length. Catches degenerate decoders: 8.99/10.30 is healthy; 0.20/10.12 means the decoder collapsed.
RuleWER and BLEU say that the system is bad. Frame accuracy says where. That is why the next slide can name a cause instead of guessing.


===== SLIDE 14 =====
12 · results before the fix
What we got with a monophone model, 6k utterances, 2 iterations, 8 mixtures, 2k vocabulary
These are the numbers the negative result rests on. They were never tuned on test; most are stored in experiments/*.json, and the frame-accuracy diagnostic is in the build ledger.
24.5 %
frame state accuracy (chance 0.8 %)
115.6 %
WER, validation, 100 utts
121.4 %
WER, test, 300 utts
7.46 / 0.00
BLEU: gold transcripts / cascade
RECOGNITIONWER above 100 % - worse than silence
| Run | n | WER | S | D | I | OOV
| validation | 100 | 1.156 | 855 | 54 | 195 | 29.1 %
| zero-OOV subset | 60 | 1.102 | 329 | 31 | 84 | 0 %
| test | 300 | 1.214 | 2,507 | 112 | 734 | 24.3 %
- Substitutions dominate - the decoder knows roughly how many words, but picks the wrong one almost every time.
- Removing OOV entirely (110.2 %) barely helps, so vocabulary is not the cause.
ABLATIONThe contribution did not win
| Condition | WER | mean wt
| fixed scale | 1.277 | 1.000
| entropy ramp | 1.231 | 0.871
| smoothed ramp | 1.203 | 0.871
| RA-HMM (ours) | 1.253 | 0.872
- All weighting beats the fixed scale - but because the acoustic model is weak, not because weighting is good.
- Our model loses to a five-line smoothed heuristic: H2 fails, as pre-registered.
DiagnosisTest WER equals train WER (158 % both), so it is not overfitting. Frame accuracy 24.5 % names the cause: the acoustic model.
Root causeBlock 2 - the acoustic model. Not the decoder, not the vocabulary, not Block 5. Proven by four independent measurements.


===== SLIDE 15 =====
13 · the repair
Four levers, tested together
Nothing here is a new idea. These are the standard levers; the test is whether they fix the block the diagnosis named.
CHANGESFrom the old configuration to the new one
| Lever | Before | After | Why it moves frame accuracy
| Training data | 6,000 utts (8.8 h) | 20,000 utts (32.4 h) | more frames per state - each Gaussian is estimated from more evidence instead of noise
| Re-estimation | 2 iterations | 4 iterations | each pass sharpens the alignment; two passes leave the model half-trained
| Mixtures | 8 per state | 16 per state | more capacity to model the spread of a phone's acoustics
| Vocabulary | 2,000 words | 5,000 words | measured OOV 17.4 % on validation - better, but not enough
| Parallel training | single core, ~2 h/iteration | 14 workers | makes the above affordable in hours, not days
config.yaml: train_utts 20000, em_iterations 4, n_mixtures 16, vocab_size 5000
Still on the tableTriphones with decision-tree tying are the largest single lever (+20–30 points of frame accuracy in the literature) and are not in this run: they require expanding the decoder from phone nodes to context-dependent states. Named as the next step, not claimed as done.
Why we expected a real gainFrame accuracy is the quantity that failed, and all four levers act directly on it. The expectation was wrong: frame accuracy did not move, and WER rose. The next slide reports it.
DisciplineSame decoder, same features, same test set, same metrics. The acoustic configuration changed; vocabulary is a separate lever. Any change is attributable - including the regression.


===== SLIDE 16 =====
14 · results after the repair
Same pipeline, same test set, more data and capacity - and worse recognition
20,000 utterances, 4 iterations, 16 mixtures, 5,000-word vocabulary. We report the measured result, not the expected one.
24.1 %
frame accuracy, same lexicon (24.5 before)
148.3 %
WER, validation (115.6 before)
145.4 %
WER, test (121.4 before)
7.46 / 0.23
BLEU: gold / cascade (0.00 before)
COMPARISONBefore and after, side by side
| Metric | Before (6k / 2 it / 8 mix / 2k) | After (20k / 4 it / 16 mix / 5k)
| Frame accuracy, same 2k lexicon | 24.5 % | 24.1 %
| WER, validation | 115.6 % | 148.3 %
| WER, test | 121.4 % | 145.4 %
| OOV token rate, validation | 29.1 % | 17.4 %
| BLEU, gold / cascade | 7.46 / 0.00 | 7.46 / 0.23
| chrF, gold / cascade | 34.65 / 0.27 | 34.65 / 18.73
| Cascade output length | 0.20 / 10.12 | 14.55 / 10.12
sources: experiments/decode_validation_v2.json, decode_test_v2_final.json, translate_validation_hyp.json, frame_accuracy_after_2klex.json. The 5k lexicon raises frame accuracy to 25.7 % but is not comparable to the 2k baseline.
Reading the resultThe repair did not fix recognition. Frame accuracy stayed at 24.1 % and WER rose to 148.3 %. The cascade chrF rose only because the output is 44 % too long - 14.55 words against 10.12 - a length artefact, not a translation win. Next: triphones and a training investigation.


===== SLIDE 17 =====
15 · conclusion
What we learned, stated so it can be checked
FINDINGSFive claims, each backed by a measurement
- The cascade is limited by its first block. Translation from gold English scores 7.46 BLEU; through the cascade, 0.23 even after the repair. The recogniser, not the translator, decides the outcome.
- The failure was diagnosable, not mysterious. Frame state accuracy 24.5 % against 0.8 % chance, with train WER equal to test WER: underfitting, not overfitting.
- Uncertainty weighting does not fix a weak model. All weighting beat the fixed scale for an uninteresting reason, and our model lost to a smoothed heuristic. H2 failed as pre-registered.
- The standard repair did not work at this scale. With the same 2k lexicon, frame accuracy moved 24.5 to 24.1 % and WER rose 115.6 to 148.3 %. The diagnosis found the block; four levers were not enough.
- The formulation is still sound. Reliability as a latent state gives a posterior weight and keeps the objective a likelihood - verified against brute-force path enumeration. It needs a competent acoustic model to be judged.
What we do not claimNovelty. The components are published; the composition is a formulation, not a discovery.
DELIVEREDWhat exists and can be rerun
- 14 modules, 244 unit tests, six invariants machine-checked, and two measured negative results.
- Four papers implemented: Rabiner 1989, Ney & Ortmanns 1999, Novoa 2018, Och & Ney 2003.
- Dataset verified 24/24; every table generated from result files.
- One-command reproduction: scripts/run_all.py.
Next, if continuedTriphones with decision-tree tying, a training investigation to explain why 16 mixtures did not raise frame accuracy, a phrase-based translation decoder, and the controlled-corruption condition - each defined, each measured the same way.
ClosingWe found the broken block, proved it with a metric, tested the standard levers, and reported that they did not fix it.