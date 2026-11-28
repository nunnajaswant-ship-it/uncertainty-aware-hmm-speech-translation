# A. Foundations: probabilistic (GMM-HMM) automatic speech recognition

Scope of this section: the canonical probabilistic lineage that licenses the design of Stage A, a
GMM-HMM English acoustic model with an MFCC front end, trained by Baum-Welch (EM) and decoded by
Viterbi with an n-gram language model and a pronunciation lexicon. Entries are restricted to
(a) probabilistic formulations, HMM-based where an HMM formulation exists, and (b) Q1 journals,
benchmark venues, or monographs by major authors (IEEE, IMS, MIT Press, Prentice Hall, now
Publishers). Date range searched: 1966-2012, with emphasis on 1970-2008.

Selection rule applied: a work is included only if it is load-bearing for at least one concrete
component of Stage A (acoustic likelihood, parameter estimation, decoding search, or the
LM/lexicon architecture). Historical surveys that review the field without contributing a
probabilistic mechanism were excluded, as were journal papers on vector quantisation or dynamic
time warping, which are superseded by the HMM formulation in our pipeline.

Search performed 2026-11-15. Sources used for verification: Crossref DOI resolution, IEEE Xplore,
publisher pages (now Publishers / Emerald, MIT Press, Oxford Academic / Wiley, Institute of
Mathematical Statistics), Google Books, ACM Digital Library, Internet Archive, and the University
of Edinburgh ASR course reading list used as an independent check on page ranges.

## Summary of entries

| ID | Reference (short) | Type | Venue | Year | Status |
|----|-------------------|------|-------|------|--------|
| E1 | Baum, Petrie, Soules, Weiss | journal | Ann. Math. Statistics 41(1) | 1970 | VERIFIED |
| E2 | Baker, DRAGON | journal | IEEE Trans. ASSP 23(1) | 1975 | VERIFIED |
| E3 | Rabiner, HMM tutorial | journal | Proc. IEEE 77(2) | 1989 | VERIFIED |
| E4 | Rabiner and Juang | book | Prentice Hall | 1993 | VERIFIED |
| E5 | Young, LVCSR review | journal | IEEE Signal Processing Magazine 13(5) | 1996 | VERIFIED |
| E6 | Jelinek | book | MIT Press | 1997 | VERIFIED |
| E7 | Gales and Young | journal | Found. Trends Signal Process. 1(3) | 2008 | VERIFIED |
| E8 | Hinton et al., DNN boundary | journal | IEEE Signal Processing Magazine 29(6) | 2012 | VERIFIED |

Count: 8 entries, 8 VERIFIED, 0 UNVERIFIED.

---

## E1. The Baum-Welch reestimation technique

**Authors:** Leonard E. Baum, Ted Petrie, George Soules, Norman Weiss
**Title:** A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains
**Type:** Journal article
**Venue:** The Annals of Mathematical Statistics (Institute of Mathematical Statistics)
**Volume:** 41 **Issue:** 1 **Pages:** 164-171 **Year:** 1970
**DOI:** 10.1214/aoms/1177697196
**Status:** VERIFIED
**Sources consulted:** https://doi.org/10.1214/aoms/1177697196 (Crossref metadata resolution), https://www.wikidata.org/wiki/Q56115035, https://oamonitor.ireland.openaire.eu/rpo/rcsi/search/publication?pid=10.1214%2Faoms%2F1177697196

This is the paper that introduces the reestimation ("maximization") procedure now called the
Baum-Welch algorithm: for a finite-state Markov chain whose emissions are drawn from a
parametrised family of distributions, it gives an iterative transformation of the parameters and
proves that the observed-data likelihood is non-decreasing at every iteration. The probabilistic
content is a latent-variable model in which the hidden state sequence is marginalised out and the
parameter update is expressed as a ratio of expected counts (state occupancy and transition
occupancy), which is exactly the E-step/M-step pair we implement. For our pipeline this is the
training objective itself: Stage A's GMM means, variances, mixture weights, transition
probabilities and initial state distributions are updated by these expected-count formulas, so any
claim we make about convergence or about local optima is a claim about this theorem.

*Field notes:* the DOI resolution and Wikidata agree on 41(1):164-171. One aggregator
(dml.mathdoc.fr) lists "no. 6", which is a harvesting error; Crossref and the IMS record give
issue 1. A companion source, not counted among the eight but relevant to the general EM naming:
Dempster, Laird and Rubin, "Maximum Likelihood from Incomplete Data via the EM Algorithm",
Journal of the Royal Statistical Society Series B 39(1), 1977, DOI 10.1111/j.2517-6161.1977.tb01600.x,
verified at https://academic.oup.com/jrsssb/article/39/1/1/7027539 (the publisher lists pages 1-22;
the JSTOR scan paginates the same article 1-38 including discussion).

---

## E2. The first HMM-based continuous speech recogniser

**Authors:** James K. Baker
**Title:** The DRAGON System - An Overview
**Type:** Journal article
**Venue:** IEEE Transactions on Acoustics, Speech, and Signal Processing
**Volume:** 23 **Issue:** 1 **Pages:** 24-29 **Year:** 1975
**DOI:** 10.1109/TASSP.1975.1162650
**Status:** VERIFIED
**Sources consulted:** https://doi.org/10.1109/tassp.1975.1162650, https://ieeexplore.ieee.org/document/1162650/, https://research.ibm.com/publications/the-dragon-system-an-overview, http://cds.cern.ch/record/696213

DRAGON is the first large system to model each knowledge source of a continuous speech
understanding system as "a probabilistic function of a Markov process" - that is, as an HMM whose
states are abstract linguistic units and whose emissions are acoustic. The paper's contribution is
architectural rather than algorithmic: it establishes that a single stochastic model class can
carry phonetics, lexicon and syntax, and that the system degrades gracefully because component
error rates are absorbed into a joint probability rather than into hand-written rules. For Stage A
this is the historical justification for our factorisation: the HMM acoustic model, the
pronunciation lexicon and the n-gram language model are three stochastic sources composed into one
search space, not three independent heuristics bolted together.

*Field notes:* all consulted records agree on 23(1):24-29. The IEEE Xplore landing page is
JavaScript-gated and returned no text, so the page range is confirmed through the DOI resolution,
the IBM Research record and the CERN bibliographic record rather than through Xplore's own HTML.

---

## E3. The reference formulation of the three HMM problems

**Authors:** Lawrence R. Rabiner
**Title:** A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition
**Type:** Journal article
**Venue:** Proceedings of the IEEE
**Volume:** 77 **Issue:** 2 **Pages:** 257-286 **Year:** 1989 (February)
**DOI:** 10.1109/5.18626
**Status:** VERIFIED
**Sources consulted:** https://ieeexplore.ieee.org/document/18626/, https://cir.nii.ac.jp/crid/1362262944650216960, https://doi.org/10.1109/5.18626

Rabiner fixes the canonical decomposition of HMM inference into three problems and gives a
practical algorithm for each: likelihood evaluation by the forward-backward recursion, optimal
state sequence by Viterbi dynamic programming, and parameter estimation by Baum-Welch
reestimation. It also supplies the implementation details our code depends on and that textbooks
usually omit: log-domain or coefficient scaling to prevent underflow over thousands of frames,
reestimation from multiple independent observation sequences, left-right (Bakis) topologies for
phoneme-sized units, and the extension from discrete to continuous (Gaussian and mixture) output
densities. This is the single most-cited specification of Stage A: it is the paper to cite for the
forward-backward and Viterbi recursions, for the left-right phone topology, and for the choice of
continuous-density emissions that GMMs instantiate.

*Field notes:* all fields confirmed directly from the IEEE Xplore record (volume 77, issue 2,
pages 257-286, date of publication 28 February 1989). No unconfirmed fields.

---

## E4. The textbook treatment of the HMM recogniser

**Authors:** Lawrence R. Rabiner, Biing-Hwang Juang
**Title:** Fundamentals of Speech Recognition
**Type:** Book (monograph)
**Venue:** PTR Prentice Hall, Englewood Cliffs, New Jersey; Prentice Hall Signal Processing Series
**Volume:** n/a **Issue:** n/a **Pages:** xxxv + 507 pp **Year:** 1993
**ISBN:** 0-13-015157-2 (978-0-13-015157-5)
**Stable URL:** https://books.google.com/books/about/Fundamentals_of_Speech_Recognition.html?id=XEVqQgAACAAJ ; https://archive.org/details/fundamentalsofsp00rabi ; https://dl.acm.org/doi/10.5555/153687
**Status:** VERIFIED
**Sources consulted:** Google Books record (id XEVqQgAACAAJ), Trinity College Cambridge library catalogue, ACM Digital Library guide record 10.5555/153687, Internet Archive item, and the publisher's printed table of contents reproduced at https://external.dandelon.com/download/attachments/dandelon/ids/DE0066927926FFD6878FAC1257A3600449F90.pdf

This is the standard graduate text that turns the 1989 tutorial into an engineering blueprint, and
its chapter structure maps almost one-to-one onto our stage design: Chapter 3 covers filter-bank
and cepstral analysis (the front end that produces our MFCC vectors), Chapter 6 gives HMM theory
and implementation including continuous observation densities, scaling, multiple observation
sequences and initialisation, Chapter 7 covers connected-word decoding by level building and
one-pass dynamic programming, and Chapter 8 covers large-vocabulary recognition with subword units,
n-gram language models, perplexity and context-dependent triphones. The probabilistic content is
the same forward-backward / Viterbi / Baum-Welch triple, but developed with the estimation-theoretic
detail (ML versus MMI versus MDI criteria, deleted interpolation, Bayesian adaptation) that a
methods chapter needs in order to defend its training choices. For us it is the citable source for
the concrete system skeleton - MFCC front end, triphone HMMs, bigram/trigram LM, lexicon-driven
search - which is otherwise scattered across conference papers.

*Field notes:* pagination is consistently reported as xxxv + 507 pp. There is no DOI for this
monograph; the ISBN and the ACM DL identifier 10.5555/153687 are the stable handles. The
"illustrated" PTR Prentice Hall 1993 imprint is the edition verified here.

---

## E5. The architecture review of large-vocabulary recognition

**Authors:** Steve J. Young
**Title:** A Review of Large-Vocabulary Continuous-Speech Recognition
**Type:** Journal article (review)
**Venue:** IEEE Signal Processing Magazine
**Volume:** 13 **Issue:** 5 **Pages:** 45-57 **Year:** 1996 (September)
**DOI:** 10.1109/79.536824
**Status:** VERIFIED (page range confirmed via secondary academic source; see field notes)
**Sources consulted:** https://doi.org/10.1109/79.536824, http://publications.eng.cam.ac.uk/343092, https://www.inf.ed.ac.uk/teaching/courses/asr/2011-12/references.html

Young's review is the compact statement of what a large-vocabulary HMM system actually consists of
and where the probability mass goes: context-dependent phone models with state tying, decision-tree
clustered triphones, n-gram language models with backing-off, lexicon and crossword transitions,
and time-synchronous beam search over a compiled recognition network. Its probabilistic content is
the composite decision rule - the most probable word sequence maximising the product of acoustic
likelihood and language model prior over a shared state graph - together with the approximation
that makes it tractable (beam pruning, language model look-ahead). For our project this is the
citation for the recogniser *architecture* as opposed to its recursions, and it is the natural
anchor for the HTK lineage that Stage A's tooling descends from.

*Field notes:* volume 13, issue 5 and the DOI are confirmed by Crossref via
https://doi.org/10.1109/79.536824 and by the Cambridge University Engineering Department
publications database. Two flags: (1) the IEEE Xplore landing page and the DOI target are
JavaScript-gated and returned no renderable text in this session, and (2) the Crossref record
carries only the start page ("45"), so the end page 57 is confirmed from the University of
Edinburgh ASR course reading list and from independent bibliographies, not from IEEE's own HTML.
Some databases also truncate the title to "A review of large-vocabulary continuous-speech"; the
full title as printed is given above.

---

## E6. The statistical-methods monograph

**Authors:** Frederick Jelinek
**Title:** Statistical Methods for Speech Recognition
**Type:** Book (monograph)
**Venue:** The MIT Press, Cambridge, Massachusetts; Language, Speech, and Communication series
**Volume:** n/a **Issue:** n/a **Pages:** xvii + 283 pp (1997 printing) **Year:** 1997
**ISBN:** 0-262-10066-5 (978-0-262-10066-3)
**Stable URL:** https://mitpress.mit.edu/9780262100663/statistical-methods-for-speech-recognition/ ; review at https://aclanthology.org/J99-2009.pdf
**Status:** VERIFIED
**Sources consulted:** MIT Press catalogue page, ACL Anthology book review J99-2009 (Eric Neufeld), Google Books record id 1C9dzcJTWowC, University of Notre Dame library catalogue, CiNii BA34514669

Jelinek states the recognition problem as a Bayes decision over a source-channel factorisation and
then derives every component from that premise: the acoustic HMM as P(O|W), the language model as
P(W), Viterbi search as exact maximisation over the product, Baum-Welch as the EM special case for
hidden state sequences, and the smoothing of probability estimates as the remedy for unseen
events. Its distinctive contribution relative to E4 is the information-theoretic and
estimation-theoretic layer - maximum entropy estimation, decision trees, parameter and data
clustering, deleted interpolation for n-gram smoothing - presented as consequences of one
probabilistic model rather than as a catalogue of tricks. For our pipeline it is the correct
citation for the language-model side (why our n-gram LM must be smoothed, and what perplexity
measures) and for the statement that Baum-Welch is derivable as EM applied to a latent-state model.

*Field notes:* two bibliographic discrepancies are recorded rather than resolved silently. The MIT
Press catalogue page currently lists a publication date of 15 January 1998 and an extent of 306
pp for the hardcover, while the 1997 first printing carries the copyright date 1997 and is
catalogued as xvii + 283 pp (confirmed by the ACL Anthology review, which states "1997, xvii+283
pp; hardbound, ISBN 0-262-10066-5"). This entry cites the 1997 printing, which is the edition the
review literature refers to. No DOI exists for the monograph.

---

## E7. The modern review of HMM-based recognition, including uncertainty

**Authors:** Mark Gales, Steve Young
**Title:** The Application of Hidden Markov Models in Speech Recognition
**Type:** Journal article (monograph-length review)
**Venue:** Foundations and Trends in Signal Processing (now Publishers)
**Volume:** 1 **Issue:** 3 **Pages:** 195-304 **Year:** 2008
**DOI:** 10.1561/2000000004
**ISSN:** 1932-8346 (print) / 1932-8354 (online) **ISBN:** 978-1-60198-120-2
**Status:** VERIFIED
**Sources consulted:** https://www.nowpublishers.com/article/Details/SIG-004, https://dl.acm.org/doi/10.1561/2000000004, https://mi.eng.cam.ac.uk/~mjfg/mjfg_NOW.pdf (author copy), https://doi.org/10.1561/2000000004

Gales and Young give the definitive account of the gap between the textbook HMM and a working
system: the core architecture with single-Gaussian diagonal-covariance HMMs is stated first, and
then every refinement needed for state-of-the-art accuracy is derived within the same probabilistic
framework - Gaussian mixture output densities, feature projection, covariance modelling, duration
models, discriminative estimation, MAP and transform-based adaptation, and noise compensation. Two
sections are directly load-bearing for us. First, the treatment of Gaussian mixture emissions is
the precise specification of our acoustic model's likelihood function and of the mixture-weight,
mean and covariance reestimations that Baum-Welch must perform. Second, section 6.3 on
uncertainty-based approaches is the point where the classical literature acknowledges that acoustic
features carry uncertainty, which is exactly the seam our project widens; citing it lets us position
our contribution as an extension of a recognised, named problem rather than as an unmotivated
addition.

*Field notes:* the volume year is genuinely ambiguous and is flagged as such. The article header
reads "Vol. 1, No. 3 (2007) 195-304" and the copyright line reads 2008; now Publishers' suggested
citation uses 2008 with a publication date of 21 February 2008. Many bibliographies cite 2007. This
entry uses 2008, matching the publisher's own suggested citation; a citation using 2007 is not
wrong. Volume, issue and page range (1, 3, 195-304) are confirmed identically by now Publishers,
ACM DL and the author's PDF.

---

## E8. The boundary: neural acoustic modelling supersedes the GMM

**Authors:** Geoffrey Hinton, Li Deng, Dong Yu, George E. Dahl, Abdel-rahman Mohamed, Navdeep Jaitly, Andrew Senior, Vincent Vanhoucke, Patrick Nguyen, Tara N. Sainath, Brian Kingsbury
**Title:** Deep Neural Networks for Acoustic Modeling in Speech Recognition: The Shared Views of Four Research Groups
**Type:** Journal article
**Venue:** IEEE Signal Processing Magazine
**Volume:** 29 **Issue:** 6 **Pages:** 82-97 **Year:** 2012 (November)
**DOI:** 10.1109/MSP.2012.2205597
**Status:** VERIFIED
**Sources consulted:** https://ieeexplore.ieee.org/document/6296526, https://doi.org/10.1109/msp.2012.2205597, https://research.google/pubs/deep-neural-networks-for-acoustic-modeling-in-speech-recognition/, https://www.cs.toronto.edu/~hinton/absps/DNN-2012-proof.pdf

This is included strictly as the era boundary, and it must be cited as such: it marks the point at
which the GMM emission model that E3, E4, E6 and E7 describe stopped being the state of the art.
The paper reports that a feed-forward network taking several frames of coefficients as input and
emitting posterior probabilities over HMM states, trained with greedy layer-wise pre-training
followed by discriminative fine-tuning, outperforms GMM-HMM systems on standard benchmarks sometimes
by large margins. Two details matter for honest positioning. First, the temporal model is still an
HMM - this is the hybrid HMM-DNN architecture, not an HMM-free one - so the probabilistic sequence
model of E1-E7 survives; only the emission distribution P(o|s) is replaced by a discriminative
network. Second, the paper is itself an argument for why a transparent GMM-HMM baseline remains
scientifically useful: it makes the likelihood, the state occupancies and the uncertainty
decomposition inspectable in a way that a deep posterior estimator does not.

*Field notes:* all fields confirmed from the IEEE Xplore record (volume 29, issue 6, November 2012,
pages 82-97) and from the author-hosted proof PDF, which carries the DOI 10.1109/MSP.2012.2205597.
No unconfirmed fields. Note that some databases list the title without the subtitle; the subtitle
is part of the published title.

---

## What this lineage does NOT cover

This lineage stops at the recogniser's output: it defines P(O|W) and P(W), how to estimate them by
Baum-Welch and how to maximise their product by Viterbi, and then it stops, because in every one of
these works recognition is the terminal task and the evaluation metric is word error rate. It
therefore supplies no treatment of what happens to a recognition hypothesis downstream: nothing here
addresses HMM-based word alignment between a source transcript and a target translation, statistical
machine translation, or speech translation as a composed task evaluated on a corpus such as CoVoST 2,
all of which belong to separate lineages. More importantly for our framing, it does not propagate
uncertainty. Uncertainty enters these works only in two narrow and non-transferable forms - noise
compensation, where the uncertainty is about the channel rather than about the hypothesis and is
absorbed into the model by parallel model combination or uncertainty decoding (E7, section 6.3), and
confidence estimation, which produces a post hoc scalar per word and is not derived from the
posterior. Nothing in this lineage gives a calibrated distribution over the acoustic state sequence
that a translation decoder could consume, nothing relaxes the frame-conditional-independence and
first-order-Markov assumptions to make such a distribution tractable, and nothing treats
Baum-Welch's point estimates as a posterior over parameters rather than as a maximum. Two further
omissions are worth naming so they are not mistaken for coverage: the MFCC front end that produces
our features is a 1980 contribution (Davis and Mermelstein) not contained in any entry above, and
discriminative sequence training (MMI, MPE, MBR) appears only as a section in E3, E4 and E7 rather
than as a primary source. Our contribution sits precisely in the gap between the calibrated
posterior that this lineage does not produce and the translation decoder that cannot yet consume one.
