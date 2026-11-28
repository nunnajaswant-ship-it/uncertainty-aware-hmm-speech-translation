# D. Speech translation problem setting - verified reference set

Owner: SCHOLAR. Verified: 2026-11-15. ASCII only.

Purpose: the 8 publications that define the problem setting our project sits in
(CoVoST 2 corpus, cascade vs end-to-end, ASR error propagation), plus the numbers we
are allowed to quote and the numbers we must not compare ourselves against.

---

## 1. Scope and search record

**Question.** What are the citable, primary definitions of (a) the CoVoST 2 en_de
benchmark and its published baselines, (b) the cascade (ASR then MT) vs end-to-end
speech translation (ST) comparison, and (c) the mechanism by which ASR errors
degrade translation quality?

**Inclusion criteria.**
- Primary source for a dataset, a baseline table, a comparison study, or an
  error-propagation analysis.
- Full bibliographic record resolvable at a publisher, ACL Anthology, or arXiv.
- Directly usable by us in one of three roles: dataset definition, baseline
  reference, or evaluation protocol.

**Exclusion criteria.**
- Secondary blog posts, model cards without a paper, papers we could not resolve
  to a stable record.
- Speech-to-speech and simultaneous/streaming ST: out of scope for this section.
- Post-2021 SOTA leaderboard chasing: not needed to define the setting, and it
  would make the reference numbers non-comparable to an HMM/GMM system.

**Sources consulted (all fetched 2026-11-15).**
- arXiv abstract pages and full text (ar5iv HTML rendering, LaTeXML) for arXiv items.
- ACL Anthology paper pages (authoritative pages, DOIs, page ranges).
- Crossref REST API (DOI, volume, issue, pages, publication date).
- OpenAlex API (record cross-check, venue, page ranges, citation counts).
- Semantic Scholar Graph API (record cross-check).
- Unpaywall API (DOI-to-title mapping, open-access status).
- Hugging Face datasets API (released-corpus split sizes and licence metadata).
- Official corpus repository README (facebookresearch/covost).

**Known limitation of this pass.** Publisher-elided abstracts (IEEE) could not be
read. Where that happened the entry says so and the content claim is attributed to
the accessible citing literature instead of being asserted from memory.

---

## 2. Entries

### D1. CoVoST 2 corpus and baselines

- Authors: Changhan Wang, Anne Wu, Juan Pino
- Title (as listed by arXiv, v3): CoVoST 2 and Massively Multilingual Speech-to-Text Translation
- Title (as used by the authors' own citation block in the corpus repo): CoVoST 2: A Massively Multilingual Speech-to-Text Translation Corpus
- Venue: arXiv preprint arXiv:2007.10310 [cs.CL] (no peer-reviewed venue found; OpenAlex record type "preprint")
- Volume / issue / pages: n/a (preprint)
- Year: 2020 (v1 2020-07-20, v3 2020-10-24)
- DOI: 10.48550/arXiv.2007.10310
- Stable URL: https://arxiv.org/abs/2007.10310
- Status: **VERIFIED** (arXiv abstract page, ar5iv full text incl. Tables 1-4, OpenAlex record)
- OpenAlex citation count at fetch time: 208.

**Contribution.** Defines the corpus we train on: 21 languages into English and
English into 15 languages, built on Mozilla Common Voice audio with professional
translations, released under CC0, plus ASR / MT / cascaded ST / end-to-end ST
baselines in one table.

**Venue quality.** Not peer reviewed. This matters for how we cite it: cite the
*corpus* to this arXiv report (the community standard) and cite the peer-reviewed
LREC 2020 paper (D2) for the corpus-construction methodology. Do not describe
CoVoST 2 as "published at LREC".

**Exact numbers reported (CoVoST 2, Table 2, test set).**
- en -> de: MT on gold transcripts (oracle) BLEU 29.0; cascaded ST (C-ST) BLEU 18.3;
  end-to-end ST trained from scratch (E-ST) BLEU 13.6; end-to-end ST with English-ASR
  pre-trained encoder BLEU 16.3.
- de -> en: ASR WER 21.4; MT BLEU 28.2 (31.2 when adding reverse-direction MT data);
  C-ST BLEU 21.0; E-ST BLEU 8.4; ASR-pre-trained ST BLEU 17.1.
- English monolingual ASR used as the front end for en -> X: WER 25.6 (Table 2, row "En").
- Corpus scale (Table 1): En -> X speech is the English Common Voice audio; De -> En
  is 119 h train / 21 h dev / 22 h test (CoVoST-extended split in parentheses).
- Scoring convention (Section 4.1): case-sensitive detokenized BLEU with sacreBLEU
  default options; character-level BLEU only for zh and ja; WER/CER computed after
  sacreBLEU tokenization, lowercasing and punctuation removal.

**How we use it.** The definition of the benchmark, the split sizes (Section 3 below),
and the four-number reference pattern we replicate: WER (recognition), BLEU on gold
transcripts (oracle condition, isolates MT), BLEU on ASR output (cascade, isolates the
propagation term).

---

### D2. CoVoST (v1) - the LREC 2020 corpus paper

- Authors: Changhan Wang, Juan Pino, Anne Wu, Jiatao Gu
- Title: CoVoST: A Diverse Multilingual Speech-To-Text Translation Corpus
- Venue: Proceedings of the Twelfth Language Resources and Evaluation Conference (LREC 2020)
- Volume / issue: n/a (conference proceedings)
- Pages: 4197-4203
- Year: 2020 (May, Marseille)
- DOI: none assigned by the publisher (ACL Anthology page shows an empty DOI field)
- Stable URL: https://aclanthology.org/2020.lrec-1.517/
- ISBN: 979-10-95546-34-4
- Status: **VERIFIED** (ACL Anthology page, full text via ar5iv for arXiv:2002.01320)

**Contribution.** Original 11-languages-into-English corpus (708 h, 11K speakers,
60+ accents), the data-collection and translation quality-control protocol
(LASER, LM perplexity, length ratio, manual re-translation), and the multi-speaker
evaluation metrics BLEU_MS and CoefVar_MS.

**Venue quality.** LREC is the standard peer-reviewed venue for language resources;
a corpus citation that is peer reviewed. Lower selectivity than ACL, higher
appropriateness for a dataset claim.

**Exact numbers reported.** CoVoST v1 baseline ASR on the CoVoST test set: De WER
40.9 / CER 16.7; MT De -> En BLEU 8.0 (CoVoST test) and 8.1 (Tatoeba); end-to-end
ST De -> En BLEU 7.6. Table 1 also reports v1 sentence counts (De train 60.3K
sentences, dev 77.3K, test 145.8K) - these are **Common Voice v3 splits**, not
CoVoST 2 splits.

**How we use it.** Methodology citation for corpus construction and quality control;
source of the multi-speaker caveat that repeated transcripts across speakers can
skew corpus-level BLEU. Warning: never mix v1 sentence counts with CoVoST 2 counts.

---

### D3. End-to-end ST of audiobooks (the cascade-beats-E2E data point)

- Authors: Alexandre Berard, Laurent Besacier, Ali Can Kocabiyikoglu, Olivier Pietquin
- Title: End-to-End Automatic Speech Translation of Audiobooks
- Venue: 2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)
- Volume: n/a; Pages: 6224-6228
- Year: 2018
- DOI: 10.1109/ICASSP.2018.8461690
- Stable URL: https://doi.org/10.1109/ICASSP.2018.8461690 (open version: https://arxiv.org/abs/1802.04200)
- Status: **VERIFIED** (Unpaywall DOI-to-title mapping; OpenAlex record; full text via arXiv:1802.04200)

**Contribution.** Establishes the "Augmented LibriSpeech" English-French audiobook
setting and the pivotal training regime we care about: source transcripts available
at training time but not at decoding time. This is exactly the cascade's information
advantage, moved into a single model.

**Venue quality.** ICASSP is the flagship IEEE signal-processing conference and the
standard archival venue for speech systems work.

**Exact numbers reported.**
- Augmented LibriSpeech test, En -> Fr: cascaded 14.6 BLEU (greedy and beam), 15.8
  (ensemble); end-to-end 12.3 (greedy), 12.9 (beam), 15.5 for the ensemble variant;
  pre-trained 13.3; multi-task 13.4 (Table 4).
- BTEC test: cascaded 40.7 (beam), end-to-end 33.7 (Table 3).
- Component quality on LibriSpeech test: ASR WER 17.9 (beam), 15.1 (ensemble); MT on
  gold transcripts BLEU 18.8 (beam), 19.3 (ensemble) (Table 2).

**How we use it.** The historical baseline for the claim "a well-built cascade beats
a same-era end-to-end model by roughly 2 BLEU on a small academic corpus". Also the
citation for the transcript-at-training-time protocol, which is the ancestor of our
oracle-transcript condition.

---

### D4. The probabilistic coupling argument

- Author: Hermann Ney
- Title: Speech translation: coupling of recognition and translation
- Venue: 1999 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP99)
- Volume: 1; Pages: 517-520
- Year: 1999 (Phoenix, AZ)
- DOI: 10.1109/ICASSP.1999.758176
- Stable URL: https://doi.org/10.1109/ICASSP.1999.758176
- Status: **VERIFIED (bibliographic)**; content verification mediated (see below)
- Record cross-checks: OpenAlex, Semantic Scholar (DBLP key conf/icassp/Ney99), Unpaywall, ACM Digital Library listing (pages 517-520, Volume 01).

**Contribution.** The formal statement that ST should be defined as a decision problem
over the joint space of transcript and translation, and that exact integration over
all transcripts is computationally intractable - which is why every practical system
approximates it, either by committing to a 1-best transcript (cascade) or by
marginalising over an approximation (lattices, n-best).

**Venue quality.** ICASSP, as in D3. This is the canonical early citation for the
coupling view; it is a 4-page position/derivation paper, not an empirical benchmark.

**Numbers reported.** None - it is a modelling/derivation paper. Do not attribute
WER/BLEU to it.

**Verification caveat (important).** The publisher has elided the abstract
(Semantic Scholar returns abstract: null, openAccessPdf status CLOSED; Unpaywall
is_oa false). The content characterisation above is therefore anchored on an
accessible source that cites it for exactly this claim: Sperber and Paulik (D5)
state "the desirable solution of full integration over transcripts is intractable
Ney (1999), approximations are possible", and classify the cascade as the
"commit to an intermediate representation" case. If the deck quotes Ney directly,
quote that sentence from D5, not from Ney.

---

### D5. Cascade vs end-to-end, the taxonomy and the challenge list

- Authors: Matthias Sperber, Matthias Paulik
- Title: Speech Translation and the End-to-End Promise: Taking Stock of Where We Are
- Venue: Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)
- Pages: 7409-7421
- Year: 2020 (July, online)
- DOI: 10.18653/v1/2020.acl-main.661
- Stable URL: https://aclanthology.org/2020.acl-main.661/
- Status: **VERIFIED** (ACL Anthology page; full text via arXiv:2004.06358 ar5iv)

**Contribution.** Names and organises the design space: loosely coupled cascade,
marginalising cascade, direct, committed triangle. Names the four foundational
challenges - erroneous early decisions (error propagation), mismatched
source-language priors between ASR output and MT input, loss of speech information,
and data scarcity - and shows that most end-to-end models re-introduce cascade-style
issues through the compromises they make for data efficiency.

**Venue quality.** ACL 2020 main conference, full review: the flagship venue of the
ACL, and the standard reference used to justify either paradigm.

**Numbers reported.** None. Verified by full-text scan: the paper contains no BLEU
table of its own; it is a survey/position paper. Any number attributed to it in a
deck would be a number it merely cites.

**How we use it.** The framing citation for "why is a cascade a legitimate object of
study" and for our terminology (we run a loosely coupled cascade; our oracle
condition is the committed-triangle diagnostic). It also gives us the honest
counter-argument we must address: data scarcity is what forces E2E compromises.

---

### D6. Cascade vs direct, with numbers and human evaluation

- Authors: Luisa Bentivogli, Mauro Cettolo, Marco Gaido, Alina Karakanta, Alberto Martinelli, Matteo Negri, Marco Turchi
- Title: Cascade versus Direct Speech Translation: Do the Differences Still Make a Difference?
- Venue: Proceedings of the 59th Annual Meeting of the ACL and the 11th IJCNLP (ACL-IJCNLP 2021), Volume 1: Long Papers
- Pages: 2873-2887
- Year: 2021 (August, online)
- DOI: 10.18653/v1/2021.acl-long.224
- Stable URL: https://aclanthology.org/2021.acl-long.224/
- Status: **VERIFIED** (ACL Anthology page; full text read, Table 1 and Section 4)

**Contribution.** The reference comparison study: same-era state-of-the-art cascade
and direct systems on MuST-C en-de / en-es / en-it, automatic metrics plus
professional post-edits (HTER, mTER) plus human judgement, plus an analysis of how
the two paradigms behave on different audio conditions and error types.

**Venue quality.** ACL-IJCNLP long paper - flagship venue, and specifically the paper
the field cites when arguing the paradigm gap is closed.

**Exact numbers reported (MuST-C, en-de).**
- MuST-C Common test set: cascade BLEU 28.86 / TER 53.93; direct BLEU 29.05 / TER 52.77.
- PE-set (post-edited references): cascade BLEU 28.96 / HTER 28.65; direct BLEU 28.46 / HTER 30.22.
- en-es: cascade 32.93 BLEU vs direct 31.98 on MuST-C Common; direct significantly
  better on HTER/mTER.
- The IWSLT trend they summarise in the introduction: best-cascade vs best-direct BLEU
  difference on en-de fell from 7.4 points (2018) to 1.6 (2019), then 1.0 in 2020 for
  pre-segmented input and -0.24 (direct ahead) with participant segmentation.

**How we use it.** This is the paper that stops us from over-claiming. It is the
citation for "the cascade/direct gap closed around 2021 for well-resourced systems",
and its per-metric disagreement (BLEU favours cascade on en-it, TER favours direct)
is a direct argument for our decision to report more than one metric (BLEU plus chrF).

---

### D7. ASR errors do not propagate uniformly

- Authors: Nicholas Ruiz, Marcello Federico
- Title: Assessing the impact of speech recognition errors on machine translation quality
- Venue: Proceedings of the 11th Conference of the Association for Machine Translation in the Americas (AMTA 2014), MT Researchers Track
- Pages: 261-274
- Year: 2014 (October, Vancouver)
- DOI: none (AMTA proceedings carry no DOIs; ACL Anthology DOI field empty)
- Stable URL: https://aclanthology.org/2014.amta-researchers.20/
- Status: **VERIFIED** (ACL Anthology page; full text read, Tables 1 and the mixed-effects results)

**Contribution.** The measurement framework for exactly the phenomenon we report:
they model translation quality (TER) as a function of ASR error types and quantities
with linear mixed-effects models, over 8 ASR systems on IWSLT 2013 English-French
with 7 post-edited MT references. Finding: WER's three error classes (substitutions,
deletions, insertions) do not contribute equally to translation degradation, and
errors interact cumulatively within an utterance.

**Venue quality.** AMTA is the regional (Americas) MT conference: peer reviewed,
specialised, lower prestige than ACL/ICASSP. Included because it is the canonical
methodological citation for ASR-error-to-MT-error attribution and no journal paper
supersedes it for this purpose.

**Exact numbers reported.**
- WER as a predictor of TER of the translated ASR hypotheses: beta = 0.696,
  t(578) = 18.42, p < 1e-4, r^2 = 0.369, F(1,225) = 339.4.
- WER is not a significant predictor of TER when translating the ASR *references*
  (i.e. clean text): beta = 0.028, t(578) = 0.719, p = 0.473.
- Table 1 example system (FBK): ASR WER 21.4 with MT TER 33.70; after compounding
  and normalisation fixes WER 16.5 with TER 32.71.

**How we use it.** Justifies our evaluation design: (i) it is why we report the
oracle-transcript condition, so the MT-side error floor is measured separately;
(ii) it is why a single WER number is not treated as a sufficient explanation of
translation quality (r^2 = 0.37 leaves most variance unexplained); (iii) its
mixed-effects design is the template if we quantify which of our ASR error types
(substitutions vs deletions) cost the most BLEU.

---

### D8. Survey treatment in a Q1 journal

- Authors: Nivedita Sethiya, Chandresh Kumar Maurya
- Title: End-to-End Speech-to-Text Translation: A Survey
- Venue: Computer Speech and Language (Elsevier)
- Volume: 90; Issue: none (article-number journal); Pages: article 101751
- Year: 2025 (March issue; DOI registered 2024)
- DOI: 10.1016/j.csl.2024.101751
- Stable URL: https://doi.org/10.1016/j.csl.2024.101751
- Status: **VERIFIED (bibliographic)** via Crossref (volume 90, article 101751,
  print date 2025-03) and OpenAlex. Full text not read (paywalled); nothing below
  depends on its body text.

**Contribution.** Journal-length survey of end-to-end ST: architectures, data
augmentation and pre-training strategies, benchmarks, and the standard
cascade-versus-end-to-end framing.

**Venue quality.** Computer Speech and Language is an Elsevier journal indexed in
SCIE/Scopus, historically a core speech-NLP journal. Honest caveat for the deck:
quartile claims are journal-level and edition-specific. Verify against the current
JCR release before writing "Q1" on a slide; "peer-reviewed Elsevier journal in
computer speech processing" is defensible without a quartile claim.

**Numbers reported.** A survey; no primary benchmark of its own. Use it only for
framing and for pointer citations, never as the source of a BLEU number.

**How we use it.** One sentence in the deck: the cascade/end-to-end distinction is
still the organising axis of the field as of 2025, i.e. our comparison is current,
not nostalgic.

---

## 3. CoVoST 2 en_de: split sizes and licence (acceptance item 2)

**Confirmed split sizes (en -> de).**

| Split | Utterances | Source of the number |
|---|---|---|
| train | 289,430 | HF dataset card metadata, config en_de |
| validation (dev) | 15,531 | same |
| test | 15,531 | same |

Confirmed at, in this order:
1. https://huggingface.co/api/datasets/facebook/covost2 - cardData.dataset_info,
   config_name "en_de", splits[].num_examples = 289430 / 15531 / 15531. This is the
   authors' own Hugging Face mirror of the release.
2. https://huggingface.co/datasets/fixie-ai/covost2/raw/main/README.md - config
   en_de, same three values; this is the parquet mirror our project actually
   downloaded (recorded in data/covost2_en_de/dataset_manifest.json).

Cross-check for the reverse direction (same API): de_en is 127,834 / 13,511 /
13,511 - do not reuse the en_de numbers for de_en.

**Critical caveat.** The CoVoST 2 paper itself (Table 1) does **not** publish
utterance counts. It publishes hours, speaker counts and token counts (En -> De:
3M/3M source/target tokens in train, 156K/155K in dev, 4M/4M in test; De -> En:
119 h / 21 h / 22 h). So the sentence "289,430 / 15,531 / 15,531" is a property of
the *released dataset*, verified from the release metadata, and must be cited as
such - not as "reported by Wang et al.". The paper's own numbers to cite are the
hours and the token counts.

**Licence.** CoVoST data is released under CC0 1.0 (public domain dedication):
stated in the CoVoST 2 abstract and conclusion ("free to use under CC0 license"),
and in the official repository licence table
(https://raw.githubusercontent.com/facebookresearch/covost/master/README.md:
"CoVoST data | CC0"), where the Tatoeba sentences (CC BY 2.0 FR), the Tatoeba audio
(various CC) and "anything else" (CC BY-NC 4.0) are listed separately.
Discrepancy to be aware of: the Hugging Face page for facebook/covost2 carries the
metadata licence tag "cc-by-nc-4.0"; that tag does not match the authors' statement
for the data and most plausibly covers the card/loading code. For our report, cite
CC0 for the corpus and note the HF tag if licence provenance is ever audited.

**Column names.** The released TSVs have four columns: path, sentence, translation,
client_id (per the repository README). The Hugging Face parquet mirror renames the
first column and stores the audio bytes inline, so our local copy exposes audio,
sentence, translation, client_id. Cite the README names when describing the corpus
format, and state that we use the HF parquet mirror.

---

## 4. Reference numbers we may cite in the deck

Every row is a number we verified in a primary source. "Comp." is comparability to
our system; read the warning column before putting a number on a slide.

| Metric | Value | System | Dataset / condition | Comp. | Warning |
|---|---|---|---|---|---|
| corpus size, train | 289,430 utts | n/a (dataset) | CoVoST 2 en_de | YES | from release metadata, not from the paper (see Section 3) |
| corpus size, dev / test | 15,531 / 15,531 utts | n/a (dataset) | CoVoST 2 en_de | YES | same split sizes for dev and test is correct for this corpus, do not "fix" it |
| WER | 25.6 | Transformer ASR (monolingual English) | CoVoST 2 En->X front end, test | WEAK | different model class and 100x our data; our GMM-HMM WER will be far higher and that is expected, not a failure |
| BLEU | 29.0 | Transformer MT on gold transcripts (oracle) | CoVoST 2 en->de, test | WEAK | this is the number our oracle condition should be read against, but case-sensitive sacreBLEU default on their tokenisation |
| BLEU | 18.3 | cascaded ST (their ASR + their MT) | CoVoST 2 en->de, test | WEAK | 2020 Transformer cascade; the ASR-error term here is 29.0 - 18.3 = 10.7 BLEU, cite the *gap* not the level |
| BLEU | 13.6 | end-to-end ST from scratch | CoVoST 2 en->de, test | NO | shows E2E without ASR pre-training is worse than cascade on this corpus; do not compare to us |
| BLEU | 16.3 | end-to-end ST, English-ASR pre-trained encoder | CoVoST 2 en->de, test | NO | as above |
| WER / BLEU | 21.4 / 21.0 | ASR / cascaded ST | CoVoST 2 de->en, test | NO | reverse direction; shown only to prove en->de and de->en are not interchangeable |
| BLEU | 15.8 vs 12.9 | cascaded (ensemble) vs E2E (beam) | Augmented LibriSpeech En->Fr, test | NO | audiobooks, not Common Voice; the ~2-3 BLEU cascade lead is the 2018 data point |
| WER / BLEU | 15.1 / 19.3 | ASR ensemble / MT on gold | LibriSpeech test | NO | component quality in the 2018 regime |
| BLEU | 28.9 vs 29.1 | cascade vs direct | MuST-C en-de, Common test | NO | TED domain, 2021 SOTA, 15k+ h of auxiliary data; this is the "gap is closed" number and it is the reason we must not claim cascade superiority |
| BLEU | 28.96 vs 28.46 | cascade vs direct | MuST-C en-de, post-edited set | NO | same study; note BLEU and HTER disagree on en-es, which is why we report BLEU and chrF |
| r^2 = 0.369 | WER explains 37% of TER variance | FBK SMT cascade | IWSLT 2013 En->Fr | METHOD | a methodological anchor, not a target; quote with beta = 0.696, p < 1e-4 |

**Three rules that follow from the table.**
1. No published chrF exists for CoVoST 2 en_de in any of these papers. Our chrF is
   therefore reported for internal consistency and for the cascade/oracle contrast
   only; it has no external reference point. Say so.
2. Our BLEU must carry its sacreBLEU signature. CoVoST 2 used case-sensitive
   detokenised BLEU, sacreBLEU defaults; Berard and Bentivogli used their era's
   configurations. A raw BLEU number without the signature is not a citation.
3. The only quantity that is genuinely comparable across all these systems is the
   *within-system* difference between the oracle-transcript condition and the
   ASR-input condition (CoVoST 2: 10.7 BLEU). That is the number our contribution
   should be discussed in terms of.

---

## 5. Why a cascade is still defensible in 2026

- **The gap is closed, so the argument cannot be accuracy.** On MuST-C en-de a
  2021 cascade scores 28.9 BLEU and a 2021 direct model 29.1 (D6), and human
  evaluation could not reliably prefer either. A modern large pre-trained
  end-to-end system beats anything an HMM/GMM cascade can produce. We must
  therefore never argue "cascade is better"; we argue that the cascade is the
  configuration in which *error attribution and uncertainty decomposition are
  measurable at all*, and that this measurement problem is unsolved regardless of
  which paradigm wins on BLEU.
- **It is the only paradigm that exposes a per-word uncertainty object.** A
  GMM-HMM recogniser emits a word lattice with acoustic and language-model scores;
  an HMM-alignment SMT decoder emits alignment posteriors. Our contribution -
  propagating calibrated uncertainty from recognition into translation - needs
  those intermediate objects. End-to-end models expose attention weights and
  token logits that are not calibrated probabilities over a shared vocabulary, so
  the same experiment is not well posed there. This is a genuine methodological
  reason, not a resource excuse.
- **Error attribution is a published, still-open research problem.** Ruiz and
  Federico (D7) showed WER explains only 37% of the variance in translation
  quality and that error types propagate unequally; Sperber and Paulik (D5) list
  erroneous early decisions as foundational challenge number one. Neither is
  closed by better end-to-end BLEU. Our oracle-transcript condition is a direct
  operationalisation of that open question.
- **The resource constraint is real and must be stated as a constraint.** CoVoST 2
  en->de is 289,430 utterances (about 119 h of source audio) and the published
  end-to-end baselines trained from scratch reach 13.6 BLEU, i.e. below the cascade
  on the same data. End-to-end parity in D6 was obtained with large pre-trained
  models plus external data. With GMM-HMM and HMM-based SMT, a cascade is the only
  configuration that trains to convergence on this data volume; we present it as a
  controlled, reproducible baseline, not as a competitor to 2026 SOTA.
- **Modularity buys the ablations a reviewer will ask for.** Swapping in the gold
  transcript (oracle), degrading the ASR (controlled WER points), or replacing
  only the MT component are all single-component edits in a cascade and impossible
  in a monolithic model. That is what makes the uncertainty analysis falsifiable:
  we can show the translation degrades *because* of a specific, measured change in
  the upstream distribution, which is the honest form of a causal claim available
  to us at this scale.

**Honest gap statement to include verbatim in the report.** "Our absolute scores
are not comparable to published end-to-end or Transformer cascade systems on
CoVoST 2 en_de; the comparison is internal (oracle vs ASR-input) and the external
numbers are cited only to bound how far the field has moved."

---

## 6. What is NOT verified here (do not cite as settled)

- Ney 1999 body text and abstract: publisher-closed. Bibliographic fields verified;
  the "intractable full integration" characterisation is quoted from D5.
- Sethiya and Maurya (D8) body text: paywalled, not read. Bibliographic fields only.
- No peer-reviewed venue exists for CoVoST 2 (D1). If a reviewer asks for the
  "CoVoST 2 paper", it is an arXiv report; the peer-reviewed corpus paper is CoVoST
  v1 at LREC 2020 (D2).
- CoVoST 2 Table 1 reports hours and tokens, not utterance counts; the counts in
  Section 3 come from release metadata.
- We did not re-count rows in the 24 local parquet shards. That check needs a
  pyarrow pass over data/covost2_en_de and was outside this task's boundary.

---

## 7. Copy-ready BibTeX (verified fields only)

```bibtex
@misc{wang2020covost2,
  title  = {{CoVoST} 2 and Massively Multilingual Speech-to-Text Translation},
  author = {Wang, Changhan and Wu, Anne and Pino, Juan},
  year   = {2020},
  eprint = {2007.10310},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi    = {10.48550/arXiv.2007.10310}
}

@inproceedings{wang-etal-2020-covost,
  title     = {{CoVoST}: A Diverse Multilingual Speech-To-Text Translation Corpus},
  author    = {Wang, Changhan and Pino, Juan and Wu, Anne and Gu, Jiatao},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  pages     = {4197--4203},
  year      = {2020},
  address   = {Marseille, France},
  publisher = {European Language Resources Association},
  url       = {https://aclanthology.org/2020.lrec-1.517/}
}

@inproceedings{berard2018audiobooks,
  title     = {End-to-End Automatic Speech Translation of Audiobooks},
  author    = {Berard, Alexandre and Besacier, Laurent and Kocabiyikoglu, Ali Can and Pietquin, Olivier},
  booktitle = {2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {6224--6228},
  year      = {2018},
  doi       = {10.1109/ICASSP.2018.8461690}
}

@inproceedings{ney1999coupling,
  title     = {Speech Translation: Coupling of Recognition and Translation},
  author    = {Ney, Hermann},
  booktitle = {1999 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP99)},
  volume    = {1},
  pages     = {517--520},
  year      = {1999},
  doi       = {10.1109/ICASSP.1999.758176}
}

@inproceedings{sperber-paulik-2020-speech,
  title     = {Speech Translation and the End-to-End Promise: Taking Stock of Where We Are},
  author    = {Sperber, Matthias and Paulik, Matthias},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  pages     = {7409--7421},
  year      = {2020},
  doi       = {10.18653/v1/2020.acl-main.661}
}

@inproceedings{bentivogli-etal-2021-cascade,
  title     = {Cascade versus Direct Speech Translation: Do the Differences Still Make a Difference?},
  author    = {Bentivogli, Luisa and Cettolo, Mauro and Gaido, Marco and Karakanta, Alina and Martinelli, Alberto and Negri, Matteo and Turchi, Marco},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  pages     = {2873--2887},
  year      = {2021},
  doi       = {10.18653/v1/2021.acl-long.224}
}

@inproceedings{ruiz-federico-2014-assessing,
  title     = {Assessing the Impact of Speech Recognition Errors on Machine Translation Quality},
  author    = {Ruiz, Nicholas and Federico, Marcello},
  booktitle = {Proceedings of the 11th Conference of the Association for Machine Translation in the Americas: MT Researchers Track},
  pages     = {261--274},
  year      = {2014},
  address   = {Vancouver, Canada},
  publisher = {Association for Machine Translation in the Americas},
  url       = {https://aclanthology.org/2014.amta-researchers.20/}
}

@article{sethiya2025survey,
  title   = {End-to-End Speech-to-Text Translation: A Survey},
  author  = {Sethiya, Nivedita and Maurya, Chandresh Kumar},
  journal = {Computer Speech and Language},
  volume  = {90},
  pages   = {101751},
  year    = {2025},
  doi     = {10.1016/j.csl.2024.101751}
}
```
