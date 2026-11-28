# Context sources (not part of the 20-paper journal set)

These are the papers consulted during the survey that are **not** eligible for the "Q1 journal /
benchmark journal / book" list, either because they appeared at a peer-reviewed conference, or
because a journal version exists and is what we cite. They are recorded here so that no evidence
is lost and so the framing of the deck is auditable.

DOIs below were resolved through `https://api.crossref.org/works/<DOI>` during the survey.
Where no DOI is registered, that is stated rather than guessed.

## A. Used for baseline numbers in the deck

| Authors | Title | Venue | Pages | Year | DOI |
|---|---|---|---|---|---|
| Wang, C.; Wu, A.; Pino, J. | CoVoST 2 and Massively Multilingual Speech Translation | Interspeech 2021 | 2247-2251 | 2021 | 10.21437/interspeech.2021-2027 |

Supplies the en-de baselines quoted on slide 01: ASR WER 25.6, text MT BLEU 29.0, cascaded ST
BLEU 18.3, end-to-end 13.6 / 16.3. Conference paper; used as a numeric baseline only, never as a
methodological authority.

## B. Alignment-model lineage (journal versions cited instead)

| Authors | Title | Venue | Year | DOI / note |
|---|---|---|---|---|
| Vogel, S.; Ney, H.; Tillmann, C. | HMM-based word alignment in statistical translation | COLING 1996, vol. 2, 836-841 | 1996 | 10.3115/993268.993313 |
| Och, F. J.; Ney, H. | Improved statistical alignment models | ACL 2000, 440-447 | 2000 | 10.3115/1075218.1075274 |
| Deng, Y.; Byrne, W. | HMM word and phrase alignment for statistical machine translation | HLT/EMNLP 2005, 169-176 | 2005 | 10.3115/1220575.1220597 |
| Brown, P. F.; Della Pietra, S. A.; Della Pietra, V. J.; Mercer, R. L. | The mathematics of statistical machine translation: parameter estimation | Computational Linguistics 19(2):263-311 | 1993 | **no DOI registered**; ACL Anthology J93-2003 |

Brown et al. 1993 is a journal article but has no registered Crossref DOI, so it is cited through
Och & Ney 2003 rather than entered with an unverifiable identifier.

## C. Closest prior art on entropy-weighted decoding (conference versions)

These matter most for the novelty argument, and are the reason the deck does not claim
"entropy-based frame weighting" as new.

| Authors | Title | Venue | Pages | Year | DOI |
|---|---|---|---|---|---|
| Chen, Y.; Wan, C.-Y.; Lee, L.-S. | Entropy-based feature parameter weighting for robust speech recognition | ICASSP 2006 | I-41-I-44 | 2006 | 10.1109/icassp.2006.1659952 |
| Chen, Y.; Wan, C.-Y.; Lee, L.-S. | Confusion-based entropy-weighted decoding for robust speech recognition | Interspeech 2008 | 1008-1011 | 2008 | 10.21437/interspeech.2008-293 |
| Yang, C.; Lee, L.-S. | Two-dimensional frame-and-feature weighted Viterbi decoding | ICASSP 2012 | 4689-4692 | 2012 | 10.1109/icassp.2012.6288965 |
| Schluter, R.; Macherey, W.; Muller, B.; Ney, H. | Log-linear model combination with word-dependent scaling factors | Interspeech 2009 | 248-251 | 2009 | 10.21437/interspeech.2009-87 |
| Sato, H. et al. | Revisiting dynamic adjustment of language model scaling factor for ASR | APSIPA ASC 2019 | 186-191 | 2019 | 10.1109/apsipaasc47483.2019.9023080 |
| Zeyer, A. et al. | Automatic learning of subword dependent model scales | Interspeech 2022 | 4133-4136 | 2022 | 10.21437/interspeech.2022-10136 |

`Chen et al. 2006` is the single closest published instance of per-frame entropy weighting of
acoustic scores; `Abdou & Scordilis` (ICSLP 2002) modulate the LM weight from word confidence
during search but have no confirmed DOI and are therefore not cited as a verified source.

## D. Journal sources considered but left out of the 20

| Paper | Journal | DOI | Why not in the set |
|---|---|---|---|
| Viterbi, A. J. (1967) | IEEE Trans. Information Theory 13(2):260-269 | 10.1109/TIT.1967.1054010 | The coding origin; Forney 1973 is the cited generalisation, so one of the two suffices |
| Baum, L. E.; Petrie, T. (1966) | Ann. Math. Statistics 37(6):1554-1563 | 10.1214/aoms/1177699147 | Superseded in our list by Baum et al. 1970, the re-estimation paper |
| Wu, C. F. J. (1983) | Annals of Statistics 11(1):95-103 | 10.1214/aos/1176346060 | EM convergence theory; relevant to a limitation note, not to the pipeline |
| Abdou, S.; Scordilis, M. S. (2004) | Speech Communication 42(3-4):409-428 | 10.1016/j.specom.2003.11.002 | Confidence-guided beam pruning; adjacent, not on our path |
| Cardenal-Lopez et al. (2006) | Speech Communication 48(11):1422-1434 | 10.1016/j.specom.2006.01.006 | Weighted Viterbi for packet loss; frame weighting but a different cause |
| Shao, X.; Barker, J. (2008) | Speech Communication 50(4):337-353 | 10.1016/j.specom.2007.11.002 | Multistream AV weights; audio-visual, off our path |
| Sanchez-Soto et al. (2009) | IEEE TASLP 17(3):436-445 | 10.1109/TASL.2008.2011513 | Unsupervised stream weights; AV, off our path |
| Etchegoyhen et al. (2022) | Applied Sciences 12(3):1097 | 10.3390/app12031097 | Cascade-vs-direct evidence; supporting only, and MDPI tier is contested |

## E. Not yet searched (recorded as a gap, not as a result)

The novelty argument in `docs/problem_statement.md` depends on four searches that the survey did
**not** complete, because they were outside the three assigned sub-fields:

1. missing-feature theory / reliability-mask HMMs (Barker, Cooke and successors)
2. variance-mixture and heavy-tailed emission HMMs for robust ASR
3. "garbage" / noise-state HMMs
4. latent reliability or latent-quality variables inside HMM decoding

Until these are run, the claim in the deck is limited to what the surveyed literature supports:
**no surveyed journal paper makes frame reliability a latent HMM state trained by EM with derived
per-frame weights.** That is a statement about the survey, not about the world.
