"""Build the expanded IEEE two-column report (initial results only)."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "submission" / "figures"
OUT = ROOT / "submission" / "IEEE_Report.docx"

TNR = "Times New Roman"


def set_run(run, size=10, bold=False, italic=False, color=None, small_caps=False):
    run.font.name = TNR
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.small_caps = small_caps
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text="", size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         first_indent=True, space_after=0, space_before=0, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.line_spacing = 1.0
    pf.keep_with_next = keep_with_next
    if first_indent:
        pf.first_line_indent = Inches(0.2)
    if text:
        r = p.add_run(text)
        set_run(r, size, bold, italic)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(9 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text.upper() if level == 1 else text)
    set_run(r, 10, bold=False, italic=(level == 2), small_caps=(level == 1))
    return p


def equation(doc, lines, number):
    if isinstance(lines, str):
        lines = [lines]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(1.675), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.35), WD_TAB_ALIGNMENT.RIGHT)
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        r = p.add_run("\t" + line)
        set_run(r, 9.5, italic=False)
    r = p.add_run("\t(" + str(number) + ")")
    set_run(r, 9.5, italic=False)
    return p


def caption(doc, text, before=2, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = keep_with_next
    r = p.add_run(text)
    set_run(r, 8, bold=False)
    return p


def table_borders(table):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", "8"), ("bottom", "8"), ("insideH", "2")):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.insert_element_before(borders, "w:shd", "w:tblLayout", "w:tblCellMar",
                                "w:tblLook", "w:tblCaption", "w:tblDescription")


def add_table(doc, data, widths, caption_text, font_size=7.8, align_right=()):
    caption(doc, caption_text, before=4, keep_with_next=True)
    table = doc.add_table(rows=len(data), cols=len(data[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table_borders(table)
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
        for row in table.rows:
            row.cells[i].width = Inches(w)
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.03)
            cell.margin_right = Inches(0.03)
            cell.margin_top = Inches(0.01)
            cell.margin_bottom = Inches(0.01)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c in align_right else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            set_run(run, font_size, bold=(r == 0))
    return table


def add_figure(doc, name, caption_text, width=3.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    caption(doc, caption_text, before=1)


def body_columns(section):
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")[0]
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "360")
    cols.set(qn("w:equalWidth"), "1")


def build() -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.9)
    sec.left_margin = Inches(0.625)
    sec.right_margin = Inches(0.625)

    style = doc.styles["Normal"]
    style.font.name = TNR
    style.font.size = Pt(10)
    style.paragraph_format.space_after = Pt(0)
    style.paragraph_format.line_spacing = 1.0

    # Title block
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("Reliability as a Latent State in a GMM-HMM\nEnglish-to-German Speech Translation Cascade")
    set_run(r, 20, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("N. Jaswanth Sriram, P. Yeshwanth, M. Vijay Bhanu")
    set_run(r, 10.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("Guide: Dr. Nagesh Subbanna")
    set_run(r, 9.5, italic=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Department of Artificial Intelligence, Amrita School of Computing, Bengaluru\n"
                  "22AIE301 Probabilistic Reasoning")
    set_run(r, 9)

    # Two-column body
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body_columns(body)

    # Abstract
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Abstract—")
    set_run(r, 9, bold=True, italic=True)
    r = p.add_run(
        "We build an English-to-German speech translation cascade from scratch with two hidden "
        "Markov models: a monophone GMM-HMM recogniser and an HMM word-alignment translator. "
        "The research question is whether frame reliability can be a latent Markov state inside "
        "the recogniser rather than a weight computed beside it. The formulation is implemented "
        "and verified, but the empirical result is negative: frame accuracy is 24.5% against "
        "0.8% chance, validation WER is 115.6%, test WER is 121.4%, and the reliability-augmented "
        "HMM loses to a smoothed entropy ramp (125.3% versus 120.3% WER). A length-stratified "
        "error analysis, a per-utterance reliability comparison, and alignment diagnostics show "
        "that the failure is acoustic rather than lexical or translational. We report the "
        "negative result and its evidence rather than tuning it away."
    )
    set_run(r, 9, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("Index Terms—")
    set_run(r, 9, bold=True, italic=True)
    r = p.add_run("hidden Markov models, Gaussian mixture models, speech recognition, statistical "
                  "machine translation, uncertainty, negative results.")
    set_run(r, 9, bold=True)

    # I. INTRODUCTION
    heading(doc, "I. Introduction")
    para(doc,
         "A speech translator is a cascade. English audio enters a recogniser, the recogniser emits "
         "English words, and a translator maps those words to German. The second stage can only use "
         "what the first stage produces: a word the recogniser drops or confuses cannot be recovered "
         "by the translator. This project asks a narrow question about the first stage and measures "
         "the whole cascade. The question matters because a cascade inherits the recogniser's error "
         "budget: improving the translator cannot recover a source sequence that is already wrong.")
    para(doc,
         "A hidden Markov model (HMM) recognises speech by choosing the most likely word sequence "
         "under a score with two terms: an acoustic likelihood and a language-model prior. The "
         "acoustic term is scaled by a single constant, α, for the entire utterance. A clean vowel "
         "and a frame buried under a cough therefore contribute equally. Published remedies make α "
         "frame-dependent by importing a weight from outside the model - an entropy statistic, a "
         "noise mask, or a variance estimate. Those remedies raise three structural problems. First, "
         "once the weight varies per frame and is computed outside the model, the decoder is no "
         "longer maximising the likelihood of a single generative model, and the MAP guarantee is "
         "lost. Second, the reliability signal is either circular (entropy is read from the same "
         "posteriors being corrected) or unvalidated (a mask is only as good as its estimator). "
         "Third, temporal structure is missing: a burst lasts tens of frames, but per-frame "
         "statistics treat each frame alone.")
    para(doc,
         "We propose to make reliability a state of the model. The hidden state becomes the pair "
         "(s_t, r_t), where s_t is the phone state and r_t is a binary reliability state with its "
         "own Markov chain. The emission for an unreliable frame is the same Gaussian mixture with "
         "every variance multiplied by κ > 1. Decoding marginalises r_t, so the effective acoustic "
         "weight is the posterior w_t = P(r_t = reliable | X). Training is exact EM over the product "
         "state space, so the objective remains a likelihood and there is no weight to grid-search. "
         "The novelty claim is deliberately narrow: the composition and its measurement, not the "
         "first use of entropy, uncertainty, or reliability in HMM decoding.")
    para(doc,
         "The hypothesis H2, fixed before the experiment, was that the reliability-augmented HMM "
         "would beat the strongest cheap competitor, a smoothed entropy ramp, in word error rate. "
         "It does not. We report that failure together with the diagnostic that explains it. The "
         "contributions are: (i) a complete, tested cascade built from scratch in numpy and scipy; "
         "(ii) an implementation of the latent reliability model; (iii) a pre-registered ablation "
         "including the strongest cheap competitor; and (iv) a measured diagnosis of where the "
         "cascade actually fails, including length-stratified error, per-utterance reliability, and "
         "alignment learning curves.")
    para(doc,
         "The paper is deliberately a negative-result study. It does not tune the comparison until "
         "the proposed model wins, and it does not hide the conditions under which the model loses. "
         "Section II positions the work, Section III describes the corpus, Section IV gives the "
         "method, Section V fixes the protocol, Section VI reports recognition, translation, "
         "reliability, and alignment evidence, and Sections VII-VIII discuss the diagnosis and the "
         "limits of the claim.")

    # II. RELATED WORK
    heading(doc, "II. Related Work")
    para(doc,
         "Rabiner [1] fixes the canonical decomposition of HMM inference into three problems: "
         "likelihood by forward recursion, best path by Viterbi, and parameter learning by "
         "Baum-Welch. Our acoustic model follows that decomposition exactly on a left-to-right "
         "phone-state lattice. Ney and Ortmanns [2] describe the decoder as a MAP decision over "
         "word sequences with acoustic, language-model, and word-penalty terms, and describe the "
         "token-passing search with recombination and pruning that we implement. The decoder in this "
         "paper is therefore a standard one-pass search; the novelty is not in the search algorithm.")
    para(doc,
         "Posterior-based confidence measures quantify how much to trust a recognised word after "
         "decoding. A distinct line makes the acoustic contribution itself frame-dependent: "
         "posterior entropy mapped through a monotone function to a per-frame weight, normalised "
         "state-posterior entropy used as a confidence feature, and entropy ratios that set the "
         "acoustic-versus-language-model balance. Novoa et al. [3] weight the acoustic likelihood by "
         "a per-frame uncertainty variance, the closest prior use of reliability weighting. Each "
         "occupies a weaker version of our claim.")
    para(doc,
         "Missing-data methods mark unreliable spectro-temporal cells and marginalise the HMM "
         "likelihood over them. Uncertainty decoding replaces the acoustic likelihood with its "
         "expectation under a per-frame posterior over clean features. A per-frame scalar "
         "reliability weight has also been used inside a modified Viterbi pass. These establish that "
         "reliability-aware likelihood evaluation is not new. In all of them the signal is supplied "
         "by a mask, an enhancement model, or a bias heuristic, and none carries a Markov chain over "
         "reliability estimated jointly with the state sequence.")
    para(doc,
         "Och and Ney [4] provide the first-order alignment HMM with jump-width transitions and an "
         "explicit empty word, which we use for the second HMM. The alignment literature normally "
         "reports alignment error rate against human annotations; our corpus has none, so we report "
         "learning curves and coverage instead. The gap this paper tests is structural: no surveyed "
         "journal work gives reliability its own transition matrix, estimates it jointly with the "
         "phone chain, and derives the decoder weight as its posterior. That composition is what we "
         "test - and, on this corpus and at this model scale, it does not win.")

    # III. DATASET
    heading(doc, "III. Dataset")
    para(doc,
         "We use CoVoST 2 en_de [5]. The downloaded corpus contains 320,492 rows and 480.9 hours. The "
         "splits are 289,430 training, 15,531 validation, and 15,531 test utterances. They are "
         "speaker-disjoint: there are zero shared speakers and zero shared clip identifiers across "
         "every split pair, and more than half of the test speakers contribute exactly one "
         "utterance. Audio is 64 kbps mono MPEG-1 Layer III stored at 48 kHz and resampled to "
         "16 kHz by our front end.")
    add_table(doc, [
        ["Split", "Utterances", "Audio", "Speakers", "Mean clip"],
        ["train", "289,430", "430.1 h", "10,049", "5.35 s"],
        ["validation", "15,531", "26.1 h", "4,373", "6.06 s"],
        ["test", "15,531", "24.7 h", "9,472", "5.72 s"],
    ], [0.62, 0.82, 0.66, 0.62, 0.66],
        "TABLE I. CoVoST 2 en_de splits used in this work.",
        font_size=7.6, align_right=(1, 2, 3, 4))
    para(doc,
         "The audio is clean but not stationary. Table II summarises the profile from 480 clips per "
         "split. Median frame level is -21.9 dBFS in training and -24.5 dBFS in test, a 2.6 dB "
         "drop; median speech rate falls from 1.84 to 1.63 words per second, about 12% slower. "
         "About 30% of frames are non-speech, and spectral flatness is 0.014-0.015, which indicates "
         "tonal speech rather than noise. Per-utterance CMVN is therefore mandatory: the model must "
         "not see the level shift as a phonetic difference. One test clip in the sample has more "
         "than 1% clipped samples; no training clip does.")
    add_table(doc, [
        ["Split", "Level", "Rate", "Active", "Flatness", "Clip"],
        ["train", "-21.9", "1.84", "0.701", "0.0154", "0"],
        ["validation", "-22.0", "1.66", "0.692", "0.0137", "0"],
        ["test", "-24.5", "1.63", "0.663", "0.0139", "1"],
    ], [0.58, 0.5, 0.45, 0.52, 0.58, 0.38],
        "TABLE II. Audio profile from 480 clips per split. Level is median mean-frame dBFS; rate "
        "is median words per second; active is median active-frame fraction; flatness is median "
        "spectral flatness over active frames; the last column counts clips with more than 1% clipped samples.",
        font_size=7.0, align_right=(1, 2, 3, 4, 5))
    para(doc,
         "The text side has 3.2% out-of-vocabulary English tokens against CMUdict, mostly British "
         "spellings and neologisms. German is 1.08 times the English token count, so alignment is "
         "not stretched. Two rows of 320,492 are degenerate; one documented filter rule handles "
         "them. Fig. 1 shows the duration distribution from our 3,000-clip sample: 56.8% of clips "
         "are 3-6 s, 37.0% are 6-10 s, and the tail is small, so a typical clip is under 1,000 "
         "frames.")
    add_figure(doc, "fig1_duration.png",
               "Fig. 1. Clip duration distribution from the 3,000-clip sample. Most clips are "
               "3-10 s, so a typical utterance is under 1,000 frames.", width=3.2)
    para(doc,
         "Two consequences follow for evaluation. First, the splits are speaker-independent by "
         "construction, so a speaker-clustered bootstrap is the appropriate interval; an "
         "utterance-level interval would be too narrow. Second, the test set is both quieter and "
         "slower, and its speakers are unseen. A test WER above the validation WER is "
         "therefore expected, not evidence of overfitting. The closed 2,000-word decoder vocabulary "
         "adds a second shift: 29.1% of validation reference tokens and 24.3% of test tokens fall "
         "outside it, so the zero-OOV subset is reported separately.")

    # IV. METHOD
    heading(doc, "IV. Method")
    add_figure(doc, "fig2_pipeline.png",
               "Fig. 2. Block diagram of the cascade. Blocks 1-3 are the baseline recogniser; "
               "block 4 is the proposed latent reliability state; block 5 is the second HMM and "
               "the translator.", width=2.55)
    para(doc,
         "Fig. 2 shows the complete cascade. The first three blocks form the recogniser, the "
         "fourth is the reliability state added to it, and the fifth is the alignment and "
         "translation stage. Sections A-E describe each block; Section F states the training "
         "protocol and the invariants used to verify it.")

    heading(doc, "A. Features", 2)
    para(doc,
         "The front end uses 25 ms Hamming windows every 10 ms, so 100 frames per second. A "
         "512-point FFT, 26 mel filters from 20 Hz to 7.6 kHz, and 13 cepstral coefficients are "
         "followed by first and second deltas, giving 39 dimensions. Per-utterance CMVN is applied "
         "last. The full corpus caches to about 13.5 GB in float16. Block 1 is deterministic: the "
         "same audio always gives the same 39 numbers, so it cannot supply an uncertainty signal. "
         "That is why the reliability model must live inside the acoustic model rather than in the "
         "feature extractor.")

    heading(doc, "B. GMM-HMM Acoustic Model", 2)
    para(doc,
         "The acoustic model is a left-to-right HMM with 40 phones (SIL plus 39 ARPAbet), three "
         "states per phone, and therefore 120 states. From a state, the model stays with probability "
         "0.7 or advances with probability 0.3; the last state self-loops. The start state is 0. "
         "Transitions are fixed in the reported runs. Each state has a diagonal-covariance Gaussian "
         "mixture with eight components, 39-dimensional means, and 39 variances per component - 632 "
         "parameters per state. The joint model is")
    equation(doc, [
        "P(X, S) = π(s_1) ∏_t P(s_t | s_{t-1})",
        "× P(x_t | s_t)",
    ], 1)
    para(doc,
         "and the emission is", keep_with_next=True)
    equation(doc, "p(x | s = j) = Σ_k w_jk N(x; μ_jk, diag(σ²_jk)).", 2)
    para(doc,
         "Inference uses the forward recursion for likelihood, the backward recursion for "
         "posteriors, and Viterbi for the best state path. All recursions run in log space. For "
         "this chain the forward cost is O(ST), not O(S²T), because each state has only two "
         "predecessors. The reported trainer uses segmental k-means: Viterbi assigns each frame to "
         "one state, the GMMs are re-estimated by EM, and the transitions stay fixed. The exact "
         "soft Baum-Welch recursions are implemented and unit-tested but are not the reported "
         "training protocol.")

    heading(doc, "C. Decoder", 2)
    para(doc,
         "The decoder chooses the English word sequence", keep_with_next=True)
    equation(doc, [
        "Ŵ = argmax_W [α log p(X | W)",
        "+ β log P(W) + γ |W|]",
    ], 3)
    para(doc,
         "with α = 1.0 and β = 0.6. The word insertion penalty γ is −10.0 in the validation "
         "baseline and −6.0 in the zero-OOV and test runs; the experiment files record both. The "
         "language model is a smoothed bigram with absolute discounting and backoff. The search is "
         "token passing over a pronunciation prefix tree: a token is a tree node, an HMM state, "
         "and the last completed word. At each frame it extends, scores the emission, recombines "
         "identical histories, and prunes to the top 200 tokens. Recombination is exact when two "
         "paths share the same future; pruning is not, so a discarded token cannot return. The "
         "decoder also accepts a per-frame acoustic weight, which is the hook used by the "
         "reliability model.")

    heading(doc, "D. Reliability-Augmented HMM", 2)
    para(doc,
         "The hidden state becomes (s_t, r_t) with r_t in {reliable, unreliable}. The reliability "
         "chain has a high self-transition probability, so a burst persists across frames. The "
         "joint model is", keep_with_next=True)
    equation(doc, [
        "P(X, S, R) = π(s_1) P(r_1)",
        "× ∏_t P(s_t | s_{t-1}) P(r_t | r_{t-1})",
        "× P(x_t | s_t, r_t)",
    ], 4)
    para(doc, "with", keep_with_next=True)
    equation(doc, [
        "P(x | s, reliable) = N(x; μ_s, Σ_s);",
        "P(x | s, unreliable) = N(x; μ_s, κΣ_s),  κ > 1.",
    ], 5)
    para(doc,
         "Decoding marginalises r_t, so the effective acoustic weight is", keep_with_next=True)
    equation(doc, "w_t = P(r_t = reliable | X).", 6)
    para(doc,
         "The weight is a posterior from forward-backward over the product chain, not a tuned "
         "number. The reliability prior and the two self-transitions are estimated by EM; κ is a "
         "fixed modelling choice. With κ = 1 the two reliability states are unidentifiable, which "
         "the test suite asserts. The ablation computes weights from the baseline hypothesis and "
         "then reruns the decoder, a two-pass approximation that we state explicitly. The two-pass "
         "protocol gives the model the baseline's frame alignment but not a jointly re-estimated "
         "decode; that limits how much of the result can be attributed to the chain itself.")

    heading(doc, "E. Alignment and Translation", 2)
    para(doc,
         "The second HMM aligns English and German words. Its state is the current English "
         "position, one of I + 1 values including the empty word. The alignment model is",
         keep_with_next=True)
    equation(doc, [
        "P(f, a | e) = P(J | I)",
        "× ∏_j P(a_j | a_{j-1}, I) P(f_j | e_{a_j})",
    ], 7)
    para(doc,
         "with jump-width transitions and p0 = 0.2 for the empty word. IBM Model 1 warms up the "
         "lexical table, then the HMM is trained by EM; Viterbi extracts alignments, which are "
         "symmetrised by intersection and union. The translation decoder is monotone and "
         "word-based: it scores lexical probability from the alignment table plus a German trigram "
         "language model, with λ = 0.1 and a null penalty of −4. The decoder consumes source "
         "positions left to right and emits at most one target word per source position; this is a "
         "word-based baseline, not a phrase-based system, and its BLEU is capped independently of "
         "recognition.")

    heading(doc, "F. Training Protocol and Invariants", 2)
    para(doc,
         "Training is four steps. (1) Flat start: each utterance's frames are distributed uniformly "
         "over the phone-state lattice implied by its transcript, and one GMM per state is fitted. "
         "(2) Viterbi alignment: the current model assigns every frame to one state. (3) GMM "
         "re-estimation: means, variances, and mixture weights are updated from the aligned frames. "
         "(4) Repeat steps 2-3 for the reported two iterations. Transitions stay fixed. The same "
         "corpus is used for the English bigram LM and the 2,000-word lexicon; OOV words are scored "
         "as errors, not silently dropped.")
    para(doc,
         "Six invariants are asserted in the test suite: posterior normalisation, forward/backward "
         "agreement, the Viterbi bound, EM monotonicity, recognition above a uniform baseline, and "
         "scale invariance at α = 1. The reliability chain is verified against brute-force "
         "enumeration of all (state, reliability) paths, and the κ = 1 case is checked for "
         "unidentifiability. These are correctness checks, not results. The decoder's complexity is "
         "O(BT) in the beam B and frames T; the forward recursion is O(ST) because each state has "
         "two predecessors; alignment is O(IJ) per pair for I source and J target words.")

    # V. SETUP
    heading(doc, "V. Experimental Setup")
    para(doc,
         "The reported acoustic model uses 6,000 training utterances (8.8 h), two re-estimation "
         "iterations, eight mixtures per state, and a 2,000-word closed vocabulary. The alignment "
         "model uses 20,000 sentence pairs. Table III records the complete configuration. The "
         "subset is fixed before any tuning, and the test partition is decoded once, at the end.")
    add_table(doc, [
        ["Parameter", "Value"],
        ["Features", "25/10 ms, 26 mel, 39-D, CMVN"],
        ["Acoustic", "40 phones x 3 states, 8 mixtures"],
        ["Training", "6,000 utterances, 2 iterations"],
        ["Vocabulary", "2,000 words, bigram LM"],
        ["Decoder", "α 1.0, β 0.6, γ -10/-6, beam 200"],
        ["Alignment", "IBM1 + HMM, 20,000 pairs, p0 0.2"],
        ["Translation", "monotone, trigram, λ 0.1, null -4"],
        ["Reliability", "κ 2, w_min 0.2, ramp γ 1, EM 5"],
    ], [0.95, 2.35],
        "TABLE III. Reported configuration. The validation baseline uses γ = -10.0; the zero-OOV "
        "and test runs use γ = -6.0.",
        font_size=7.2)
    para(doc,
         "Evaluation reports word error rate (S + D + I) / N_ref with its substitution, deletion, "
         "and insertion counts; frame-level state accuracy against the forced alignment of the true "
         "transcript; BLEU and chrF for translation; and OOV rate and length ratio as diagnostics. "
         "Confidence intervals, where reported, resample speakers rather than utterances. The "
         "recognition table reports 100 validation utterances, a 60-utterance zero-OOV subset, and "
         "300 test utterances. The reliability ablation uses the same 60 validation utterances for "
         "all four conditions, so differences are paired at the utterance level.")
    para(doc,
         "The reliability ablation compares four conditions on the same 60 utterances with the "
         "same acoustic model and search settings: a fixed scale, an entropy ramp, a smoothed "
         "entropy ramp, and the reliability-augmented HMM. The smoothed ramp is the strongest cheap "
         "competitor. H2 predicted that the reliability model would beat it. The two-pass protocol "
         "and the fixed κ are stated in advance; no weight is tuned on the test split.")

    # VI. RESULTS
    heading(doc, "VI. Results")
    heading(doc, "A. Recognition", 2)
    para(doc,
         "Table IV reports recognition for the system described in Section V. Validation WER is "
         "115.6% on 100 utterances, the zero-OOV subset is 110.2% on 60, and test WER is 121.4% on "
         "300. The substitution count dominates: the decoder knows roughly how many words, but "
         "chooses the wrong one. Removing OOV entirely barely changes WER, which localises the "
         "failure in the acoustic model rather than the vocabulary.")
    add_table(doc, [
        ["Run", "n", "WER", "S", "D", "I", "OOV"],
        ["validation", "100", "1.156", "855", "54", "195", "29.1%"],
        ["zero-OOV", "60", "1.102", "329", "31", "84", "0%"],
        ["test", "300", "1.214", "2,507", "112", "734", "24.3%"],
    ], [0.7, 0.3, 0.5, 0.5, 0.35, 0.35, 0.5],
        "TABLE IV. Recognition results of the reported system. WER above 100% is real: emitting "
        "nothing gives exactly 100%, and insertions push above.",
        font_size=7.4, align_right=(1, 2, 3, 4, 5, 6))
    para(doc,
         "Frame state accuracy is 24.5% against 0.8% chance for 120 states. The model "
         "discriminates - about thirty times chance - but far below what recognition needs. The "
         "mean margin between the best and second-best state is 2.62 nats. Fig. 3 shows the "
         "per-utterance distribution: the mean is 24.5%, the median is 22.2%, and the range is "
         "10.8-54.0%. The model is not uniformly poor; a few utterances are substantially better, "
         "but none reaches the level needed for continuous recognition. The model therefore "
         "discriminates, but not enough.")
    add_figure(doc, "fig3_frame_accuracy.png",
               "Fig. 3. Per-utterance frame accuracy on 50 training utterances. The dashed line is "
               "the mean (24.5%); chance for 120 states is 0.8%. The spread is 10.8-54.0%.", width=3.2)

    heading(doc, "B. Error Analysis by Length", 2)
    para(doc,
         "Fig. 4 stratifies test WER by reference length. Short utterances are the hardest: 1-5 "
         "words gives 147.1% WER on 51 utterances, 6-9 gives 124.9% on 121, 10-13 gives 120.3% on "
         "91, and 14+ gives 108.3% on 37. The trend is monotone. Two mechanisms are consistent "
         "with it. First, a short reference offers fewer words over which to amortise a fixed "
         "number of insertions, and insertion counts are high (734 insertions on 2,761 test "
         "reference words). Second, the language prior has less context in a short utterance, so "
         "the decoder is more willing to emit a plausible but wrong word sequence. The pattern is "
         "a property of the weak acoustic model, not evidence that the decoder is length-blind.")
    add_figure(doc, "fig4_wer_length.png",
               "Fig. 4. Test WER by reference length. Short utterances are the hardest; all bins "
               "exceed 100% because insertions dominate.", width=3.2)
    para(doc,
         "A qualitative example makes the failure concrete. For the validation reference \"have you "
         "got a ring\", the decoder emits \"thought game\": five reference words become two, both "
         "wrong. For \"when water is scarce avoid wasting it\", it emits \"half wing large does hours "
         "house always say days fifty at\": the output is longer than the reference and shares almost "
         "no content. These are not isolated transcription slips; they are the expected behaviour of an "
         "acoustic model whose frame accuracy is 24.5%.")

    heading(doc, "C. Translation", 2)
    para(doc,
         "Table V reports translation twice: from gold English transcripts, which isolates the "
         "translator, and through the full cascade. From gold English, BLEU is 7.46 and chrF is "
         "34.65, with output length 8.99 against a reference of 10.30 - the length is right, the "
         "wording is not. Through the cascade, BLEU is 0.00 and chrF is 0.27, with output length "
         "0.20 against 10.12. The translator is not the bottleneck; the recogniser is.")
    add_table(doc, [
        ["Condition", "n", "BLEU", "chrF", "Out/ref len"],
        ["gold English", "150", "7.46", "34.65", "8.99 / 10.30"],
        ["full cascade", "60", "0.00", "0.27", "0.20 / 10.12"],
    ], [0.85, 0.3, 0.5, 0.5, 0.95],
        "TABLE V. Translation from gold English versus through the cascade.",
        font_size=7.4, align_right=(1, 2, 3, 4))
    para(doc,
         "Fig. 5 makes the collapse visible. Gold English outputs track the reference length around "
         "the diagonal; the cascade produces empty output for 58 of 60 utterances, with two short "
         "non-empty outputs. The monotone decoder has no source sequence it can trust, so it "
         "prefers the null penalty to a wrong German word. This is a rational response to a source whose "
         "WER exceeds 100%, but it means the cascade's translation score cannot be improved by tuning the "
         "translator alone.")
    add_figure(doc, "fig5_translation_length.png",
               "Fig. 5. Translation output length versus reference length. Gold English stays near "
               "the diagonal; the cascade produces empty output for 58 of 60 utterances.", width=3.2)

    heading(doc, "D. Reliability Ablation", 2)
    para(doc,
         "Table VI is the decisive measurement. Every weighting beats the fixed scale, but for an "
         "uninteresting reason: when the acoustic model is weak, suppressing acoustic evidence lets "
         "the language prior dominate, and the language prior is better than the acoustics. The "
         "gain measures how bad the acoustics are, not how good the weighting is. The "
         "reliability-augmented HMM loses to a five-line smoothed heuristic: 125.3% against 120.3% "
         "WER. H2 fails, as pre-registered.")
    add_table(doc, [
        ["Condition", "WER", "Mean w_t"],
        ["fixed scale", "1.277", "1.000"],
        ["entropy ramp", "1.231", "0.871"],
        ["smoothed ramp", "1.203", "0.871"],
        ["RA-HMM (ours)", "1.253", "0.872"],
    ], [1.55, 0.7, 0.8],
        "TABLE VI. Four decodings of the same 60 utterances. The smoothed ramp is the strongest "
        "cheap competitor; the proposed model does not beat it.",
        font_size=7.6, align_right=(1, 2))
    para(doc,
         "Fig. 6 decomposes the comparison per utterance. RA-HMM beats the fixed scale on 19 "
         "utterances, ties on 30, and loses on 11; the smoothed ramp beats the fixed scale on 27, "
         "ties on 31, and loses on only 2. Against the smoothed ramp, RA-HMM wins 10, ties 23, and "
         "loses 27. The aggregate ordering is therefore not driven by a few outliers: the proposed "
         "model is better than the baseline but worse than the cheap competitor on the same "
         "utterances.")
    add_figure(doc, "fig6_reliability.png",
               "Fig. 6. Per-utterance comparison on the 60-utterance ablation set. RA-HMM beats the "
               "fixed scale (19 wins, 11 losses) but loses to the smoothed ramp (10 wins, 27 "
               "losses).", width=3.2)
    para(doc,
         "Fig. 7 shows the aggregate WER by condition. The ordering is fixed-scale 127.7%, entropy "
         "123.1%, smoothed 120.3%, and RA-HMM 125.3%. The smoothed ramp's advantage is not a "
         "tie; it is a consistent 5-point gap over the proposed model. The RA-HMM's mean weight is "
         "0.872, essentially the same as the entropy ramp's 0.871, so the failure is not that the "
         "posterior is constant. The posterior moves, but it does not move in a way that helps the "
         "search.")
    add_figure(doc, "fig7_ablation.png",
               "Fig. 7. WER by decoding condition. All weighting beats the fixed scale, but the "
               "proposed RA-HMM loses to the smoothed entropy ramp.", width=3.2)
    para(doc,
         "Two further measurements constrain the mechanism. First, κ saturates rather than "
         "discriminates: mean weight is 0.861 at κ = 2, 0.964 at κ = 4, and 0.987 at κ = 8. "
         "Inflating a variance is penalised by the density normalisation, so large κ makes almost "
         "every frame look reliable. Second, the posterior correlates only weakly with state "
         "entropy (+0.06, +0.07, and +0.03 at the same κ values): it tracks frame fit, not state "
         "ambiguity. That is a different and arguably better signal, but on clean read speech there "
         "is little for it to detect.")

    heading(doc, "E. Alignment Diagnostics", 2)
    para(doc,
         "Table VII and Fig. 8 report the second HMM. IBM Model 1 starts at -44.66 nats per pair "
         "and converges to -32.06 after six iterations; the HMM starts at -29.72 and converges to "
         "-24.98. Both curves are monotone. The final lexical table covers 99.92% of source types, "
         "with mean fertility 0.962 and symmetry agreement 0.58. The coverage is high because the "
         "table is estimated on the same 20,000 pairs used for alignment; it is a fit diagnostic, "
         "not a held-out estimate.")
    add_table(doc, [
        ["Metric", "Value"],
        ["Sentence pairs", "20,000"],
        ["IBM1 final loglik/pair", "-32.06"],
        ["HMM final loglik/pair", "-24.98"],
        ["Table coverage", "99.92%"],
        ["Fertility", "0.962"],
        ["Symmetry agreement", "0.58"],
        ["German LM vocabulary", "36,579"],
    ], [1.55, 1.55],
        "TABLE VII. Alignment diagnostics on 20,000 sentence pairs.",
        font_size=7.4, align_right=(1,))
    add_figure(doc, "fig8_alignment.png",
               "Fig. 8. Alignment training on 20,000 pairs. IBM1 warms the lexical table; the HMM "
               "converges to -24.98 nats per pair. Final table coverage is 99.92% and fertility is "
               "0.962.", width=3.2)
    para(doc,
         "The alignment stage is not the limiting factor. Its coverage is high and its objective "
         "is monotone, but the translation score is capped by the recogniser. The corpus has no "
         "human word alignments, so we do not report AER; the learning curves and coverage are the "
         "available evidence. A held-out alignment evaluation would require annotation that CoVoST "
         "2 does not provide.")

    heading(doc, "F. Summary of Findings", 2)
    para(doc,
         "Four findings summarise the results. (1) The recogniser is far below usable accuracy: "
         "24.5% frame accuracy, 115.6% validation WER, and 121.4% test WER. (2) The failure is "
         "acoustic, not lexical: removing OOV changes WER from 115.6% to 110.2%, and gold-English "
         "translation reaches BLEU 7.46 while the cascade reaches 0.00. (3) The proposed reliability "
         "state is implemented and identifiable, but it loses to a smoothed entropy ramp (125.3% "
         "versus 120.3%). (4) The failure is length-dependent: short utterances are the hardest, "
         "consistent with insertion-heavy decoding on a weak acoustic model.")

    # VII. DISCUSSION
    heading(doc, "VII. Discussion and Limitations")
    para(doc,
         "The result is negative but informative. The reliability model is not a decoder patch: "
         "the weight is a posterior, the objective remains a likelihood, and EM is monotone over "
         "the product state space. The implementation is verified against brute-force enumeration. "
         "What fails is the empirical premise that this mechanism helps at this model scale. On "
         "clean speech, most frames are reliable, and a smoothed entropy ramp captures the useful "
         "signal more cheaply. Reporting a win here would require ignoring the ablation.")
    para(doc,
         "Two explanations are consistent with the numbers. First, the acoustic model is too weak "
         "for a WER-based comparison to have power: when most reference words are substituted, "
         "differences between reweightings are differences between two bad decoders. Second, the "
         "corpus is clean read speech, so the reliability posterior has little sustained corruption "
         "to detect; its mean weight is 0.87 in the reported κ = 2 ablation and rises to 0.99 at "
         "κ = 8, and it tracks frame fit rather than state ambiguity. Both explanations point to the same next step: make the "
         "acoustic model strong enough that search effects are visible.")
    para(doc,
         "Several limitations bound the claim. The acoustic model is monophone: one model per "
         "phone, with no triphones or decision-tree tying. It is trained on 6,000 utterances, not "
         "the full 289,430. The covariance is diagonal, which ignores correlations between MFCC "
         "dimensions. State alignment is hard Viterbi, and the transitions are fixed at 0.7/0.3 "
         "rather than learned. The reliability ablation uses a two-pass protocol, so the weights "
         "are not jointly re-estimated with the decoder. Translation is monotone and word-based, "
         "which caps BLEU independently of recognition. The corpus has no human word alignments, "
         "so we do not report AER; the alignment stage is judged extrinsically through translation. "
         "The test split is decoded once, which is deliberate but still a single sample. The "
         "validation baseline and the test runs use different word penalties (-10.0 and -6.0); the "
         "difference is recorded rather than hidden.")
    para(doc,
         "The diagnosis is nonetheless actionable. Frame accuracy, not WER alone, localises the "
         "failure in the acoustic model. The next levers are the standard ones: context-dependent "
         "phones with tying, more training data, and a phrase-based translation decoder. A "
         "controlled-corruption condition would give the reliability model something to detect; "
         "that experiment is defined but not run here. A stronger recogniser is the precondition "
         "for a fair test of the reliability state, not an optional extra.")

    # VIII. CONCLUSION
    heading(doc, "VIII. Conclusion")
    para(doc,
         "We built a complete English-to-German speech translation cascade from scratch, "
         "implemented the core models from the cited work, and tested a model-level formulation of "
         "frame reliability. The formulation is correct and verified; the empirical result is "
         "negative. Frame accuracy is 24.5% against 0.8% chance, WER is 115.6% on validation and "
         "121.4% on test, gold-English BLEU is 7.46, cascade BLEU is 0.00, and the "
         "reliability-augmented HMM loses to a smoothed entropy ramp. The evidence points to the "
         "acoustic model, not the decoder, vocabulary, or translator.")
    para(doc,
         "We report the negative result, the pre-registered ablation, and the diagnosis, and we do "
         "not claim novelty for the components. The useful part is the diagnostic: at 24.5% frame "
         "accuracy, the recogniser is the limiting factor, and under those conditions the proposed "
         "state does not beat a smoothed entropy heuristic. A second attempt should first raise "
         "frame accuracy with context-dependent phones and more data, then re-run the same "
         "pre-registered comparison; until then, the negative result stands.")

    # APPENDIX
    heading(doc, "Appendix: Reproducibility Map", 1)
    para(doc,
         "Every reported number is traceable to the project tree. Features are under "
         "data/processed/feats; the acoustic model, lexicon, language models and alignment "
         "table are under data/processed/model; recognition and translation results are "
         "experiments/decode_*.json and experiments/translate_*.json; frame accuracy is "
         "experiments/frame_accuracy_before.json; and the reliability ablation is "
         "experiments/reliability_validation_kappa2.json. The code reads the same JSON formats.",
         align=WD_ALIGN_PARAGRAPH.LEFT)

    # REFERENCES
    heading(doc, "References")
    refs = [
        "[1] L. R. Rabiner, “A tutorial on hidden Markov models and selected applications in speech recognition,” Proc. IEEE, vol. 77, no. 2, pp. 257–286, 1989.",
        "[2] H. Ney and S. Ortmanns, “Dynamic programming search for continuous speech recognition,” IEEE Signal Processing Magazine, vol. 16, no. 5, pp. 64–83, 1999.",
        "[3] J. Novoa, J. Fredes, V. Poblete, and N. B. Yoma, “Uncertainty weighting and propagation in DNN–HMM-based speech recognition,” Computer Speech & Language, vol. 47, pp. 30–46, 2018.",
        "[4] F. J. Och and H. Ney, “A systematic comparison of various statistical alignment models,” Computational Linguistics, vol. 29, no. 1, pp. 19–51, 2003.",
        "[5] C. Wang, A. Wu, and J. Pino, “CoVoST 2 and massively multilingual speech-to-text translation,” in Proc. Interspeech, 2021, pp. 2247–2251.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.first_line_indent = Inches(-0.2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref)
        set_run(r, 7.6)

    doc.save(str(OUT))
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
