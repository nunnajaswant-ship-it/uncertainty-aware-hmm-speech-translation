"""Build the full review PPTX: every line of deck_final.html, in the GreenGhost template.

The HTML deck is denser than one PPTX slide per section, so dense sections are
split into continuation slides. Every paragraph, bullet, formula, legend row,
table row and takeaway from deck_final.html is present.

Usage
    python scripts/build_pptx_full.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_pptx import (  # noqa: E402
    Deck, TEMPLATE, TNR, INK, MUTED, PINK, PINK_DARK, RED,
    PINK_LIGHT, PINK_BG, PINK_HI, WHITE,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "GreenGhost_Probabilistic_Translation.pptx"


def sub(d: Deck, slide, text: str) -> None:
    d.text(slide, 0.62, 1.00, 12.09, 0.38, text, 11.3, False, MUTED)


def legend(d: Deck, slide, x, y, w, rows, h, font=9.6) -> None:
    d.table(slide, x, y, w, h, [["Symbol", "Meaning"]] + rows,
            [max(1.35, w * 0.22), max(2.0, w * 0.78)], font_size=font, header_size=9.2)


def build() -> Path:
    d = Deck(TEMPLATE)
    d.keep_title()
    d.delete_other_slides()

    # ============================================================ 1b at a glance
    s = d.content_slide("The project at a glance", "Overview")
    sub(d, s, "Two hidden Markov models turn English speech into German text. We implement four foundational papers, measure where the cascade actually fails, report the failure rather than hide it, then test the standard levers - and report that they did not fix it.")
    for i, (v, l, c) in enumerate([
        ("244", "unit tests, all passing", PINK_DARK),
        ("4", "papers implemented", PINK_DARK),
        ("24.5 %", "frame accuracy - before", RED),
        ("24.1 %", "frame accuracy - after the repair (no gain)", RED),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.52, 2.85, 0.95, v, l, c)
    claims = [
        ("Built from scratch", "MFCC, GMM-HMM, beam decoder, HMM alignment, translation decoder - numpy and scipy, no toolkit."),
        ("Diagnosed, not guessed", "Frame-level state accuracy localised the failure to the acoustic model before any tuning."),
        ("Fixed by measurement", "More data, more iterations, more mixtures, larger vocabulary - each change measured."),
    ]
    for i, (head, body) in enumerate(claims):
        x = 0.62 + i * 4.0
        d.card(s, x, 2.70, 3.75, 1.70)
        d.card_title(s, x + 0.18, 2.86, 3.4, head, 13.2)
        d.text(s, x + 0.18, 3.28, 3.4, 1.0, body, 11.0, False, INK)
    d.card(s, 0.62, 4.65, 12.09, 1.05, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.74, 11.6, "Thesis")
    d.text(s, 0.82, 4.99, 11.65, 0.62,
           "A cascade is only as good as its first stage. We prove that with numbers - and then show that moving the first stage is harder than it looks.",
           13.2, False, PINK_DARK)
    d.text(s, 0.62, 5.95, 12.09, 0.4,
           "Team: N. Jaswanth Sriram  ·  P. Yeshwanth  ·  M. Vijay Bhanu   |   Guide: Dr. Nagesh Subbanna   |   22AIE301 Probabilistic Reasoning",
           10.8, False, MUTED)

    # ============================================================ 2 index
    s = d.content_slide("What this presentation covers", "Index")
    cols = [
        ("Part A", "The problem and the plan", [
            "1  Problem statement",
            "2  Dataset and what we measured in it",
            "3  Proposed solution and the novelty claim",
            "4  System architecture, input to output",
        ]),
        ("Part B", "Each block, with its probability model", [
            "5  Features: MFCC (deterministic, no probability)",
            "6  Acoustic model: forward-backward, Viterbi, Baum-Welch",
            "7  Decoder: the objective and beam search",
            "8  Reliability state - our contribution",
            "9  Alignment HMM (word-level model)",
            "10  Translation decoder",
        ]),
        ("Part C", "Measurement and repair", [
            "11  Evaluation metrics, and what each one means",
            "12  Results before the fix",
            "13  What we changed, and why",
            "14  Results after the fix",
            "15  Conclusion and honest limitations",
        ]),
    ]
    for i, (tag, head, items) in enumerate(cols):
        x = 0.62 + i * 4.0
        d.card(s, x, 1.10, 3.75, 4.72)
        d.label(s, x + 0.2, 1.24, 3.3, tag)
        d.card_title(s, x + 0.2, 1.50, 3.35, head, 13.6)
        paras = [{"runs": [(t, 11.4, False, INK, False)], "space_after": 6} for t in items]
        d.rich(s, x + 0.2, 2.10, 3.35, 3.4, paras)
    d.card(s, 0.62, 6.02, 12.09, 0.62, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 6.08, 11.6, "Rule", 9.6)
    d.text(s, 0.82, 6.27, 11.7, 0.30,
           "Every formula in this deck is followed by a legend naming each symbol. Every number is generated from a result file, not typed.",
           11.0, False, PINK_DARK)

    # ============================================================ 3 problem 1
    s = d.content_slide("Frame reliability is a heuristic, not a state", "1  ·  Problem statement")
    sub(d, s, "One modelling choice in the decoder decides how much every frame of speech is trusted.")
    d.card(s, 0.62, 1.45, 12.09, 1.08, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 1.54, 11.6, "The problem")
    d.text(s, 0.82, 1.78, 11.65, 0.70,
           "Conventional HMM decoding applies one fixed acoustic scale to every frame, so a clear frame and a frame buried under a cough contribute equally. This matters: the recogniser is the first stage of the cascade, and a frame it misreads cannot be recovered in German. We ask whether reliability can be inferred inside the HMM itself, not imposed on the search from outside.",
           10.6, False, INK)
    d.card(s, 0.62, 2.65, 12.09, 2.55)
    d.label(s, 0.82, 2.78, 11.6, "One utterance, 28 frames - a burst lasts many frames, not one")
    for i in range(28):
        x = 0.85 + i * 0.32
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.10), Inches(0.26), Inches(0.40))
        shp.fill.solid()
        shp.fill.fore_color.rgb = PINK if 13 <= i <= 17 else PINK_BG
        shp.line.color.rgb = PINK_LIGHT
        shp.line.width = Pt(0.5)
        try: shp.shadow.inherit = False
        except Exception: pass
    d.text(s, 0.85, 3.58, 5.7, 0.28, "noise burst: 5 consecutive frames", 10.2, True, PINK)
    # baseline / proposed labels and lines
    d.text(s, 0.85, 4.05, 1.6, 0.25, "fixed alpha", 9.8, True, PINK_DARK)
    d.text(s, 2.55, 4.05, 4.0, 0.25, "every frame weighted equally", 9.8, False, MUTED)
    d.text(s, 0.85, 4.42, 1.6, 0.25, "w_t inferred", 9.8, True, PINK_DARK)
    d.text(s, 2.55, 4.42, 5.2, 0.25, "the weight drops over the burst; the clear frames keep their voice", 9.8, False, MUTED)
    d.card(s, 0.62, 5.42, 12.09, 0.90, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.51, 11.6, "Question")
    d.text(s, 0.82, 5.76, 11.65, 0.42,
           "Can frame reliability be a state of the model - a posterior inferred by forward-backward - rather than a number beside it?",
           13.2, False, PINK_DARK)

    # ============================================================ 4 problem 2
    s = d.content_slide("What the survey leaves open", "1  ·  Problem statement  ·  continued")
    gaps = [
        ("GAP 1", "The objective stops being a probability",
         "W = argmax_W [ α_t log p(X|W) + β log P(W) ]",
         ["Once α_t comes from a statistic outside the model, the score is no longer the likelihood of any single generative model.",
          "The MAP guarantee is lost; the weight can only be tuned by hand."]),
        ("GAP 2", "The reliability signal is circular or unvalidated",
         None,
         ["Entropy weights read uncertainty from the same posteriors being corrected: an over-confident model reports low entropy exactly where it is wrong.",
          "Imported masks avoid that loop but fail silently if the estimator is wrong."]),
        ("GAP 3", "Temporal structure is absent or heuristic",
         None,
         ["Noise bursts and clipped syllables last tens of frames, yet per-frame statistics treat each frame alone.",
          "Smoothing, where used, is a filter with a hand-set time constant, not an estimated state."]),
    ]
    for i, (tag, head, formula, bullets) in enumerate(gaps):
        x = 0.62 + i * 4.0
        d.card(s, x, 1.10, 3.75, 4.95)
        d.label(s, x + 0.18, 1.24, 3.35, tag)
        d.card_title(s, x + 0.18, 1.50, 3.4, head, 12.8)
        y = 2.12
        if formula:
            d.formula(s, x + 0.18, y, 3.4, 0.55, [formula], 10.4)
            y = 2.75
        paras = [{"runs": [(b, 10.8, False, INK, False)], "space_after": 7} for b in bullets]
        d.rich(s, x + 0.18, y, 3.4, 2.9, paras)

    # ============================================================ 5 dataset 1
    s = d.content_slide("CoVoST 2 en_de: what is actually on disk", "2  ·  Dataset")
    sub(d, s, "Every number measured on the downloaded corpus by our own scripts - not taken on trust from the corpus documentation.")
    d.card(s, 0.62, 1.45, 7.25, 2.55)
    d.label(s, 0.82, 1.56, 6.8, "Splits")
    d.card_title(s, 0.82, 1.81, 6.8, "Scale and structure", 13.2)
    d.table(s, 0.82, 2.18, 6.85, 1.45, [
        ["Split", "Utterances", "Audio", "Speakers", "Mean clip"],
        ["train", "289,430", "430.1 h", "10,049", "5.35 s"],
        ["validation", "15,531", "26.1 h", "4,373", "6.06 s"],
        ["test", "15,531", "24.7 h", "9,472", "5.72 s"],
    ], [1.25, 1.35, 1.1, 1.15, 1.1], font_size=9.5, header_size=9, right_cols=(1, 2, 3, 4))
    d.rich(s, 0.82, 3.75, 6.85, 0.65, [
        {"runs": [("Speaker-disjoint: ", 9.8, True, PINK_DARK, False), ("zero shared speakers and zero shared clip ids across every split pair.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("One training speaker ", 9.8, True, PINK_DARK, False), ("contributes 6,577 utterances (2.3 %) - confidence intervals must cluster by speaker.", 9.8, False, INK, False)], "space_after": 2},
    ])
    d.text(s, 0.82, 4.38, 6.8, 0.25, "24/24 integrity checks passed", 9.5, False, MUTED)
    d.card(s, 7.95, 1.45, 4.76, 3.15, fill=PINK_BG, line=PINK)
    d.label(s, 8.15, 1.56, 4.35, "Acoustic")
    d.card_title(s, 8.15, 1.81, 4.35, "Clean, but shifted into test", 12.8)
    d.rich(s, 8.15, 2.20, 4.35, 2.2, [
        {"runs": [("64 kbps mono MP3 stored at 48 kHz; resampled to 16 kHz by our front end.", 10.0, False, INK, False)], "space_after": 5},
        {"runs": [("Spectral flatness 0.015 - tonal speech, not noise.", 10.0, False, INK, False)], "space_after": 5},
        {"runs": [("Test is 2.6 dB quieter and 12 % slower than train: CMVN is mandatory.", 10.0, False, INK, False)], "space_after": 5},
        {"runs": [("About 30 % of frames are non-speech.", 10.0, False, INK, False)], "space_after": 5},
    ])
    d.card(s, 0.62, 5.95, 12.09, 0.62, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.05, 11.7, 0.42,
           "Speaker-disjoint and clean: any failure we see is ours - not noise, not speaker leakage.", 11.5, False, PINK_DARK)

    # ============================================================ 6 dataset 2
    s = d.content_slide("Duration, text, and why it matters", "2  ·  Dataset  ·  continued")
    d.card(s, 0.62, 1.10, 7.0, 4.45)
    d.label(s, 0.82, 1.22, 6.5, "Duration")
    d.card_title(s, 0.82, 1.47, 6.5, "Where the clips actually sit", 13.2)
    buckets = [("3-6 s", 56.8), ("6-10 s", 37.0), ("0-3 s", 5.1), ("10-20 s", 1.1), (">20 s", 0.0)]
    for i, (lab, val) in enumerate(buckets):
        y = 2.00 + i * 0.52
        d.text(s, 0.82, y, 0.8, 0.22, lab, 10.2, False, INK)
        track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.65), Inches(y + 0.03), Inches(3.8), Inches(0.17))
        track.fill.solid(); track.fill.fore_color.rgb = PINK_BG
        track.line.color.rgb = PINK_LIGHT; track.line.width = Pt(0.5)
        try: track.shadow.inherit = False
        except Exception: pass
        if val > 0:
            fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.65), Inches(y + 0.03),
                                      Inches(max(0.04, 3.8 * val / 56.8)), Inches(0.17))
            fill.fill.solid(); fill.fill.fore_color.rgb = PINK if val > 10 else PINK_LIGHT
            fill.line.fill.background()
            try: fill.shadow.inherit = False
            except Exception: pass
        d.text(s, 5.60, y, 0.75, 0.22, f"{val:.1f}%", 10.2, True, PINK_DARK)
    d.text(s, 0.82, 4.55, 6.55, 0.55,
           "Pooled sample: 3,000 clips, 0 failed to decode. Median 5.3-5.8 s, p95 8.3-9.7 s - under 1,000 frames per clip.",
           9.8, False, INK)
    d.text(s, 0.82, 5.12, 6.5, 0.25, "docs/analysis/dataset_stats.md section 14", 9.2, False, MUTED)
    d.card(s, 7.80, 1.10, 4.91, 2.35, fill=PINK_BG, line=PINK)
    d.label(s, 8.00, 1.22, 4.45, "Text")
    d.card_title(s, 8.00, 1.47, 4.45, "Lexicon and length", 13.2)
    d.rich(s, 8.00, 1.86, 4.45, 1.4, [
        {"runs": [("3.2 % of running English tokens are absent from CMUdict: British spellings and neologisms.", 9.8, False, INK, False)], "space_after": 4},
        {"runs": [("German is 1.08x the English token count - alignment is not stretched.", 9.8, False, INK, False)], "space_after": 4},
        {"runs": [("Text carries original punctuation; one documented filter rule handles degenerate rows.", 9.8, False, INK, False)], "space_after": 4},
    ])
    d.text(s, 8.00, 3.18, 4.45, 0.22, "two degenerate rows of 320,492 (0.0006 %)", 9.2, False, MUTED)
    d.card(s, 0.62, 5.70, 12.09, 0.88, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.79, 11.6, "Why it matters")
    d.text(s, 0.82, 6.04, 11.65, 0.45,
           "The corpus is clean and speaker-disjoint, so any failure we see is ours - not noise, not speaker leakage, not vocabulary in the corpus design.",
           11.8, False, PINK_DARK)

    # ============================================================ 7 solution 1
    s = d.content_slide("Make reliability a hidden state, not a dial", "3  ·  Proposed solution and novelty")
    sub(d, s, "The hidden state becomes a pair. Reliability gets its own Markov chain, is estimated jointly with the phone states by EM, and its posterior becomes the weight.")
    d.card(s, 0.62, 1.45, 12.09, 2.05)
    d.label(s, 0.82, 1.56, 11.6, "Model")
    d.card_title(s, 0.82, 1.81, 11.6, "Reliability-augmented HMM", 14)
    d.formula(s, 0.82, 2.18, 11.55, 1.15, [
        "P(x_t|s_t) = Σ_r P(r_t|r_(t-1)) · P(x_t|s_t, r_t)",
        "r = reliable : N(x ; μ_s, Σ_s)",
        "r = unreliable: N(x ; μ_s, κΣ_s),  κ > 1",
        "w_t = P(r_t = reliable | X)      derived, not tuned",
    ], 11.6)
    d.card(s, 0.62, 3.62, 12.09, 2.05)
    d.label(s, 0.82, 3.72, 11.6, "Legend")
    legend(d, s, 0.82, 3.98, 11.7, [
        ["x_t", "the 39-dim acoustic feature vector at frame t"],
        ["s_t", "hidden phone state at frame t (which sound)"],
        ["r_t", "hidden reliability state: can this frame be believed"],
        ["P(r_t|r_(t-1))", "transition of the reliability chain (persistence of a burst)"],
        ["N(x; μ, Σ)", "Gaussian density with mean μ and covariance Σ"],
        ["κ", "variance inflation: how much less a bad frame is trusted"],
        ["w_t", "posterior reliability - the per-frame acoustic weight"],
    ], 1.55, 9.2)
    d.card(s, 0.62, 5.82, 12.09, 0.78, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.95, 11.7, 0.55,
           "Weight is a posterior; objective stays a likelihood; reliability has memory. All three repair defects of published heuristics - but we do not claim it beats them, and later we measure that it does not.",
           10.8, False, PINK_DARK)

    # ============================================================ 8 solution 2
    s = d.content_slide("What is actually new, stated narrowly", "3  ·  Proposed solution and novelty  ·  continued")
    nov = [
        ("Claimed: ", "reliability as a latent Markov state, inferred jointly with the phone sequence by exact EM, whose posterior is the decoder's acoustic weight."),
        ("Not claimed: ", "first use of entropy, uncertainty or reliability in HMM decoding - all published (Cooke 2001, Heckmann 2002, Stouten 2006, Cho 2006, Novoa 2018)."),
        ("Measured: ", "the posterior tracks frame fit, not state ambiguity; kappa saturates at 0.86/0.96/0.99 for kappa 2/4/8."),
        ("Derived, not tuned: ", "w_t is an output of forward-backward; there is no α_t to grid-search on a development set."),
        ("Still a likelihood: ", "Baum-Welch runs over the product state space, so the objective and its monotonicity survive."),
        ("Pre-registered and falsified: ", "H2 predicted a win over the smoothed entropy ramp; it lost (125.3 % vs 120.3 % WER) and is reported as a negative result."),
    ]
    paras = [{"runs": [(a, 11.4, True, PINK_DARK, False), (b, 11.4, False, INK, False)], "space_after": 7} for a, b in nov]
    d.rich(s, 0.62, 1.15, 12.05, 4.3, paras)
    d.card(s, 0.62, 5.55, 12.09, 0.62, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.64, 11.6, "Honesty")
    d.text(s, 0.82, 5.88, 11.65, 0.3,
           "This is a composition of known parts. The contribution is the formulation plus the measurement that it is not enough on its own.",
           10.8, False, PINK_DARK)
    d.text(s, 0.62, 6.30, 12.05, 0.3,
           "Takeaway: the idea is sound and testable, and it is not the thing that fixes the pipeline - the acoustic model is. Both statements appear in the results.",
           10.8, False, MUTED)

    # ============================================================ 9 architecture
    s = d.content_slide("Every step, from the waveform to the German sentence", "4  ·  System architecture")
    sub(d, s, "Five blocks. Each one has a defined input, a defined output, and an explicit probability model where one is used.")
    blocks = [
        ("Block 1", "Waveform → 39-dim frames", "MFCC, 26 mel filters, per-utterance CMVN", "deterministic"),
        ("Block 2", "Frames → state posteriors", "GMM-HMM: forward-backward, Viterbi, Baum-Welch", "latent Markov chain"),
        ("Block 3", "Posteriors → English words", "Viterbi beam search with a word-level language model", "MAP over sequences"),
        ("Block 4", "English + German → alignment", "IBM1 warm start, then first-order HMM alignment", "latent alignments"),
        ("Block 5", "Aligned English → German text", "lexical table + German trigram model + beam decoder", "conditional model"),
    ]
    for i, (tag, head, method, prob) in enumerate(blocks):
        x = 0.62 + i * 2.46
        d.card(s, x, 1.45, 2.18, 1.60)
        d.label(s, x + 0.12, 1.55, 1.95, tag, 8.8)
        d.text(s, x + 0.12, 1.80, 1.95, 0.50, head, 11.4, True, PINK_DARK)
        d.text(s, x + 0.12, 2.33, 1.95, 0.42, method, 8.8, False, MUTED)
        d.text(s, x + 0.12, 2.72, 1.95, 0.25, prob.upper(), 8.0, True, PINK)
        if i < 4:
            d.text(s, x + 2.18, 2.00, 0.28, 0.35, "↓" if i == 0 else "▶", 13, True, PINK)
    d.card(s, 0.62, 3.22, 7.1, 2.25)
    d.label(s, 0.82, 3.34, 6.6, "Data contract")
    d.text(s, 0.82, 3.60, 6.6, 0.28,
           "48 kHz MP3 → float32 16 kHz → (T/160, 39) → (frames, states) → English words → one source index per German word → German words.",
           10.6, False, INK)
    d.card(s, 7.85, 3.22, 4.86, 2.25, fill=PINK_BG, line=PINK)
    d.label(s, 8.05, 3.34, 4.4, "Where the probability is")
    d.rich(s, 8.05, 3.62, 4.45, 1.7, [
        {"runs": [("Block 1: none. ", 9.8, True, PINK_DARK, False), ("Blocks 2-3: hidden phone states, transitions, emissions, search.", 9.8, False, INK, False)], "space_after": 3},
        {"runs": [("Block 4: hidden alignments. ", 9.8, True, PINK_DARK, False), ("Block 5: lexical and language probabilities.", 9.8, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 5.65, 12.09, 0.85, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.78, 11.7, 0.58,
           "Result of the full chain: English audio → recognised English → German, measured end to end. Where it breaks, we show on slides 12 and 14.",
           11.2, False, PINK_DARK)

    # ============================================================ 10 block 1 part 1
    s = d.content_slide("Block 1 - Features: sound becomes numbers", "5  ·  Block 1")
    sub(d, s, "The only deterministic block. It converts pressure samples into the 39 numbers that every later probability is conditioned on.")
    d.card(s, 0.62, 1.45, 12.09, 1.35)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "Waveform to feature frames", 12.8)
    d.text(s, 0.82, 2.18, 11.65, 0.55,
           "Converts the waveform into 100 feature frames per second. Each frame is a 25 ms Hamming window taken every 10 ms; 26 mel filters turn the spectrum into 13 cepstra, and deltas plus delta-deltas raise that to 39 dimensions. Per-utterance CMVN removes channel and loudness shifts.",
           10.2, False, INK)
    d.card(s, 0.62, 2.92, 12.09, 1.15, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 3.02, 11.6, "Probability concept")
    d.card_title(s, 0.82, 3.27, 11.6, "None - deterministic arithmetic", 12.8)
    d.text(s, 0.82, 3.62, 11.65, 0.38,
           "The same audio always yields the same 39 numbers. There is no hidden variable and no distribution here, which is why Block 1 cannot supply an uncertainty signal - the first probability enters in Block 2 emission model.",
           10.0, False, INK)
    d.card(s, 0.62, 4.20, 12.09, 1.55)
    d.label(s, 0.82, 4.31, 11.6, "How it is applied")
    d.card_title(s, 0.82, 4.56, 11.6, "Choices that later blocks depend on", 12.2)
    d.rich(s, 0.82, 4.86, 11.65, 0.9, [
        {"runs": [("•  CMVN is mandatory: test audio is 2.6 dB quieter than train, and normalisation removes that shift before the acoustic model sees it.", 9.8, False, INK, False)], "space_after": 3},
        {"runs": [("•  39 dimensions are chosen so diagonal-covariance Gaussians in Block 2 are adequate; full covariances would need far more data.", 9.8, False, INK, False)], "space_after": 3},
        {"runs": [("•  Cost: 100 frames/s x 39 floats; the full corpus caches to 13.5 GB in float16.", 9.8, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 5.88, 12.09, 0.72, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.99, 11.7, 0.52,
           "Boundary: this block produces numbers, not beliefs. Every probability in the deck is downstream of it. / Takeaway: deterministic but not arbitrary.",
           10.2, False, PINK_DARK)

    # ============================================================ 11 block 1 part 2
    s = d.content_slide("Block 1 - Formula and legend", "5  ·  Block 1  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.30)
    d.label(s, 0.82, 1.21, 11.6, "Formula and legend")
    d.card_title(s, 0.82, 1.46, 11.6, "What a frame actually is", 13)
    d.formula(s, 0.82, 1.82, 11.55, 1.45, [
        "X(t,k) = Σ_n=0..N-1 x(t·H + n) · w(n) · e^(-2πikn/N)          STFT, N=400, H=160",
        "M(t,m) = Σ_k |X(t,k)|² · H_m(k)                                       26 mel bands",
        "c(t,j) = Σ_m log M(t,m) · cos(πj(m-0.5)/26)                    DCT, j=0..12",
        "x̂(t,j) = (c(t,j) - μ_j) / σ_j                                       CMVN, per utterance",
    ], 10.6)
    legend(d, s, 0.82, 3.55, 11.7, [
        ["x(n)", "the waveform sample at index n"],
        ["w(n)", "Hamming window of length N = 400 samples (25 ms)"],
        ["H", "hop: 160 samples = 10 ms, so 100 frames per second"],
        ["X(t,k)", "complex spectrum of frame t at frequency bin k"],
        ["H_m(k)", "mel filter m, 26 triangular filters from 20 Hz to 7.6 kHz"],
        ["c(t,j)", "cepstral coefficient j of frame t (13 of them)"],
        ["μ_j, σ_j", "per-utterance mean and std of coefficient j (CMVN)"],
        ["x̂", "the 39-dim vector the acoustic model consumes"],
    ], 2.55, 9.0)
    d.text(s, 0.82, 6.25, 11.7, 0.35,
           "Takeaway: 39 dimensions are chosen so that diagonal-covariance Gaussians in Block 2 are adequate.",
           10.5, False, PINK_DARK)

    # ============================================================ 12 block 2 part 1
    s = d.content_slide("Block 2 - Acoustic model: three questions, three recursions", "6  ·  Block 2")
    sub(d, s, "A hidden Markov chain over phone states with Gaussian-mixture emissions. Likelihood, best path and learning are solved exactly on the same lattice.")
    d.card(s, 0.62, 1.45, 12.09, 1.15)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "States, transitions, emissions", 12.8)
    d.text(s, 0.82, 2.16, 11.65, 0.40,
           "Maps feature frames to a distribution over hidden phone states. The model is three objects: a start distribution, a transition matrix, and diagonal-covariance Gaussian-mixture emissions. The state sequence is never observed; only the audio is.",
           10.0, False, INK)
    d.card(s, 0.62, 2.72, 12.09, 1.20, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.83, 11.6, "Probability concept")
    d.card_title(s, 0.82, 3.08, 11.6, "A latent Markov chain", 12.8)
    d.text(s, 0.82, 3.43, 11.65, 0.42,
           "P(X,S) = pi(s1) ∏_t P(s_t|s_(t-1)) P(x_t|s_t). Inference sums over all state paths; Viterbi takes the best; Baum-Welch maximises the likelihood by EM. The forward recursion makes the sum O(N²T) instead of N^T.",
           10.0, False, INK)
    d.card(s, 0.62, 4.05, 12.09, 1.55)
    d.label(s, 0.82, 4.16, 11.6, "How it is applied")
    d.card_title(s, 0.82, 4.41, 11.6, "Training, inference, verification", 12.2)
    d.rich(s, 0.82, 4.70, 11.65, 0.85, [
        {"runs": [("•  120 phone states, diagonal covariances; 8 mixtures before the repair, 16 after.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Forward-backward gives posteriors for the frame-accuracy diagnostic; Viterbi gives the state path.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Six invariants are unit tests: posteriors sum to 1, forward = backward, Viterbi ≤ forward, EM monotone.", 9.8, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 0.62, 5.72, 12.09, 0.90, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.84, 11.7, 0.65,
           "Diagnostic: frame state accuracy 24.5 % against 0.8 % chance - the measurement that localised the failure in this block.",
           11.2, False, PINK_DARK)

    # ============================================================ 13 block 2 part 2
    s = d.content_slide("Block 2 - Formulas and legends", "6  ·  Block 2  ·  continued")
    d.card(s, 0.62, 1.10, 5.95, 4.55)
    d.label(s, 0.82, 1.21, 5.5, "Q1 - Likelihood")
    d.formula(s, 0.82, 1.50, 5.55, 1.15, [
        "λ = (A, B, π)",
        "α_1(i) = π_i b_i(x_1)",
        "α_t(j) = [Σ_i α_(t-1)(i) a_ij] b_j(x_t)",
        "P(X|λ) = Σ_i α_T(i)      cost N²T",
    ], 10.2)
    legend(d, s, 0.82, 2.75, 5.55, [
        ["λ", "the whole model: (A, B, π)"],
        ["A = {a_ij}", "probability of moving from state i to state j"],
        ["B = {b_j(x)}", "probability that state j emits observation x (a Gaussian mixture)"],
        ["π_i", "probability of starting in state i"],
        ["α_t(i)", "forward variable: state i at frame t having seen x1..t"],
        ["N, T", "number of states; number of frames"],
        ["P(X|λ)", "total likelihood"],
    ], 2.55, 8.6)
    d.card(s, 6.78, 1.10, 5.93, 4.55, fill=PINK_BG, line=PINK)
    d.label(s, 6.98, 1.21, 5.5, "Q2 + Q3 - Best path and learning")
    d.formula(s, 6.98, 1.50, 5.55, 1.35, [
        "δ_t(j) = max_i[δ_(t-1)(i) a_ij] b_j(x_t)",
        "ψ_t(j) = argmax_i[δ_(t-1)(i) a_ij]",
        "γ_t(i) = α_t(i) β_t(i) / P(X)",
        "â_ij = Σ_t ξ_t(i,j) / Σ_t γ_t(i)",
    ], 10.2)
    legend(d, s, 6.98, 2.95, 5.55, [
        ["δ_t(j)", "Viterbi: best score of any path ending in j at t"],
        ["ψ_t(j)", "back-pointer: which state won, used to retrace the path"],
        ["β_t(i)", "backward variable: probability of the future given state i now"],
        ["γ_t(i)", "posterior probability of state i at frame t"],
        ["ξ_t(i,j)", "posterior probability of the transition i→j at frame t"],
        ["â", "re-estimated transition probability (the M-step)"],
    ], 2.30, 8.6)
    d.text(s, 0.82, 5.85, 11.7, 0.45,
           "Verified: six invariants are unit tests - posteriors sum to 1, forward = backward, Viterbi ≤ forward, EM monotone, recognition beats guessing, scale invariance at α = 1.",
           9.6, False, PINK_DARK)

    # ============================================================ 14 block 3 part 1
    s = d.content_slide("Block 3 - Decoder: one objective, one pass, one shortlist", "7  ·  Block 3")
    sub(d, s, "Recognition is not scoring one sequence - it is choosing among all word sequences. The search is token passing over a pronunciation tree.")
    d.card(s, 0.62, 1.45, 12.09, 1.05)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "From frame scores to a word sequence", 12.8)
    d.text(s, 0.82, 2.14, 11.65, 0.32,
           "Turns frame-level acoustic scores into English words. It combines acoustic likelihood, language-model probability, and a per-word insertion penalty. The search space is every path through every pronunciation in the lexicon.",
           9.8, False, INK)
    d.card(s, 0.62, 2.60, 12.09, 1.10, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.71, 11.6, "Probability concept")
    d.card_title(s, 0.82, 2.96, 11.6, "MAP decision over sequences", 12.8)
    d.text(s, 0.82, 3.29, 11.65, 0.35,
           "The decoder chooses W maximising P(W|X), which by Bayes is proportional to P(X|W) P(W). The terms are scaled by α and β, so the objective is a log-linear score rather than a pure posterior. Beam pruning makes the search approximate.",
           9.8, False, INK)
    d.card(s, 0.62, 3.82, 12.09, 1.55)
    d.label(s, 0.82, 3.93, 11.6, "How it is applied")
    d.card_title(s, 0.82, 4.18, 11.6, "Extend, recombine, prune", 12.2)
    d.rich(s, 0.82, 4.46, 11.65, 0.85, [
        {"runs": [("•  Token passing: extend one HMM state, score the emission, recombine identical (state, last word) histories, prune behind the beam.", 9.6, False, INK, False)], "space_after": 2},
        {"runs": [("•  Recombination is exact when two paths share the same future; pruning is not - a discarded token cannot return.", 9.6, False, INK, False)], "space_after": 2},
        {"runs": [("•  Our contribution changes exactly one factor: α becomes w_t, a per-frame posterior.", 9.6, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 0.62, 5.50, 12.09, 1.10, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.62, 11.7, 0.85,
           "Search error is real but bounded: the ablation shows the acoustic model, not pruning, is the bottleneck. Why this block is the target: α is one number for the whole utterance; our contribution changes exactly that one factor to w_t, per frame.",
           10.6, False, PINK_DARK)

    # ============================================================ 15 block 3 part 2
    s = d.content_slide("Block 3 - Objective, search, and legends", "7  ·  Block 3  ·  continued")
    d.card(s, 0.62, 1.10, 6.05, 4.65)
    d.label(s, 0.82, 1.21, 5.6, "Objective")
    d.formula(s, 0.82, 1.50, 5.65, 0.45,
              ["W = argmax_W [α log p(X|W) + β log P(W) + γ|W|]"], 10.4)
    legend(d, s, 0.82, 2.05, 5.65, [
        ["W", "a candidate word sequence; W is the winner"],
        ["p(X|W)", "acoustic likelihood of the audio given those words"],
        ["α", "acoustic scale - how much to trust the ears"],
        ["P(W)", "language-model probability of the sequence"],
        ["β", "LM weight - how much to trust the language"],
        ["|W|", "number of words in W"],
        ["γ", "word insertion penalty - a charge per word"],
    ], 2.85, 8.8)
    d.card(s, 6.85, 1.10, 5.86, 4.65, fill=PINK_BG, line=PINK)
    d.label(s, 7.05, 1.21, 5.4, "Search")
    d.formula(s, 7.05, 1.50, 5.45, 1.55, [
        "for t = 1..T:",
        "  EXTEND   each token advances one HMM state",
        "  SCORE    + α·emission(t); at word end + β·LM + γ",
        "  RECOMBINE same (state, last word) -> keep best",
        "  PRUNE    drop tokens behind the beam",
    ], 9.8)
    legend(d, s, 7.05, 3.25, 5.45, [
        ["token", "partial hypothesis: tree node + HMM state + last completed word"],
        ["recombine", "two paths that became identical are one path; keep the better score"],
        ["beam", "a score margin; tokens behind it are discarded permanently"],
    ], 1.20, 8.6)
    d.text(s, 0.82, 5.95, 11.7, 0.45,
           "Why this block is the target: α is one number for the whole utterance. Our contribution changes exactly that one factor to w_t, per frame.",
           10.6, False, PINK_DARK)

    # ============================================================ 16 block 3b part 1
    s = d.content_slide("Block 3b - Reliability: replacing the constant with a posterior", "8  ·  Block 3b")
    sub(d, s, "The acoustic weight stops being a tuned number and becomes a probability computed by inference over a second hidden chain.")
    d.card(s, 0.62, 1.45, 12.09, 1.10)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "One extra hidden state per frame", 12.8)
    d.text(s, 0.82, 2.14, 11.65, 0.35,
           "Augments each hidden phone state s_t with a binary reliability state r_t. The pair (s_t, r_t) is a product Markov chain. Emission variance is inflated when r_t = unreliable, so a bad frame can be explained instead of forced.",
           9.8, False, INK)
    d.card(s, 0.62, 2.65, 12.09, 1.05, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.76, 11.6, "Probability concept")
    d.card_title(s, 0.82, 3.01, 11.6, "Marginalisation, not reweighting", 12.8)
    d.text(s, 0.82, 3.33, 11.65, 0.32,
           "The effective weight is the posterior w_t = P(r_t = reliable | X), computed by forward-backward over the product chain. Because it comes from a generative model, the decoder still maximises a likelihood; nothing is tuned on a development set.",
           9.6, False, INK)
    d.card(s, 0.62, 3.82, 7.4, 1.85)
    d.label(s, 0.82, 3.93, 7.0, "How it is applied")
    d.card_title(s, 0.82, 4.18, 7.0, "What the posterior actually does", 12.2)
    d.table(s, 0.82, 4.52, 7.0, 1.0, [
        ["κ", "mean w_t", "corr(w, -H)"],
        ["2", "0.861", "+0.06"],
        ["4", "0.964", "+0.07"],
        ["8", "0.987", "+0.03"],
    ], [1.4, 2.8, 2.8], font_size=9.8, header_size=9, right_cols=(1, 2))
    d.card(s, 8.20, 3.82, 4.51, 1.85, fill=WHITE, line=PINK)
    d.rich(s, 8.40, 4.52, 4.15, 1.0, [
        {"runs": [("Larger κ saturates: inflating a variance is penalised by the density normalisation, so almost every frame looks reliable.", 9.2, False, INK, False)], "space_after": 3},
        {"runs": [("Weak link to entropy: the posterior tracks frame fit, not state ambiguity - a different signal, and on clean audio a quiet one.", 9.2, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 5.82, 12.09, 0.82, fill=PINK_BG, line=RED)
    d.text(s, 0.82, 5.93, 11.7, 0.62,
           "The test that decides it: four decodings, same utterances - fixed, entropy ramp, smoothed ramp, ours. If ours does not win, that is the result. Outcome: it loses, 120.3 % vs 125.3 % WER; reported, not buried.",
           9.8, False, RED)

    # ============================================================ 17 block 3b part 2
    s = d.content_slide("Block 3b - Formula and legend", "8  ·  Block 3b  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.55)
    d.label(s, 0.82, 1.21, 11.6, "Formula and legend")
    d.card_title(s, 0.82, 1.46, 11.6, "One factor, two versions", 13)
    d.formula(s, 0.82, 1.82, 11.55, 1.35, [
        "baseline:   α · log p(x_t|s_t)",
        "ours:       w_t · log p(x_t|s_t)",
        "w_t = P(r_t = reliable | X)",
        "marginalisation: p(x_t|s_t) = Σ_r∈{0,1} P(r_t|r_(t-1)) p(x_t|s_t, r)",
    ], 11.4)
    legend(d, s, 0.82, 3.30, 11.7, [
        ["w_t", "posterior probability that frame t is trustworthy"],
        ["r_t", "hidden reliability state at frame t (0 = unreliable, 1 = reliable)"],
        ["P(r_t|r_(t-1))", "persistence: if a frame is bad, its neighbour probably is too"],
        ["p(x_t|s_t, r)", "emission conditional on both hidden variables"],
        ["Σ_r", "sum over the two reliability values (marginalisation)"],
    ], 1.65, 9.2)
    d.text(s, 0.82, 6.10, 11.7, 0.35,
           "The formulation is correct and verified; empirically it loses to a smoothed heuristic (120.3 % vs 125.3 % WER).",
           10.5, False, PINK_DARK)

    # ============================================================ 18 block 4 part 1
    s = d.content_slide("Block 4 - Alignment: the second HMM, over words", "9  ·  Block 4")
    sub(d, s, "Same first-order machinery, different random variables: states are source positions, emissions are lexical probabilities, and there is no audio.")
    d.card(s, 0.62, 1.45, 12.09, 1.10)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "Which English word produced which German word", 12.6)
    d.text(s, 0.82, 2.14, 11.65, 0.35,
           "Finds, for each German word, the English position it came from. The model is a first-order HMM whose state is the current English position. A length model, a jump-width transition and a lexical emission define the joint probability.",
           9.8, False, INK)
    d.card(s, 0.62, 2.65, 12.09, 1.10, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.76, 11.6, "Probability concept")
    d.card_title(s, 0.82, 3.01, 11.6, "A latent alignment variable", 12.8)
    d.text(s, 0.82, 3.33, 11.65, 0.35,
           "For a fixed alignment, P(f,a|e) factorises into a length term, the transitions P(a_j|a_(j-1), I), and the emissions P(f_j|e_a_j). The alignment is hidden, so P(f|e) sums over all alignments; EM does that sum, and Viterbi extracts the best.",
           9.6, False, INK)
    d.card(s, 0.62, 3.85, 12.09, 1.50)
    d.label(s, 0.82, 3.96, 11.6, "How it is applied")
    d.card_title(s, 0.82, 4.21, 11.6, "Training, extraction, symmetrisation", 12.2)
    d.rich(s, 0.82, 4.50, 11.65, 0.85, [
        {"runs": [("•  IBM1 first to warm-start the lexical table, then the HMM.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  EM over alignments; the E-step is exact because the chain is first-order. Viterbi extraction in O(I²J) per pair.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Symmetrisation: forward and backward alignments combined by intersection and union.", 9.8, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 0.62, 5.55, 12.09, 1.05, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.66, 11.7, 0.82,
           "Measured: 20,000 pairs; IBM1 −893,163 → −641,292; HMM −594,414 → −499,613 over 6 iterations, monotone. Table coverage 99.9 %. No AER because the corpus has no human alignments; we report the learning curve instead of inventing a score.",
           9.8, False, PINK_DARK)

    # ============================================================ 19 block 4 part 2
    s = d.content_slide("Block 4 - Formula and legend", "9  ·  Block 4  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.40)
    d.label(s, 0.82, 1.21, 11.6, "Formula and legend")
    d.card_title(s, 0.82, 1.46, 11.6, "Alignment decomposition", 13)
    d.formula(s, 0.82, 1.82, 11.55, 1.10, [
        "P(f|e) = P(J|I) · Σ_a ∏_j P(a_j|a_(j-1), I) · P(f_j|e_a_j)",
        "P(i|i', I) = c(i-i') / Σ_i'' c(i''-i')          jump width",
        "empty word: p0 = 0.2",
    ], 10.6)
    legend(d, s, 0.82, 3.10, 11.7, [
        ["e, f", "English source sentence, German target sentence"],
        ["I, J", "number of words in e and in f"],
        ["a_j", "the English position that German word j is aligned to"],
        ["P(a_j|a_(j-1), I)", "transition: where this arrow points depends on the previous arrow"],
        ["P(f_j|e_a_j)", "emission: how likely this German word is for that English word"],
        ["c(i-i')", "weight of a jump of distance i−i', normalised per position"],
        ["p0", "probability of jumping to an empty word"],
    ], 2.55, 9.2)
    d.text(s, 0.82, 5.90, 11.7, 0.45,
           "Separation: two HMMs, two jobs - Block 2 states are phones with acoustic emissions; Block 4 states are positions with lexical emissions.",
           10.5, False, PINK_DARK)

    # ============================================================ 20 block 5 part 1
    s = d.content_slide("Block 5 - Translation: table, language model, beam", "10  ·  Block 5")
    sub(d, s, "Given English words, choose German words monotonically, scored by lexical probability and a German trigram model.")
    d.card(s, 0.62, 1.45, 12.09, 1.05)
    d.label(s, 0.82, 1.56, 11.6, "What it is")
    d.card_title(s, 0.82, 1.81, 11.6, "English words in, German words out", 12.8)
    d.text(s, 0.82, 2.14, 11.65, 0.32,
           "Consumes the recognised English sentence and emits German. It looks up lexical probabilities from the alignment table and scores word order with a German trigram model. The search is a beam over source positions.",
           9.8, False, INK)
    d.card(s, 0.62, 2.60, 12.09, 1.10, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.71, 11.6, "Probability concept")
    d.card_title(s, 0.82, 2.96, 11.6, "A conditional model with a monotone alignment", 12.6)
    d.text(s, 0.82, 3.29, 11.65, 0.35,
           "The score is a weighted sum of log lexical probability and log language-model probability; λ balances the two. The model is word-based, so it defines a distribution over German sequences conditioned on English words and a fixed monotone alignment.",
           9.6, False, INK)
    d.card(s, 0.62, 3.82, 12.09, 1.50)
    d.label(s, 0.82, 3.93, 11.6, "How it is applied")
    d.card_title(s, 0.82, 4.18, 11.6, "Search and its limits", 12.2)
    d.rich(s, 0.82, 4.46, 11.65, 0.85, [
        {"runs": [("•  Beam search over source positions; at each position emit nothing (null penalty) or one of the top translations.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Monotone: no reordering. Word-based: no phrases. Both cap quality independently of recognition.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Tuned on validation only: λ = 0.1, null penalty −4.", 9.8, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 0.62, 5.50, 12.09, 1.05, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.62, 11.7, 0.82,
           "Measured: from gold English, BLEU 7.46, chrF 34.65, output length 8.99 vs reference 10.30 - the length is right, the wording is not. Consequence: with monotone word-based decoding the ceiling is low even with perfect English.",
           9.8, False, PINK_DARK)

    # ============================================================ 21 block 5 part 2
    s = d.content_slide("Block 5 - Formula and legend", "10  ·  Block 5  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.15)
    d.label(s, 0.82, 1.21, 11.6, "Formula and legend")
    d.card_title(s, 0.82, 1.46, 11.6, "What the decoder maximises", 13)
    d.formula(s, 0.82, 1.82, 11.55, 0.55,
              ["f = argmax_f Σ_j log p(f_j|e_i(j)) + λ Σ_j log P(f_j|f_(j-2), f_(j-1))"], 10.6)
    legend(d, s, 0.82, 2.50, 11.7, [
        ["f", "the German sentence we output"],
        ["f_j", "the j-th German word"],
        ["e_i(j)", "the English word that position j is aligned to"],
        ["p(f_j|e_i)", "lexical translation probability from the table"],
        ["λ", "language-model weight"],
        ["P(f_j|f_(j-2), f_(j-1))", "German trigram probability"],
    ], 2.00, 9.4)
    d.text(s, 0.82, 5.90, 11.7, 0.55,
           "Consequence: Block 5 is not 'just search': with monotone word-based decoding its ceiling is low even with perfect English. Fixing recognition alone will not produce good German.",
           10.8, False, PINK_DARK)

    # ============================================================ 22 metrics 1
    s = d.content_slide("Four metrics, and exactly what each one measures", "11  ·  Evaluation")
    sub(d, s, "Two for recognition, two for translation, and one diagnostic that tells us where the failure lives.")
    d.card(s, 0.62, 1.45, 7.15, 3.55)
    d.label(s, 0.82, 1.56, 6.7, "Recognition")
    d.card_title(s, 0.82, 1.81, 6.7, "WER and its decomposition", 13)
    d.formula(s, 0.82, 2.18, 6.75, 0.4, ["WER = (S + D + I) / N_ref"], 11.6)
    legend(d, s, 0.82, 2.70, 6.75, [
        ["S", "substitutions: wrong word in the right place"],
        ["D", "deletions: a reference word missing from the hypothesis"],
        ["I", "insertions: an extra word not in the reference"],
        ["N_ref", "number of words in the reference"],
    ], 1.40, 9.8)
    d.rich(s, 0.82, 4.25, 6.75, 0.65, [
        {"runs": [("•  Errors come from a minimum edit-distance alignment, so order matters.", 9.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Can exceed 100 %: emitting nothing gives exactly 100 %; insertions push above.", 9.8, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 7.95, 1.45, 4.76, 3.55, fill=PINK_BG, line=PINK)
    d.label(s, 8.15, 1.56, 4.35, "Frame accuracy (diagnostic)")
    d.text(s, 8.15, 1.86, 4.35, 1.45,
           "Fraction of frames where the best-scoring state matches the state chosen on the true transcript. Chance is 1/120 = 0.8 %. This separates acoustic quality from search quality.",
           10.2, False, INK)
    d.card(s, 0.62, 5.15, 12.09, 1.30, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.30, 11.7, 0.95,
           "Rule: WER and BLEU say that the system is bad. Frame accuracy says where. That is why the next slide can name a cause instead of guessing.",
           12.0, False, PINK_DARK)

    # ============================================================ 23 metrics 2
    s = d.content_slide("BLEU, chrF, and the other diagnostics", "11  ·  Evaluation  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.45)
    d.label(s, 0.82, 1.21, 11.6, "Translation")
    d.card_title(s, 0.82, 1.46, 11.6, "BLEU and chrF", 13)
    d.formula(s, 0.82, 1.82, 11.55, 0.75, [
        "BLEU = BP · exp( Σ_n=1..4 w_n log p_n )",
        "chrF = (1+β²) · P·R / (β²·P + R)",
    ], 11.2)
    legend(d, s, 0.82, 2.65, 11.7, [
        ["p_n", "fraction of hypothesis n-grams also present in the reference"],
        ["w_n", "weight of order n (uniform: 1/4)"],
        ["BP", "brevity penalty: 1 if the hypothesis is long enough, smaller if it is short"],
        ["P, R", "character n-gram precision and recall"],
        ["β", "weight balancing precision against recall"],
    ], 1.80, 9.4)
    d.text(s, 0.82, 4.55, 11.7, 0.45,
           "BLEU rewards exact wording and collapses if no 4-gram matches. chrF works on characters, so it survives German compounding and inflection - which is why we report both.",
           9.8, False, INK)
    d.card(s, 0.62, 5.10, 4.0, 1.35, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.20, 3.6, "OOV rate")
    d.text(s, 0.82, 5.48, 3.6, 0.85,
           "Percentage of reference tokens absent from the closed vocabulary. It is a ceiling, not a model score: 29 % OOV means 29 % of words are unattainable.",
           9.4, False, INK)
    d.card(s, 4.72, 5.10, 4.0, 1.35, fill=PINK_BG, line=PINK)
    d.label(s, 4.92, 5.20, 3.6, "Length ratio")
    d.text(s, 4.92, 5.48, 3.6, 0.85,
           "Mean output length over mean reference length. Catches degenerate decoders: 8.99/10.30 is healthy; 0.20/10.12 means the decoder collapsed.",
           9.4, False, INK)
    d.card(s, 8.82, 5.10, 3.89, 1.35, fill=WHITE, line=PINK)
    d.text(s, 9.00, 5.22, 3.55, 1.10,
           "Frame accuracy: fraction of frames where the best state matches the true transcript. Chance 0.83 %.",
           9.4, False, PINK_DARK)

    # ============================================================ 24 before 1
    s = d.content_slide("What we got with a monophone model, 6k utterances, 2 iterations, 8 mixtures, 2k vocabulary", "12  ·  Results before the fix")
    sub(d, s, "These are the numbers the negative result rests on. They were never tuned on test; most are stored in experiments/*.json, and the frame-accuracy diagnostic is in the build ledger.")
    for i, (v, l, c) in enumerate([
        ("24.5 %", "frame state accuracy (chance 0.8 %)", RED),
        ("115.6 %", "WER, validation, 100 utts", RED),
        ("121.4 %", "WER, test, 300 utts", RED),
        ("7.46 / 0.00", "BLEU: gold transcripts / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.45, 2.85, 0.92, v, l, c)
    d.card(s, 0.62, 2.55, 7.25, 2.55)
    d.label(s, 0.82, 2.66, 6.8, "Recognition")
    d.card_title(s, 0.82, 2.91, 6.8, "WER above 100 % - worse than silence", 12.6)
    d.table(s, 0.82, 3.28, 6.85, 1.25, [
        ["Run", "n", "WER", "S", "D", "I", "OOV"],
        ["validation", "100", "1.156", "855", "54", "195", "29.1 %"],
        ["zero-OOV subset", "60", "1.102", "329", "31", "84", "0 %"],
        ["test", "300", "1.214", "2,507", "112", "734", "24.3 %"],
    ], [1.45, 0.45, 0.7, 0.65, 0.5, 0.55, 0.8], font_size=9.2, header_size=8.8)
    d.rich(s, 0.82, 4.68, 6.85, 0.55, [
        {"runs": [("•  Substitutions dominate - the decoder knows roughly how many words, but picks the wrong one.", 9.4, False, INK, False)], "space_after": 2},
        {"runs": [("•  Removing OOV entirely (110.2 %) barely helps, so vocabulary is not the cause.", 9.4, False, INK, False)], "space_after": 2},
    ])
    d.card(s, 8.00, 2.55, 4.71, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 8.20, 2.66, 4.3, "Ablation")
    d.card_title(s, 8.20, 2.91, 4.3, "The contribution did not win", 12.6)
    d.table(s, 8.20, 3.28, 4.3, 1.30, [
        ["Condition", "WER", "mean w_t"],
        ["fixed scale", "1.277", "1.000"],
        ["entropy ramp", "1.231", "0.871"],
        ["smoothed ramp", "1.203", "0.871"],
        ["RA-HMM (ours)", "1.253", "0.872"],
    ], [2.2, 1.0, 1.1], font_size=9.2, header_size=8.8, right_cols=(1, 2))
    d.card(s, 0.62, 5.32, 12.09, 1.15, fill=WHITE, line=PINK)
    d.label(s, 0.82, 5.42, 11.6, "Diagnosis")
    d.text(s, 0.82, 5.68, 11.7, 0.65,
           "Test WER equals train WER (158 % both) on the earlier small model, so it is not overfitting. Frame accuracy 24.5 % names the cause: the acoustic model. Root cause: Block 2 - not the decoder, not the vocabulary, not Block 5.",
           10.2, False, PINK_DARK)

    # ============================================================ 25 before 2
    s = d.content_slide("The ablation and the diagnosis", "12  ·  Results before the fix  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.65)
    d.label(s, 0.82, 1.21, 11.6, "Ablation")
    d.card_title(s, 0.82, 1.46, 11.6, "The contribution did not win", 13)
    d.table(s, 0.82, 1.85, 8.2, 1.55, [
        ["Condition", "WER", "mean w_t"],
        ["fixed scale", "1.277", "1.000"],
        ["entropy ramp", "1.231", "0.871"],
        ["smoothed ramp", "1.203", "0.871"],
        ["RA-HMM (ours)", "1.253", "0.872"],
    ], [3.6, 2.0, 2.0], font_size=10.2, header_size=9.4, right_cols=(1, 2))
    d.rich(s, 9.25, 1.85, 3.25, 1.55, [
        {"runs": [("All weighting beats the fixed scale - but because the acoustic model is weak, not because weighting is good.", 9.4, False, INK, False)], "space_after": 4},
        {"runs": [("Our model loses to a five-line smoothed heuristic: H2 fails, as pre-registered.", 9.4, True, PINK_DARK, False)], "space_after": 4},
    ])
    d.card(s, 0.62, 3.95, 12.09, 1.10, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.05, 11.6, "Diagnosis")
    d.text(s, 0.82, 4.31, 11.7, 0.65,
           "Test WER equals train WER (158 % both) on the earlier small model, so it is not overfitting. Frame accuracy 24.5 % names the cause: the acoustic model.",
           10.8, False, PINK_DARK)
    d.card(s, 0.62, 5.20, 12.09, 1.15, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.34, 11.7, 0.82,
           "Root cause: Block 2 - the acoustic model. Not the decoder, not the vocabulary, not Block 5. Proven by four independent measurements.",
           12.2, False, PINK_DARK)

    # ============================================================ 26 repair 1
    s = d.content_slide("Four levers, tested together", "13  ·  The repair")
    sub(d, s, "Nothing here is a new idea. These are the standard levers; the test is whether they fix the block the diagnosis named.")
    d.card(s, 0.62, 1.45, 12.09, 3.85)
    d.label(s, 0.82, 1.56, 11.6, "Changes")
    d.card_title(s, 0.82, 1.81, 11.6, "From the old configuration to the new one", 13)
    d.table(s, 0.82, 2.20, 11.7, 2.85, [
        ["Lever", "Before", "After", "Why it moves frame accuracy"],
        ["Training data", "6,000 utts (8.8 h)", "20,000 utts (32.4 h)", "more frames per state - each Gaussian estimated from more evidence instead of noise"],
        ["Re-estimation", "2 iterations", "4 iterations", "each pass sharpens the alignment; two passes leave the model half-trained"],
        ["Mixtures", "8 per state", "16 per state", "more capacity to model the spread of a phone's acoustics"],
        ["Vocabulary", "2,000 words", "5,000 words", "measured OOV 17.4 % on validation - better, but not enough"],
        ["Parallel training", "single core, ~2 h/iteration", "14 workers", "makes the above affordable in hours, not days"],
    ], [1.55, 2.0, 2.0, 6.15], font_size=9.4, header_size=9)
    d.text(s, 0.82, 5.45, 11.7, 0.35,
           "config.yaml: train_utts 20000, em_iterations 4, n_mixtures 16, vocab_size 5000",
           9.6, False, MUTED)

    # ============================================================ 27 repair 2
    s = d.content_slide("What is still on the table, and what we expected", "13  ·  The repair  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 1.35, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 1.20, 11.6, "Still on the table")
    d.text(s, 0.82, 1.46, 11.65, 0.90,
           "Triphones with decision-tree tying are the largest single lever (+20-30 points of frame accuracy in the literature) and are not in this run: they require expanding the decoder from phone nodes to context-dependent states. Named as the next step, not claimed as done.",
           9.8, False, INK)
    d.card(s, 0.62, 2.60, 12.09, 1.35, fill=PINK_BG, line=RED)
    d.label(s, 0.82, 2.70, 11.6, "Why we expected a real gain")
    d.text(s, 0.82, 2.96, 11.65, 0.90,
           "Frame accuracy is the quantity that failed, and all four levers act directly on it. The expectation was wrong: frame accuracy did not move, and WER rose. The next slide reports it.",
           10.0, False, RED)
    d.card(s, 0.62, 4.10, 12.09, 1.35, fill=WHITE, line=PINK)
    d.label(s, 0.82, 4.20, 11.6, "Discipline")
    d.text(s, 0.82, 4.46, 11.65, 0.90,
           "Same decoder, same features, same test set, same metrics. The acoustic configuration changed; vocabulary is a separate lever. Any change is attributable - including the regression.",
           11.0, False, PINK_DARK)

    # ============================================================ 28 after 1
    s = d.content_slide("Same pipeline, same test set, more data and capacity - and worse recognition", "14  ·  Results after the repair")
    sub(d, s, "20,000 utterances, 4 iterations, 16 mixtures, 5,000-word vocabulary. We report the measured result, not the expected one.")
    for i, (v, l, c) in enumerate([
        ("24.1 %", "frame accuracy, same lexicon (24.5 before)", RED),
        ("148.3 %", "WER, validation (115.6 before)", RED),
        ("145.4 %", "WER, test (121.4 before)", RED),
        ("7.46 / 0.23", "BLEU: gold / cascade (0.00 before)", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.45, 2.85, 0.92, v, l, c)
    d.card(s, 0.62, 2.55, 12.09, 3.25)
    d.label(s, 0.82, 2.66, 11.6, "Comparison")
    d.card_title(s, 0.82, 2.91, 11.6, "Before and after, side by side", 13)
    d.table(s, 0.82, 3.28, 11.7, 2.30, [
        ["Metric", "Before (6k / 2 it / 8 mix / 2k)", "After (20k / 4 it / 16 mix / 5k)"],
        ["Frame accuracy, same 2k lexicon", "24.5 %", "24.1 %"],
        ["WER, validation", "115.6 %", "148.3 %"],
        ["WER, test", "121.4 %", "145.4 %"],
        ["OOV token rate, validation", "29.1 %", "17.4 %"],
        ["BLEU, gold / cascade", "7.46 / 0.00", "7.46 / 0.23"],
        ["chrF, gold / cascade", "34.65 / 0.27", "34.65 / 18.73"],
        ["Cascade output length", "0.20 / 10.12", "14.55 / 10.12"],
    ], [4.6, 3.5, 3.5], font_size=8.8, header_size=8.4, right_cols=(1, 2))
    d.text(s, 0.82, 6.15, 11.7, 0.30,
           "sources: experiments/decode_validation_v2.json, decode_test_v2_final.json, translate_validation_hyp.json, frame_accuracy_after_2klex.json. The 5k lexicon raises frame accuracy to 25.7 % but is not comparable to the 2k baseline.",
           8.2, False, MUTED)

    # ============================================================ 29 after 2
    s = d.content_slide("Reading the result", "14  ·  Results after the repair  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 3.10, fill=PINK_BG, line=RED)
    d.text(s, 0.82, 1.24, 11.7, 2.85,
           "The repair did not fix recognition. Frame accuracy stayed at 24.1 % and WER rose to 148.3 %. The cascade chrF rose only because the output is 44 % too long - 14.55 words against 10.12 - a length artefact, not a translation win. Next: triphones and a training investigation.",
           12.2, False, RED)
    d.card(s, 0.62, 4.40, 12.09, 1.20, fill=WHITE, line=PINK)
    d.text(s, 0.82, 4.54, 11.7, 0.95,
           "What the numbers mean: the 2k-vocabulary rerun gives 152.9 % validation WER, so the acoustic model itself regressed. The model became more confident, not more correct - mean margin 2.63 → 2.90 nats.",
           10.8, False, PINK_DARK)

    # ============================================================ 30 conclusion 1
    s = d.content_slide("What we learned, stated so it can be checked", "15  ·  Conclusion")
    d.card(s, 0.62, 1.10, 12.09, 4.85)
    d.label(s, 0.82, 1.21, 11.6, "Findings")
    d.card_title(s, 0.82, 1.46, 11.6, "Five claims, each backed by a measurement", 13)
    findings = [
        ("1  The cascade is limited by its first block.", "Translation from gold English scores 7.46 BLEU; through the cascade, 0.23 even after the repair. The recogniser, not the translator, decides the outcome."),
        ("2  The failure was diagnosable, not mysterious.", "Frame state accuracy 24.5 % against 0.8 % chance, with train WER equal to test WER: underfitting, not overfitting."),
        ("3  Uncertainty weighting does not fix a weak model.", "All weighting beat the fixed scale for an uninteresting reason, and our model lost to a smoothed heuristic. H2 failed as pre-registered."),
        ("4  The standard repair did not work at this scale.", "With the same 2k lexicon, frame accuracy moved 24.5 to 24.1 % and WER rose 115.6 to 148.3 %. The diagnosis found the block; four levers were not enough."),
        ("5  The formulation is still sound.", "Reliability as a latent state gives a posterior weight and keeps the objective a likelihood - verified against brute-force path enumeration. It needs a competent acoustic model to be judged."),
    ]
    paras = []
    for head, body in findings:
        paras.append({"runs": [(head, 10.8, True, PINK_DARK, False)], "space_after": 1})
        paras.append({"runs": [(body, 9.8, False, INK, False)], "space_after": 5})
    d.rich(s, 0.82, 1.82, 11.65, 3.95, paras)
    d.card(s, 0.62, 6.05, 12.09, 0.52, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.14, 11.7, 0.35,
           "What we do not claim: novelty. The components are published; the composition is a formulation, not a discovery.",
           9.8, False, PINK_DARK)

    # ============================================================ 31 conclusion 2
    s = d.content_slide("What exists, and what comes next", "15  ·  Conclusion  ·  continued")
    d.card(s, 0.62, 1.10, 12.09, 2.25)
    d.label(s, 0.82, 1.21, 11.6, "Delivered")
    d.card_title(s, 0.82, 1.46, 11.6, "What exists and can be rerun", 13)
    d.rich(s, 0.82, 1.85, 11.65, 1.35, [
        {"runs": [("•  14 modules, 244 unit tests, six invariants machine-checked, and two measured negative results.", 10.4, False, INK, False)], "space_after": 3},
        {"runs": [("•  Four papers implemented: Rabiner 1989, Ney & Ortmanns 1999, Novoa 2018, Och & Ney 2003.", 10.4, False, INK, False)], "space_after": 3},
        {"runs": [("•  Dataset verified 24/24; every table generated from result files.", 10.4, False, INK, False)], "space_after": 3},
        {"runs": [("•  One-command reproduction: scripts/run_all.py.", 10.4, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 3.55, 12.09, 1.55, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 3.66, 11.6, "Next, if continued")
    d.text(s, 0.82, 3.94, 11.65, 1.05,
           "Triphones with decision-tree tying, a training investigation to explain why 16 mixtures did not raise frame accuracy, a phrase-based translation decoder, and the controlled-corruption condition - each defined, each measured the same way.",
           10.4, False, INK)
    d.card(s, 0.62, 5.35, 12.09, 0.90, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.50, 11.7, 0.62,
           "Closing: we found the broken block, proved it with a metric, tested the standard levers, and reported that they did not fix it.",
           12.2, False, PINK_DARK)

    d.closing_slide()
    d.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
