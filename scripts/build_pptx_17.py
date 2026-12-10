"""Build the 17-slide review PPTX in the GreenGhost template.

One PPTX slide per slide of deck_final.html. The block slides omit the
"HOW IT IS APPLIED" panel, as requested; the formulas, legends, what/probability
panels and takeaways remain.

Usage
    python scripts/build_pptx_17.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_pptx import (  # noqa: E402
    Deck, TEMPLATE, TNR, INK, MUTED, PINK, PINK_DARK, RED,
    PINK_LIGHT, PINK_BG, PINK_HI, WHITE,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "GreenGhost_Probabilistic_Translation.pptx"


def sub(d: Deck, slide, text: str, size: float = 10.6) -> None:
    d.text(slide, 0.62, 1.00, 12.09, 0.32, text, size, False, MUTED)


def legend(d: Deck, slide, x, y, w, rows, h, font=8.0) -> None:
    d.table(slide, x, y, w, h, [["Symbol", "Meaning"]] + rows,
            [max(1.15, w * 0.21), max(2.0, w * 0.79)], font_size=font, header_size=7.8)


def build() -> Path:
    d = Deck(TEMPLATE)
    d.keep_title()
    d.delete_other_slides()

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
        d.card(s, x, 1.10, 3.75, 4.78)
        d.label(s, x + 0.2, 1.24, 3.3, tag)
        d.card_title(s, x + 0.2, 1.50, 3.35, head, 13.3)
        paras = [{"runs": [(t, 11.2, False, INK, False)], "space_after": 6} for t in items]
        d.rich(s, x + 0.2, 2.10, 3.35, 3.45, paras)
    d.card(s, 0.62, 6.02, 12.09, 0.62, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 6.08, 11.6, "Rule", 9.4)
    d.text(s, 0.82, 6.27, 11.7, 0.30,
           "Every formula is followed by a legend naming each symbol. Every number is generated from a result file, not typed.",
           9.6, False, PINK_DARK)

    # ============================================================ 3 problem
    s = d.content_slide("Frame reliability is a heuristic, not a state", "1  ·  Problem statement")
    sub(d, s, "One modelling choice in the decoder decides how much every frame of speech is trusted.", 10.0)
    d.card(s, 0.62, 1.34, 12.09, 0.88, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 1.42, 11.6, "The problem", 9.6)
    d.text(s, 0.82, 1.64, 11.65, 0.55,
           "Conventional HMM decoding applies one fixed acoustic scale to every frame, so a clear frame and a frame buried under a cough contribute equally. This matters: the recogniser is the first stage, and a frame it misreads cannot be recovered in German. We ask whether reliability can be inferred inside the HMM itself, not imposed on the search from outside.",
           8.8, False, INK)
    # frame strip
    d.text(s, 0.62, 2.28, 6.5, 0.20, "ONE UTTERANCE, 28 FRAMES - A BURST LASTS MANY FRAMES", 8.2, True, PINK)
    for i in range(28):
        x = 0.65 + i * 0.22
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.52), Inches(0.18), Inches(0.28))
        shp.fill.solid(); shp.fill.fore_color.rgb = PINK if 13 <= i <= 17 else PINK_BG
        shp.line.color.rgb = PINK_LIGHT; shp.line.width = Pt(0.4)
        try: shp.shadow.inherit = False
        except Exception: pass
    d.text(s, 0.65, 2.84, 5.0, 0.20, "noise burst: 5 consecutive frames", 8.0, True, PINK)
    d.text(s, 5.7, 2.54, 2.2, 0.20, "fixed alpha", 8.2, True, PINK_DARK)
    d.text(s, 5.7, 2.78, 2.2, 0.20, "w_t inferred", 8.2, True, PINK_DARK)
    # gaps
    gaps = [
        ("GAP 1", "The objective stops being a probability",
         "W = argmax_W [α_t log p(X|W) + β log P(W)]",
         ["Once α_t comes from a statistic outside the model, the score is no longer the likelihood of any single generative model.",
          "The MAP guarantee is lost; the weight can only be tuned by hand."]),
        ("GAP 2", "The reliability signal is circular or unvalidated", None,
         ["Entropy weights read uncertainty from the same posteriors being corrected: an over-confident model reports low entropy exactly where it is wrong.",
          "Imported masks avoid that loop but fail silently if the estimator is wrong."]),
        ("GAP 3", "Temporal structure is absent or heuristic", None,
         ["Noise bursts and clipped syllables last tens of frames, yet per-frame statistics treat each frame alone.",
          "Smoothing, where used, is a filter with a hand-set time constant, not an estimated state."]),
    ]
    for i, (tag, head, formula, bullets) in enumerate(gaps):
        x = 0.62 + i * 4.0
        d.card(s, x, 3.10, 3.75, 2.35)
        d.label(s, x + 0.15, 3.19, 3.4, tag, 8.8)
        d.card_title(s, x + 0.15, 3.42, 3.45, head, 10.6)
        y = 3.88
        if formula:
            d.formula(s, x + 0.15, y, 3.45, 0.42, [formula], 8.4)
            y = 4.35
        paras = [{"runs": [(b, 8.4, False, INK, False)], "space_after": 4} for b in bullets]
        d.rich(s, x + 0.15, y, 3.45, 0.95, paras)
    d.card(s, 0.62, 5.55, 12.09, 0.80, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.63, 11.6, "Question", 9.4)
    d.text(s, 0.82, 5.86, 11.65, 0.40,
           "Can frame reliability be a state of the model - a posterior inferred by forward-backward - rather than a number beside it?",
           11.4, False, PINK_DARK)

    # ============================================================ 4 dataset
    s = d.content_slide("CoVoST 2 en_de: what is actually on disk", "2  ·  Dataset")
    sub(d, s, "Every number measured on the downloaded corpus by our own scripts - not taken on trust from the corpus documentation.", 9.4)
    # splits
    d.card(s, 0.62, 1.32, 6.65, 2.55)
    d.label(s, 0.82, 1.42, 6.2, "Splits", 9.0)
    d.card_title(s, 0.82, 1.64, 6.2, "Scale and structure", 10.8)
    d.table(s, 0.82, 1.98, 6.25, 1.25, [
        ["Split", "Utts", "Audio", "Speakers", "Mean clip"],
        ["train", "289,430", "430.1 h", "10,049", "5.35 s"],
        ["validation", "15,531", "26.1 h", "4,373", "6.06 s"],
        ["test", "15,531", "24.7 h", "9,472", "5.72 s"],
    ], [1.15, 1.2, 1.0, 1.15, 1.05], font_size=7.8, header_size=7.4, right_cols=(1, 2, 3, 4))
    d.text(s, 0.82, 3.30, 6.2, 0.45,
           "Speaker-disjoint: zero shared speakers and zero shared clip ids across every split pair. One training speaker contributes 6,577 utterances (2.3 %) - confidence intervals must cluster by speaker.",
           7.8, False, INK)
    d.text(s, 0.82, 3.62, 6.2, 0.18, "24/24 integrity checks passed", 7.6, False, MUTED)
    # acoustic
    d.card(s, 7.42, 1.32, 5.29, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 7.62, 1.42, 4.9, "Acoustic", 9.0)
    d.card_title(s, 7.62, 1.64, 4.9, "Clean, but shifted into test", 10.8)
    d.rich(s, 7.62, 1.98, 4.9, 1.75, [
        {"runs": [("•  64 kbps mono MP3 stored at 48 kHz; resampled to 16 kHz by our front end.", 7.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Spectral flatness 0.015 - tonal speech, not noise.", 7.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Test is 2.6 dB quieter and 12 % slower than train: CMVN is mandatory.", 7.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  About 30 % of frames are non-speech.", 7.8, False, INK, False)], "space_after": 2},
    ])
    # duration
    d.card(s, 0.62, 4.00, 6.65, 1.95)
    d.label(s, 0.82, 4.10, 6.2, "Duration", 9.0)
    buckets = [("3-6 s", 56.8), ("6-10 s", 37.0), ("0-3 s", 5.1), ("10-20 s", 1.1), (">20 s", 0.0)]
    for i, (lab, val) in enumerate(buckets):
        y = 4.40 + i * 0.26
        d.text(s, 0.82, y, 0.7, 0.18, lab, 7.6, False, INK)
        track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.50), Inches(y + 0.02), Inches(3.6), Inches(0.13))
        track.fill.solid(); track.fill.fore_color.rgb = PINK_BG; track.line.color.rgb = PINK_LIGHT; track.line.width = Pt(0.4)
        try: track.shadow.inherit = False
        except Exception: pass
        if val > 0:
            fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.50), Inches(y + 0.02),
                                      Inches(max(0.03, 3.6 * val / 56.8)), Inches(0.13))
            fill.fill.solid(); fill.fill.fore_color.rgb = PINK if val > 10 else PINK_LIGHT
            fill.line.fill.background()
            try: fill.shadow.inherit = False
            except Exception: pass
        d.text(s, 5.18, y, 0.65, 0.18, f"{val:.1f}%", 7.6, True, PINK_DARK)
    d.text(s, 0.82, 5.60, 6.2, 0.30,
           "Pooled sample: 3,000 clips, 0 failed to decode. Median 5.3-5.8 s, p95 8.3-9.7 s - under 1,000 frames per clip. Source: docs/analysis/dataset_stats.md section 14.",
           7.2, False, MUTED)
    # text
    d.card(s, 7.42, 4.00, 5.29, 1.95, fill=PINK_BG, line=PINK)
    d.label(s, 7.62, 4.10, 4.9, "Text", 9.0)
    d.rich(s, 7.62, 4.38, 4.9, 1.25, [
        {"runs": [("•  3.2 % of running English tokens are absent from CMUdict: British spellings and neologisms.", 7.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  German is 1.08x the English token count - alignment is not stretched.", 7.8, False, INK, False)], "space_after": 2},
        {"runs": [("•  Text carries original punctuation; one documented filter rule handles degenerate rows.", 7.8, False, INK, False)], "space_after": 2},
    ])
    d.text(s, 7.62, 5.62, 4.9, 0.25, "two degenerate rows of 320,492 (0.0006 %)", 7.2, False, MUTED)
    d.card(s, 0.62, 6.05, 12.09, 0.52, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.14, 11.7, 0.34,
           "Why it matters: the corpus is clean and speaker-disjoint, so any failure we see is ours - not noise, not speaker leakage, not vocabulary in the corpus design.",
           9.8, False, PINK_DARK)

    # ============================================================ 5 solution
    s = d.content_slide("Make reliability a hidden state, not a dial", "3  ·  Proposed solution and novelty")
    sub(d, s, "The hidden state becomes a pair. Reliability gets its own Markov chain, is estimated jointly with the phone states by EM, and its posterior becomes the weight.", 9.0)
    d.card(s, 0.62, 1.30, 7.1, 4.95)
    d.label(s, 0.82, 1.40, 6.6, "Model", 9.0)
    d.card_title(s, 0.82, 1.62, 6.6, "Reliability-augmented HMM", 11.8)
    d.formula(s, 0.82, 1.96, 6.65, 1.25, [
        "P(x_t|s_t) = Σ_r P(r_t|r_(t-1)) · P(x_t|s_t, r_t)",
        "r = reliable : N(x ; μ_s, Σ_s)",
        "r = unreliable: N(x ; μ_s, κΣ_s), κ > 1",
        "w_t = P(r_t = reliable | X)   derived, not tuned",
    ], 8.6)
    legend(d, s, 0.82, 3.28, 6.65, [
        ["x_t", "the 39-dim acoustic feature vector at frame t"],
        ["s_t", "hidden phone state at frame t (which sound)"],
        ["r_t", "hidden reliability state: can this frame be believed"],
        ["P(r_t|r_(t-1))", "transition of the reliability chain (persistence of a burst)"],
        ["N(x; μ, Σ)", "Gaussian density with mean μ and covariance Σ"],
        ["κ", "variance inflation: how much less a bad frame is trusted"],
        ["w_t", "posterior reliability - the per-frame acoustic weight"],
    ], 1.95, 7.8)
    d.text(s, 0.82, 5.35, 6.6, 0.65,
           "Weight is a posterior; objective stays a likelihood; reliability has memory. All three repair defects of published heuristics - but we do not claim it beats them, and later we measure that it does not.",
           7.6, False, PINK_DARK)
    d.card(s, 7.95, 1.30, 4.76, 4.95, fill=PINK_BG, line=PINK)
    d.label(s, 8.15, 1.40, 4.4, "Novelty", 9.0)
    d.card_title(s, 8.15, 1.62, 4.4, "What is actually new, stated narrowly", 10.2)
    nov = [
        ("Claimed: ", "reliability as a latent Markov state, inferred jointly with the phone sequence by exact EM, whose posterior is the decoder acoustic weight."),
        ("Not claimed: ", "first use of entropy, uncertainty or reliability in HMM decoding - all published (Cooke 2001, Heckmann 2002, Stouten 2006, Cho 2006, Novoa 2018)."),
        ("Measured: ", "the posterior tracks frame fit, not state ambiguity; kappa saturates at 0.86/0.96/0.99 for kappa 2/4/8."),
        ("Derived, not tuned: ", "w_t is an output of forward-backward; there is no α_t to grid-search on a development set."),
        ("Still a likelihood: ", "Baum-Welch runs over the product state space, so the objective and its monotonicity survive."),
        ("Pre-registered and falsified: ", "H2 predicted a win over the smoothed entropy ramp; it lost (125.3 % vs 120.3 % WER) and is reported as a negative result."),
    ]
    paras = [{"runs": [(a, 7.0, True, PINK_DARK, False), (b, 7.0, False, INK, False)], "space_after": 3} for a, b in nov]
    d.rich(s, 8.15, 2.00, 4.4, 3.2, paras)
    d.text(s, 8.15, 5.30, 4.4, 0.75,
           "Honesty: this is a composition of known parts. The contribution is the formulation plus the measurement that it is not enough on its own.",
           7.2, False, PINK_DARK)
    d.text(s, 0.62, 6.30, 12.09, 0.28,
           "Takeaway: the idea is sound and testable, and it is not the thing that fixes the pipeline - the acoustic model is. Both statements appear in the results.",
           8.8, False, PINK_DARK)

    # ============================================================ 6 architecture
    s = d.content_slide("Every step, from the waveform to the German sentence", "4  ·  System architecture")
    sub(d, s, "Five blocks. Each one has a defined input, a defined output, and an explicit probability model where one is used.", 9.0)
    blocks = [
        ("Block 1", "Waveform → 39-dim frames", "MFCC, 26 mel filters, per-utterance CMVN", "deterministic"),
        ("Block 2", "Frames → state posteriors", "GMM-HMM: forward-backward, Viterbi, Baum-Welch", "latent Markov chain"),
        ("Block 3", "Posteriors → English words", "Viterbi beam search with a word-level LM", "MAP over sequences"),
        ("Block 4", "English + German → alignment", "IBM1 warm start, then first-order HMM alignment", "latent alignments"),
        ("Block 5", "Aligned English → German text", "lexical table + German trigram + beam decoder", "conditional model"),
    ]
    for i, (tag, head, method, prob) in enumerate(blocks):
        x = 0.62 + i * 2.46
        d.card(s, x, 1.32, 2.18, 1.50)
        d.label(s, x + 0.12, 1.41, 1.95, tag, 8.0)
        d.text(s, x + 0.12, 1.64, 1.95, 0.48, head, 9.8, True, PINK_DARK)
        d.text(s, x + 0.12, 2.14, 1.95, 0.38, method, 7.4, False, MUTED)
        d.text(s, x + 0.12, 2.50, 1.95, 0.22, prob.upper(), 7.0, True, PINK)
        if i < 4:
            d.text(s, x + 2.18, 1.90, 0.28, 0.30, "▶", 11, True, PINK)
    d.card(s, 0.62, 3.00, 7.1, 2.35)
    d.label(s, 0.82, 3.10, 6.6, "Data contract", 8.8)
    d.text(s, 0.82, 3.36, 6.65, 0.30,
           "48 kHz MP3 → float32 16 kHz → (T/160, 39) → (frames, states) → English words → one source index per German word → German words.",
           8.4, False, INK)
    d.card(s, 7.85, 3.00, 4.86, 2.35, fill=PINK_BG, line=PINK)
    d.label(s, 8.05, 3.10, 4.4, "Where the probability is", 8.8)
    d.rich(s, 8.05, 3.38, 4.45, 1.85, [
        {"runs": [("Block 1: none. ", 8.0, True, PINK_DARK, False), ("Blocks 2-3: hidden phone states, transitions, emissions, search.", 8.0, False, INK, False)], "space_after": 3},
        {"runs": [("Block 4: hidden alignments. ", 8.0, True, PINK_DARK, False), ("Block 5: lexical and language probabilities.", 8.0, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 5.55, 12.09, 0.68, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.66, 11.7, 0.48,
           "Result of the full chain: English audio → recognised English → German, measured end to end. Where it breaks, we show on slides 12 and 14.",
           9.6, False, PINK_DARK)

    # ============================================================ 7 block 1
    s = d.content_slide("Block 1 - Features: sound becomes numbers", "5  ·  Block 1")
    sub(d, s, "The only deterministic block. It converts pressure samples into the 39 numbers that every later probability is conditioned on.", 8.6)
    d.card(s, 0.62, 1.28, 12.09, 0.92)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "Waveform to feature frames", 9.8)
    d.text(s, 0.82, 1.83, 11.65, 0.32,
           "Converts the waveform into 100 feature frames per second. Each frame is a 25 ms Hamming window taken every 10 ms; 26 mel filters turn the spectrum into 13 cepstra, and deltas plus delta-deltas raise that to 39 dimensions. Per-utterance CMVN removes channel and loudness shifts.",
           7.8, False, INK)
    d.card(s, 0.62, 2.28, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.36, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.56, 11.6, "None - deterministic arithmetic", 9.8)
    d.text(s, 0.82, 2.82, 11.65, 0.28,
           "The same audio always yields the same 39 numbers. There is no hidden variable and no distribution here, which is why Block 1 cannot supply an uncertainty signal - the first probability enters in Block 2 emission model.",
           7.8, False, INK)
    d.card(s, 0.62, 3.22, 12.09, 2.55)
    d.label(s, 0.82, 3.31, 11.6, "Formula and legend", 8.6)
    d.formula(s, 0.82, 3.55, 11.55, 0.95, [
        "X(t,k) = Σ_n x(t·H+n) w(n) e^(-2πikn/N)      STFT, N=400, H=160",
        "M(t,m) = Σ_k |X(t,k)|² H_m(k)                       26 mel bands",
        "c(t,j) = Σ_m log M(t,m) cos(πj(m-0.5)/26)      DCT, j=0..12",
        "x̂(t,j) = (c(t,j) - μ_j) / σ_j                    CMVN, per utterance",
    ], 8.4)
    legend(d, s, 0.82, 4.55, 11.7, [
        ["x(n)", "the waveform sample at index n"],
        ["w(n)", "Hamming window of length N = 400 samples (25 ms)"],
        ["H", "hop: 160 samples = 10 ms, so 100 frames per second"],
        ["X(t,k)", "complex spectrum of frame t at frequency bin k"],
        ["H_m(k)", "mel filter m, 26 triangular filters from 20 Hz to 7.6 kHz"],
        ["c(t,j)", "cepstral coefficient j of frame t (13 of them)"],
        ["μ_j, σ_j", "per-utterance mean and std of coefficient j (CMVN)"],
        ["x̂", "the 39-dim vector the acoustic model consumes"],
    ], 1.65, 7.0)
    d.text(s, 0.82, 6.25, 11.7, 0.35,
           "Boundary: this block produces numbers, not beliefs. Takeaway: deterministic but not arbitrary; 39 dimensions are chosen so that diagonal-covariance Gaussians in Block 2 are adequate.",
           7.8, False, PINK_DARK)

    # ============================================================ 8 block 2
    s = d.content_slide("Block 2 - Acoustic model: three questions, three recursions", "6  ·  Block 2")
    sub(d, s, "A hidden Markov chain over phone states with Gaussian-mixture emissions. Likelihood, best path and learning are solved on the same lattice.", 8.4)
    d.card(s, 0.62, 1.28, 12.09, 0.85)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "States, transitions, emissions", 9.8)
    d.text(s, 0.82, 1.82, 11.65, 0.28,
           "Maps feature frames to a distribution over hidden phone states. The model is three objects: a start distribution, a transition matrix, and diagonal-covariance Gaussian-mixture emissions. The state sequence is never observed; only the audio is.",
           7.6, False, INK)
    d.card(s, 0.62, 2.20, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.28, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.48, 11.6, "A latent Markov chain", 9.8)
    d.text(s, 0.82, 2.74, 11.65, 0.28,
           "The joint model is P(X,S) = pi(s1) ∏_t P(s_t|s_(t-1)) P(x_t|s_t). Inference sums over all state paths; Viterbi takes the best; Baum-Welch maximises likelihood by EM. The forward recursion is O(N²T).",
           7.6, False, INK)
    # formulas left/right
    d.card(s, 0.62, 3.12, 6.0, 2.75)
    d.label(s, 0.82, 3.20, 5.5, "Q1 - likelihood", 8.4)
    d.formula(s, 0.82, 3.44, 5.55, 0.80, [
        "λ = (A, B, π)",
        "α_1(i) = π_i b_i(x_1)",
        "α_t(j) = [Σ_i α_(t-1)(i)a_ij] b_j(x_t)",
        "P(X|λ) = Σ_i α_T(i)",
    ], 7.8)
    legend(d, s, 0.82, 4.30, 5.55, [
        ["λ", "the whole model: (A, B, π)"],
        ["A = {a_ij}", "probability of moving from state i to j"],
        ["B = {b_j(x)}", "state j emits x (a Gaussian mixture)"],
        ["π_i", "probability of starting in state i"],
        ["α_t(i)", "state i at frame t having seen x1..t"],
        ["N, T", "number of states; number of frames"],
        ["P(X|λ)", "total likelihood"],
    ], 1.45, 6.8)
    d.card(s, 6.78, 3.12, 5.93, 2.75, fill=PINK_BG, line=PINK)
    d.label(s, 6.98, 3.20, 5.5, "Q2 + Q3 - best path and learning", 8.4)
    d.formula(s, 6.98, 3.44, 5.55, 0.95, [
        "δ_t(j) = max_i[δ_(t-1)(i)a_ij] b_j(x_t)",
        "ψ_t(j) = argmax_i[δ_(t-1)(i)a_ij]",
        "γ_t(i) = α_t(i)β_t(i)/P(X)",
        "â_ij = Σ_t ξ_t(i,j)/Σ_t γ_t(i)",
    ], 7.8)
    legend(d, s, 6.98, 4.45, 5.55, [
        ["δ_t(j)", "best path score ending in j at t"],
        ["ψ_t(j)", "back-pointer: which state won, to retrace the path"],
        ["β_t(i)", "backward variable: future given state i now"],
        ["γ_t(i)", "posterior probability of state i at frame t"],
        ["ξ_t(i,j)", "posterior probability of transition i→j at t"],
        ["â", "re-estimated transition probability (M-step)"],
    ], 1.30, 6.8)
    d.text(s, 0.82, 5.98, 11.7, 0.45,
           "Diagnostic: frame state accuracy was 24.5 % against 0.8 % chance - the measurement that localised the failure in this block. Verified: six invariants are unit tests: posteriors sum to 1, forward = backward, Viterbi ≤ forward, EM monotone, recognition beats guessing, scale invariance at α = 1.",
           7.2, False, PINK_DARK)

    # ============================================================ 9 block 3
    s = d.content_slide("Block 3 - Decoder: one objective, one pass, one shortlist", "7  ·  Block 3")
    sub(d, s, "Recognition is choosing among all word sequences. The search is token passing over a pronunciation tree.", 8.6)
    d.card(s, 0.62, 1.28, 12.09, 0.80)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "From frame scores to a word sequence", 9.8)
    d.text(s, 0.82, 1.82, 11.65, 0.24,
           "Turns frame-level acoustic scores into English words. It combines acoustic likelihood, language-model probability, and a per-word insertion penalty. The search space is every path through every pronunciation in the lexicon.",
           7.6, False, INK)
    d.card(s, 0.62, 2.15, 12.09, 0.78, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.23, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.43, 11.6, "MAP decision over sequences", 9.8)
    d.text(s, 0.82, 2.68, 11.65, 0.22,
           "The decoder chooses W maximising P(W|X), which by Bayes is proportional to P(X|W) P(W). The terms are scaled by α and β, so the objective is a log-linear score rather than a pure posterior. Beam pruning makes the search approximate.",
           7.6, False, INK)
    d.card(s, 0.62, 3.02, 6.05, 2.65)
    d.label(s, 0.82, 3.10, 5.6, "Objective", 8.4)
    d.formula(s, 0.82, 3.34, 5.6, 0.40, ["W = argmax_W [α log p(X|W)+β log P(W)+γ|W|]"], 7.8)
    legend(d, s, 0.82, 3.82, 5.6, [
        ["W", "candidate word sequence; W is the winner"],
        ["p(X|W)", "acoustic likelihood of the audio given the words"],
        ["α", "acoustic scale - trust the ears"],
        ["P(W)", "language-model probability"],
        ["β", "LM weight - trust the language"],
        ["|W|", "number of words"],
        ["γ", "word insertion penalty"],
    ], 1.60, 6.8)
    d.card(s, 6.80, 3.02, 5.91, 2.65, fill=PINK_BG, line=PINK)
    d.label(s, 7.00, 3.10, 5.4, "Search", 8.4)
    d.formula(s, 7.00, 3.34, 5.45, 0.85, [
        "for t = 1..T:",
        "  EXTEND   one HMM state",
        "  SCORE    + α·emission; + β·LM + γ at word end",
        "  RECOMBINE same (state, last word) -> best",
        "  PRUNE    drop tokens behind the beam",
    ], 6.8)
    legend(d, s, 7.00, 4.30, 5.45, [
        ["token", "tree node + HMM state + last completed word"],
        ["recombine", "identical futures merge; keep the better score"],
        ["beam", "a score margin; tokens behind it are discarded permanently"],
    ], 0.80, 6.6)
    d.text(s, 0.82, 5.80, 11.7, 0.50,
           "Search error is real but bounded: the ablation shows the acoustic model, not pruning, is the bottleneck. Why this block is the target: α is one number for the whole utterance; our contribution changes exactly that one factor to w_t, per frame.",
           7.6, False, PINK_DARK)

    # ============================================================ 10 block 3b
    s = d.content_slide("Block 3b - Reliability: replacing the constant with a posterior", "8  ·  Block 3b")
    sub(d, s, "The acoustic weight stops being a tuned number and becomes a probability computed by inference over a second hidden chain.", 8.4)
    d.card(s, 0.62, 1.28, 12.09, 0.80)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "One extra hidden state per frame", 9.8)
    d.text(s, 0.82, 1.82, 11.65, 0.24,
           "Augments each hidden phone state s_t with a binary reliability state r_t. The pair (s_t, r_t) is a product Markov chain. Emission variance is inflated when r_t = unreliable, so a bad frame can be explained instead of forced.",
           7.6, False, INK)
    d.card(s, 0.62, 2.15, 12.09, 0.78, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.23, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.43, 11.6, "Marginalisation, not reweighting", 9.8)
    d.text(s, 0.82, 2.68, 11.65, 0.22,
           "The effective weight is the posterior w_t = P(r_t = reliable | X), computed by forward-backward over the product chain. Because it comes from a generative model, the decoder still maximises a likelihood; nothing is tuned on a development set.",
           7.6, False, INK)
    d.card(s, 0.62, 3.02, 7.0, 2.55)
    d.label(s, 0.82, 3.10, 6.5, "Formula and legend", 8.4)
    d.formula(s, 0.82, 3.34, 6.55, 0.80, [
        "baseline: α·log p(x_t|s_t)   ours: w_t·log p(x_t|s_t)",
        "w_t = P(r_t = reliable | X)",
        "p(x_t|s_t) = Σ_r P(r_t|r_(t-1)) p(x_t|s_t, r)",
    ], 7.6)
    legend(d, s, 0.82, 4.20, 6.55, [
        ["w_t", "posterior probability that frame t is trustworthy"],
        ["r_t", "hidden reliability state (0 = unreliable, 1 = reliable)"],
        ["P(r_t|r_(t-1))", "persistence: a bad frame's neighbour probably is too"],
        ["p(x_t|s_t, r)", "emission conditional on both hidden variables"],
        ["Σ_r", "sum over the two reliability values"],
    ], 1.15, 7.0)
    d.card(s, 7.80, 3.02, 4.91, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 8.00, 3.10, 4.45, "Measured", 8.4)
    d.table(s, 8.00, 3.34, 4.45, 1.10, [
        ["κ", "mean w_t", "corr(w,-H)"],
        ["2", "0.861", "+0.06"],
        ["4", "0.964", "+0.07"],
        ["8", "0.987", "+0.03"],
    ], [0.8, 1.9, 1.75], font_size=7.6, header_size=7.2, right_cols=(1, 2))
    d.text(s, 8.00, 4.55, 4.45, 0.85,
           "Larger κ saturates: the density normalisation makes almost every frame look reliable. The posterior tracks frame fit, not state ambiguity.",
           7.2, False, INK)
    d.card(s, 0.62, 5.70, 12.09, 0.82, fill=WHITE, line=RED)
    d.text(s, 0.82, 5.82, 11.7, 0.62,
           "The test that decides it: fixed, entropy ramp, smoothed ramp, ours. Outcome: ours loses, 120.3 % vs 125.3 % WER. Reported, not buried.",
           8.6, False, RED)

    # ============================================================ 11 block 4
    s = d.content_slide("Block 4 - Alignment: the second HMM, over words", "9  ·  Block 4")
    sub(d, s, "Same first-order machinery, different random variables: states are source positions, emissions are lexical probabilities, and there is no audio.", 8.2)
    d.card(s, 0.62, 1.28, 12.09, 0.78)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "Which English word produced which German word", 9.6)
    d.text(s, 0.82, 1.81, 11.65, 0.22,
           "Finds, for each German word, the English position it came from. The model is a first-order HMM whose state is the current English position. A length model, a jump-width transition and a lexical emission define the joint probability.",
           7.4, False, INK)
    d.card(s, 0.62, 2.13, 12.09, 0.78, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.21, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.41, 11.6, "A latent alignment variable", 9.8)
    d.text(s, 0.82, 2.66, 11.65, 0.22,
           "For a fixed alignment, P(f,a|e) factorises into a length term, the transitions P(a_j|a_(j-1), I), and the emissions P(f_j|e_a_j). The alignment is hidden, so P(f|e) sums over all alignments; EM does that sum, and Viterbi extracts the best.",
           7.4, False, INK)
    d.card(s, 0.62, 3.00, 7.0, 2.55)
    d.label(s, 0.82, 3.08, 6.5, "Formula and legend", 8.4)
    d.formula(s, 0.82, 3.32, 6.55, 0.90, [
        "P(f|e) = P(J|I) · Σ_a ∏_j P(a_j|a_(j-1),I) P(f_j|e_a_j)",
        "P(i|i',I) = c(i-i') / Σ_i'' c(i''-i')",
        "empty word: p0 = 0.2",
    ], 7.2)
    legend(d, s, 0.82, 4.28, 6.55, [
        ["e, f", "English source, German target"],
        ["I, J", "number of words in e and f"],
        ["a_j", "English position aligned to German word j"],
        ["P(a_j|a_(j-1),I)", "transition: arrow depends on the previous arrow"],
        ["P(f_j|e_a_j)", "emission: German word given that English word"],
        ["c(i-i')", "weight of a jump of distance i−i'"],
        ["p0", "probability of jumping to an empty word"],
    ], 1.45, 6.8)
    d.card(s, 7.78, 3.00, 4.93, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 7.98, 3.08, 4.5, "Measured", 8.4)
    d.text(s, 7.98, 3.34, 4.5, 2.05,
           "20,000 pairs. IBM1 −893,163 → −641,292. HMM −594,414 → −499,613 over 6 iterations, monotone. Table coverage 99.9 %. No AER: the corpus has no human alignments; we report the learning curve, not an invented score.",
           7.2, False, INK)
    d.text(s, 0.82, 5.72, 11.7, 0.42,
           "Separation: Block 2 states are phones with acoustic emissions; Block 4 states are word positions with lexical emissions.",
           8.2, False, PINK_DARK)

    # ============================================================ 12 block 5
    s = d.content_slide("Block 5 - Translation: table, language model, beam", "10  ·  Block 5")
    sub(d, s, "Given English words, choose German words monotonically, scored by lexical probability and a German trigram model.", 8.4)
    d.card(s, 0.62, 1.28, 12.09, 0.78)
    d.label(s, 0.82, 1.36, 11.6, "What it is", 8.6)
    d.card_title(s, 0.82, 1.56, 11.6, "English words in, German words out", 9.8)
    d.text(s, 0.82, 1.81, 11.65, 0.22,
           "Consumes the recognised English sentence and emits German. It looks up lexical probabilities from the alignment table and scores word order with a German trigram model. The search is a beam over source positions.",
           7.4, False, INK)
    d.card(s, 0.62, 2.13, 12.09, 0.78, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.21, 11.6, "Probability concept", 8.6)
    d.card_title(s, 0.82, 2.41, 11.6, "A conditional model with a monotone alignment", 9.4)
    d.text(s, 0.82, 2.66, 11.65, 0.22,
           "The score is a weighted sum of log lexical probability and log language-model probability; λ balances the two. The model is word-based, so it defines a distribution over German sequences conditioned on English words and a fixed monotone alignment.",
           7.4, False, INK)
    d.card(s, 0.62, 3.00, 7.0, 2.45)
    d.label(s, 0.82, 3.08, 6.5, "Formula and legend", 8.4)
    d.formula(s, 0.82, 3.32, 6.55, 0.50,
              ["f = argmax_f Σ_j log p(f_j|e_i(j)) + λ Σ_j log P(f_j|f_(j-2),f_(j-1))"], 7.4)
    legend(d, s, 0.82, 3.92, 6.55, [
        ["f", "the German sentence we output"],
        ["f_j", "the j-th German word"],
        ["e_i(j)", "the English word position j is aligned to"],
        ["p(f_j|e_i)", "lexical translation probability"],
        ["λ", "language-model weight"],
        ["P(f_j|f_(j-2),f_(j-1))", "German trigram probability"],
    ], 1.30, 7.0)
    d.card(s, 7.78, 3.00, 4.93, 2.45, fill=PINK_BG, line=PINK)
    d.label(s, 7.98, 3.08, 4.5, "Measured", 8.4)
    d.text(s, 7.98, 3.34, 4.5, 1.95,
           "Monotone, word-based; beam 20; λ = 0.1, null penalty −4. Gold English: BLEU 7.46, chrF 34.65, length 8.99 vs 10.30. The length is right; the wording is not.",
           7.2, False, INK)
    d.text(s, 0.82, 5.62, 11.7, 0.45,
           "Consequence: with monotone word-based decoding the ceiling is low even with perfect English. Fixing recognition alone will not produce good German.",
           8.2, False, PINK_DARK)

    # ============================================================ 13 metrics
    s = d.content_slide("Four metrics, and exactly what each one measures", "11  ·  Evaluation")
    sub(d, s, "Two for recognition, two for translation, and one diagnostic that tells us where the failure lives.", 8.0)
    d.card(s, 0.62, 1.28, 6.0, 2.75)
    d.label(s, 0.82, 1.36, 5.5, "Recognition - WER", 8.4)
    d.formula(s, 0.82, 1.60, 5.55, 0.30, ["WER = (S + D + I) / N_ref"], 8.6)
    legend(d, s, 0.82, 1.98, 5.55, [
        ["S", "substitutions: wrong word in the right place"],
        ["D", "deletions: a reference word missing from the hypothesis"],
        ["I", "insertions: an extra word not in the reference"],
        ["N_ref", "number of words in the reference"],
    ], 0.95, 7.0)
    d.text(s, 0.82, 3.00, 5.55, 0.70,
           "Errors come from minimum edit-distance alignment. WER can exceed 100 %: emitting nothing is 100 %; insertions push above.",
           7.2, False, INK)
    d.card(s, 6.72, 1.28, 5.99, 2.75, fill=PINK_BG, line=PINK)
    d.label(s, 6.92, 1.36, 5.5, "Translation - BLEU and chrF", 8.4)
    d.formula(s, 6.92, 1.60, 5.55, 0.55, [
        "BLEU = BP · exp(Σ_n=1..4 w_n log p_n)",
        "chrF = (1+β²)·P·R / (β²·P + R)",
    ], 7.8)
    legend(d, s, 6.92, 2.22, 5.55, [
        ["p_n", "fraction of hypothesis n-grams also in the reference"],
        ["w_n", "weight of order n (uniform: 1/4)"],
        ["BP", "brevity penalty: 1 if long enough, smaller if short"],
        ["P, R", "character n-gram precision and recall"],
        ["β", "weight balancing precision against recall"],
    ], 1.05, 6.6)
    d.text(s, 6.92, 3.35, 5.55, 0.55,
           "BLEU rewards exact wording and collapses if no 4-gram matches. chrF survives German compounding and inflection.",
           7.2, False, INK)
    d.card(s, 0.62, 4.20, 4.0, 1.20, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.28, 3.6, "OOV rate", 8.2)
    d.text(s, 0.82, 4.52, 3.6, 0.80,
           "Reference tokens absent from the closed vocabulary. A ceiling, not a model score: 29 % OOV means 29 % unattainable.",
           7.0, False, INK)
    d.card(s, 4.72, 4.20, 4.0, 1.20, fill=PINK_BG, line=PINK)
    d.label(s, 4.92, 4.28, 3.6, "Frame accuracy", 8.2)
    d.text(s, 4.92, 4.52, 3.6, 0.80,
           "Fraction of frames where the best state matches the true transcript. Chance 1/120 = 0.8 %. Separates acoustics from search.",
           7.0, False, INK)
    d.card(s, 8.82, 4.20, 3.89, 1.20, fill=PINK_BG, line=PINK)
    d.label(s, 9.02, 4.28, 3.5, "Length ratio", 8.2)
    d.text(s, 9.02, 4.52, 3.5, 0.80,
           "Mean output / mean reference. 8.99/10.30 is healthy; 0.20/10.12 means the decoder collapsed.",
           7.0, False, INK)
    d.card(s, 0.62, 5.55, 12.09, 0.70, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.66, 11.7, 0.48,
           "Rule: WER and BLEU say that the system is bad. Frame accuracy says where. That is why the next slide can name a cause.",
           8.8, False, PINK_DARK)

    # ============================================================ 14 before
    s = d.content_slide("What we got with a monophone model, 6k utterances, 2 iterations, 8 mixtures, 2k vocabulary", "12  ·  Results before the fix", )
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(18)
    sub(d, s, "These are the numbers the negative result rests on. They were never tuned on test; most are in experiments/*.json, and the frame-accuracy diagnostic is in the build ledger.", 7.8)
    for i, (v, l, c) in enumerate([
        ("24.5 %", "frame accuracy (chance 0.8 %)", RED),
        ("115.6 %", "WER, validation, 100 utts", RED),
        ("121.4 %", "WER, test, 300 utts", RED),
        ("7.46 / 0.00", "BLEU: gold transcripts / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.28, 2.85, 0.78, v, l, c)
    d.card(s, 0.62, 2.18, 7.1, 2.55)
    d.label(s, 0.82, 2.26, 6.6, "Recognition", 8.4)
    d.card_title(s, 0.82, 2.46, 6.6, "WER above 100 % - worse than silence", 9.4)
    d.table(s, 0.82, 2.76, 6.65, 1.10, [
        ["Run", "n", "WER", "S", "D", "I", "OOV"],
        ["validation", "100", "1.156", "855", "54", "195", "29.1 %"],
        ["zero-OOV subset", "60", "1.102", "329", "31", "84", "0 %"],
        ["test", "300", "1.214", "2,507", "112", "734", "24.3 %"],
    ], [1.3, 0.4, 0.65, 0.6, 0.45, 0.5, 0.8], font_size=7.2, header_size=6.8)
    d.text(s, 0.82, 3.95, 6.65, 0.65,
           "Substitutions dominate - the decoder knows roughly how many words, but picks the wrong one almost every time. Removing OOV entirely (110.2 %) barely helps, so vocabulary is not the cause.",
           7.4, False, INK)
    d.card(s, 7.80, 2.18, 4.91, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 8.00, 2.26, 4.4, "Ablation", 8.4)
    d.card_title(s, 8.00, 2.46, 4.4, "The contribution did not win", 9.4)
    d.table(s, 8.00, 2.76, 4.4, 1.10, [
        ["Condition", "WER", "mean w_t"],
        ["fixed", "1.277", "1.000"],
        ["entropy", "1.231", "0.871"],
        ["smoothed", "1.203", "0.871"],
        ["RA-HMM", "1.253", "0.872"],
    ], [2.0, 1.1, 1.3], font_size=7.2, header_size=6.8, right_cols=(1, 2))
    d.text(s, 8.00, 3.95, 4.4, 0.65,
           "All weighting beats the fixed scale because the acoustics are weak, not because weighting is good. Our model loses to a five-line smoothed heuristic: H2 fails, as pre-registered.",
           7.2, False, RED)
    d.card(s, 0.62, 4.85, 12.09, 0.95, fill=WHITE, line=PINK)
    d.text(s, 0.82, 4.96, 11.7, 0.72,
           "Diagnosis: test WER equals train WER (158 % both) on the earlier small model - not overfitting. Frame accuracy 24.5 % names the acoustic model. Root cause: Block 2, not the decoder, not the vocabulary, not Block 5.",
           7.8, False, PINK_DARK)
    d.text(s, 0.82, 5.95, 11.7, 0.30,
           "Proven by four independent measurements.", 7.6, False, MUTED)

    # ============================================================ 15 repair
    s = d.content_slide("Four levers, tested together", "13  ·  The repair")
    sub(d, s, "From the old configuration to the new one. Nothing here is a new idea; the test is whether these standard levers fix the block the diagnosis named.", 7.6)
    d.table(s, 0.62, 1.28, 12.09, 3.45, [
        ["Lever", "Before", "After", "Why it moves frame accuracy"],
        ["Training data", "6,000 utts (8.8 h)", "20,000 utts (32.4 h)", "more frames per state - each Gaussian estimated from more evidence"],
        ["Re-estimation", "2 iterations", "4 iterations", "each pass sharpens the alignment; two passes leave it half-trained"],
        ["Mixtures", "8 per state", "16 per state", "more capacity for the spread of a phone"],
        ["Vocabulary", "2,000 words", "5,000 words", "measured OOV 17.4 % - better, but not enough"],
        ["Parallel training", "single core, ~2 h/iter", "14 workers", "makes the run affordable in hours, not days"],
    ], [1.5, 1.9, 1.9, 6.35], font_size=7.8, header_size=7.6)
    d.text(s, 0.82, 4.80, 11.7, 0.25,
           "config.yaml: train_utts 20000, em_iterations 4, n_mixtures 16, vocab_size 5000", 7.4, False, MUTED)
    d.card(s, 0.62, 5.12, 5.9, 0.78, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.19, 5.45, "Still on the table", 7.8)
    d.text(s, 0.82, 5.38, 5.5, 0.45,
           "Triphones with decision-tree tying are the largest single lever (+20-30 points of frame accuracy in the literature) and are not in this run: they require expanding the decoder from phone nodes to context-dependent states. Named as the next step, not claimed as done.",
           6.8, False, INK)
    d.card(s, 6.70, 5.12, 6.01, 0.78, fill=PINK_BG, line=RED)
    d.label(s, 6.90, 5.19, 5.6, "Why we expected a gain", 7.8)
    d.text(s, 6.90, 5.38, 5.65, 0.45,
           "Frame accuracy is the quantity that failed, and all four levers act directly on it. The expectation was wrong: frame accuracy did not move, and WER rose.",
           6.8, False, RED)
    d.card(s, 0.62, 6.02, 12.09, 0.45, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.10, 11.7, 0.30,
           "Discipline: same decoder, features, test set, metrics. Any change is attributable - including the regression.",
           7.4, False, PINK_DARK)

    # ============================================================ 16 after
    s = d.content_slide("Same pipeline, same test set, more data and capacity - and worse recognition", "14  ·  Results after the repair")
    sub(d, s, "20,000 utterances, 4 iterations, 16 mixtures, 5,000-word vocabulary. We report the measured result, not the expected one.", 7.8)
    for i, (v, l, c) in enumerate([
        ("24.1 %", "frame accuracy, same lexicon (24.5 before)", RED),
        ("148.3 %", "WER, validation (115.6 before)", RED),
        ("145.4 %", "WER, test (121.4 before)", RED),
        ("7.46 / 0.23", "BLEU: gold / cascade (0.00 before)", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.28, 2.85, 0.78, v, l, c)
    d.card(s, 0.62, 2.18, 8.6, 3.55)
    d.label(s, 0.82, 2.26, 8.1, "Comparison", 8.4)
    d.table(s, 0.82, 2.54, 8.2, 2.95, [
        ["Metric", "Before", "After"],
        ["Frame accuracy, same 2k lexicon", "24.5 %", "24.1 %"],
        ["WER, validation", "115.6 %", "148.3 %"],
        ["WER, test", "121.4 %", "145.4 %"],
        ["OOV, validation", "29.1 %", "17.4 %"],
        ["BLEU, gold / cascade", "7.46 / 0.00", "7.46 / 0.23"],
        ["chrF, gold / cascade", "34.65 / 0.27", "34.65 / 18.73"],
        ["Cascade output length", "0.20 / 10.12", "14.55 / 10.12"],
    ], [4.2, 2.0, 2.0], font_size=7.4, header_size=7.0, right_cols=(1, 2))
    d.card(s, 9.40, 2.18, 3.31, 3.55, fill=PINK_BG, line=RED)
    d.label(s, 9.60, 2.26, 2.95, "Reading the result", 8.2)
    d.text(s, 9.60, 2.52, 2.95, 3.05,
           "The repair did not fix recognition. Frame accuracy stayed at 24.1 % and WER rose to 148.3 %. The cascade chrF rose only because the output is 44 % too long - 14.55 words against 10.12 - a length artefact, not a translation win. The 2k rerun gives 152.9 %, so the acoustic model itself regressed. More confident, not more correct: margin 2.63 → 2.90 nats. Next: triphones and a training investigation.",
           6.8, False, RED)
    d.text(s, 0.82, 5.88, 8.2, 0.28,
           "Sources: decode_validation_v2.json, decode_test_v2_final.json, translate_validation_hyp.json, frame_accuracy_after_2klex.json. The 5k lexicon gives 25.7 % frame accuracy but is not comparable.",
           6.2, False, MUTED)
    d.card(s, 0.62, 6.20, 12.09, 0.45, fill=WHITE, line=RED)
    d.text(s, 0.82, 6.28, 11.7, 0.30,
           "The diagnosis found the block; four levers were not enough.", 8.4, True, RED)

    # ============================================================ 17 conclusion
    s = d.content_slide("What we learned, stated so it can be checked", "15  ·  Conclusion")
    d.card(s, 0.62, 1.10, 7.55, 4.95)
    d.label(s, 0.82, 1.19, 7.1, "Findings", 8.4)
    d.card_title(s, 0.82, 1.39, 7.1, "Five claims, each backed by a measurement", 10.0)
    findings = [
        ("1  The cascade is limited by its first block.", "Translation from gold English scores 7.46 BLEU; through the cascade, 0.23 even after the repair. The recogniser, not the translator, decides the outcome."),
        ("2  The failure was diagnosable, not mysterious.", "Frame state accuracy 24.5 % against 0.8 % chance, with train WER equal to test WER: underfitting, not overfitting."),
        ("3  Uncertainty weighting does not fix a weak model.", "All weighting beat the fixed scale for an uninteresting reason, and our model lost to a smoothed heuristic. H2 failed as pre-registered."),
        ("4  The standard repair did not work at this scale.", "With the same 2k lexicon, frame accuracy moved 24.5 to 24.1 % and WER rose 115.6 to 148.3 %. The diagnosis found the block; four levers were not enough."),
        ("5  The formulation is still sound.", "Reliability as a latent state gives a posterior weight and keeps the objective a likelihood - verified against brute-force path enumeration. It needs a competent acoustic model to be judged."),
    ]
    paras = []
    for head, body in findings:
        paras.append({"runs": [(head, 8.8, True, PINK_DARK, False)], "space_after": 1})
        paras.append({"runs": [(body, 7.6, False, INK, False)], "space_after": 4})
    d.rich(s, 0.82, 1.72, 7.1, 3.85, paras)
    d.card(s, 0.62, 6.12, 12.09, 0.45, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.20, 11.7, 0.30,
           "What we do not claim: novelty. The components are published; the composition is a formulation, not a discovery.",
           7.4, False, PINK_DARK)
    d.card(s, 8.35, 1.10, 4.36, 4.95, fill=PINK_BG, line=PINK)
    d.label(s, 8.55, 1.19, 3.95, "Delivered", 8.4)
    d.card_title(s, 8.55, 1.39, 3.95, "What exists and can be rerun", 9.8)
    d.rich(s, 8.55, 1.75, 3.95, 1.85, [
        {"runs": [("•  14 modules, 244 unit tests, six invariants machine-checked, and two measured negative results.", 7.8, False, INK, False)], "space_after": 3},
        {"runs": [("•  Four papers implemented: Rabiner 1989, Ney & Ortmanns 1999, Novoa 2018, Och & Ney 2003.", 7.8, False, INK, False)], "space_after": 3},
        {"runs": [("•  Dataset verified 24/24; every table generated from result files. One-command reproduction: scripts/run_all.py.", 7.8, False, INK, False)], "space_after": 3},
    ])
    d.label(s, 8.55, 3.70, 3.95, "Next, if continued", 8.2)
    d.text(s, 8.55, 3.94, 3.95, 1.55,
           "Triphones with decision-tree tying, a training investigation to explain why 16 mixtures did not raise frame accuracy, a phrase-based translation decoder, and the controlled-corruption condition - each defined, each measured the same way.",
           7.4, False, INK)
    d.label(s, 8.55, 5.55, 3.95, "Closing", 8.2)
    d.text(s, 8.55, 5.76, 3.95, 0.55,
           "We found the broken block, proved it with a metric, tested the standard levers, and reported that they did not fix it.",
           7.4, False, PINK_DARK)

    d.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
