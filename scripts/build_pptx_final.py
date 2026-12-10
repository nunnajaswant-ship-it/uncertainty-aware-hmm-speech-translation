"""Build the 17-slide review deck with 14 pt body text in the GreenGhost template.

Main slide titles keep their template size. Body paragraphs and bullets are 14 pt.
Tables and symbol legends are 10.5-11 pt because a 7-row legend cannot be set at
14 pt without leaving the slide. The "HOW IT IS APPLIED" panels are removed.

Usage
    python scripts/build_pptx_final.py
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

BODY = 14
SMALL = 10.5


def sub(d: Deck, s, text: str) -> None:
    d.text(s, 0.62, 1.00, 12.09, 0.36, text, 12, False, MUTED)


def legend(d: Deck, s, x, y, w, rows, h) -> None:
    d.table(s, x, y, w, h, [["Symbol", "Meaning"]] + rows,
            [max(1.4, w * 0.20), max(2.5, w * 0.80)], font_size=10.2, header_size=9.8)


def build() -> Path:
    d = Deck(TEMPLATE)
    d.keep_title()
    d.delete_other_slides()

    # 2 index
    s = d.content_slide("What this presentation covers", "Index")
    cols = [
        ("Part A", "The problem and the plan", [
            "1  Problem statement",
            "2  Dataset and what we measured",
            "3  Proposed solution and novelty",
            "4  System architecture",
        ]),
        ("Part B", "Each block, with its probability model", [
            "5  Features: MFCC",
            "6  Acoustic model: GMM-HMM",
            "7  Decoder: objective and search",
            "8  Reliability state",
            "9  Alignment HMM",
            "10  Translation decoder",
        ]),
        ("Part C", "Measurement and honesty", [
            "11  Evaluation metrics",
            "12  Results before",
            "13  The repair",
            "14  Results after",
            "15  Conclusion",
        ]),
    ]
    for i, (tag, head, items) in enumerate(cols):
        x = 0.62 + i * 4.0
        d.card(s, x, 1.12, 3.75, 4.62)
        d.label(s, x + 0.2, 1.26, 3.3, tag, 11)
        d.card_title(s, x + 0.2, 1.52, 3.35, head, 14)
        paras = [{"runs": [(t, BODY, False, INK, False)], "space_after": 8} for t in items]
        d.rich(s, x + 0.2, 2.18, 3.35, 3.25, paras)
    d.card(s, 0.62, 5.95, 12.09, 0.65, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.05, 11.7, 0.45,
           "Every formula has a legend; every number comes from a result file.", BODY, False, PINK_DARK)

    # 3 problem
    s = d.content_slide("Frame reliability is a heuristic, not a state", "1  ·  Problem statement")
    sub(d, s, "One modelling choice decides how much every frame of speech is trusted.")
    d.card(s, 0.62, 1.38, 12.09, 1.20, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 1.47, 11.6, "The problem", 11)
    d.text(s, 0.82, 1.71, 11.65, 0.78,
           "HMM decoding applies one fixed acoustic scale to every frame, so a clear frame and a frame buried under a cough contribute equally. The recogniser is the first stage; a frame it misreads cannot be recovered in German. Can reliability be inferred inside the HMM itself?",
           BODY, False, INK)
    d.text(s, 0.62, 2.70, 6.6, 0.25, "ONE UTTERANCE, 28 FRAMES, 5-FRAME BURST", 10.5, True, PINK)
    for i in range(28):
        x = 0.65 + i * 0.22
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.00), Inches(0.18), Inches(0.30))
        shp.fill.solid(); shp.fill.fore_color.rgb = PINK if 13 <= i <= 17 else PINK_BG
        shp.line.color.rgb = PINK_LIGHT; shp.line.width = Pt(0.5)
        try: shp.shadow.inherit = False
        except Exception: pass
    d.text(s, 0.65, 3.36, 5.5, 0.25, "noise burst: 5 consecutive frames", 10.5, True, PINK)
    d.text(s, 5.8, 3.02, 2.0, 0.24, "fixed alpha", 10.5, True, PINK_DARK)
    d.text(s, 5.8, 3.28, 2.0, 0.24, "w_t inferred", 10.5, True, PINK_DARK)
    gaps = [
        ("GAP 1", "Objective stops being a probability",
         "W = argmax_W [α_t log p(X|W) + β log P(W)]",
         "Outside the model, the score is no longer a likelihood; the MAP guarantee is lost."),
        ("GAP 2", "Reliability is circular or unvalidated",
         None,
         "Entropy reads from the posteriors being corrected; imported masks fail silently."),
        ("GAP 3", "Temporal structure is absent",
         None,
         "A burst lasts tens of frames, but per-frame statistics treat each frame alone."),
    ]
    for i, (tag, head, formula, body) in enumerate(gaps):
        x = 0.62 + i * 4.0
        d.card(s, x, 3.70, 3.75, 2.05)
        d.label(s, x + 0.16, 3.79, 3.4, tag, 10.5)
        d.card_title(s, x + 0.16, 4.02, 3.45, head, 14)
        y = 4.55
        if formula:
            d.formula(s, x + 0.16, y, 3.45, 0.55, [formula], 11.5)
            y = 5.15
        d.text(s, x + 0.16, y, 3.45, 0.55, body, 14, False, INK)
    d.card(s, 0.62, 5.90, 12.09, 0.65, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.00, 11.7, 0.45,
           "Question: can frame reliability be a state of the model, not a number beside it?", BODY, False, PINK_DARK)

    # 4 dataset
    s = d.content_slide("CoVoST 2 en_de: what is actually on disk", "2  ·  Dataset")
    sub(d, s, "Every number measured by our own scripts, not taken on trust.")
    d.card(s, 0.62, 1.38, 6.7, 2.65)
    d.label(s, 0.82, 1.47, 6.2, "Splits", 10.5)
    d.table(s, 0.82, 1.72, 6.3, 1.20, [
        ["Split", "Utts", "Audio", "Speakers", "Mean clip"],
        ["train", "289,430", "430.1 h", "10,049", "5.35 s"],
        ["validation", "15,531", "26.1 h", "4,373", "6.06 s"],
        ["test", "15,531", "24.7 h", "9,472", "5.72 s"],
    ], [1.1, 1.2, 1.0, 1.2, 1.1], font_size=10.0, header_size=9.5, right_cols=(1, 2, 3, 4))
    d.text(s, 0.82, 3.02, 6.3, 0.55,
           "Speaker-disjoint: zero shared speakers and clip ids. One training speaker contributes 6,577 utterances (2.3 %).",
           14, False, INK)
    d.text(s, 0.82, 3.62, 6.2, 0.25, "24/24 integrity checks passed", 10.5, False, MUTED)
    d.card(s, 7.55, 1.38, 5.16, 2.65, fill=PINK_BG, line=PINK)
    d.label(s, 7.75, 1.47, 4.7, "Acoustic", 10.5)
    d.text(s, 7.75, 1.78, 4.75, 1.85,
           "64 kbps mono MP3 at 48 kHz, resampled to 16 kHz.\n"
           "Spectral flatness 0.015 - tonal speech.\n"
           "Test is 2.6 dB quieter and 12 % slower: CMVN mandatory.\n"
           "About 30 % of frames are non-speech.", 14, False, INK)
    d.card(s, 0.62, 4.18, 6.7, 1.75)
    d.label(s, 0.82, 4.27, 6.2, "Duration", 10.5)
    buckets = [("3-6 s", 56.8), ("6-10 s", 37.0), ("0-3 s", 5.1), ("10-20 s", 1.1), (">20 s", 0.0)]
    for i, (lab, val) in enumerate(buckets):
        y = 4.58 + i * 0.24
        d.text(s, 0.82, y, 0.8, 0.20, lab, 10.0, False, INK)
        track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.55), Inches(y + 0.03), Inches(3.5), Inches(0.12))
        track.fill.solid(); track.fill.fore_color.rgb = PINK_BG; track.line.color.rgb = PINK_LIGHT; track.line.width = Pt(0.4)
        try: track.shadow.inherit = False
        except Exception: pass
        if val > 0:
            fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.55), Inches(y + 0.03),
                                      Inches(max(0.03, 3.5 * val / 56.8)), Inches(0.12))
            fill.fill.solid(); fill.fill.fore_color.rgb = PINK if val > 10 else PINK_LIGHT
            fill.line.fill.background()
            try: fill.shadow.inherit = False
            except Exception: pass
        d.text(s, 5.15, y, 0.7, 0.20, f"{val:.1f}%", 10.0, True, PINK_DARK)
    d.text(s, 0.82, 5.70, 6.3, 0.22,
           "3,000-clip sample: median 5.3-5.8 s, p95 8.3-9.7 s.", 9.5, False, MUTED)
    d.card(s, 7.55, 4.18, 5.16, 1.75, fill=PINK_BG, line=PINK)
    d.label(s, 7.75, 4.27, 4.7, "Text", 10.5)
    d.text(s, 7.75, 4.58, 4.75, 1.20,
           "3.2 % of English tokens are OOV (British spellings, neologisms).\n"
           "German is 1.08x longer; alignment is not stretched.\n"
           "Two degenerate rows of 320,492.", 14, False, INK)
    d.card(s, 0.62, 6.05, 12.09, 0.50, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.14, 11.7, 0.32,
           "The corpus is clean and speaker-disjoint, so any failure is ours.", BODY, False, PINK_DARK)

    # 5 solution
    s = d.content_slide("Make reliability a hidden state, not a dial", "3  ·  Proposed solution and novelty")
    sub(d, s, "The hidden state becomes a pair; its posterior becomes the weight.")
    d.card(s, 0.62, 1.38, 7.1, 2.20)
    d.label(s, 0.82, 1.47, 6.6, "Model", 10.5)
    d.formula(s, 0.82, 1.74, 6.7, 1.15, [
        "P(x_t|s_t) = Σ_r P(r_t|r_(t-1)) P(x_t|s_t,r_t)",
        "reliable: N(x; μ_s, Σ_s)",
        "unreliable: N(x; μ_s, κΣ_s), κ > 1",
        "w_t = P(r_t = reliable | X)",
    ], 12.2)
    header = ["x_t", "s_t", "r_t", "κ", "w_t"]
    d.text(s, 0.82, 2.98, 6.6, 0.45,
           "x_t frame · s_t phone state · r_t reliability · κ variance inflation · w_t posterior",
           10.5, False, MUTED)
    d.card(s, 0.62, 3.68, 7.1, 2.55)
    d.label(s, 0.82, 3.77, 6.6, "Legend", 10.5)
    legend(d, s, 0.82, 4.02, 6.65, [
        ["x_t", "39-dim feature vector at frame t"],
        ["s_t", "hidden phone state"],
        ["r_t", "hidden reliability state"],
        ["P(r_t|r_(t-1))", "reliability persistence"],
        ["N(x; μ, Σ)", "Gaussian density"],
        ["κ", "variance inflation"],
        ["w_t", "posterior acoustic weight"],
    ], 2.05)
    d.card(s, 7.95, 1.38, 4.76, 4.85, fill=PINK_BG, line=PINK)
    d.label(s, 8.15, 1.47, 4.4, "Novelty", 10.5)
    d.card_title(s, 8.15, 1.74, 4.4, "What is actually new", 14)
    d.rich(s, 8.15, 2.10, 4.4, 3.05, [
        {"runs": [("Claimed: ", 14, True, PINK_DARK, False), ("reliability as a latent state, joint EM, posterior weight.", 14, False, INK, False)], "space_after": 6},
        {"runs": [("Not claimed: ", 14, True, PINK_DARK, False), ("first use of entropy or uncertainty - all published.", 14, False, INK, False)], "space_after": 6},
        {"runs": [("Derived: ", 14, True, PINK_DARK, False), ("no α_t grid search; the objective stays a likelihood.", 14, False, INK, False)], "space_after": 6},
        {"runs": [("Falsified: ", 14, True, PINK_DARK, False), ("H2 lost to the smoothed ramp, 125.3 vs 120.3 WER.", 14, False, INK, False)], "space_after": 6},
    ])
    d.text(s, 8.15, 5.25, 4.4, 0.75,
           "A composition of known parts. The contribution is the formulation plus the measurement that it is not enough.",
           14, False, PINK_DARK)
    d.text(s, 0.62, 6.28, 12.09, 0.30,
           "Takeaway: the idea is sound and testable; it is not what fixes the pipeline.", BODY, False, PINK_DARK)

    # 6 architecture
    s = d.content_slide("Every step, from the waveform to the German sentence", "4  ·  System architecture")
    sub(d, s, "Five blocks, each with a defined input and output.")
    blocks = [
        ("Block 1", "Waveform → frames", "MFCC + CMVN", "deterministic"),
        ("Block 2", "Frames → states", "GMM-HMM", "latent Markov"),
        ("Block 3", "States → English", "beam search + LM", "MAP"),
        ("Block 4", "Words → alignment", "IBM1 + HMM", "latent alignments"),
        ("Block 5", "English → German", "table + trigram", "conditional"),
    ]
    for i, (tag, head, method, prob) in enumerate(blocks):
        x = 0.62 + i * 2.46
        d.card(s, x, 1.38, 2.18, 1.55)
        d.label(s, x + 0.12, 1.47, 1.95, tag, 9.5)
        d.text(s, x + 0.12, 1.72, 1.95, 0.45, head, 14, True, PINK_DARK)
        d.text(s, x + 0.12, 2.22, 1.95, 0.35, method, 11, False, MUTED)
        d.text(s, x + 0.12, 2.55, 1.95, 0.22, prob.upper(), 9.5, True, PINK)
        if i < 4:
            d.text(s, x + 2.18, 2.00, 0.28, 0.30, "▶", 12, True, PINK)
    d.card(s, 0.62, 3.10, 7.1, 2.35)
    d.label(s, 0.82, 3.19, 6.6, "Data contract", 10.5)
    d.text(s, 0.82, 3.46, 6.65, 1.70,
           "48 kHz MP3 → float32 16 kHz → (T/160, 39) → (frames, states) → English words → one source index per German word → German words.",
           14, False, INK)
    d.card(s, 7.85, 3.10, 4.86, 2.35, fill=PINK_BG, line=PINK)
    d.label(s, 8.05, 3.19, 4.4, "Where probability lives", 10.5)
    d.text(s, 8.05, 3.46, 4.5, 1.75,
           "Block 1: none.\nBlocks 2-3: states, transitions, emissions, search.\nBlock 4: hidden alignments.\nBlock 5: lexical and LM probabilities.",
           14, False, INK)
    d.card(s, 0.62, 5.65, 12.09, 0.70, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.76, 11.7, 0.48,
           "Result: English audio → recognised English → German, measured end to end.", BODY, False, PINK_DARK)

    # 7 block 1
    s = d.content_slide("Block 1 - Features: sound becomes numbers", "5  ·  Block 1")
    sub(d, s, "Deterministic: pressure samples become 39 numbers per frame.")
    d.card(s, 0.62, 1.38, 12.09, 0.95)
    d.label(s, 0.82, 1.47, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.74, 11.65, 0.52,
           "100 frames/s; 25 ms windows every 10 ms; 26 mel filters; 13 cepstra + deltas = 39 dimensions; per-utterance CMVN.",
           14, False, INK)
    d.card(s, 0.62, 2.42, 12.09, 0.82, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.50, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.76, 11.65, 0.42,
           "None. Same audio, same numbers; no hidden variable. Block 1 cannot supply uncertainty.",
           14, False, INK)
    d.card(s, 0.62, 3.32, 12.09, 2.35)
    d.label(s, 0.82, 3.41, 11.6, "Formula and legend", 10.5)
    d.formula(s, 0.82, 3.67, 11.55, 0.95, [
        "X(t,k) = Σ_n x(t·H+n) w(n) e^(-2πikn/N)",
        "M(t,m) = Σ_k |X(t,k)|² H_m(k)",
        "c(t,j) = Σ_m log M(t,m) cos(πj(m-0.5)/26)",
        "x̂(t,j) = (c(t,j)-μ_j)/σ_j",
    ], 12.2)
    legend(d, s, 0.82, 4.68, 11.7, [
        ["x(n)", "waveform sample"],
        ["w(n)", "25 ms window"],
        ["H", "10 ms hop (160 samples)"],
        ["X(t,k)", "spectrum"],
        ["H_m(k)", "mel filter"],
        ["c(t,j)", "cepstrum"],
        ["μ_j, σ_j", "utterance CMVN statistics"],
        ["x̂", "39-dim vector"],
    ], 1.45)

    # 8 block 2
    s = d.content_slide("Block 2 - Acoustic model: three recursions", "6  ·  Block 2")
    sub(d, s, "A hidden Markov chain over phone states with Gaussian-mixture emissions.")
    d.card(s, 0.62, 1.38, 12.09, 0.85)
    d.label(s, 0.82, 1.46, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.72, 11.65, 0.42,
           "40 phones × 3 states = 120; 16 mixtures per state; diagonal covariance. The state sequence is never observed.",
           14, False, INK)
    d.card(s, 0.62, 2.30, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.38, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.64, 11.65, 0.42,
           "P(X,S) = pi(s1) ∏ P(s_t|s_(t-1)) P(x_t|s_t); forward sums, Viterbi maximises, Baum-Welch learns.",
           14, False, INK)
    d.card(s, 0.62, 3.25, 6.0, 3.05)
    d.label(s, 0.82, 3.34, 5.5, "Q1 - likelihood", 10.5)
    d.formula(s, 0.82, 3.60, 5.55, 0.90, [
        "α_1(i)=π_i b_i(x_1)",
        "α_t(j)=[Σ_i α_(t-1)(i)a_ij]b_j(x_t)",
        "P(X|λ)=Σ_i α_T(i)",
    ], 11.5)
    legend(d, s, 0.82, 4.55, 5.55, [
        ["λ", "model (A,B,π)"],
        ["A", "transitions"],
        ["B", "Gaussian emissions"],
        ["π", "start distribution"],
        ["α_t(i)", "forward variable"],
        ["N,T", "states, frames"],
        ["P(X|λ)", "likelihood"],
    ], 1.55)
    d.card(s, 6.78, 3.25, 5.93, 3.05, fill=PINK_BG, line=PINK)
    d.label(s, 6.98, 3.34, 5.5, "Q2 + Q3", 10.5)
    d.formula(s, 6.98, 3.60, 5.55, 0.90, [
        "δ_t(j)=max_i[δ_(t-1)(i)a_ij]b_j(x_t)",
        "γ_t(i)=α_t(i)β_t(i)/P(X)",
        "â_ij=Σξ/Σγ",
    ], 11.5)
    legend(d, s, 6.98, 4.55, 5.55, [
        ["δ", "best path score"],
        ["ψ", "back-pointer"],
        ["β", "backward variable"],
        ["γ", "state posterior"],
        ["ξ", "transition posterior"],
        ["â", "re-estimated transition"],
    ], 1.40)
    d.text(s, 0.82, 6.38, 11.7, 0.25,
           "Frame accuracy 24.5 % vs 0.8 % chance: the bottleneck.", 14, False, RED)

    # 9 block 3
    s = d.content_slide("Block 3 - Decoder: objective and search", "7  ·  Block 3")
    sub(d, s, "Choosing among all word sequences by MAP, with a language model.")
    d.card(s, 0.62, 1.38, 12.09, 0.85)
    d.label(s, 0.82, 1.46, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.72, 11.65, 0.42,
           "Combines acoustic likelihood, language-model probability and a word penalty; searches every pronunciation path.",
           14, False, INK)
    d.card(s, 0.62, 2.30, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.38, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.64, 11.65, 0.42,
           "P(W|X) is proportional to P(X|W)P(W); α and β make the score log-linear; beam pruning makes it approximate.",
           14, False, INK)
    d.card(s, 0.62, 3.25, 6.0, 2.80)
    d.label(s, 0.82, 3.34, 5.5, "Objective", 10.5)
    d.formula(s, 0.82, 3.60, 5.55, 0.45, ["W=argmax[α log p(X|W)+β log P(W)+γ|W|]"], 11.0)
    legend(d, s, 0.82, 4.15, 5.55, [
        ["W", "candidate sentence"],
        ["p(X|W)", "acoustic likelihood"],
        ["α", "acoustic scale"],
        ["P(W)", "language probability"],
        ["β", "LM weight"],
        ["|W|", "word count"],
        ["γ", "word penalty"],
    ], 1.65)
    d.card(s, 6.78, 3.25, 5.93, 2.80, fill=PINK_BG, line=PINK)
    d.label(s, 6.98, 3.34, 5.5, "Search", 10.5)
    d.text(s, 6.98, 3.62, 5.5, 0.75,
           "Token passing: extend, score, recombine, prune.\n"
           "Top-200 shortlist; recombination is an approximation.",
           14, False, INK)
    d.text(s, 6.98, 4.55, 5.5, 1.25,
           "Token = tree node + HMM state + last word.\n"
           "Recombine identical futures; prune the rest.\n"
           "A pruned token cannot return.",
           14, False, MUTED)
    d.text(s, 0.82, 6.18, 11.7, 0.30,
           "We change one factor: α becomes w_t, a per-frame posterior.", BODY, False, PINK_DARK)

    # 10 block 3b
    s = d.content_slide("Block 3b - Reliability: a posterior, not a dial", "8  ·  Block 3b")
    sub(d, s, "A second hidden chain decides how much each frame is trusted.")
    d.card(s, 0.62, 1.38, 12.09, 0.85)
    d.label(s, 0.82, 1.46, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.72, 11.65, 0.42,
           "Augments s_t with binary r_t; the pair is a product chain; unreliable frames use variance κ.",
           14, False, INK)
    d.card(s, 0.62, 2.30, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.38, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.64, 11.65, 0.42,
           "w_t = P(r_t = reliable | X), a posterior from product-chain forward-backward.",
           14, False, INK)
    d.card(s, 0.62, 3.25, 7.0, 2.65)
    d.label(s, 0.82, 3.34, 6.5, "Formula and legend", 10.5)
    d.formula(s, 0.82, 3.60, 6.55, 0.75, [
        "baseline: α log p(x_t|s_t)   ours: w_t log p(x_t|s_t)",
        "w_t = P(r_t = reliable | X)",
        "p(x_t|s_t) = Σ_r P(r_t|r_(t-1)) p(x_t|s_t,r)",
    ], 11.2)
    legend(d, s, 0.82, 4.48, 6.55, [
        ["w_t", "posterior reliable weight"],
        ["r_t", "reliability state"],
        ["P(r_t|r_(t-1))", "persistence"],
        ["p(x_t|s_t,r)", "conditional emission"],
        ["Σ_r", "marginalisation"],
    ], 1.30)
    d.card(s, 7.80, 3.25, 4.91, 2.65, fill=PINK_BG, line=PINK)
    d.label(s, 8.00, 3.34, 4.45, "Measured", 10.5)
    d.table(s, 8.00, 3.60, 4.45, 1.10, [
        ["κ", "mean w_t", "corr"],
        ["2", "0.861", "+0.06"],
        ["4", "0.964", "+0.07"],
        ["8", "0.987", "+0.03"],
    ], [0.8, 1.9, 1.75], font_size=10.0, header_size=9.5, right_cols=(1, 2))
    d.text(s, 8.00, 4.85, 4.45, 0.85,
           "κ saturates; the posterior tracks frame fit, not ambiguity.", 14, False, INK)
    d.card(s, 0.62, 6.10, 12.09, 0.45, fill=WHITE, line=RED)
    d.text(s, 0.82, 6.18, 11.7, 0.30,
           "H2 failed: RA-HMM 125.3 % vs smoothed 120.3 % WER.", BODY, True, RED)

    # 11 block 4
    s = d.content_slide("Block 4 - Alignment: the second HMM", "9  ·  Block 4")
    sub(d, s, "States are English positions; emissions are lexical probabilities.")
    d.card(s, 0.62, 1.38, 12.09, 0.85)
    d.label(s, 0.82, 1.46, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.72, 11.65, 0.42,
           "For each German word, find the English position it came from; the alignment is hidden.",
           14, False, INK)
    d.card(s, 0.62, 2.30, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.38, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.64, 11.65, 0.42,
           "P(f,a|e) = length × transitions × emissions; P(f|e) sums over alignments.",
           14, False, INK)
    d.card(s, 0.62, 3.25, 7.0, 2.60)
    d.label(s, 0.82, 3.34, 6.5, "Formula and legend", 10.5)
    d.formula(s, 0.82, 3.60, 6.55, 0.85, [
        "P(f|e)=P(J|I)Σ_a∏_j P(a_j|a_(j-1),I)P(f_j|e_a_j)",
        "P(i|i',I)=c(i-i')/Σ_i''c(i''-i')",
        "p0 = 0.2",
    ], 11.0)
    legend(d, s, 0.82, 4.55, 6.55, [
        ["e,f", "English, German"],
        ["I,J", "lengths"],
        ["a_j", "aligned position"],
        ["P(a_j|...)", "jump transition"],
        ["P(f_j|e)", "lexical emission"],
        ["c(i-i')", "jump width"],
        ["p0", "empty word"],
    ], 1.62)
    d.card(s, 7.78, 3.25, 4.93, 2.60, fill=PINK_BG, line=PINK)
    d.label(s, 7.98, 3.34, 4.5, "Measured", 10.5)
    d.text(s, 7.98, 3.62, 4.5, 2.05,
           "20,000 pairs. IBM1 −893,163 → −641,292; HMM −594,414 → −499,613; coverage 99.9 %. No AER: no human alignments.",
           14, False, INK)
    d.text(s, 0.82, 6.38, 11.7, 0.30,
           "Two HMMs: Block 2 states are phones; Block 4 states are positions.", BODY, False, PINK_DARK)

    # 12 block 5
    s = d.content_slide("Block 5 - Translation: table, language model, beam", "10  ·  Block 5")
    sub(d, s, "English words in, German words out, monotonically.")
    d.card(s, 0.62, 1.38, 12.09, 0.85)
    d.label(s, 0.82, 1.46, 11.6, "What it is", 10.5)
    d.text(s, 0.82, 1.72, 11.65, 0.42,
           "Looks up lexical probabilities and scores word order with a German trigram model.",
           14, False, INK)
    d.card(s, 0.62, 2.30, 12.09, 0.85, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 2.38, 11.6, "Probability concept", 10.5)
    d.text(s, 0.82, 2.64, 11.65, 0.42,
           "A conditional model over German sequences, with a monotone alignment.",
           14, False, INK)
    d.card(s, 0.62, 3.25, 7.0, 2.45)
    d.label(s, 0.82, 3.34, 6.5, "Formula and legend", 10.5)
    d.formula(s, 0.82, 3.60, 6.55, 0.45,
              ["f=argmax Σ log p(f_j|e_i(j)) + λ Σ log P(f_j|f_(j-2),f_(j-1))"], 10.5)
    legend(d, s, 0.82, 4.20, 6.55, [
        ["f", "German sentence"],
        ["f_j", "German word"],
        ["e_i(j)", "aligned English word"],
        ["p(f_j|e)", "lexical probability"],
        ["λ", "LM weight"],
        ["P(f_j|...)", "trigram probability"],
    ], 1.35)
    d.card(s, 7.78, 3.25, 4.93, 2.45, fill=PINK_BG, line=PINK)
    d.label(s, 7.98, 3.34, 4.5, "Measured", 10.5)
    d.text(s, 7.98, 3.62, 4.5, 1.90,
           "Monotone, word-based; beam 20; λ=0.1, null −4. Gold BLEU 7.46, chrF 34.65. Length 8.99 vs 10.30.",
           14, False, INK)
    d.text(s, 0.82, 5.95, 11.7, 0.45,
           "Consequence: the monotone ceiling is low even with perfect English.", BODY, False, PINK_DARK)

    # 13 metrics
    s = d.content_slide("Four metrics, and what each one measures", "11  ·  Evaluation")
    sub(d, s, "Two for recognition, two for translation, one diagnostic.")
    d.card(s, 0.62, 1.38, 6.0, 2.55)
    d.label(s, 0.82, 1.47, 5.5, "Recognition - WER", 10.5)
    d.formula(s, 0.82, 1.72, 5.55, 0.35, ["WER=(S+D+I)/N_ref"], 13.0)
    d.text(s, 0.82, 2.12, 5.55, 0.75,
           "S substitutions, D deletions, I insertions, N_ref reference words. Can exceed 100 %: silence is 100 %, insertions push above.",
           14, False, INK)
    d.card(s, 6.72, 1.38, 5.99, 2.55, fill=PINK_BG, line=PINK)
    d.label(s, 6.92, 1.47, 5.5, "Translation - BLEU and chrF", 10.5)
    d.formula(s, 6.92, 1.72, 5.55, 0.55, [
        "BLEU=BP·exp(Σw_n log p_n)",
        "chrF=(1+β²)PR/(β²P+R)",
    ], 11.5)
    d.text(s, 6.92, 2.40, 5.55, 0.95,
           "BLEU rewards exact wording and collapses without a 4-gram. chrF works on characters, so it survives German compounding.",
           14, False, INK)
    d.card(s, 0.62, 4.05, 4.0, 1.25, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.13, 3.6, "Frame accuracy", 10.5)
    d.text(s, 0.82, 4.39, 3.6, 0.80,
           "Best state vs true transcript; chance 0.8 %. Separates acoustics from search.",
           14, False, INK)
    d.card(s, 4.72, 4.05, 4.0, 1.25, fill=PINK_BG, line=PINK)
    d.label(s, 4.92, 4.13, 3.6, "OOV rate", 10.5)
    d.text(s, 4.92, 4.39, 3.6, 0.80,
           "Reference tokens outside the vocabulary; a ceiling, not a score.",
           14, False, INK)
    d.card(s, 8.82, 4.05, 3.89, 1.25, fill=PINK_BG, line=PINK)
    d.label(s, 9.02, 4.13, 3.5, "Length ratio", 10.5)
    d.text(s, 9.02, 4.39, 3.5, 0.80,
           "Output / reference length; catches collapsed decoders.",
           14, False, INK)
    d.card(s, 0.62, 5.55, 12.09, 0.65, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.65, 11.7, 0.45,
           "WER and BLEU say that it is bad; frame accuracy says where.", BODY, False, PINK_DARK)

    # 14 before
    s = d.content_slide("Before the fix: 6k utterances, 8 mixtures, 2k vocabulary", "12  ·  Results before the fix")
    sub(d, s, "The numbers the negative result rests on; never tuned on test.")
    for i, (v, l, c) in enumerate([
        ("24.5 %", "frame accuracy", RED),
        ("115.6 %", "WER, validation", RED),
        ("121.4 %", "WER, test", RED),
        ("7.46 / 0.00", "BLEU: gold / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.38, 2.85, 0.82, v, l, c)
    d.card(s, 0.62, 2.35, 7.1, 2.30)
    d.label(s, 0.82, 2.44, 6.6, "Recognition", 10.5)
    d.table(s, 0.82, 2.70, 6.65, 1.10, [
        ["Run", "n", "WER", "S", "D", "I", "OOV"],
        ["validation", "100", "1.156", "855", "54", "195", "29.1 %"],
        ["zero-OOV", "60", "1.102", "329", "31", "84", "0 %"],
        ["test", "300", "1.214", "2,507", "112", "734", "24.3 %"],
    ], [1.3, 0.4, 0.65, 0.6, 0.45, 0.5, 0.8], font_size=9.8, header_size=9.2)
    d.text(s, 0.82, 3.90, 6.65, 0.65,
           "Substitutions dominate; removing OOV only reaches 110.2 %, so vocabulary is not the cause.",
           14, False, INK)
    d.card(s, 7.80, 2.35, 4.91, 2.30, fill=PINK_BG, line=PINK)
    d.label(s, 8.00, 2.44, 4.4, "Ablation", 10.5)
    d.table(s, 8.00, 2.70, 4.4, 1.05, [
        ["Condition", "WER"],
        ["fixed", "1.277"],
        ["entropy", "1.231"],
        ["smoothed", "1.203"],
        ["RA-HMM", "1.253"],
    ], [3.0, 1.2], font_size=9.8, header_size=9.2, right_cols=(1,))
    d.text(s, 8.00, 3.85, 4.4, 0.70,
           "All weighting beats fixed; ours loses to smoothed. H2 fails.",
           14, False, RED)
    d.card(s, 0.62, 4.82, 12.09, 1.35, fill=WHITE, line=PINK)
    d.text(s, 0.82, 4.96, 11.7, 1.05,
           "Diagnosis: test WER equals train WER (158 % both) on the earlier small model, so not overfitting. Frame accuracy 24.5 % names the acoustic model. Root cause: Block 2, not the decoder, not the vocabulary, not Block 5.",
           14, False, PINK_DARK)

    # 15 repair
    s = d.content_slide("Four standard levers, tested together", "13  ·  The repair")
    sub(d, s, "The test is whether these levers fix the block the diagnosis named.")
    d.table(s, 0.62, 1.38, 12.09, 3.35, [
        ["Lever", "Before", "After", "Why"],
        ["Training data", "6k utts (8.8 h)", "20k utts (32.4 h)", "more frames per state"],
        ["Re-estimation", "2 iterations", "4 iterations", "sharper alignment"],
        ["Mixtures", "8 per state", "16 per state", "more capacity"],
        ["Vocabulary", "2k words", "5k words", "OOV 17.4 %"],
        ["Parallel training", "single core", "14 workers", "affordable run"],
    ], [1.6, 2.1, 2.1, 6.1], font_size=10.5, header_size=10)
    d.card(s, 0.62, 4.90, 5.9, 1.05, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.99, 5.45, "Still on the table", 10.5)
    d.text(s, 0.82, 5.24, 5.5, 0.65,
           "Triphones with decision-tree tying: largest lever, not in this run.",
           14, False, INK)
    d.card(s, 6.70, 4.90, 6.01, 1.05, fill=PINK_BG, line=RED)
    d.label(s, 6.90, 4.99, 5.6, "Why we expected a gain", 10.5)
    d.text(s, 6.90, 5.24, 5.65, 0.65,
           "Frame accuracy was the failure; all four levers act on it. The expectation was wrong.",
           14, False, RED)
    d.card(s, 0.62, 6.10, 12.09, 0.45, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.18, 11.7, 0.30,
           "Same decoder, features, test set, metrics. The comparison is attributable.", BODY, False, PINK_DARK)

    # 16 after
    s = d.content_slide("After the repair: more data, worse recognition", "14  ·  Results after the repair")
    sub(d, s, "20k utterances, 4 iterations, 16 mixtures, 5k vocabulary.")
    for i, (v, l, c) in enumerate([
        ("24.1 %", "frame accuracy", RED),
        ("148.3 %", "WER, validation", RED),
        ("145.4 %", "WER, test", RED),
        ("7.46 / 0.23", "BLEU: gold / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.38, 2.85, 0.82, v, l, c)
    d.card(s, 0.62, 2.35, 8.6, 3.55)
    d.label(s, 0.82, 2.44, 8.1, "Comparison", 10.5)
    d.table(s, 0.82, 2.70, 8.2, 3.00, [
        ["Metric", "Before", "After"],
        ["Frame accuracy", "24.5 %", "24.1 %"],
        ["WER, validation", "115.6 %", "148.3 %"],
        ["WER, test", "121.4 %", "145.4 %"],
        ["OOV, validation", "29.1 %", "17.4 %"],
        ["BLEU, gold / cascade", "7.46 / 0.00", "7.46 / 0.23"],
        ["chrF, gold / cascade", "34.65 / 0.27", "34.65 / 18.73"],
        ["Output length", "0.20 / 10.12", "14.55 / 10.12"],
    ], [4.4, 2.0, 2.0], font_size=10.0, header_size=9.5, right_cols=(1, 2))
    d.card(s, 9.40, 2.35, 3.31, 3.55, fill=PINK_BG, line=RED)
    d.label(s, 9.60, 2.44, 2.95, "Reading the result", 10.5)
    d.text(s, 9.60, 2.72, 2.95, 3.05,
           "The repair did not fix recognition. WER rose to 148.3 %. The 2k rerun gives 152.9 %, so the model itself regressed. The chrF rise is a length artefact: 14.55 vs 10.12.",
           14, False, RED)
    d.card(s, 0.62, 6.10, 12.09, 0.45, fill=WHITE, line=RED)
    d.text(s, 0.82, 6.18, 11.7, 0.30,
           "The diagnosis found the block; four levers were not enough.", BODY, True, RED)

    # 17 conclusion
    s = d.content_slide("What we learned, stated so it can be checked", "15  ·  Conclusion")
    d.card(s, 0.62, 1.12, 7.55, 4.90)
    d.label(s, 0.82, 1.21, 7.1, "Findings", 10.5)
    d.rich(s, 0.82, 1.52, 7.1, 4.30, [
        {"runs": [("1  Cascade limited by its first block. ", 14, True, PINK_DARK, False), ("Gold 7.46 BLEU; cascade 0.23 even after the repair.", 14, False, INK, False)], "space_after": 8},
        {"runs": [("2  Failure diagnosable. ", 14, True, PINK_DARK, False), ("24.5 % frame accuracy vs 0.8 % chance; train = test WER.", 14, False, INK, False)], "space_after": 8},
        {"runs": [("3  Weighting does not fix a weak model. ", 14, True, PINK_DARK, False), ("H2 failed: 125.3 vs 120.3 WER.", 14, False, INK, False)], "space_after": 8},
        {"runs": [("4  The repair did not work. ", 14, True, PINK_DARK, False), ("24.1 % frame accuracy; 148.3 % validation WER.", 14, False, INK, False)], "space_after": 8},
        {"runs": [("5  The formulation is sound. ", 14, True, PINK_DARK, False), ("Posterior weight; likelihood preserved; needs a competent acoustic model.", 14, False, INK, False)], "space_after": 8},
    ])
    d.card(s, 8.35, 1.12, 4.36, 4.90, fill=PINK_BG, line=PINK)
    d.label(s, 8.55, 1.21, 3.95, "Delivered", 10.5)
    d.text(s, 8.55, 1.50, 3.95, 1.70,
           "14 modules, 244 tests, six invariants, two negative results. Four papers implemented; dataset 24/24.",
           14, False, INK)
    d.label(s, 8.55, 3.30, 3.95, "Next", 10.5)
    d.text(s, 8.55, 3.58, 3.95, 1.55,
           "Triphones, a mixture ablation, a phrase-based decoder, and the controlled-corruption condition.",
           14, False, INK)
    d.text(s, 8.55, 5.30, 3.95, 0.55,
           "We do not claim novelty; the composition is a formulation.",
           11.0, False, PINK_DARK)
    d.card(s, 0.62, 6.12, 12.09, 0.45, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.20, 11.7, 0.30,
           "We found the broken block, proved it with a metric, and reported that the levers did not fix it.",
           BODY, False, PINK_DARK)

    d.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
