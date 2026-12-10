"""Format the humanized report as IEEE two-column, with real tables and figures."""
from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_report_docx import (  # noqa: E402
    ROOT,
    TNR,
    add_figure,
    add_table,
    body_columns,
    equation,
    heading,
    para,
    set_run,
)

SRC = ROOT / "humanized-2026-12-02T08-25-02-459Z.docx"
OUT = ROOT / "submission" / "Humanized_IEEE_Report.docx"

raw = [p.text.strip() for p in Document(SRC).paragraphs]

# Minimal factual corrections; everything else keeps the humanized wording.
REPL = [
    ("clipped frames", "clipped samples"),
    ("Two of the rows with 320,492 tokens are degenerate", "Two of the 320,492 rows are degenerate"),
    ("with 39 components each", "with 39-dimensional diagonal covariances"),
    ("O(S2T)", "O(S²T)"),
    (
        "The modeling parameter κ is set to 1. Since κ is 1, the reliability states cannot be differentiated.",
        "The modeling parameter κ is a fixed choice, not an estimated quantity; with κ = 1 the two reliability states are unidentifiable.",
    ),
    (
        "with transition probabilities of 1-0.2 for other words and 0.2 for the empty word.",
        "with jump-width transitions and p0 = 0.2 for the empty word.",
    ),
    (
        "WER remains unchanged even when the decoder does not make prediction for out-of-vocabulary words. This demonstrates that the acoustic model is more erroneous than the vocabulary model.",
        "WER changes only from 115.6% to 110.2% when out-of-vocabulary words are removed. This localises the failure in the acoustic model rather than the vocabulary.",
    ),
    ("There are less words", "There are fewer words"),
    (
        "The results, from lowest to highest WER, are RA-HMM (125.3%), smoothed ramp (120.3%), entropy (123.1%), and fixed-scale (127.7%).",
        "The results, from lowest to highest WER, are smoothed ramp (120.3%), entropy (123.1%), RA-HMM (125.3%), and fixed-scale (127.7%).",
    ),
    ("Both graphs decrease monotonically.", "Both curves improve monotonically."),
    ("very poor.Frame", "very poor. Frame"),
    (
        "Reliability HMM is lower than the smoothed entropy ramp.",
        "The reliability HMM performs worse than the smoothed entropy ramp.",
    ),
]


def txt(i: int) -> str:
    s = raw[i] if i < len(raw) else ""
    for a, b in REPL:
        s = s.replace(a, b)
    return s.strip()


TABLES = {
    21: (
        [
            ["Split", "Utterances", "Audio", "Speakers", "Mean clip"],
            ["train", "289,430", "430.1 h", "10,049", "5.35 s"],
            ["validation", "15,531", "26.1 h", "4,373", "6.06 s"],
            ["test", "15,531", "24.7 h", "9,472", "5.72 s"],
        ],
        [0.62, 0.82, 0.66, 0.62, 0.66],
        7.6,
        (1, 2, 3, 4),
        42,
    ),
    43: (
        [
            ["Split", "Level", "Rate", "Active", "Flatness", "Clip"],
            ["train", "-21.9", "1.84", "0.701", "0.0154", "0"],
            ["validation", "-22.0", "1.66", "0.692", "0.0137", "0"],
            ["test", "-24.5", "1.63", "0.663", "0.0139", "1"],
        ],
        [0.58, 0.5, 0.45, 0.52, 0.58, 0.38],
        7.0,
        (1, 2, 3, 4, 5),
        68,
    ),
    109: (
        [
            ["Parameter", "Value"],
            ["Features", "25/10 ms, 26 mel, 39-D, CMVN"],
            ["Acoustic", "40 phones x 3 states, 8 mixtures"],
            ["Training", "6,000 utterances, 2 iterations"],
            ["Vocabulary", "2,000 words, bigram LM"],
            ["Decoder", "α 1.0, β 0.6, γ -10/-6, beam 200"],
            ["Alignment", "IBM1 + HMM, 20,000 pairs, p0 0.2"],
            ["Translation", "monotone, trigram, λ 0.1, null -4"],
            ["Reliability", "κ 2, w_min 0.2, ramp γ 1, EM 5"],
        ],
        [0.95, 2.35],
        7.2,
        (),
        128,
    ),
    133: (
        [
            ["Run", "n", "WER", "S", "D", "I", "OOV"],
            ["validation", "100", "1.156", "855", "54", "195", "29.1%"],
            ["zero-OOV", "60", "1.102", "329", "31", "84", "0%"],
            ["test", "300", "1.214", "2,507", "112", "734", "24.3%"],
        ],
        [0.7, 0.3, 0.5, 0.5, 0.35, 0.35, 0.5],
        7.4,
        (1, 2, 3, 4, 5, 6),
        162,
    ),
    170: (
        [
            ["Condition", "n", "BLEU", "chrF", "Out/ref len"],
            ["gold English", "150", "7.46", "34.65", "8.99 / 10.30"],
            ["full cascade", "60", "0.00", "0.27", "0.20 / 10.12"],
        ],
        [0.85, 0.3, 0.5, 0.5, 0.95],
        7.4,
        (1, 2, 3, 4),
        186,
    ),
    190: (
        [
            ["Condition", "WER", "Mean w_t"],
            ["fixed scale", "1.277", "1.000"],
            ["entropy ramp", "1.231", "0.871"],
            ["smoothed ramp", "1.203", "0.871"],
            ["RA-HMM (ours)", "1.253", "0.872"],
        ],
        [1.55, 0.7, 0.8],
        7.6,
        (1, 2),
        206,
    ),
    213: (
        [
            ["Metric", "Value"],
            ["Sentence pairs", "20,000"],
            ["IBM1 final loglik/pair", "-32.06"],
            ["HMM final loglik/pair", "-24.98"],
            ["Table coverage", "99.92%"],
            ["Fertility", "0.962"],
            ["Symmetry agreement", "0.58"],
            ["German LM vocabulary", "36,579"],
        ],
        [1.55, 1.55],
        7.4,
        (1,),
        230,
    ),
}

FIGURES = {
    69: ("fig1_duration.png", 3.2),
    72: ("fig2_pipeline.png", 2.55),
    163: ("fig3_frame_accuracy.png", 3.2),
    166: ("fig4_wer_length.png", 3.2),
    187: ("fig5_translation_length.png", 3.2),
    207: ("fig6_reliability.png", 3.2),
    209: ("fig7_ablation.png", 3.2),
    230: ("fig8_alignment.png", 3.2),
}

EQS = {
    78: (["P(X, S) = π(s_1) ∏_t P(s_t | s_{t-1})", "× P(x_t | s_t)"], 1, 80),
    81: (["p(x | s = j) = Σ_k w_jk N(x; μ_jk, diag(σ²_jk))."], 2, 82),
    85: (["Ŵ = argmax_W [α log p(X | W)", "+ β log P(W) + γ |W|]"], 3, 87),
    90: (
        [
            "P(X, S, R) = π(s_1) P(r_1)",
            "× ∏_t P(s_t | s_{t-1}) P(r_t | r_{t-1})",
            "× P(x_t | s_t, r_t)",
        ],
        4,
        93,
    ),
    94: (
        [
            "P(x | s, reliable) = N(x; μ_s, Σ_s);",
            "P(x | s, unreliable) = N(x; μ_s, κΣ_s), κ > 1.",
        ],
        5,
        96,
    ),
    97: (["w_t = P(r_t = reliable | X)."], 6, 98),
    101: (
        ["P(f, a | e) = P(J | I)", "× ∏_j P(a_j | a_{j-1}, I) P(f_j | e_{a_j})"],
        7,
        103,
    ),
}

HEADINGS = {
    "I. INTRODUCTION": 1,
    "II. RELATED WORK": 1,
    "III. DATASET": 1,
    "IV. METHOD": 1,
    "A. Features": 2,
    "B. GMM-HMM Acoustic Model": 2,
    "C. Decoder": 2,
    "D. Reliability-Augmented HMM": 2,
    "E. Alignment and Translation": 2,
    "F. Training Protocol and Invariants": 2,
    "V. EXPERIMENTAL SETUP": 1,
    "VI. RESULTS": 1,
    "A. Recognition": 2,
    "B. Error Analysis by Length": 2,
    "C. Translation": 2,
    "D. Reliability Ablation": 2,
    "E. Alignment Diagnostics": 2,
    "F. Summary of Findings": 2,
    "VII. DISCUSSION AND LIMITATIONS": 1,
    "VIII. CONCLUSION": 1,
    "APPENDIX: REPRODUCIBILITY MAP": 1,
    "REFERENCES": 1,
}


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

    # title block
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(txt(0) + "\n" + txt(1))
    set_run(r, 20, bold=True)
    for idx, size, italic in ((2, 10.5, False), (3, 9.5, True)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt(idx))
        set_run(r, size, italic=italic)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(txt(4) + "\n" + txt(5))
    set_run(r, 9)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body_columns(body)

    # abstract
    abstract = txt(6)
    label, _, rest = abstract.partition("—")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(label + "—")
    set_run(r, 9, bold=True, italic=True)
    r = p.add_run(rest)
    set_run(r, 9, bold=True)

    # index terms
    terms = txt(7)
    label, _, rest = terms.partition("—")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(label + "—")
    set_run(r, 9, bold=True, italic=True)
    r = p.add_run(rest)
    set_run(r, 9, bold=True)

    i = 8
    n = len(raw)
    while i < n:
        t = txt(i)
        if not t:
            i += 1
            continue
        if i in TABLES:
            data, widths, fs, ar, nxt = TABLES[i]
            add_table(doc, data, widths, t, font_size=fs, align_right=ar)
            i = nxt
            continue
        if i in FIGURES:
            name, width = FIGURES[i]
            add_figure(doc, name, t, width=width)
            i += 1
            continue
        if i in EQS:
            lines, number, nxt = EQS[i]
            equation(doc, lines, number)
            i = nxt
            continue
        if t in HEADINGS:
            heading(doc, t, HEADINGS[t])
            i += 1
            continue
        if t.startswith("[") and "]" in t[:4]:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.2)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(t)
            set_run(r, 7.6)
            i += 1
            continue
        para(doc, t)
        i += 1

    doc.save(str(OUT))
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
