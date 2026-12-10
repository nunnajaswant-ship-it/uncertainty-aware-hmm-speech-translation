"""Build the final review PPTX inside the GreenGhost_Review2 template.

The template supplies the 16:9 canvas, the title slide, the footer strip and the
logo. Every content slide is built with the template's own palette and fonts:
Times New Roman, red E00000 titles, deep-pink B8114F accents, dark-pink AA022A
table headers, white cards with E6C9D6 borders and FDF2F6 highlights.

Usage
    python scripts/build_pptx.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(r"C:\Users\nunna\Downloads\GreenGhost_Review2.pptx")
OUT = ROOT / "GreenGhost_Probabilistic_Translation.pptx"

TNR = "Times New Roman"
MATH = "Cambria Math"

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x59, 0x59, 0x59)
PINK = RGBColor(0xB8, 0x11, 0x4F)
PINK_DARK = RGBColor(0xAA, 0x02, 0x2A)
RED = RGBColor(0xE0, 0x00, 0x00)
PINK_LIGHT = RGBColor(0xE6, 0xC9, 0xD6)
PINK_BG = RGBColor(0xFD, 0xF2, 0xF6)
PINK_HI = RGBColor(0xF7, 0xE1, 0xE9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xFB, 0xF7, 0xF9)

NO_STYLE_NO_GRID = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


class Deck:
    def __init__(self, template: Path):
        self.prs = Presentation(str(template))
        self.slide_no = 1

    # ------------------------------------------------------------------ slides
    def keep_title(self) -> None:
        slide = self.prs.slides[0]
        for sh in slide.shapes:
            if sh.name.startswith("Rectangle 9"):
                tf = sh.text_frame
                tf.word_wrap = True
                tf.clear()
                p = tf.paragraphs[0]
                r = p.add_run()
                r.text = "Uncertainty-Aware HMM English-to-German Speech Translation"
                r.font.name = TNR
                r.font.size = Pt(26)
                r.font.bold = True
                r.font.color.rgb = WHITE
                p2 = tf.add_paragraph()
                p2.space_before = Pt(2)
                r2 = p2.add_run()
                r2.text = "Final review  ·  22AIE301 Probabilistic Reasoning"
                r2.font.name = TNR
                r2.font.size = Pt(12.5)
                r2.font.color.rgb = PINK_HI
            elif sh.name.startswith("Team Members"):
                self._set_text(sh, "Team No: 19", 18, True, WHITE)
            elif sh.name == "TextBox 16":
                tf = sh.text_frame
                tf.word_wrap = True
                tf.clear()
                lines = [
                    ("Project Advisor:  Dr. Nagesh Subbanna", 17, True, WHITE),
                    ("Department of Artificial Intelligence, Amrita School of Computing, Bengaluru", 12.5, False, WHITE),
                    ("22AIE301  ·  Probabilistic Reasoning", 12.5, False, WHITE),
                ]
                for i, (txt, size, bold, color) in enumerate(lines):
                    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    r = p.add_run()
                    r.text = txt
                    r.font.name = TNR
                    r.font.size = Pt(size)
                    r.font.bold = bold
                    r.font.color.rgb = color
            elif sh.name == "Picture 5":
                pass
        # tagline in the gap between the team table and the advisor
        self.text(slide, 1.56, 5.02, 10.0, 0.38,
                  "Built from scratch  ·  diagnosed, not guessed  ·  measured, not assumed  ·  244 tests  ·  4 papers  ·  24.5 % → 24.1 %",
                  13, False, PINK_HI, italic=True)
        self.slide_no = 2

    def delete_other_slides(self) -> None:
        sld_ids = self.prs.slides._sldIdLst
        for idx, sld_id in enumerate(list(sld_ids)):
            if idx == 0:
                continue
            r_id = sld_id.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            self.prs.part.drop_rel(r_id)
            sld_ids.remove(sld_id)

    def content_slide(self, title: str, kicker: str) -> object:
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[1])
        for ph in list(slide.placeholders):
            if ph.placeholder_format.idx == 1:  # content placeholder
                ph._element.getparent().remove(ph._element)
        # title
        t = slide.shapes.title
        t.left, t.top, t.width, t.height = Inches(0.62), Inches(0.26), Inches(12.09), Inches(0.55)
        tf = t.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.clear()
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = title
        r.font.name = TNR
        r.font.size = Pt(24 if len(title) > 55 else 27)
        r.font.bold = True
        r.font.color.rgb = RED
        # kicker
        self.text(slide, 0.62, 0.83, 12.09, 0.25, kicker.upper(), 10.5, True, PINK)
        # slide number
        self.text(slide, 0.15, 7.08, 0.6, 0.28, str(self.slide_no), 11, False, WHITE)
        self.slide_no += 1
        return slide

    def closing_slide(self) -> None:
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[2])
        t = slide.shapes.title
        t.left, t.top, t.width, t.height = Inches(1.23), Inches(2.55), Inches(11.5), Inches(1.45)
        tf = t.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = "THANK YOU"
        r.font.name = TNR
        r.font.size = Pt(44)
        r.font.bold = True
        r.font.color.rgb = RED
        self.text(slide, 1.8, 4.25, 10.4, 0.45, "Questions welcome", 18, False, PINK, align=PP_ALIGN.CENTER)
        self.text(slide, 1.8, 4.80, 10.4, 0.4,
                  "N. Jaswanth Sriram  ·  P. Yeshwanth  ·  M. Vijay Bhanu", 13, False, MUTED,
                  align=PP_ALIGN.CENTER)
        self.text(slide, 0.15, 7.08, 0.6, 0.28, str(self.slide_no), 11, False, WHITE)
        self.slide_no += 1

    # ------------------------------------------------------------------ helpers
    def _set_text(self, shape, text, size, bold, color, font=TNR):
        tf = shape.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color

    def text(self, slide, x, y, w, h, text, size=13, bold=False, color=INK,
             font=TNR, italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        return tb

    def rich(self, slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP):
        """paras: list of dicts {runs:[(text, size, bold, color, italic)], align, space_after, line_spacing}"""
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = para.get("align", PP_ALIGN.LEFT)
            p.space_after = Pt(para.get("space_after", 3))
            p.line_spacing = para.get("line_spacing", 1.0)
            for (txt, size, bold, color, italic) in para["runs"]:
                r = p.add_run()
                r.text = txt
                r.font.name = TNR
                r.font.size = Pt(size)
                r.font.bold = bold
                r.font.italic = italic
                r.font.color.rgb = color
        return tb

    def card(self, slide, x, y, w, h, fill=WHITE, line=PINK_LIGHT, radius=0.06):
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                     Inches(w), Inches(h))
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
        try:
            shp.shadow.inherit = False
        except Exception:
            pass
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
        return shp

    def label(self, slide, x, y, w, text, size=10.5):
        self.text(slide, x, y, w, 0.22, text.upper(), size, True, PINK)

    def card_title(self, slide, x, y, w, text, size=15):
        self.text(slide, x, y, w, 0.35, text, size, True, PINK_DARK)

    def formula(self, slide, x, y, w, h, lines, size=12.5):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(3)
            p.line_spacing = 1.05
            r = p.add_run()
            r.text = line
            r.font.name = MATH
            r.font.size = Pt(size)
            r.font.color.rgb = INK
        return tb

    def stat(self, slide, x, y, w, h, value, label, color=PINK_DARK):
        self.card(slide, x, y, w, h)
        self.text(slide, x + 0.14, y + 0.10, w - 0.28, 0.38, value, 21, True, color)
        self.text(slide, x + 0.14, y + 0.48, w - 0.28, h - 0.52, label, 10.2, False, MUTED)

    def table(self, slide, x, y, w, h, data, col_widths, font_size=11,
              header_size=10.5, right_cols=(), highlight_rows=()):
        rows, cols = len(data), len(data[0])
        shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shape.table
        tbl.first_row = True
        tbl.horz_banding = False
        # remove the default table style so our fills and borders are the only style
        tblPr = shape._element.graphic.graphicData.tbl.tblPr
        for child in list(tblPr):
            if child.tag.endswith("tableStyleId"):
                tblPr.remove(child)
        style = etree.SubElement(tblPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
        style.text = NO_STYLE_NO_GRID
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
        for r, row in enumerate(data):
            tbl.rows[r].height = Inches(h / rows)
            for c, val in enumerate(row):
                cell = tbl.cell(r, c)
                cell.margin_left = Inches(0.07)
                cell.margin_right = Inches(0.07)
                cell.margin_top = Inches(0.03)
                cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = PINK_DARK
                elif r in highlight_rows:
                    cell.fill.fore_color.rgb = PINK_HI
                else:
                    cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else PINK_BG
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.RIGHT if c in right_cols else PP_ALIGN.LEFT
                run = p.add_run()
                run.text = str(val)
                run.font.name = TNR
                run.font.size = Pt(header_size if r == 0 else font_size)
                run.font.bold = r == 0
                run.font.color.rgb = WHITE if r == 0 else INK
        return tbl

    def save(self, out: Path) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out))


def build() -> Path:
    d = Deck(TEMPLATE)
    d.keep_title()
    d.delete_other_slides()

    # ---------------------------------------------------------------- 2 index
    s = d.content_slide("What this presentation covers", "Index")
    cols = [
        ("Part A", "The problem and the plan", [
            "1  Problem statement",
            "2  Dataset and what is on disk",
            "3  Proposed solution and novelty",
            "4  System architecture",
        ]),
        ("Part B", "Each block and its probability", [
            "5  Features: MFCC",
            "6  Acoustic model: GMM-HMM",
            "7  Decoder: objective and search",
            "8  Reliability: our contribution",
            "9  Alignment HMM",
            "10  Translation decoder",
        ]),
        ("Part C", "Measurement and honesty", [
            "11  Evaluation metrics",
            "12  Results before the repair",
            "13  The repair",
            "14  Results after the repair",
            "15  Conclusion",
        ]),
    ]
    for i, (tag, head, items) in enumerate(cols):
        x = 0.62 + i * 4.0
        d.card(s, x, 1.12, 3.75, 4.55)
        d.label(s, x + 0.2, 1.28, 3.3, tag)
        d.card_title(s, x + 0.2, 1.55, 3.35, head, 14.5)
        paras = [{"runs": [(t, 12.5, False, INK, False)], "space_after": 7} for t in items]
        d.rich(s, x + 0.2, 2.15, 3.35, 3.25, paras)
    d.card(s, 0.62, 5.92, 12.09, 0.72, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.04, 11.7, 0.45,
           "Every formula is followed by a legend. Every number comes from a result file, not from memory.",
           14, False, PINK_DARK)

    # ---------------------------------------------------------------- 3 problem
    s = d.content_slide("One acoustic weight for every frame", "1  ·  Problem statement")
    d.card(s, 0.62, 1.10, 12.09, 1.02, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 1.19, 11.6, "The problem")
    d.text(s, 0.82, 1.43, 11.65, 0.62,
           "HMM decoding uses one acoustic scale α for the whole utterance. A clear frame and a frame buried "
           "under a cough are trusted equally. The recogniser is the first stage, so a frame it misreads "
           "cannot be recovered in German.", 12.8, False, INK)
    # frame strip
    d.text(s, 0.62, 2.24, 6.0, 0.22, "ONE UTTERANCE · 28 FRAMES · 5-FRAME BURST", 9.5, True, PINK)
    for i in range(28):
        x = 0.65 + i * 0.22
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.50),
                                 Inches(0.18), Inches(0.28))
        shp.fill.solid()
        shp.fill.fore_color.rgb = PINK if 13 <= i <= 17 else PINK_BG
        shp.line.color.rgb = PINK_LIGHT
        shp.line.width = Pt(0.5)
        try:
            shp.shadow.inherit = False
        except Exception:
            pass
    d.text(s, 7.0, 2.46, 5.6, 0.32,
           "baseline: every frame gets the same weight  ·  ours: w_t drops over the burst",
           11, False, MUTED)
    gaps = [
        ("GAP 1", "Objective stops being a probability",
         "W = argmax_W [α_t log p(X|W) + β log P(W)]",
         "Once α_t comes from outside the model, the score is no longer a likelihood; the MAP guarantee is lost."),
        ("GAP 2", "Reliability is circular or unvalidated",
         None,
         "Entropy reads uncertainty from the same posteriors being corrected. Imported masks fail silently when the estimator is wrong."),
        ("GAP 3", "Temporal structure is absent",
         None,
         "A burst lasts tens of frames, but per-frame statistics treat each frame alone. Smoothing is a filter, not a state."),
    ]
    for i, (tag, head, formula, body) in enumerate(gaps):
        x = 0.62 + i * 4.0
        d.card(s, x, 3.05, 3.75, 2.35)
        d.label(s, x + 0.18, 3.18, 3.3, tag)
        d.card_title(s, x + 0.18, 3.43, 3.4, head, 13.2)
        y = 4.02
        if formula:
            d.formula(s, x + 0.18, y, 3.4, 0.5, [formula], 11.2)
            y = 4.58
        d.text(s, x + 0.18, y, 3.4, 0.82, body, 11.2, False, INK)
    d.card(s, 0.62, 5.60, 12.09, 0.88, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.69, 11.6, "Our question")
    d.text(s, 0.82, 5.94, 11.65, 0.45,
           "Can frame reliability be a state of the model, inferred by forward-backward, rather than a number beside it?",
           14, False, PINK_DARK)

    # ---------------------------------------------------------------- 4 dataset
    s = d.content_slide("CoVoST 2 en_de: what is actually on disk", "2  ·  Dataset")
    stats = [
        ("320,492", "rows in total"),
        ("480.9 h", "audio in total"),
        ("289,430", "train utterances"),
        ("15,531", "validation utterances"),
        ("15,531", "test utterances"),
        ("23,894", "speakers in total"),
        ("5.35 s", "mean training clip"),
        ("24 / 24", "integrity checks"),
    ]
    for i, (v, l) in enumerate(stats):
        col, row = i % 2, i // 2
        d.stat(s, 0.62 + col * 3.55, 1.12 + row * 1.12, 3.35, 0.95, v, l)
    # duration chart
    d.card(s, 7.55, 1.12, 5.16, 4.38)
    d.label(s, 7.75, 1.27, 4.7, "Duration")
    d.card_title(s, 7.75, 1.52, 4.7, "Where the clips actually sit", 14)
    buckets = [("3-6 s", 56.8), ("6-10 s", 37.0), ("0-3 s", 5.1), ("10-20 s", 1.1), (">20 s", 0.0)]
    for i, (lab, val) in enumerate(buckets):
        y = 2.10 + i * 0.56
        d.text(s, 7.72, y, 0.75, 0.25, lab, 11, False, INK)
        track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.48), Inches(y + 0.03),
                                   Inches(3.35), Inches(0.18))
        track.fill.solid(); track.fill.fore_color.rgb = PINK_BG
        track.line.color.rgb = PINK_LIGHT; track.line.width = Pt(0.5)
        try: track.shadow.inherit = False
        except Exception: pass
        if val > 0:
            fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.48), Inches(y + 0.03),
                                      Inches(max(0.04, 3.35 * val / 56.8)), Inches(0.18))
            fill.fill.solid(); fill.fill.fore_color.rgb = PINK if val > 10 else PINK_LIGHT
            fill.line.fill.background()
            try: fill.shadow.inherit = False
            except Exception: pass
        d.text(s, 11.90, y, 0.65, 0.25, f"{val:.1f}%", 10.5, True, PINK_DARK)
    d.text(s, 7.75, 4.95, 4.7, 0.35,
           "3,000-clip sample · median 5.3-5.8 s · p95 8.3-9.7 s", 9.5, False, MUTED)
    d.card(s, 0.62, 5.72, 12.09, 0.80, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.80, 11.6, "Why it matters")
    d.text(s, 0.82, 6.04, 11.65, 0.40,
           "Speaker-disjoint: zero shared speakers and clip ids. The corpus is clean, so any failure we see is ours.",
           13.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 5 solution
    s = d.content_slide("Make reliability a hidden state, not a dial", "3  ·  Proposed solution and novelty")
    d.card(s, 0.62, 1.12, 7.15, 4.78)
    d.label(s, 0.82, 1.27, 6.7, "The model")
    d.card_title(s, 0.82, 1.53, 6.7, "Reliability-augmented HMM", 15)
    d.formula(s, 0.82, 2.05, 6.7, 2.15, [
        "P(x_t | s_t) = Σ_r P(r_t | r_(t-1)) P(x_t | s_t, r_t)",
        "",
        "reliable:    N(x; μ_s, Σ_s)",
        "unreliable:  N(x; μ_s, κΣ_s),   κ > 1",
        "",
        "w_t = P(r_t = reliable | X)",
    ], 13)
    d.text(s, 0.82, 4.25, 6.7, 0.35,
           "x_t frame · s_t phone state · r_t reliability · κ variance inflation · w_t posterior weight",
           9.8, False, MUTED)
    d.text(s, 0.82, 4.68, 6.7, 0.95,
           "The weight is a posterior, not a tuned dial. Training is exact EM over the product state space; "
           "the objective stays a likelihood.", 11.8, False, INK)
    d.card(s, 7.92, 1.12, 4.79, 4.78, fill=PINK_BG, line=PINK)
    d.label(s, 8.12, 1.27, 4.4, "Novelty")
    d.card_title(s, 8.12, 1.53, 4.4, "What is actually new, stated narrowly", 13.2)
    nov = [
        ("Claimed: ", "reliability as a latent Markov state, inferred jointly with phones by exact EM, whose posterior is the decoder weight."),
        ("Not claimed: ", "first use of entropy, uncertainty or reliability - all published."),
        ("Derived, not tuned: ", "w_t is an output of forward-backward; no α_t grid search."),
        ("Still a likelihood: ", "product-state EM keeps monotonicity."),
        ("Pre-registered and falsified: ", "H2 lost to the smoothed ramp, 125.3 vs 120.3 WER."),
    ]
    paras = [{"runs": [(a, 11.2, True, PINK_DARK, False), (b, 11.2, False, INK, False)], "space_after": 5}
             for a, b in nov]
    d.rich(s, 8.12, 2.05, 4.4, 3.5, paras)
    d.card(s, 0.62, 6.02, 12.09, 0.68, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.15, 11.7, 0.42,
           "The idea is sound and testable; it is not the thing that fixes the pipeline.",
           14, False, PINK_DARK)

    # ---------------------------------------------------------------- 6 architecture
    s = d.content_slide("Every step, from waveform to German", "4  ·  System architecture")
    blocks = [
        ("BLOCK 1", "Waveform → frames", "MFCC + CMVN", "deterministic"),
        ("BLOCK 2", "Frames → states", "GMM-HMM", "latent Markov"),
        ("BLOCK 3", "States → English", "beam search + LM", "MAP"),
        ("BLOCK 4", "English + German → alignment", "IBM1 + HMM", "latent alignments"),
        ("BLOCK 5", "Aligned English → German", "table + trigram", "conditional"),
    ]
    for i, (tag, head, method, prob) in enumerate(blocks):
        x = 0.62 + i * 2.46
        d.card(s, x, 1.12, 2.18, 1.62, fill=WHITE, line=PINK_LIGHT)
        d.label(s, x + 0.12, 1.22, 1.95, tag, 9.2)
        d.text(s, x + 0.12, 1.47, 1.95, 0.52, head, 12.4, True, PINK_DARK)
        d.text(s, x + 0.12, 2.02, 1.95, 0.25, method, 9.8, False, MUTED)
        d.text(s, x + 0.12, 2.35, 1.95, 0.22, prob.upper(), 8.4, True, PINK)
        if i < 4:
            d.text(s, x + 2.19, 1.72, 0.26, 0.35, "▶", 14, True, PINK)
    d.card(s, 0.62, 3.02, 7.1, 2.65)
    d.label(s, 0.82, 3.15, 6.6, "Data contract")
    d.card_title(s, 0.82, 3.40, 6.6, "Shapes at each boundary", 14)
    contract = [
        "48 kHz MP3  →  float32 16 kHz",
        "→  (T/160, 39) feature frames",
        "→  (frames, 120) state scores",
        "→  English words",
        "→  one source index per German word",
        "→  German words",
    ]
    d.rich(s, 0.82, 3.90, 6.55, 1.65,
           [{"runs": [(t, 12.2, False, INK, False)], "space_after": 3} for t in contract])
    d.card(s, 7.85, 3.02, 4.86, 2.65, fill=PINK_BG, line=PINK)
    d.label(s, 8.05, 3.15, 4.4, "Where the probability is")
    d.card_title(s, 8.05, 3.40, 4.4, "Only Blocks 2-5", 14)
    d.rich(s, 8.05, 3.90, 4.45, 1.6, [
        {"runs": [("Block 1: ", 11.2, True, PINK_DARK, False), ("none - arithmetic.", 11.2, False, INK, False)], "space_after": 4},
        {"runs": [("Blocks 2-3: ", 11.2, True, PINK_DARK, False), ("hidden phone states, transitions, emissions, search.", 11.2, False, INK, False)], "space_after": 4},
        {"runs": [("Block 4: ", 11.2, True, PINK_DARK, False), ("hidden alignments.", 11.2, False, INK, False)], "space_after": 4},
        {"runs": [("Block 5: ", 11.2, True, PINK_DARK, False), ("lexical and language probabilities.", 11.2, False, INK, False)], "space_after": 4},
    ])
    d.card(s, 0.62, 5.90, 12.09, 0.78, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.04, 11.7, 0.45,
           "Only Blocks 2-5 are probabilistic. Block 1 is arithmetic; it cannot supply an uncertainty signal.",
           13.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 7 block 1
    s = d.content_slide("Block 1 - Features: sound becomes numbers", "5  ·  Block 1")
    d.card(s, 0.62, 1.10, 6.55, 1.55)
    d.label(s, 0.82, 1.22, 6.1, "What it is")
    d.text(s, 0.82, 1.47, 6.15, 1.05,
           "25 ms windows every 10 ms · 26 mel filters · 13 MFCCs + 13 deltas + 13 delta-deltas · "
           "per-utterance CMVN · 100 frames per second · 39 numbers per frame.", 12.2, False, INK)
    d.card(s, 7.35, 1.10, 5.36, 1.55, fill=PINK_BG, line=PINK)
    d.label(s, 7.55, 1.22, 4.9, "Probability concept")
    d.card_title(s, 7.55, 1.47, 4.9, "None - deterministic", 14)
    d.text(s, 7.55, 1.88, 4.95, 0.65,
           "Same audio, same 39 numbers. No hidden variable. This block cannot supply uncertainty.", 11.5, False, INK)
    d.card(s, 0.62, 2.85, 12.09, 3.12)
    d.label(s, 0.82, 2.98, 11.6, "Formula")
    d.formula(s, 0.82, 3.28, 11.75, 1.95, [
        "X(t,k) = Σ_n x(tH + n) w(n) e^(-2πikn/N)          STFT, N = 400, H = 160",
        "M(t,m) = Σ_k |X(t,k)|² H_m(k)                        26 mel bands",
        "c(t,j) = Σ_m log M(t,m) cos(πj(m - 0.5)/26)         13 cepstra, j = 0..12",
        "x̂(t,j) = (c(t,j) - μ_j) / σ_j                       CMVN, per utterance",
    ], 12.2)
    d.text(s, 0.82, 5.30, 11.7, 0.55,
           "x waveform · w window · H hop · X spectrum · H_m mel filter · c cepstrum · μ/σ utterance statistics · x̂ final 39-dim vector",
           9.5, False, MUTED)
    d.card(s, 0.62, 6.08, 12.09, 0.58, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.18, 11.7, 0.38,
           "Deterministic but not arbitrary: 39 dimensions chosen so diagonal Gaussians in Block 2 are adequate.",
           12.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 8 block 2
    s = d.content_slide("Block 2 - Acoustic model: three recursions", "6  ·  Block 2")
    for i, (v, l) in enumerate([("40", "phones: SIL + 39 ARPAbet"), ("120", "HMM states: 3 per phone"),
                                ("16", "mixtures per state"), ("151,680", "GMM parameters")]):
        d.stat(s, 0.62 + i * 3.05, 1.10, 2.85, 0.88, v, l)
    d.card(s, 0.62, 2.12, 5.9, 1.55)
    d.label(s, 0.82, 2.24, 5.45, "The model")
    d.card_title(s, 0.82, 2.49, 5.45, "A left-to-right Markov chain", 13.6)
    d.text(s, 0.82, 2.90, 5.5, 0.68,
           "40 phones × 3 states = 120. From a state: stay with 0.7, advance with 0.3. Last state loops. "
           "Transitions are fixed in the reported runs.", 10.8, False, INK)
    d.card(s, 6.70, 2.12, 5.99, 1.55, fill=PINK_BG, line=PINK)
    d.label(s, 6.90, 2.24, 5.5, "Emissions")
    d.card_title(s, 6.90, 2.49, 5.5, "A diagonal Gaussian mixture", 13.6)
    d.formula(s, 6.90, 2.88, 5.6, 0.35,
              ["p(x|s) = Σ_k w_k N(x; μ_k, diag(σ²_k))"], 11.2)
    d.text(s, 6.90, 3.25, 5.6, 0.35,
           "16 components × 79 numbers = 1,264 per state; variance floor 0.001.", 10.2, False, MUTED)
    d.card(s, 0.62, 3.82, 7.2, 1.62)
    d.label(s, 0.82, 3.94, 6.7, "Inference")
    d.formula(s, 0.82, 4.22, 6.85, 0.95, [
        "α_t(j) = [Σ_i α_(t-1)(i) a_ij] b_j(x_t)          forward",
        "δ_t(j) = max_i [δ_(t-1)(i) a_ij] b_j(x_t)        Viterbi",
        "γ_t(i) = α_t(i) β_t(i) / P(X)                         posterior",
    ], 10.8)
    d.card(s, 7.95, 3.82, 4.76, 1.62, fill=WHITE, line=PINK)
    d.label(s, 8.15, 3.94, 4.35, "Learning + diagnostic")
    d.text(s, 8.15, 4.22, 4.4, 1.05,
           "Reported trainer: Viterbi hard alignment + refit, 2 passes before, 4 after. "
           "Exact Baum-Welch is implemented and tested.", 10.6, False, INK)
    d.card(s, 0.62, 5.58, 12.09, 0.92, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 5.66, 11.6, "The diagnostic that matters")
    d.text(s, 0.82, 5.92, 11.7, 0.45,
           "Frame accuracy 24.5% against 0.8% chance. The model discriminates, but far too weakly for recognition.",
           13, False, PINK_DARK)

    # ---------------------------------------------------------------- 9 block 3
    s = d.content_slide("Block 3 - Decoder: choose the best sentence", "7  ·  Block 3")
    d.card(s, 0.62, 1.10, 7.1, 2.50)
    d.label(s, 0.82, 1.22, 6.6, "The objective")
    d.formula(s, 0.82, 1.52, 6.75, 0.62,
              ["W = argmax_W [α log p(X|W) + β log P(W) + γ|W|]"], 12.5)
    d.text(s, 0.82, 2.22, 6.7, 0.62,
           "W candidate sentence · p(X|W) acoustic likelihood · P(W) language prior · |W| word count",
           9.8, False, MUTED)
    d.text(s, 0.82, 2.82, 6.7, 0.55,
           "α = 1.0 acoustic scale  ·  β = 0.6 language weight  ·  γ = 0.0 word penalty",
           11.2, True, PINK_DARK)
    d.card(s, 7.92, 1.10, 4.79, 2.50, fill=PINK_BG, line=PINK)
    d.label(s, 8.12, 1.22, 4.4, "The search")
    d.card_title(s, 8.12, 1.47, 4.4, "Token passing", 13.6)
    d.rich(s, 8.12, 1.88, 4.4, 1.55, [
        {"runs": [("Token = ", 10.8, True, PINK_DARK, False), ("(tree node, HMM state, last word).", 10.8, False, INK, False)], "space_after": 3},
        {"runs": [("Extend, score, recombine, prune. ", 10.8, False, INK, False), ("Top-200 shortlist.", 10.8, True, PINK_DARK, False)], "space_after": 3},
        {"runs": [("Recombination is an approximation; pruning can err.", 10.8, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 3.78, 12.09, 1.55, fill=WHITE, line=PINK)
    d.label(s, 0.82, 3.90, 11.6, "Language model")
    d.card_title(s, 0.82, 4.15, 11.6, "A smoothed bigram", 13.6)
    d.formula(s, 0.82, 4.54, 7.4, 0.42,
              ["P(w|h) = max(c(hw) - D, 0)/c(h) + D · N1+(h.)/c(h) · P(w|h')"], 11.2)
    d.text(s, 8.45, 4.52, 4.05, 0.65,
           "D = 0.75 · backoff to shorter contexts · <unk> for unseen words", 10.2, False, MUTED)
    d.card(s, 0.62, 5.52, 12.09, 0.95, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 5.68, 11.7, 0.62,
           "We change exactly one factor: α becomes w_t, a per-frame posterior. Everything else in the decoder stays the same.",
           13.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 10 block 3b
    s = d.content_slide("Block 3b - Reliability: a posterior, not a dial", "8  ·  Block 3b")
    for i, (v, l) in enumerate([("2", "reliability states"), ("240", "product states: 120 × 2"),
                                ("κ = 4", "variance inflation"), ("5", "EM iterations")]):
        d.stat(s, 0.62 + i * 3.05, 1.08, 2.85, 0.82, v, l)
    d.card(s, 0.62, 2.08, 6.85, 2.72)
    d.label(s, 0.82, 2.20, 6.4, "The change")
    d.formula(s, 0.82, 2.50, 6.5, 1.30, [
        "baseline:   α · log p(x_t|s_t)",
        "ours:       w_t · log p(x_t|s_t)",
        "",
        "w_t = P(r_t = reliable | X)",
        "P(x|s, unreliable) = N(x; μ_s, κΣ_s)",
    ], 11.6)
    d.text(s, 0.82, 3.95, 6.45, 0.65,
           "The weight is an output of forward-backward over the product chain. There is no α_t to tune.",
           10.8, False, INK)
    d.card(s, 7.65, 2.08, 5.06, 2.72, fill=PINK_BG, line=PINK)
    d.label(s, 7.85, 2.20, 4.6, "Measured")
    d.card_title(s, 7.85, 2.45, 4.6, "What the posterior does", 13.6)
    d.rich(s, 7.85, 2.88, 4.6, 1.75, [
        {"runs": [("Mean w_t: ", 10.8, True, PINK_DARK, False), ("0.861 / 0.964 / 0.987 at κ = 2 / 4 / 8.", 10.8, False, INK, False)], "space_after": 5},
        {"runs": [("Correlation with entropy: ", 10.8, True, PINK_DARK, False), ("+0.06 / +0.07 / +0.03.", 10.8, False, INK, False)], "space_after": 5},
        {"runs": [("It tracks frame fit, not state ambiguity. On clean audio, a quiet signal.", 10.8, False, INK, False)], "space_after": 5},
    ])
    d.card(s, 0.62, 5.00, 12.09, 1.02, fill=PINK_BG, line=RED)
    d.label(s, 0.82, 5.10, 11.6, "The result")
    d.text(s, 0.82, 5.35, 11.7, 0.55,
           "H2 failed: RA-HMM 125.3% vs smoothed entropy ramp 120.3% WER. Every weighting beat fixed, "
           "but for an uninteresting reason.", 13, False, RED)
    d.text(s, 0.82, 6.15, 11.7, 0.35,
           "The formulation is correct; the empirical result is negative. Both are reported.",
           11.5, False, MUTED)

    # ---------------------------------------------------------------- 11 block 4
    s = d.content_slide("Block 4 - Alignment: the second HMM", "9  ·  Block 4")
    for i, (v, l) in enumerate([("20,000", "sentence pairs"), ("25,792", "table source words"),
                                ("99.92%", "table coverage"), ("36,579", "German LM words")]):
        d.stat(s, 0.62 + i * 3.05, 1.08, 2.85, 0.82, v, l)
    d.card(s, 0.62, 2.08, 6.85, 2.70)
    d.label(s, 0.82, 2.20, 6.4, "The model")
    d.formula(s, 0.82, 2.50, 6.5, 1.10, [
        "P(f|e) = P(J|I) · Σ_a ∏_j P(a_j|a_(j-1), I) P(f_j|e_a_j)",
        "",
        "state = English position 0..I  ·  p0 = 0.2 empty word",
        "transition = jump width c(i - i'), normalised",
    ], 11.4)
    d.text(s, 0.82, 3.80, 6.45, 0.75,
           "The alignment is hidden. EM sums over it; Viterbi extracts the best one. The state space is "
           "I + 1 per sentence pair, not a fixed inventory.", 10.8, False, INK)
    d.card(s, 7.65, 2.08, 5.06, 2.70, fill=PINK_BG, line=PINK)
    d.label(s, 7.85, 2.20, 4.6, "Learning")
    d.card_title(s, 7.85, 2.45, 4.6, "IBM1 → HMM → Viterbi", 13.6)
    d.rich(s, 7.85, 2.88, 4.6, 1.7, [
        {"runs": [("IBM1: ", 10.8, True, PINK_DARK, False), ("5 EM iterations; every alignment equally likely.", 10.8, False, INK, False)], "space_after": 4},
        {"runs": [("HMM: ", 10.8, True, PINK_DARK, False), ("5 EM iterations, warm-started from IBM1.", 10.8, False, INK, False)], "space_after": 4},
        {"runs": [("Then Viterbi extraction and intersection/union symmetrisation.", 10.8, False, INK, False)], "space_after": 4},
    ])
    d.card(s, 0.62, 5.00, 12.09, 1.00, fill=WHITE, line=PINK)
    d.label(s, 0.82, 5.10, 11.6, "Measured")
    d.text(s, 0.82, 5.36, 11.7, 0.55,
           "IBM1 −893,163 → −641,292 · HMM −594,414 → −499,613 · monotone at every step. "
           "Fertility 0.962 · symmetry 0.58.", 12.2, False, INK)
    d.text(s, 0.82, 6.12, 11.7, 0.38,
           "No AER: the corpus has no human alignments. We report the learning curve instead of inventing a score.",
           10.8, False, MUTED)

    # ---------------------------------------------------------------- 12 block 5
    s = d.content_slide("Block 5 - Translation: phrasebook + grammar", "10  ·  Block 5")
    d.card(s, 0.62, 1.08, 7.1, 2.45)
    d.label(s, 0.82, 1.20, 6.6, "The score")
    d.formula(s, 0.82, 1.50, 6.75, 0.75,
              ["f = argmax_f Σ_j log p(f_j|e_i(j)) + λ Σ_j log P(f_j|f_(j-2), f_(j-1))"], 11.3)
    d.text(s, 0.82, 2.30, 6.7, 0.55,
           "f German sequence · e English words · p(f|e) lexical table · λ = 0.1 · null penalty −4",
           9.8, False, MUTED)
    d.text(s, 0.82, 2.85, 6.7, 0.45,
           "Monotone, word-based, raw-sum score. The final </s> probability is added.",
           10.8, False, INK)
    d.card(s, 7.92, 1.08, 4.79, 2.45, fill=PINK_BG, line=PINK)
    d.label(s, 8.12, 1.20, 4.4, "The limits")
    d.card_title(s, 8.12, 1.45, 4.4, "Deliberately simple", 13.6)
    d.rich(s, 8.12, 1.86, 4.4, 1.4, [
        {"runs": [("Monotone: ", 10.8, True, PINK_DARK, False), ("no reordering.", 10.8, False, INK, False)], "space_after": 3},
        {"runs": [("Word-based: ", 10.8, True, PINK_DARK, False), ("no phrases, one word per source word.", 10.8, False, INK, False)], "space_after": 3},
        {"runs": [("Beam 20, n-best 5, max 40 words.", 10.8, False, INK, False)], "space_after": 3},
    ])
    d.card(s, 0.62, 3.72, 3.85, 1.55)
    d.label(s, 0.82, 3.84, 3.4, "Gold English")
    d.text(s, 0.82, 4.10, 3.45, 0.55, "BLEU 7.46", 20, True, PINK_DARK)
    d.text(s, 0.82, 4.68, 3.45, 0.35, "chrF 34.65 · length 8.99 / 10.30", 10.5, False, MUTED)
    d.card(s, 4.72, 3.72, 3.85, 1.55)
    d.label(s, 4.92, 3.84, 3.4, "Cascade before")
    d.text(s, 4.92, 4.10, 3.45, 0.55, "BLEU 0.00", 20, True, RED)
    d.text(s, 4.92, 4.68, 3.45, 0.35, "chrF 0.27 · length 0.20 / 10.12", 10.5, False, MUTED)
    d.card(s, 8.82, 3.72, 3.89, 1.55, fill=PINK_BG, line=PINK)
    d.label(s, 9.02, 3.84, 3.4, "Cascade after repair")
    d.text(s, 9.02, 4.10, 3.45, 0.55, "BLEU 0.23", 20, True, PINK_DARK)
    d.text(s, 9.02, 4.68, 3.45, 0.50, "chrF 18.73 · length 14.55 / 10.12", 10.5, False, MUTED)
    d.card(s, 0.62, 5.52, 12.09, 0.95, fill=WHITE, line=PINK)
    d.text(s, 0.82, 5.68, 11.7, 0.62,
           "Even with perfect English, a monotone word-based decoder has a low ceiling. The chrF rise after the repair "
           "is a length artefact, not a translation win.", 12.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 13 metrics
    s = d.content_slide("Four metrics, and what each one measures", "11  ·  Evaluation")
    metrics = [
        ("WER", "Word error rate", "WER = (S + D + I) / N_ref",
         "S substitutions · D deletions · I insertions · N_ref reference words. Can exceed 100%."),
        ("FRAME ACCURACY", "The diagnostic", "argmax_j P(s_t = j | X) == true state",
         "Fraction of frames where the best state matches the true transcript. Chance 0.83%."),
        ("BLEU", "Translation, exact wording", "BLEU = BP · exp(Σ_n w_n log p_n)",
         "n-gram precision with a brevity penalty. Collapses if no 4-gram matches."),
        ("chrF", "Translation, characters", "chrF = (1+β²) P R / (β² P + R)",
         "Character n-gram F-score. Survives German compounding and inflection."),
    ]
    for i, (tag, head, formula, body) in enumerate(metrics):
        x = 0.62 + (i % 2) * 6.12
        y = 1.08 + (i // 2) * 2.35
        d.card(s, x, y, 5.92, 2.18)
        d.label(s, x + 0.18, y + 0.12, 5.5, tag)
        d.card_title(s, x + 0.18, y + 0.37, 5.5, head, 13.4)
        d.formula(s, x + 0.18, y + 0.78, 5.55, 0.38, [formula], 11.2)
        d.text(s, x + 0.18, y + 1.30, 5.55, 0.75, body, 11.2, False, INK)
    d.card(s, 0.62, 5.88, 12.09, 0.72, fill=PINK_BG, line=PINK)
    d.text(s, 0.82, 6.02, 11.7, 0.45,
           "WER and BLEU say that the system is bad. Frame accuracy says where.",
           13.5, False, PINK_DARK)

    # ---------------------------------------------------------------- 14 before
    s = d.content_slide("Before the fix: worse than silence", "12  ·  Results before the repair")
    for i, (v, l, c) in enumerate([
        ("24.5%", "frame state accuracy", RED),
        ("115.6%", "WER, validation, 100 utts", RED),
        ("121.4%", "WER, test, 300 utts", RED),
        ("7.46 / 0.00", "BLEU: gold / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.08, 2.85, 0.88, v, l, c)
    d.card(s, 0.62, 2.10, 7.15, 2.45)
    d.label(s, 0.82, 2.22, 6.7, "Recognition")
    d.table(s, 0.82, 2.52, 6.75, 1.75, [
        ["Run", "n", "WER", "S", "D", "I", "OOV"],
        ["validation", "100", "1.156", "855", "54", "195", "29.1%"],
        ["zero-OOV", "60", "1.102", "329", "31", "84", "0%"],
        ["test", "300", "1.214", "2,507", "112", "734", "24.3%"],
    ], [1.55, 0.45, 0.72, 0.7, 0.5, 0.55, 0.8], font_size=10.2, header_size=9.8)
    d.card(s, 7.95, 2.10, 4.76, 2.45, fill=PINK_BG, line=PINK)
    d.label(s, 8.15, 2.22, 4.35, "Ablation")
    d.table(s, 8.15, 2.52, 4.35, 1.75, [
        ["Condition", "WER"],
        ["fixed scale", "1.277"],
        ["entropy ramp", "1.231"],
        ["smoothed ramp", "1.203"],
        ["RA-HMM (ours)", "1.253"],
    ], [3.2, 1.05], font_size=10.3, header_size=9.8, right_cols=(1,))
    d.card(s, 0.62, 4.78, 12.09, 1.02, fill=WHITE, line=PINK)
    d.label(s, 0.82, 4.88, 11.6, "Diagnosis")
    d.text(s, 0.82, 5.14, 11.7, 0.55,
           "The acoustic model. Removing OOV barely helps (110.2%), so vocabulary is not the cause; "
           "frame accuracy 24.5% names the block.", 12.8, False, PINK_DARK)
    d.text(s, 0.82, 5.96, 11.7, 0.35,
           "Train WER equal to test WER on the earlier small model: underfitting, not overfitting.",
           10.8, False, MUTED)

    # ---------------------------------------------------------------- 15 repair
    s = d.content_slide("Four standard levers, tested together", "13  ·  The repair")
    d.table(s, 0.62, 1.08, 12.09, 3.55, [
        ["Lever", "Before", "After", "Why it should move frame accuracy"],
        ["Training data", "6,000 utts (8.8 h)", "20,000 utts (32.4 h)", "More frames per state; each Gaussian sees more evidence."],
        ["Re-estimation", "2 iterations", "4 iterations", "Each pass sharpens the alignment."],
        ["Mixtures", "8 per state", "16 per state", "More capacity for the spread of a phone."],
        ["Vocabulary", "2,000 words", "5,000 words", "Measured OOV 29.1% → 17.4% on validation."],
        ["Parallel training", "single core", "14 workers", "Makes the run affordable in hours, not days."],
    ], [1.6, 2.2, 2.2, 6.0], font_size=10.6, header_size=10.0)
    d.card(s, 0.62, 4.82, 5.9, 1.10, fill=PINK_BG, line=PINK)
    d.label(s, 0.82, 4.92, 5.45, "Still on the table")
    d.text(s, 0.82, 5.16, 5.5, 0.70,
           "Triphones with decision-tree tying: the largest lever, not in this run because the decoder "
           "must move from phone nodes to context-dependent states.", 9.8, False, INK)
    d.card(s, 6.70, 4.82, 6.01, 1.10, fill=PINK_BG, line=RED)
    d.label(s, 6.90, 4.92, 5.6, "Why we expected a real gain")
    d.text(s, 6.90, 5.16, 5.65, 0.70,
           "Frame accuracy was the quantity that failed, and all four levers act on it. The expectation "
           "was wrong: frame accuracy did not move, and WER rose.", 9.8, False, RED)
    d.card(s, 0.62, 6.05, 12.09, 0.62, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.15, 11.7, 0.42,
           "Same decoder, features, test set and metrics. The comparison is attributable - including the regression.",
           11.8, False, PINK_DARK)

    # ---------------------------------------------------------------- 16 after
    s = d.content_slide("After the repair: more data, worse recognition", "14  ·  Results after the repair")
    for i, (v, l, c) in enumerate([
        ("24.1%", "frame accuracy, same lexicon", RED),
        ("148.3%", "WER, validation", RED),
        ("145.4%", "WER, test", RED),
        ("7.46 / 0.23", "BLEU: gold / cascade", PINK_DARK),
    ]):
        d.stat(s, 0.62 + i * 3.05, 1.08, 2.85, 0.88, v, l, c)
    d.card(s, 0.62, 2.10, 8.55, 3.95)
    d.label(s, 0.82, 2.22, 8.1, "Comparison")
    d.table(s, 0.82, 2.52, 8.15, 3.30, [
        ["Metric", "Before", "After"],
        ["Frame accuracy, same 2k lexicon", "24.5%", "24.1%"],
        ["WER, validation", "115.6%", "148.3%"],
        ["WER, test", "121.4%", "145.4%"],
        ["OOV, validation", "29.1%", "17.4%"],
        ["BLEU, gold / cascade", "7.46 / 0.00", "7.46 / 0.23"],
        ["chrF, gold / cascade", "34.65 / 0.27", "34.65 / 18.73"],
        ["Cascade output length", "0.20 / 10.12", "14.55 / 10.12"],
    ], [4.0, 2.0, 2.0], font_size=10.4, header_size=9.8, right_cols=(1, 2))
    d.card(s, 9.35, 2.10, 3.36, 3.95, fill=PINK_BG, line=RED)
    d.label(s, 9.55, 2.22, 3.0, "Reading the result")
    d.rich(s, 9.55, 2.52, 3.0, 3.35, [
        {"runs": [("The repair did not fix recognition.", 10.8, True, RED, False)], "space_after": 5},
        {"runs": [("Frame accuracy stayed at 24.1%; WER rose to 148.3%.", 10.2, False, INK, False)], "space_after": 5},
        {"runs": [("The 2k-vocabulary rerun gives 152.9%; the acoustic model itself regressed.", 10.2, False, INK, False)], "space_after": 5},
        {"runs": [("More confident, not more correct: margin 2.63 → 2.90 nats.", 10.2, False, INK, False)], "space_after": 5},
        {"runs": [("Cascade chrF is a length artefact: 14.55 vs 10.12 words.", 10.2, False, INK, False)], "space_after": 5},
    ])
    d.card(s, 0.62, 6.18, 12.09, 0.50, fill=WHITE, line=RED)
    d.text(s, 0.82, 6.26, 11.7, 0.35,
           "The diagnosis found the block; four levers were not enough.", 12.5, True, RED)

    # ---------------------------------------------------------------- 17 conclusion
    s = d.content_slide("What we learned, stated so it can be checked", "15  ·  Conclusion")
    d.card(s, 0.62, 1.08, 7.55, 4.62)
    d.label(s, 0.82, 1.20, 7.1, "Five findings")
    findings = [
        ("1  The cascade is limited by its first block.", "Gold English 7.46 BLEU; through the cascade, 0.23 even after the repair."),
        ("2  The failure was diagnosable.", "Frame accuracy 24.5% vs 0.83% chance; train WER equal to test WER: underfitting."),
        ("3  Uncertainty weighting does not fix a weak model.", "H2 failed: 125.3% vs smoothed 120.3%."),
        ("4  The standard repair did not work at this scale.", "Frame accuracy 24.1%, validation WER 148.3%, test WER 145.4%."),
        ("5  The formulation is still sound.", "Reliability as a latent state; verified against brute-force enumeration."),
    ]
    paras = []
    for head, body in findings:
        paras.append({"runs": [(head, 11.2, True, PINK_DARK, False)], "space_after": 1})
        paras.append({"runs": [(body, 10.8, False, INK, False)], "space_after": 6})
    d.rich(s, 0.82, 1.52, 7.1, 3.95, paras)
    d.card(s, 8.35, 1.08, 4.36, 4.62, fill=PINK_BG, line=PINK)
    d.label(s, 8.55, 1.20, 3.95, "Delivered")
    d.card_title(s, 8.55, 1.45, 3.95, "What exists and can be rerun", 12.8)
    d.rich(s, 8.55, 1.88, 3.95, 1.85, [
        {"runs": [("14 modules, 244 unit tests, six invariants.", 10.4, False, INK, False)], "space_after": 4},
        {"runs": [("Four papers implemented. Dataset verified 24/24.", 10.4, False, INK, False)], "space_after": 4},
        {"runs": [("One-command reproduction: scripts/run_all.py.", 10.4, False, INK, False)], "space_after": 4},
        {"runs": [("Two measured negative results.", 10.4, True, PINK_DARK, False)], "space_after": 4},
    ])
    d.label(s, 8.55, 3.82, 3.95, "Next")
    d.text(s, 8.55, 4.08, 3.95, 1.45,
           "Triphones with decision-tree tying · controlled mixture ablation · phrase-based decoder · "
           "controlled-corruption condition.", 10.2, False, INK)
    d.card(s, 0.62, 5.88, 12.09, 0.72, fill=WHITE, line=PINK)
    d.text(s, 0.82, 6.00, 11.7, 0.48,
           "We found the broken block, proved it with a metric, tested the standard levers, and reported that they did not fix it.",
           11.8, False, PINK_DARK)

    notes = [
        "Introduce the team and the course. One sentence: English audio in, German text out. State the honest headline: two negative results, both measured.",
        "Three parts: problem and plan, each block and its probability, then measurement. Every formula has a legend; every number comes from a result file.",
        "One acoustic weight alpha for every frame. Three gaps: objective stops being a probability; reliability is circular or unvalidated; temporal structure is absent. Our question: can reliability be a state?",
        "320,492 rows, 480.9 hours, speaker-disjoint. Test is 2.6 dB quieter and 12% slower, so CMVN is mandatory. Clean data means the failure is ours.",
        "Product state (s_t, r_t), variance inflation kappa, posterior weight w_t. Narrow claim only: formulation and measurement, not first use, not novelty.",
        "Five blocks. Data contract: 16 kHz, T/160 frames, 39 numbers, states, words, alignment, German. Only Blocks 2-5 are probabilistic.",
        "Block 1 is deterministic: 25 ms windows, 10 ms hop, 26 mel filters, 13 MFCC + deltas, CMVN, 39 dimensions. It cannot supply uncertainty.",
        "Block 2: 40 phones, 3 states each, 120 states; 16 mixtures; forward, Viterbi, EM. Frame accuracy 24.5% against 0.8% chance is the bottleneck.",
        "Block 3: MAP objective with alpha, beta, gamma; bigram LM; token passing with top-200 shortlist. We change exactly one factor: alpha becomes w_t.",
        "Block 3b: product chain, kappa=4, posterior w_t. Kappa saturates; H2 failed: 125.3 vs 120.3 WER.",
        "Block 4: IBM1 then HMM alignment; states are English positions; p0=0.2. 25,792-word table, 99.92% coverage, 36,579-word German LM. No AER.",
        "Block 5: monotone word-based decoder; lambda=0.1, null=-4. Gold 7.46; cascade 0.00 before, 0.23 after but length 14.55 vs 10.12, so the chrF rise is an artefact.",
        "WER, frame accuracy, BLEU, chrF. WER and BLEU say that it is bad; frame accuracy says where.",
        "Before: 24.5% frame accuracy, 115.6 validation WER, 121.4 test WER. Ablation: fixed 127.7, entropy 123.1, smoothed 120.3, ours 125.3. Diagnosis: acoustic model.",
        "Repair: 20k utterances, 4 iterations, 16 mixtures, 5k vocabulary, 14 workers. OOV fell to 17.4%, but the expectation was wrong: frame accuracy did not move and WER rose.",
        "After: 24.1% frame accuracy, 148.3% validation WER, 145.4% test WER. The 2k-vocabulary rerun gives 152.9%, so the acoustic model itself regressed. The repair did not work.",
        "Five findings. The cascade is limited by its first block; the failure was diagnosable; uncertainty weighting does not fix a weak model; the standard repair did not work; the formulation is still sound. Two measured negative results.",
        "Thank the audience and invite questions. The detailed walkthrough is in docs/project_guide.pdf.",
    ]
    for i, sl in enumerate(d.prs.slides):
        if i < len(notes):
            sl.notes_slide.notes_text_frame.text = notes[i]
    d.closing_slide()
    d.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
