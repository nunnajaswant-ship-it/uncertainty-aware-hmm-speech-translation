"""Build the paper PDF from docs/paper/paper.md.

A deliberately small Markdown renderer (headings, tables, code fences, lists, emphasis) so the
document has no external toolchain dependency. The generated tables are spliced in where the
draft contains the [[TABLES]] marker.

Usage
    python scripts/build_paper.py
    python scripts/build_paper.py --no-pdf     # HTML only
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "docs" / "paper"

CSS = """
@page { size: A4; margin: 18mm 17mm 16mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.4pt; line-height: 1.55;
       color: #14181d; margin: 0; }
h1 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 19pt; line-height: 1.2; margin: 0 0 6mm; }
h2 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 13.5pt; margin: 8mm 0 3mm;
     border-bottom: 1.5px solid #1d4ed8; padding-bottom: 1.5mm; }
h3 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11.4pt; margin: 6mm 0 2mm; color: #163ba8; }
h4 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.4pt; margin: 4mm 0 1.5mm; }
p { margin: 0 0 2.6mm; text-align: justify; }
ul, ol { margin: 0 0 3mm; padding-left: 6mm; }
li { margin-bottom: 1.2mm; }
code { font-family: Consolas, monospace; font-size: .88em; background: #eef1f5; padding: 0 1.5px; }
pre { font-family: Consolas, monospace; font-size: 9pt; background: #f5f8fc; border-left: 3px solid #1d4ed8;
      padding: 2.5mm 3.5mm; overflow-x: auto; page-break-inside: avoid; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; margin: 2.5mm 0 4mm; }
th { text-align: left; padding: 1.7mm 2mm; background: #fafbfc; border-bottom: 1px solid #d5dde7;
     font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.3pt; text-transform: uppercase;
     letter-spacing: .04em; color: #48566a; }
td { padding: 1.6mm 2mm; border-bottom: 1px solid #eef1f5; vertical-align: top; }
tr:last-child td { border-bottom: none; }
hr { border: none; border-top: 1px solid #e2e7ee; margin: 6mm 0; }
blockquote { border-left: 3px solid #e2e7ee; margin: 0 0 3mm; padding-left: 4mm; color: #48566a; }
.pending { background: #fdf6ea; border-left: 3px solid #a45c07; padding: 2mm 3mm; font-size: 9.6pt; }
"""


def inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = text.replace("[[PENDING]]", '<span style="color:#a45c07">[pending]</span>')
    return text


def render(md: str) -> str:
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(html.escape(lines[i]))
                i += 1
            i += 1
            out.append("<pre>" + "\n".join(block) + "</pre>")
            continue

        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t = ["<table><thead><tr>"] + [f"<th>{inline(h)}</th>" for h in header] + ["</tr></thead><tbody>"]
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue

        if line.strip() == "---":
            out.append("<hr>")
            i += 1
            continue

        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ol>")
            continue

        if line.startswith(">"):
            out.append(f"<blockquote>{inline(line.lstrip('> '))}</blockquote>")
            i += 1
            continue

        if line.strip() == "":
            i += 1
            continue

        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,4}\s|```|\||\s*[-*]\s|\s*\d+\.\s)", lines[i]):
            para.append(lines[i])
            i += 1
        joined = " ".join(para)
        cls = ' class="pending"' if "[[PENDING" in joined else ""
        out.append(f"<p{cls}>{inline(joined)}</p>")

    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    md = (PAPER / "paper.md").read_text(encoding="utf-8")
    tables = PAPER / "tables.md"
    if "[[TABLES]]" in md and tables.exists():
        md = md.replace("[[TABLES]]", tables.read_text(encoding="utf-8"))
    elif tables.exists() and "[[PENDING: generated tables" in md:
        md = md.replace("`[[PENDING: generated tables are inserted here by scripts/make_tables.py]]`",
                        tables.read_text(encoding="utf-8"))

    body = render(md)
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Reliability as a Latent State</title><style>{CSS}</style></head><body>{body}</body></html>"""
    html_path = PAPER / "paper.html"
    html_path.write_text(doc, encoding="utf-8")
    print(f"wrote {html_path}")

    if args.no_pdf:
        return 0

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge = next((p for p in edge_candidates if p.exists()), None)
    if edge is None:
        print("Edge not found; HTML written, PDF skipped")
        return 0
    pdf = PAPER / "paper.pdf"
    uri = "file:///" + str(html_path).replace("\\", "/").replace(" ", "%20")
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-sandbox",
                    "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={pdf}", uri], check=False)
    print(f"wrote {pdf} ({pdf.stat().st_size} bytes)" if pdf.exists() else "PDF failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
