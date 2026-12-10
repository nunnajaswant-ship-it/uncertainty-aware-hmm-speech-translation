"""Build the complete project guide (HTML and PDF) from docs/project_guide.md.

The renderer is deliberately small and dependency-free. It supports headings,
tables, code fences, ordered and unordered lists, blockquotes, bold, italic and
inline code, which is all the guide uses.

Usage
    python scripts/build_guide.py
    python scripts/build_guide.py --no-pdf
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def inline(text: str) -> str:
    """Inline formatting for the guide.

    Only code spans and bold are enabled. Single asterisks are multiplication
    signs in this document, not italic markers, so they must stay literal.
    """
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text

CSS = """
@page { size: A4; margin: 17mm 15mm 17mm 15mm; }
body {
  font-family: Georgia, 'Times New Roman', serif;
  font-size: 10.5pt; line-height: 1.55; color: #14181d; margin: 0;
  max-width: 190mm; margin-left: auto; margin-right: auto;
}
h1 {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: 19pt; line-height: 1.2;
  margin: 0 0 4mm; page-break-before: always; page-break-after: avoid;
  letter-spacing: -0.01em;
}
h1:first-of-type { page-break-before: avoid; font-size: 25pt; margin-bottom: 2mm; }
h2 {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: 13.4pt; line-height: 1.25;
  margin: 7mm 0 2.5mm; border-bottom: 1.5px solid #1d4ed8; padding-bottom: 1.4mm;
  page-break-after: avoid;
}
h3 {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: 11.2pt; margin: 5mm 0 1.8mm;
  color: #163ba8; page-break-after: avoid;
}
h4 { font-size: 10.5pt; margin: 4mm 0 1.5mm; page-break-after: avoid; }
p { margin: 0 0 2.5mm; text-align: justify; }
ul, ol { margin: 0 0 3mm; padding-left: 6mm; }
li { margin-bottom: 1.1mm; }
code {
  font-family: Consolas, 'Courier New', monospace; font-size: .87em;
  background: #eef1f5; padding: 0 1.5px; border-radius: 2px;
}
pre {
  font-family: Consolas, 'Courier New', monospace; font-size: 8.6pt; line-height: 1.45;
  background: #f5f8fc; border-left: 3px solid #1d4ed8; padding: 2.4mm 3.2mm;
  overflow-x: auto; page-break-inside: avoid; margin: 0 0 3mm;
}
pre code { background: none; padding: 0; }
table {
  width: 100%; border-collapse: collapse; font-size: 8.7pt; margin: 2.4mm 0 4mm;
  page-break-inside: auto;
}
th {
  text-align: left; padding: 1.6mm 2mm; background: #fafbfc;
  border-bottom: 1px solid #d5dde7; font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 8.1pt; text-transform: uppercase; letter-spacing: .04em; color: #48566a;
}
td { padding: 1.5mm 2mm; border-bottom: 1px solid #eef1f5; vertical-align: top; }
tr { page-break-inside: avoid; }
tr:last-child td { border-bottom: none; }
hr { border: none; border-top: 1px solid #e2e7ee; margin: 5mm 0; }
blockquote {
  border-left: 3px solid #9db8ea; margin: 0 0 3mm; padding: 1.5mm 0 1.5mm 4mm;
  color: #243040; background: #fbfcfe; page-break-inside: avoid;
}
blockquote p { margin: 0; }
.toc {
  border: 1px solid #e2e7ee; border-radius: 5px; padding: 4mm 5mm;
  margin: 4mm 0 6mm; background: #fbfcfe; column-count: 2; column-gap: 8mm;
  font-family: 'Segoe UI', Arial, sans-serif; font-size: 9pt; line-height: 1.35;
}
.toc .toc-h1 { font-weight: 700; color: #163ba8; margin: 2mm 0 1mm; break-after: avoid; }
.toc .toc-h2 { margin: 0 0 .8mm; color: #243040; }
.toc a { color: inherit; text-decoration: none; }
.toc a:hover { color: #1d4ed8; }
.pending { background: #fdf6ea; border-left: 3px solid #a45c07; padding: 2mm 3mm; }
@media screen {
  body { background: #fff; padding: 10mm 0; }
  h1 { border-top: 1px solid #eef1f5; padding-top: 8mm; }
  h1:first-of-type { border-top: none; padding-top: 0; }
}
"""


def render_guide(md: str) -> str:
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
            out.append("<pre><code>" + "\n".join(block) + "</code></pre>")
            continue

        if line.startswith("|") and i + 1 < len(lines) and set(
            lines[i + 1].replace("|", "").strip()
        ) <= set("-: "):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t = ["<table><thead><tr>"]
            t += [f"<th>{inline(h)}</th>" for h in header]
            t.append("</tr></thead><tbody>")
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

        if line.startswith(">"):
            chunks: list[str] = []
            current: list[str] = []
            while i < len(lines) and lines[i].startswith(">"):
                text = lines[i].lstrip(">").strip()
                if text:
                    current.append(text)
                elif current:
                    chunks.append(" ".join(current))
                    current = []
                i += 1
            if current:
                chunks.append(" ".join(current))
            out.append(
                "<blockquote>"
                + "<br><br>".join(inline(c) for c in chunks)
                + "</blockquote>"
            )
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

        if line.strip() == "":
            i += 1
            continue

        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
            r"^(#{1,4}\s|```|\||\s*[-*]\s|\s*\d+\.\s|>)", lines[i]
        ):
            para.append(lines[i])
            i += 1
        joined = " ".join(para)
        cls = ' class="pending"' if "[[PENDING" in joined else ""
        out.append(f"<p{cls}>{inline(joined)}</p>")

    return "\n".join(out)


def add_ids_and_toc(body: str) -> tuple[str, str]:
    entries: list[tuple[int, str, str]] = []

    def repl(m: re.Match) -> str:
        level = int(m.group(1))
        inner = m.group(2)
        plain = re.sub(r"<[^>]+>", "", inner)
        slug = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:70]
        if not slug:
            slug = f"section-{len(entries) + 1}"
        used = {e[2] for e in entries}
        base = slug
        n = 2
        while slug in used:
            slug = f"{base}-{n}"
            n += 1
        entries.append((level, plain, slug))
        return f'<h{level} id="{slug}">{inner}</h{level}>'

    body = re.sub(r"<h([12])>(.*?)</h\1>", repl, body, flags=re.S)

    toc = ['<nav class="toc">']
    for level, plain, slug in entries:
        cls = "toc-h1" if level == 1 else "toc-h2"
        toc.append(f'<div class="{cls}"><a href="#{slug}">{html.escape(plain)}</a></div>')
    toc.append("</nav>")
    toc_html = "\n".join(toc)

    # Put the contents page after the introductory block, just before Part A.
    marker = "<hr>"
    if marker in body:
        head, tail = body.split(marker, 1)
        body = head + marker + toc_html + tail
    else:
        body = toc_html + body
    return body, toc_html


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    md_path = DOCS / "project_guide.md"
    md = md_path.read_text(encoding="utf-8")
    body = render_guide(md)
    body, _ = add_ids_and_toc(body)

    doc = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
        '<title>Complete Project Guide and Speaker Script</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    html_path = DOCS / "project_guide.html"
    html_path.write_text(doc, encoding="utf-8")
    print(f"wrote {html_path} ({len(doc)} chars)")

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

    pdf = DOCS / "project_guide.pdf"
    uri = "file:///" + str(html_path).replace("\\", "/").replace(" ", "%20")
    subprocess.run(
        [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=12000",
            f"--print-to-pdf={pdf}",
            uri,
        ],
        check=False,
    )
    if pdf.exists():
        print(f"wrote {pdf} ({pdf.stat().st_size} bytes)")
    else:
        print("PDF failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
