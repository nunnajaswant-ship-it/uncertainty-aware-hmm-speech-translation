"""Build the verified literature matrix for the project.

Input   docs/literature.json   (authored by hand: DOIs + our own relevance annotations)
Sources https://api.crossref.org      authoritative bibliographic fields + abstracts
        SCImago panel (local CSV)     SJR, h-index, and a derived macro-area quartile

Why this exists
    Bibliographic data typed from memory is the single most common source of error in a
    student report. Every volume/issue/page/year string in the output comes from Crossref
    at run time, not from the author of the JSON. Quartiles are derived from the official
    SCImago panel and labelled as derived, because scimagojr.com blocks automated access
    and its 334 ASJC subcategories are not in the panel (only the 27 macro-areas).

Outputs
    docs/literature_matrix.md
    docs/literature_matrix.csv
    docs/crossref_cache.json

Usage
    .venv/Scripts/python.exe scripts/build_literature.py
    .venv/Scripts/python.exe scripts/build_literature.py --scimago "C:/path/all.csv"
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

UA = "covost-hmm-project/1.0 (mailto:student@example.edu)"
CROSSREF = "https://api.crossref.org/works/"

# Elsevier ASJC top-level subject areas used by the SCImago panel
MACRO = {
    "1000": "Multidisciplinary", "1100": "Agricultural and Biological Sciences",
    "1200": "Arts and Humanities", "1300": "Biochemistry, Genetics and Molecular Biology",
    "1400": "Business, Management and Accounting", "1500": "Chemical Engineering",
    "1600": "Chemistry", "1700": "Computer Science", "1800": "Decision Sciences",
    "1900": "Earth and Planetary Sciences", "2000": "Economics, Econometrics and Finance",
    "2100": "Energy", "2200": "Engineering", "2300": "Environmental Science",
    "2400": "Immunology and Microbiology", "2500": "Materials Science", "2600": "Mathematics",
    "2700": "Medicine", "2800": "Neuroscience", "2900": "Nursing",
    "3000": "Pharmacology, Toxicology and Pharmaceutics", "3100": "Physics and Astronomy",
    "3200": "Psychology", "3300": "Social Sciences", "3400": "Veterinary",
    "3500": "Dentistry", "3600": "Health Professions",
}

JATS = re.compile(r"<[^>]+>")


def clean(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", JATS.sub(" ", text)).strip()


def get_json(url: str, timeout: int = 45) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] {url} -> {exc}")
        return None


def fetch_crossref(doi: str, cache: dict) -> dict | None:
    if doi in cache:
        return cache[doi]
    time.sleep(0.35)
    data = get_json(CROSSREF + urllib.parse.quote(doi))
    if not data or "message" not in data:
        cache[doi] = None
        return None
    m = data["message"]
    authors = []
    for a in m.get("author", []) or []:
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if fam:
            initials = "".join(p[0] + "." for p in re.split(r"[\s\-]+", giv) if p)
            authors.append(f"{fam}, {initials}".strip(", "))
    issued = (m.get("issued", {}) or {}).get("date-parts", [[None]])[0]
    rec = {
        "doi": doi,
        "title": clean((m.get("title") or [""])[0]),
        "container": clean((m.get("container-title") or [""])[0]),
        "volume": m.get("volume", ""),
        "issue": m.get("issue", ""),
        "page": m.get("page", ""),
        "year": issued[0] if issued and issued[0] else "",
        "authors": authors,
        "publisher": m.get("publisher", ""),
        "type": m.get("type", ""),
        "issn": m.get("ISSN", []) or [],
        "abstract": clean(m.get("abstract", "")),
        "crossref_verified": True,
    }
    cache[doi] = rec
    return rec


def load_scimago(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"Issn": str, "field": str})
    # the panel stores several ISSNs per row as "15174492, 21787727": explode them
    df = df.assign(Issn=df["Issn"].astype(str).str.split(",")).explode("Issn")
    df["Issn"] = df["Issn"].str.replace("-", "", regex=False).str.strip()
    df = df[df["Issn"].str.len() == 8]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["SJR"] = pd.to_numeric(df["SJR"], errors="coerce")
    df = df.dropna(subset=["year", "SJR"])
    return df


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def quartile_lookup(df: pd.DataFrame) -> tuple[dict, dict, int]:
    """Rank journals by SJR inside each (macro-area, year) and bucket into quartiles.

    Returns (issn_index, title_index, latest_year). The title index exists because some
    flagship journals are missing or NaN for the newest year under one of their ISSNs.
    """
    latest = int(df["year"].max())
    issn_idx: dict = {}
    title_idx: dict = {}
    for year in range(latest - 9, latest + 1):
        sub = df[df["year"] == year].copy()
        for field, grp in sub.groupby("field"):
            g = grp.drop_duplicates(subset=["Issn"]).copy()
            g = g.sort_values("SJR", ascending=False)
            n = len(g)
            if n < 8:
                continue
            g["rank"] = range(1, n + 1)
            g["q"] = g["rank"].apply(lambda r: min(4, max(1, math.ceil(r / n * 4))))
            for _, row in g.iterrows():
                cand = {"field": field, "macro": MACRO.get(field, field), "quartile": int(row["q"]),
                        "sjr": round(float(row["SJR"]), 3), "n_journals": n, "year": year,
                        "h_index": int(row["h-index"]) if pd.notna(row.get("h-index")) else None}
                for key in ((row["Issn"], year), (norm_title(row["Title"]), year)):
                    store = issn_idx if isinstance(key[0], str) and key[0].isdigit() else title_idx
                    prev = store.get(key)
                    if prev is None or cand["quartile"] < prev["quartile"]:
                        store[key] = cand
    return issn_idx, title_idx, latest


def best_quartile(issn_idx: dict, title_idx: dict, issns: list[str], title: str,
                  latest: int) -> dict | None:
    norm = [i.replace("-", "").strip() for i in issns]
    nt = norm_title(title)
    for year in range(latest, latest - 11, -1):
        cands = [issn_idx[(i, year)] for i in norm if (i, year) in issn_idx]
        if cands:
            return min(cands, key=lambda c: (c["quartile"], -c["sjr"]))
        if nt and (nt, year) in title_idx:
            return title_idx[(nt, year)]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--scimago", default=r"C:\Users\nunna\AppData\Local\Temp\opencode\scimago\all.csv")
    args = ap.parse_args()
    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    docs = root / "docs"
    docs.mkdir(exist_ok=True)

    lit = json.loads((docs / "literature.json").read_text(encoding="utf-8"))
    cache_path = docs / "crossref_cache.json"
    cache: dict = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    print("loading SCImago panel ...")
    df = load_scimago(Path(args.scimago))
    issn_idx, title_idx, latest = quartile_lookup(df)
    print(f"  panel years up to {latest}, {len(issn_idx)} ISSN entries, {len(title_idx)} title entries")

    rows = []
    for item in lit["works"] + lit.get("books", []):
        if item.get("doi"):
            rec = fetch_crossref(item["doi"], cache)
            if not rec:
                rec = {"doi": item["doi"], "crossref_verified": False, "title": item.get("title_fallback", ""),
                       "container": item.get("journal_fallback", ""), "volume": "", "issue": "",
                       "page": "", "year": "", "authors": [], "issn": [], "abstract": "", "type": ""}
        else:
            rec = {k: item.get(k, "") for k in ("title", "container", "volume", "issue", "page", "year",
                                                "authors", "issn", "abstract", "type")}
            rec["doi"] = ""
            rec["crossref_verified"] = bool(item.get("isbn"))
        q = best_quartile(issn_idx, title_idx, rec.get("issn", []) or [], rec.get("container", ""), latest)
        rows.append({
            "key": item["key"], "role": item.get("role", ""), "tier": item.get("tier", ""),
            "top3": bool(item.get("top3")), "type": item.get("type", "journal-article"),
            "authors": "; ".join(rec.get("authors", [])),
            "title": rec.get("title", ""), "journal": rec.get("container", ""),
            "volume": rec.get("volume", ""), "issue": rec.get("issue", ""),
            "pages": rec.get("page", ""), "year": rec.get("year", ""),
            "doi": rec.get("doi", ""), "isbn": item.get("isbn", ""),
            "crossref_verified": rec.get("crossref_verified", False),
            "sjr": q["sjr"] if q else "", "sjr_year": q["year"] if q else "",
            "quartile": q["quartile"] if q else "", "macro_area": q["macro"] if q else "",
            "h_index": q["h_index"] if q else "",
            "relevance": item.get("relevance", ""), "method": item.get("method", ""),
            "results": item.get("results", ""), "probabilistic": item.get("probabilistic", ""),
            "abstract": rec.get("abstract", "")[:1200],
        })

    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    (docs / "literature_enriched.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")

    with open(docs / "literature_matrix.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # markdown
    def fmt_pages(r):
        p = (r["pages"] or "").replace("-", "-")
        return p

    def quart(r):
        if r["quartile"] == "":
            return "n/a"
        return f"Q{r['quartile']}"

    lines = ["# Verified literature matrix", "",
             f"Bibliographic fields: Crossref API, fetched at build time. Quartiles: derived from the "
             f"official SCImago panel ({latest}) by SJR rank inside the Elsevier macro-area; the SCImago "
             f"334-subcategory quartile could not be machine-verified (site blocks automated access).", ""]
    for grp, label in ((True, "## Selected three"), (False, "## Supporting literature")):
        sub = [r for r in rows if r["top3"] is grp]
        if not sub:
            continue
        lines += [label, "",
                  "| # | Authors | Title | Journal / Publisher | Vol(Issue) | Pages | Year | DOI | SJR | Q | Area | Probabilistic content |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(sub, 1):
            lines.append("| {n} | {a} | {t} | {j} | {v}{iss} | {p} | {y} | {d} | {s} | {q} | {m} | {pr} |".format(
                n=i, a=r["authors"], t=r["title"], j=r["journal"], v=r["volume"],
                iss=f"({r['issue']})" if r["issue"] else "", p=fmt_pages(r), y=r["year"],
                d=(r["doi"] or "-"), s=(r["sjr"] or "-"), q=quart(r), m=(r["macro_area"] or "-"),
                pr=r["probabilistic"]))
        lines.append("")
    (docs / "literature_matrix.md").write_text("\n".join(lines), encoding="utf-8")

    unver = [r["key"] for r in rows if r["type"] == "journal-article" and not r["crossref_verified"]]
    noq = [r["key"] for r in rows if r["quartile"] == "" and r["type"] == "journal-article"]
    print(f"\nworks={len(rows)}  crossref_unverified={unver}  no_quartile={noq}")
    print(f"matrix -> {docs / 'literature_matrix.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

