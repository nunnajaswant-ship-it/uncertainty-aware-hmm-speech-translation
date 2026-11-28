"""Look up SCImago SJR and a derived quartile for a list of journals by ISSN.

Quartile method (stated again because every table depends on it): journals are ranked by SJR
inside each Elsevier macro-area and year in the official SCImago panel, and buckets are
1..4 by rank. This is a DERIVED quartile, not the published 334-subcategory one, because
scimagojr.com blocks automated access. Report it as derived and name the macro-area.

Usage:
    .venv/Scripts/python.exe scripts/journal_quartile_lookup.py 1094-6969 1558-7916 ...
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

PANEL = Path(r"C:\Users\nunna\AppData\Local\Temp\opencode\scimago\all.csv")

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


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    wanted = [w.replace("-", "").strip() for w in sys.argv[1:]]

    df = pd.read_csv(PANEL, dtype={"Issn": str, "field": str})
    df = df.assign(Issn=df["Issn"].astype(str).str.split(",")).explode("Issn")
    df["Issn"] = df["Issn"].str.replace("-", "", regex=False).str.strip()
    df = df[df["Issn"].str.len() == 8]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["SJR"] = pd.to_numeric(df["SJR"], errors="coerce")
    df = df.dropna(subset=["year", "SJR"])

    latest = int(df["year"].max())
    print(f"panel year {latest}\n")
    print(f"{'ISSN':<10}{'Q':>4}{'SJR':>8}{'#jrn':>7}  {'macro-area':<26} title")
    for issn in wanted:
        best = None
        for year in range(latest, latest - 6, -1):
            sub = df[df["year"] == year]
            rows = sub[sub["Issn"] == issn]
            if rows.empty:
                continue
            cands = []
            for _, r in rows.iterrows():
                grp = sub[sub["field"] == r["field"]].drop_duplicates(subset=["Issn"])
                n = len(grp)
                if n < 8:
                    continue
                rank = int((grp["SJR"] > r["SJR"]).sum()) + 1
                q = min(4, max(1, math.ceil(rank / n * 4)))
                cands.append((q, -r["SJR"], r["field"], r["SJR"], n, r["Title"]))
            if cands:
                q, negsjr, field, sjr, n, title = min(cands)
                best = (q, -negsjr, field, n, title, year)
                break
        if best:
            q, sjr, field, n, title, year = best
            print(f"{issn:<10}{'Q'+str(q):>4}{sjr:>8.3f}{n:>7}  "
                  f"{MACRO.get(field, field)[:25]:<26} {title[:44]}  ({year})")
        else:
            print(f"{issn:<10}{'--':>4}{'-':>8}{'-':>7}  {'not in panel (discontinued?)':<26}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
