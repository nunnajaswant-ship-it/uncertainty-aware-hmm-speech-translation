"""Generate every table in the paper from experiments/*.json.

No number in the paper may be typed by hand: this script reads the experiment artefacts and
writes Markdown. If a result file is missing, the table says so rather than inventing a value.

Usage
    python scripts/make_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import common  # noqa: E402


def load_all() -> dict[str, dict]:
    out = {}
    for p in sorted((common.EXPERIMENTS).glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main() -> int:
    runs = load_all()
    lines = ["# Generated tables", "",
             "Produced by `scripts/make_tables.py` from `experiments/*.json`. Do not edit by hand.", ""]

    # ---- Table 1: recognition ----
    lines += ["## Table 1 - Recognition", "",
              "| Run | Split | n | WER | S | D | I | OOV token rate |",
              "|---|---|---|---|---|---|---|---|"]
    any_rec = False
    for k, r in runs.items():
        if not k.startswith("decode_"):
            continue
        any_rec = True
        lines.append(f"| {k} | {r.get('split')} | {r.get('n')} | {fmt(r.get('wer'),3)} | "
                     f"{r.get('sub')} | {r.get('del')} | {r.get('ins')} | "
                     f"{fmt(r.get('oov_token_rate'),3)} |")
    if not any_rec:
        lines.append("| (no decode runs yet) | | | | | | | |")
    lines.append("")

    # ---- Table 2: translation ----
    lines += ["## Table 2 - Translation", "",
              "| Run | Source | n | BLEU | chrF | mean output len | mean reference len |",
              "|---|---|---|---|---|---|---|"]
    any_tr = False
    for k, r in runs.items():
        if not k.startswith("translate_"):
            continue
        any_tr = True
        lines.append(f"| {k} | {r.get('source')} | {r.get('n')} | {fmt(r.get('bleu'))} | "
                     f"{fmt(r.get('chrf'))} | {r.get('mean_target_len')} | "
                     f"{r.get('mean_ref_len')} |")
    if not any_tr:
        lines.append("| (no translation runs yet) | | | | | | |")
    lines.append("")

    # ---- Table 3: reliability ablation ----
    lines += ["## Table 3 - Reliability ablation", "",
              "| Run | Variant | WER | S | D | I | mean weight |",
              "|---|---|---|---|---|---|---|"]
    any_rel = False
    for k, r in runs.items():
        if not k.startswith("reliability_"):
            continue
        for v, m in r.get("variants", {}).items():
            any_rel = True
            lines.append(f"| {k} | {v} | {fmt(m.get('wer'),3)} | {m.get('sub')} | "
                         f"{m.get('del')} | {m.get('ins')} | {fmt(m.get('mean_weight'),3)} |")
    if not any_rel:
        lines.append("| (no reliability runs yet) | | | | | | |")
    lines.append("")

    # ---- Table 4: models and cost ----
    lines += ["## Table 4 - Models and cost", "",
              "| Artefact | Content |", "|---|---|"]
    tr = common.ROOT / "data" / "processed" / "model" / "train_report.json"
    if tr.exists():
        rep = json.loads(tr.read_text(encoding="utf-8"))
        it = rep.get("iterations", [])
        last = it[-1] if it else {}
        lines.append(f"| acoustic | {rep.get('train_utts')} utts, {rep.get('vocab')} words, "
                     f"{len(it)} iterations, last loglik/utt {fmt(last.get('loglik'))}, "
                     f"{rep.get('wall_seconds')} s |")
    al = common.ROOT / "data" / "processed" / "model" / "align_report.json"
    if al.exists():
        rep = json.loads(al.read_text(encoding="utf-8"))
        lines.append(f"| alignment | {rep.get('pairs')} pairs, table coverage "
                     f"{fmt(rep.get('table_coverage'),3)}, fertility "
                     f"{fmt(rep.get('fertility_mean'),2)}, {rep.get('wall_seconds')} s |")
    lines.append("")

    text = "\n".join(lines) + "\n"
    out = common.ROOT / "docs" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {out / 'tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
