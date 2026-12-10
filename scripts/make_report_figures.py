"""Generate the extra measured figures for the expanded IEEE report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval import corpus_wer  # noqa: E402
from src.textnorm import tokenise_en  # noqa: E402

OUT = ROOT / "submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MAROON = "#A51C4B"
ROSE = "#D98AA6"
LIGHT = "#EAD6DE"
GRAY = "#5B6573"
DARK = "#6E1030"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)


def load(name: str) -> dict:
    return json.loads((ROOT / "experiments" / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / name, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


# Fig. 4: frame accuracy distribution
fa = json.loads((ROOT / "experiments" / "frame_accuracy_before.json").read_text(encoding="utf-8"))
acc = np.array([u["accuracy"] for u in fa["utterances"]], dtype=float)
fig, ax = plt.subplots(figsize=(3.3, 2.05))
bins = np.arange(0.05, 0.60, 0.05)
counts, edges = np.histogram(acc, bins=bins)
centers = (edges[:-1] + edges[1:]) / 2
ax.bar(centers, counts, width=0.045, color=ROSE, edgecolor=MAROON, linewidth=0.5, alpha=0.9)
ax.axvline(acc.mean(), color=DARK, linestyle="--", linewidth=0.9, label=f"mean {acc.mean():.3f}")
ax.set_xlim(0.0, 0.60)
ax.set_ylim(0, 18)
ax.set_xlabel("per-utterance frame accuracy", fontsize=7)
ax.set_ylabel("utterances", fontsize=7)
ax.text(0.012, 9.4, f"chance {fa['chance']:.3f}", fontsize=6.5, color=GRAY)
ax.annotate("", xy=(0.008, 8.6), xytext=(0.035, 8.6),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.6))
ax.grid(axis="y", color="#EEF1F5", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="upper right")
save(fig, "fig3_frame_accuracy.png")

# Fig. 5: test WER by reference length
test = load("decode_test_final.json")
edges = [(1, 5), (6, 9), (10, 13), (14, 99)]
labels, wers, counts = [], [], []
for lo, hi in edges:
    rows = [u for u in test["utterances"] if lo <= len(tokenise_en(u["ref"])) <= hi]
    if not rows:
        continue
    m = corpus_wer([u["ref"] for u in rows], [u["hyp"] for u in rows])
    labels.append(f"{lo}-{hi}" if hi < 99 else f"{lo}+")
    wers.append(100.0 * m["wer"])
    counts.append(len(rows))
fig, ax = plt.subplots(figsize=(3.3, 2.15))
x = np.arange(len(labels))
bars = ax.bar(x, wers, color=[ROSE, ROSE, MAROON, MAROON], width=0.62,
              edgecolor=MAROON, linewidth=0.4)
for b, w, n in zip(bars, wers, counts):
    ax.text(b.get_x() + b.get_width() / 2, w + 1.5, f"{w:.1f}", ha="center",
            va="bottom", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{lab}\n(n={n})" for lab, n in zip(labels, counts)], fontsize=6.6)
ax.set_ylabel("test WER (%)", fontsize=7)
ax.set_ylim(100, 160)
ax.set_xlabel("reference length (words)", fontsize=7)
ax.grid(axis="y", color="#EEF1F5", lw=0.5)
ax.set_axisbelow(True)
save(fig, "fig4_wer_length.png")

# Fig. 6: per-utterance reliability win/tie/loss
rel = load("reliability_validation_kappa2.json")
U = rel["utterances"]


def pair_wer(ref: str, hyp: str) -> float:
    return corpus_wer([ref], [hyp])["wer"]


def compare(a: str, b: str) -> tuple[int, int, int]:
    wa = [pair_wer(u["ref"], u[a]) for u in U]
    wb = [pair_wer(u["ref"], u[b]) for u in U]
    wins = sum(x < y - 1e-12 for x, y in zip(wa, wb))
    ties = sum(abs(x - y) <= 1e-12 for x, y in zip(wa, wb))
    losses = sum(x > y + 1e-12 for x, y in zip(wa, wb))
    return wins, ties, losses


comparisons = [
    ("RA vs fixed", compare("ra-hmm", "fixed")),
    ("RA vs smoothed", compare("ra-hmm", "smoothed")),
    ("Smoothed vs fixed", compare("smoothed", "fixed")),
]
fig, ax = plt.subplots(figsize=(3.3, 2.15))
x = np.arange(len(comparisons))
width = 0.24
wins = [c[1][0] for c in comparisons]
ties = [c[1][1] for c in comparisons]
losses = [c[1][2] for c in comparisons]
ax.bar(x - width, wins, width, label="win", color=MAROON, edgecolor=MAROON, linewidth=0.3)
ax.bar(x, ties, width, label="tie", color=LIGHT, edgecolor=MAROON, linewidth=0.3)
ax.bar(x + width, losses, width, label="loss", color=GRAY, edgecolor=GRAY, linewidth=0.3)
for i in range(len(comparisons)):
    for off, val in ((-width, wins[i]), (0, ties[i]), (width, losses[i])):
        ax.text(i + off, val + 0.8, str(val), ha="center", va="bottom", fontsize=6.2)
ax.set_xticks(x)
ax.set_xticklabels([c[0] for c in comparisons], fontsize=6.6)
ax.set_ylabel("utterances (of 60)", fontsize=7)
ax.set_ylim(0, 38)
ax.legend(frameon=False, fontsize=6.4, ncol=3, loc="upper left")
ax.grid(axis="y", color="#EEF1F5", lw=0.5)
ax.set_axisbelow(True)
save(fig, "fig6_reliability.png")

# Fig. 7: translation output length vs reference length
gold = load("translate_validation_gold.json")["utterances"]
casc = json.loads((ROOT / "experiments" / "archive" / "translate_validation_hyp_before.json").read_text(encoding="utf-8"))["utterances"]
fig, ax = plt.subplots(figsize=(3.3, 2.25))
gx = [len(u["ref"].split()) for u in gold]
gy = [len(u["hyp"].split()) for u in gold]
cx = [len(u["ref"].split()) for u in casc]
cy = [len(u["hyp"].split()) for u in casc]
ax.scatter(gx, gy, s=10, color=MAROON, alpha=0.55, label="gold English", linewidths=0)
ax.scatter(cx, cy, s=12, color=GRAY, marker="x", alpha=0.75, label="cascade")
lim = 25
ax.plot([0, lim], [0, lim], color="#9AA3AE", lw=0.6, linestyle="--")
ax.set_xlim(0, lim)
ax.set_ylim(-0.5, lim)
ax.set_xlabel("reference length (tokens)", fontsize=7)
ax.set_ylabel("output length (tokens)", fontsize=7)
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
save(fig, "fig5_translation_length.png")

# Fig. 8: alignment learning curves
rep = json.loads((ROOT / "data" / "processed" / "model" / "align_report.json").read_text(encoding="utf-8"))
pairs = rep["pairs"]
ibm = np.array(rep["ibm1_history"], dtype=float) / pairs
hmm = np.array(rep["hmm_history"], dtype=float) / pairs
fig, ax = plt.subplots(figsize=(3.3, 2.05))
it = np.arange(1, len(ibm) + 1)
ax.plot(it, ibm, marker="o", ms=3.2, lw=1.0, color=ROSE, label="IBM Model 1")
ax.plot(it, hmm, marker="s", ms=3.0, lw=1.0, color=MAROON, label="HMM alignment")
ax.set_xlabel("EM iteration", fontsize=7)
ax.set_ylabel("log-likelihood / pair (nats)", fontsize=7)
ax.set_xticks(it)
ax.grid(axis="y", color="#EEF1F5", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.6, loc="lower right")
save(fig, "fig8_alignment.png")

print("done")
