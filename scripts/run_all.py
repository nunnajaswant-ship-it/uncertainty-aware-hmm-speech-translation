"""Run the whole project end to end, in dependency order.

Every stage is idempotent: features already cached are rebuilt only if missing, and the acoustic
model resumes from its last checkpoint. Re-running this script after an interruption continues
instead of starting over.

Stages
    1  features     train / validation / test
    2  acoustic     flat start + re-estimation (resumable)
    3  alignment    IBM1 -> HMM alignment -> table -> German LM
    4  baseline     decode validation, sweep the acoustic scale and word penalty
    5  reliability  the four-condition ablation on validation
    6  translation  German from gold transcripts and from recognised transcripts
    7  test         one final decode of the test partition
    8  tables       regenerate every paper table from experiments/*.json

Usage
    python scripts/run_all.py                 # everything
    python scripts/run_all.py --stage tables  # one stage
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv").exists() else sys.executable


def run(args: list[str]) -> None:
    print(f"\n=== {' '.join(args)} ===", flush=True)
    t0 = time.time()
    proc = subprocess.run([PY] + args, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"stage failed ({proc.returncode}): {' '.join(args)}")
    print(f"--- {time.time() - t0:.0f}s", flush=True)


STAGES = {
    "features": [
        ["scripts/build_features.py", "--split", "train", "--limit", "6000", "--workers", "12"],
        ["scripts/build_features.py", "--split", "validation", "--limit", "800", "--workers", "12"],
        ["scripts/build_features.py", "--split", "test", "--limit", "2000", "--workers", "12"],
    ],
    "acoustic": [["scripts/train_acoustic.py", "--train", "6000", "--iterations", "3"]],
    "alignment": [["scripts/train_alignment.py", "--pairs", "20000", "--table-pairs", "20000",
                   "--diag-pairs", "50"]],
    "baseline": [["scripts/decode_eval.py", "--split", "validation", "--limit", "150",
                  "--alpha", "1.0", "--beta", "0.6", "--gamma", "-10", "--tag", "baseline"]],
    "reliability": [["scripts/run_reliability.py", "--split", "validation", "--limit", "150",
                     "--gamma", "-10", "--tag", "abl"]],
    "translation": [
        ["scripts/translate_eval.py", "--split", "validation", "--limit", "150", "--source", "gold"],
        ["scripts/translate_eval.py", "--split", "validation", "--limit", "150", "--source", "hyp",
         "--hyp", "experiments/decode_validation_baseline.json"],
    ],
    "test": [["scripts/decode_eval.py", "--split", "test", "--limit", "1000",
              "--alpha", "1.0", "--beta", "0.6", "--gamma", "-10", "--tag", "final"]],
    "tables": [["scripts/make_tables.py"]],
}

ORDER = ["features", "acoustic", "alignment", "baseline", "reliability", "translation", "test", "tables"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None, choices=ORDER + [None])
    ap.add_argument("--from", dest="start", default=None, choices=ORDER)
    ap.add_argument("--skip-missing", action="store_true",
                    help="continue past a stage whose inputs are absent")
    args = ap.parse_args()

    order = ORDER
    if args.stage:
        order = [args.stage]
    elif args.start:
        order = ORDER[ORDER.index(args.start):]

    for stage in order:
        for cmd in STAGES[stage]:
            try:
                run(cmd)
            except SystemExit as exc:
                if args.skip_missing:
                    print(f"skipped: {exc}")
                    continue
                raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
