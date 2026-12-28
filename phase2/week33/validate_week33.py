#!/usr/bin/env python3
"""Validate Phase 2 Week 33 without rerunning expensive work."""

from __future__ import annotations

import sys
from pathlib import Path

PHASE2_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE2_ROOT) not in sys.path:
    sys.path.insert(0, str(PHASE2_ROOT))

from utils.week_validation import validate_week  # noqa: E402

CODE_PATHS = (
    "week33/README.md",
    "week33/run_week33.sh",
    "week33/validate_week33.py",
    "week33/tests/test_week33.py",
)
COMPLETE_PATHS = (
    "paper/main.pdf",
    "paper/figures/plot.py",
    "adaptstack/CHANGELOG.md",
    "adaptstack/notebooks/sft.ipynb",
    "adaptstack/notebooks/opd.ipynb",
    "adaptstack/notebooks/analysis.ipynb",
    "paper/main.tex",
    "paper/references.bib",
    "paper/figures",
    "results/week33_release/build_report.md",
    "results/week33_release/model_card.md",
    "results/week33_release/dataset_card.md",
    "results/week33_release/release_notes.md",
)


if __name__ == "__main__":
    raise SystemExit(
        validate_week(
            week_file=__file__,
            week=33,
            code_paths=CODE_PATHS,
            complete_paths=COMPLETE_PATHS,
        )
    )
