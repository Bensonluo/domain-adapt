#!/usr/bin/env python3
"""Validate Phase 2 Week 34 without rerunning expensive work."""

from __future__ import annotations

import sys
from pathlib import Path

PHASE2_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE2_ROOT) not in sys.path:
    sys.path.insert(0, str(PHASE2_ROOT))

from utils.week_validation import validate_week  # noqa: E402

CODE_PATHS = (
    "week34/README.md",
    "week34/run_week34.sh",
    "week34/validate_week34.py",
    "week34/tests/test_week34.py",
)
COMPLETE_PATHS = (
    "results/week34_retrospective/deliverables.md",
    "results/week34_retrospective/domain_boundary.md",
    "results/week34_retrospective/talk_outline.md",
    "results/week34_retrospective/phase2_summary.md",
)


if __name__ == "__main__":
    raise SystemExit(
        validate_week(
            week_file=__file__,
            week=34,
            code_paths=CODE_PATHS,
            complete_paths=COMPLETE_PATHS,
        )
    )
