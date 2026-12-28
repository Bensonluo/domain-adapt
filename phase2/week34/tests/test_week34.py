"""Regression tests for the Week 34 experiment records."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week34.py"


class Week34Tests(unittest.TestCase):
    def test_code_paths(self) -> None:
        result = subprocess.run(
            [sys.executable, str(VALIDATOR), "--scope", "code"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_deliverables(self) -> None:
        result = subprocess.run(
            [sys.executable, str(VALIDATOR), "--scope", "complete"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_experiment(self):
        import re

        index = WEEK_DIR.parent / "results/week34_retrospective/deliverables.md"
        paths = re.findall(r"\]\(([^)]+)\)", index.read_text())
        self.assertGreaterEqual(len(paths), 10)
        for path in paths:
            self.assertTrue((index.parent / path.split("#")[0]).exists(), path)
        for n in range(25, 35):
            self.assertIn(f"week{n}/README.md", index.read_text())


if __name__ == "__main__":
    unittest.main()
