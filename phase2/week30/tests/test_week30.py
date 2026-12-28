"""Regression tests for the Week 30 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week30.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


class Week30Tests(unittest.TestCase):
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
        controls = read("week27_methods/statistics.json")
        combo = read("week30_hybrid/statistics.json")
        self.assertEqual(combo["online_budget_s"], controls["online_budget_s"])
        for arm, s in combo["arms"].items():
            self.assertEqual(s["equal_prompts"], controls["arms"][arm]["equal_prompts"])
            groups = [r["rewards"] for r in s["history"] if "rewards" in r]
            self.assertEqual(s["zero_variance"], sum(len(set(g)) == 1 for g in groups))
            self.assertEqual(s["all_wrong"], sum(not any(g) for g in groups))
            self.assertEqual(s["sampled_tokens"], sum(map(len, groups)))


if __name__ == "__main__":
    unittest.main()
