"""Regression tests for the Week 31 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week31.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


def lines(path):
    return [
        json.loads(line)
        for line in (WEEK_DIR.parent / "results" / path).read_text().splitlines()
    ]


class Week31Tests(unittest.TestCase):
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
        stats = read("week31_transfer/statistics.json")
        rows = lines("week31_transfer/predictions.jsonl")
        self.assertFalse(set(stats["legal_fit_ids"]) & {r["id"] for r in rows})
        self.assertEqual(
            stats["teacher_votes"],
            sum(r["arm"] == "teacher_disagreement" for r in rows),
        )
        for name, d in stats["sets"].items():
            for pair, s in d["pairs"].items():
                a, b = pair.split("_to_")
                left, right = (
                    {
                        r["id"]: r
                        for r in rows
                        if r["dataset"] == name and r["arm"] == arm
                    }
                    for arm in (a, b)
                )
                self.assertEqual(left.keys(), right.keys())
                self.assertEqual(len(left), d["n"])
                self.assertEqual(
                    sum(x["pred"] == x["gold"] for x in right.values()), s["after"]
                )
                self.assertEqual(
                    s["after"] - s["before"], s["corrected"] - s["regressed"]
                )

    def test_teacher_coverage(self):
        from collections import defaultdict

        choices = defaultdict(set)
        votes = []
        for row in lines("week31_transfer/predictions.jsonl"):
            if row["arm"] == "teacher_disagreement":
                votes.append(row["id"])
            else:
                choices[row["id"]].add(row["pred"])
        self.assertEqual(len(votes), len(set(votes)))
        self.assertEqual(
            set(votes), {i for i, options in choices.items() if len(options) > 1}
        )


if __name__ == "__main__":
    unittest.main()
