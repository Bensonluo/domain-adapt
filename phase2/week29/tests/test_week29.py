"""Regression tests for the Week 29 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week29.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


class Week29Tests(unittest.TestCase):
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
        from statistics import median

        profile = read("week29_efficiency/profile.json")
        c = profile["compression"]
        self.assertEqual(
            c["positions"], read("week25_serving/parity.json")["runs"][0]["valid"]
        )
        self.assertTrue(0 <= c["means"]["mass20"] <= c["means"]["mass50"] <= 1)
        self.assertEqual(c["bytes_per_position"]["full"], 4 * c["vocab"])
        for a, b in zip(profile["unquantized"], profile["quantized"], strict=True):
            self.assertEqual((a["batch"], a["length"]), (b["batch"], b["length"]))
            for r in (a, b):
                self.assertAlmostEqual(
                    r["batch"] * r["length"] / median(r["seconds"]), r["tokens_per_s"]
                )

    def test_paired_quality(self):
        path = WEEK_DIR.parent / "results/week29_efficiency/predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        quality = read("week29_efficiency/profile.json")["quality"]
        self.assertEqual(len({r["bf16"]["id"] for r in rows}), len(rows))
        self.assertEqual(len(rows), quality["n"])
        differences = []
        for r in rows:
            a, b = r["bf16"], r["int4"]
            self.assertEqual((a["id"], a["gold"]), (b["id"], b["gold"]))
            differences.append(
                int(b["gold"] == b["pred"]) - int(a["gold"] == a["pred"])
            )
        self.assertEqual(differences.count(1), quality["corrected"])
        self.assertEqual(differences.count(-1), quality["regressed"])
        self.assertEqual(
            [r["bf16"]["id"] for r in rows if r["bf16"]["pred"] != r["int4"]["pred"]],
            quality["changed"],
        )


if __name__ == "__main__":
    unittest.main()
