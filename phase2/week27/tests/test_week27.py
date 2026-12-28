"""Regression tests for the Week 27 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week27.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


def lines(path):
    return [
        json.loads(line)
        for line in (WEEK_DIR.parent / "results" / path).read_text().splitlines()
    ]


class Week27Tests(unittest.TestCase):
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
        for summary, predictions in [
            ("statistics", "predictions"),
            ("reselect", "reselect_predictions"),
        ]:
            table = read(f"week27_methods/{summary}.json")
            rows = lines(f"week27_methods/{predictions}.jsonl")
            for arm, s in table["arms"].items():
                for mode in ("equal_prompts", "time_limit"):
                    pred = [x for x in rows if x["arm"] == arm and x["budget"] == mode]
                    self.assertEqual(len({x["id"] for x in pred}), s[mode]["n"])
                    self.assertEqual(
                        sum(x["pred"] == x["gold"] for x in pred), s[mode]["after"]
                    )
                self.assertLessEqual(
                    s["time_limit"]["seconds"], table["online_budget_s"] + 1e-8
                )
                if summary == "reselect":
                    for h in s["history"]:
                        self.assertIn(h["selected"], h["candidates"])
                        self.assertFalse(h["fallback"])
        refresh = read("week27_methods/refresh.json")
        self.assertEqual(len(refresh), 9)
        for arm, s in refresh.items():
            self.assertEqual(s["loss"], "reverse")
            for i, r in enumerate(s["history"]):
                self.assertEqual(r["sample_version"], i - i % s["block"])

    def test_evaluation_precision(self):
        import csv
        from collections import Counter

        root = WEEK_DIR.parent / "results/week27_methods"
        with (root / "projection.csv").open(encoding="utf-8-sig") as f:
            groups = list(csv.DictReader(f))
        with (root / "ties.csv").open(encoding="utf-8-sig") as f:
            ties = list(csv.DictReader(f))
        self.assertEqual(len(groups), 66)
        self.assertEqual(sum(int(g["题数"]) for g in groups), 18112)
        self.assertEqual(len(ties), 252)
        self.assertEqual(len({(r["配置"], r["原始行号"]) for r in ties}), len(ties))
        counts = Counter(r["配置"] for r in ties)
        changed = Counter(r["配置"] for r in ties if r["BF16 判定"] != r["FP32 判定"])
        self.assertEqual(sum(changed.values()), 132)
        for r in ties:
            self.assertEqual(r["FP32 判定"], r["FP64 判定"])
        for g in groups:
            key = g["对照配置（-time 为等时）"]
            self.assertEqual(int(g["对照 BF16 最高分并列"]), counts[key])
            self.assertEqual(int(g["对照 BF16 与 FP32 选项分歧"]), changed[key])
            self.assertEqual(int(g["对照 FP32 与 FP64 选项分歧"]), 0)
        for prefix, column in [("original_bf16/", "BF16"), ("", "FP32")]:
            arms = read(prefix + "week27_methods/statistics.json")["arms"]
            for g in groups:
                name = g["对照配置（-time 为等时）"]
                if name.removesuffix("-time") in arms:
                    budget = "time_limit" if name.endswith("-time") else "equal_prompts"
                    report = arms[name.removesuffix("-time")][budget]
                    self.assertEqual(report["after"], int(g[column + " 末层 对照答对"]))


if __name__ == "__main__":
    unittest.main()
