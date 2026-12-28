"""Regression tests for the Week 28 experiment records."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week28.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


def lines(path):
    return [
        json.loads(line)
        for line in (WEEK_DIR.parent / "results" / path).read_text().splitlines()
    ]


class Week28Tests(unittest.TestCase):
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

    @unittest.skipUnless(os.getenv("ADAPTSTACK_METAL"), "requires MLX with Metal")
    def test_gradient_directions(self):
        sys.path.insert(0, str(WEEK_DIR.parent / "adaptstack/src"))
        import mlx.core as mx
        from adaptstack.training.distill.trajectories import divergence

        q = mx.log(mx.array([0.8, 0.2]))
        p = mx.log(mx.array([0.5, 0.5]))
        self.assertAlmostEqual(
            divergence(q, p, "forward").item(), 0.5 * math.log(0.625 * 2.5), places=6
        )
        self.assertAlmostEqual(
            divergence(q, p, "reverse").item(),
            0.8 * math.log(1.6) + 0.2 * math.log(0.4),
            places=6,
        )
        js = divergence(q, p, "js").item()
        self.assertAlmostEqual(js, divergence(p, q, "js").item(), places=6)
        self.assertAlmostEqual(divergence(p, p, "js").item(), 0.0, places=6)
        self.assertTrue(0 < js < math.log(2))

    def test_experiment(self):
        stats = read("week28_stability/statistics.json")
        self.assertEqual(len(stats["arms"]), 18)
        self.assertEqual(len(stats["probes"]), 12)
        self.assertEqual(set(stats["teachers"]), {"3B", "0.5B"})
        rows = lines("week28_stability/predictions.jsonl")
        base = {
            r["sft"]["id"]: r["sft"] for r in lines("week23_pipeline/predictions.jsonl")
        }
        for arm, s in stats["arms"].items():
            pred = [x for x in rows if x["arm"] == arm]
            self.assertEqual(
                [x["id"] for x in pred if x["pred"] != base[x["id"]]["pred"]],
                s["changed"],
            )
            self.assertEqual(sum(x["pred"] == x["gold"] for x in pred), s["after"])
            self.assertEqual(s["tokens"], sum(len(x["by_token"]) for x in s["history"]))
            for x in s["history"]:
                self.assertAlmostEqual(
                    sum(x["by_token"]) / x["tokens"], x["loss"], places=5
                )
                self.assertGreater(x["grad_norm"], 0)


if __name__ == "__main__":
    unittest.main()
