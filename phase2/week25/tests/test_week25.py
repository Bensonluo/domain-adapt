"""Regression tests for the Week 25 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week25.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


class Week25Tests(unittest.TestCase):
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

    def test_response_alignment(self):
        sys.path.insert(0, str(WEEK_DIR.parent / "adaptstack/src"))
        from adaptstack.inference.vllm_deploy.runner import positions

        seq = [2, 7, 8, 9]
        choice = dict(
            prompt_token_ids=seq,
            prompt_logprobs=[
                None,
                {"7": {"logprob": -7}},
                {"8": {"logprob": -0.3}},
                {"1": {"logprob": -1}},
            ],
        )
        self.assertEqual(positions(choice, seq, 2), [-0.3, None])
        with self.assertRaises(ValueError):
            positions(choice, [2, 7, 9, 8], 2)
        with self.assertRaises(ValueError):
            positions(choice, seq, len(seq))

    def test_experiment(self):
        for report in read("week25_serving/parity.json")["runs"]:
            errors = [e for t in report["traces"] for e in t["abs_error"]]
            self.assertEqual(len(errors), report["expected"])
            self.assertEqual(len(errors), report["valid"])
            self.assertAlmostEqual(sum(errors) / len(errors), report["mean_abs"])
            self.assertEqual(max(errors), report["max_abs"])
            for trace in report["traces"]:
                self.assertEqual(trace["first"], trace["abs_error"][0])
                self.assertEqual(trace["last"], trace["abs_error"][-1])

    def test_top20(self):
        from statistics import mean

        report = read("week25_serving/top20.json")
        records = report["records"]
        self.assertEqual(len(records), report["positions"])
        self.assertEqual(len({(r["step"], r["position"]) for r in records}), 174)
        self.assertEqual(sum(r["overlap"] == 20 for r in records), report["exact_sets"])
        for key in ("mass", "overlap"):
            self.assertAlmostEqual(mean(r[key] for r in records), report["mean_" + key])
        for key in ("direct", "service"):
            self.assertAlmostEqual(
                mean(abs(r[key] - r["full"]) for r in records), report["mae_nats"][key]
            )


if __name__ == "__main__":
    unittest.main()
