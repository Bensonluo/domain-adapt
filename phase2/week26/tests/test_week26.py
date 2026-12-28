"""Regression tests for the Week 26 experiment records."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week26.py"


def read(path):
    return json.loads((WEEK_DIR.parent / "results" / path).read_text())


class Week26Tests(unittest.TestCase):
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

    @unittest.skipUnless(os.getenv("ADAPTSTACK_VERL"), "requires local verl")
    def test_signed_reward_and_truncated_mass(self):
        import yaml

        sys.path.insert(0, str(WEEK_DIR))
        from bridge import signal

        cfg = yaml.safe_load(
            (WEEK_DIR.parent / "adaptstack/configs/verl_opd.yaml").read_text()
        )
        settings = cfg["distillation"]["distillation_loss"]
        _, grad, _, clamped = signal(
            [[-1, -4], [-0.2, -4]],
            [[-0.2, -5], [-1, -5]],
            [[1, 2], [2, 3]],
            [5, 6],
            [1, 2],
            settings | {"topk": 2},
        )
        self.assertEqual(clamped, 1)
        self.assertEqual(grad[1].tolist(), [0.0, 0.0])
        val, grad, _, _ = signal(
            [[-1], [-0.2]],
            [[-0.2], [-1]],
            [[1], [2]],
            [5, 6],
            [1, 2],
            settings | cfg["local"]["pg_override"],
        )
        self.assertAlmostEqual(val, 0)
        self.assertAlmostEqual(grad[0, 0], -0.4)
        self.assertAlmostEqual(grad[1, 0], 0.4)

    def test_experiment(self):
        runs = read("week26_training/run_summary.json")["runs"]
        self.assertEqual(set(runs), {"forward_kl_topk", "k1"})
        for name, r in read("week26_training/resume.json").items():
            self.assertTrue(r["reply_match"])
            self.assertAlmostEqual(
                r["restarted"], runs[name][r["version"]]["loss"], places=5
            )
            self.assertLessEqual(r["max_weight_error"], 1e-5)
            for i, h in enumerate(runs[name]):
                self.assertEqual((h["policy_version"], h["next_version"]), (i, i + 1))
                self.assertGreater(h["tokens"], 0)
                self.assertAlmostEqual(
                    h["teacher_rpc_s"],
                    h["teacher_engine_s"] + h["queue_s"] + h["transport_and_api_s"],
                )
                self.assertLess(h["grad_error"], 1e-6)
                self.assertLess(h["reference_error"], 2e-5)


if __name__ == "__main__":
    unittest.main()
