"""Regression tests for the Week 33 experiment records."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week33.py"


class Week33Tests(unittest.TestCase):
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

    def run_example(self, name, target=None, mutate=None):
        path = WEEK_DIR.parent / f"adaptstack/notebooks/{name}.ipynb"
        cells = [
            c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"
        ]
        self.assertGreater(len(cells), 1)
        env = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for i, cell in enumerate(cells):
                exec(compile("".join(cell["source"]), str(path), "exec"), env)
                if i == 0 and mutate:
                    key = "rows" if target.endswith(".jsonl") else "read"
                    load = env[key]

                    def altered(filename):
                        value = load(filename)
                        if filename == target:
                            mutate(value)
                        return value

                    env[key] = altered

    def test_experiment(self):
        root = WEEK_DIR.parent
        for name in ("sft", "opd", "analysis"):
            with self.subTest(notebook=name):
                self.run_example(name)
        self.assertTrue((root / "paper/main.pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("bibliography{references}", (root / "paper/main.tex").read_text())

    def test_corrupt_records(self):
        def wrong_totals(d):
            score = d["arms"]["sft-123"]["equal_prompts"]
            score["before"] += 1
            score["after"] += 1

        def wrong_loss(d):
            d["arms"]["3B-online-reverse-456"]["history"][1]["loss"] += 100

        def wrong_version(d):
            d["3B-periodic-reverse-123"]["history"][2]["sample_version"] = 1

        def wrong_interval(d):
            d["arms"]["sft-123"]["equal_prompts"]["paired_bootstrap_pp"] = [99, 100]

        cases = [
            (
                "sft",
                "week23_pipeline/week23_summary.json",
                lambda d: d["data.prepare"].update(answer_tokens=0),
            ),
            ("sft", "week23_pipeline/predictions.jsonl", lambda d: d.pop(0)),
            ("opd", "week27_methods/refresh.json", wrong_version),
            ("opd", "week28_stability/statistics.json", wrong_loss),
            ("analysis", "week27_methods/statistics.json", wrong_interval),
            ("analysis", "week27_methods/statistics.json", wrong_totals),
            ("analysis", "week27_methods/predictions.jsonl", lambda d: d.append(d[0])),
        ]
        for name, path, mutate in cases:
            with (
                self.subTest(name=name, path=path, mutate=mutate),
                self.assertRaises(AssertionError),
            ):
                self.run_example(name, path, mutate)


if __name__ == "__main__":
    unittest.main()
