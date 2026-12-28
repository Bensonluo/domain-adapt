"""Regression tests for the Week 32 experiment records."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]
VALIDATOR = WEEK_DIR / "validate_week32.py"


class Week32Tests(unittest.TestCase):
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
        import runpy

        module = runpy.run_path(str(WEEK_DIR.parent / "adaptstack/demo/app.py"))
        data = module["collect"]()
        self.assertEqual(len(data["ids"]), len(data["pred"]["OPD 96"]))
        self.assertEqual(len(data["traces"]), 18)
        self.assertEqual(data["teacher"][data["ids"].index(142)], "C")
        self.assertEqual(data["pred"]["teacher-0.5B"][data["ids"].index(142)][0], "B")
        med = data["slices"]["medqa"]
        self.assertEqual(med["teacher"][med["ids"].index("medqa/1049")], "C")
        for name, s in module["read"]("week31_transfer/statistics.json")[
            "sets"
        ].items():
            self.assertEqual(len(data["slices"][name]["ids"]), s["n"])
        page = module["HERE"] / "index.html"
        if page.exists():
            text = page.read_text()
            self.assertNotIn("/*RESULTS*/", text)
            self.assertEqual(
                json.loads(text.split("const data=", 1)[1].split(";\n", 1)[0]), data
            )
        original = module["collect"].__globals__["rows"]
        module["collect"].__globals__["rows"] = lambda name: (
            original(name)[::-1] if "week24" in name else original(name)
        )
        with self.assertRaises(ValueError):
            module["collect"]()


if __name__ == "__main__":
    unittest.main()
