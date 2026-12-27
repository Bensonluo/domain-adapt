"""Numerical checks use the optional MLX environment."""

import json
import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adaptstack/src"))
from adaptstack.eval.pipeline import compare  # noqa: E402


class Week24Tests(unittest.TestCase):
    def test_rollouts_and_scores(self):
        root = ROOT / "results/week24_opd"
        self.check_run(root)
        if (root / "cap256").exists():
            self.check_run(root / "cap256")

    def check_run(self, root):
        result = json.loads((root / "week24_summary.json").read_text())
        steps = [
            json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(steps), result["config"]["steps"])
        self.assertEqual(sum(s["answer_tokens"] for s in steps), result["total_tokens"])
        for n, s in enumerate(steps):
            self.assertEqual((s["policy_version"], s["next_version"]), (n, n + 1))
            self.assertTrue(0 < s["grad_norm"] < math.inf and 0 <= s["kl"] < math.inf)
        source = ROOT / "results/week23_pipeline"
        baseline = json.loads((source / "week23_summary.json").read_text())
        self.assertEqual(result["start_sha256"], baseline["adapter_sha256"])
        self.assertNotEqual(result["start_sha256"], result["end_sha256"])
        self.assertTrue(result["teacher_frozen"])
        before = [
            json.loads(x)["sft"]
            for x in (source / "predictions.jsonl").read_text().splitlines()
        ]
        after = [
            json.loads(x) for x in (root / "predictions.jsonl").read_text().splitlines()
        ]
        self.assertEqual(compare(before, after), result["counts"])
        if (root / "teacher.json").is_file():
            teacher = json.loads((root / "teacher.json").read_text())
            self.assertEqual(compare(before, teacher["predictions"]), teacher["counts"])

    @unittest.skipUnless(os.getenv("ADAPTSTACK_METAL"), "requires MLX with Metal")
    def test_kl_direction_and_mask(self):
        import mlx.core as mx
        from adaptstack.training.distill.opd import reverse_kl
        from adaptstack.training.pipeline import answer_logits

        z = mx.log(mx.array([0.8, 0.2]))
        teacher = mx.log(mx.array([0.5, 0.5]))
        self.assertAlmostEqual(reverse_kl(z, z).item(), 0.0, places=6)
        self.assertAlmostEqual(
            reverse_kl(z, teacher).item(),
            0.8 * math.log(1.6) + 0.2 * math.log(0.4),
            places=6,
        )
        self.assertEqual(
            mx.grad(lambda t: reverse_kl(z, t))(teacher).tolist(), [0.0, 0.0]
        )

        class Toy:
            tie_word_embeddings = False

            def __init__(self):
                self.args = self

            def model(self, x):
                return x

            def lm_head(self, x):
                return x

        self.assertEqual(
            answer_logits(Toy(), mx.array([[1, 2, 3, 4, 5]]), 3).tolist(), [[3, 4]]
        )
