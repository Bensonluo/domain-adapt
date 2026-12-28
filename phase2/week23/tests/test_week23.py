"""Check split boundaries and paired scoring with optional MLX coverage."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adaptstack/src"))
from adaptstack.data.pipeline import prepare  # noqa: E402
from adaptstack.eval.pipeline import compare  # noqa: E402


class Tokenizer:
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [4, 5]

    def apply_chat_template(self, *args, **kwargs):
        return [1, 3]


class Week23Tests(unittest.TestCase):
    def test_overlap_and_permutation(self):
        opts = dict(zip("ABCDE", "12345", strict=True))
        row = dict(question="Case A?", option=opts, answer="A")
        flipped = dict(row, option=dict(opts, A="2", B="1"), answer="B")
        with tempfile.TemporaryDirectory() as folder:
            train, dev = Path(folder) / "train", Path(folder) / "dev"
            dev.write_text(json.dumps([row, flipped, dict(row, answer="AB")]))
            train.write_text(
                "\n".join(
                    json.dumps(
                        dict(
                            Question=q,
                            Answer="A",
                            Explanation="reason",
                            Options=[dict(key=k, value=v) for k, v in opts.items()],
                        )
                    )
                    for q in ("caseＡ", "case B")
                )
            )
            data = prepare(train, dev, Tokenizer(), 123, 1, 8)
            self.assertEqual(data["audit"]["train_ids"], [1])
            self.assertEqual(data["audit"]["dev_excluded"]["duplicates"], [1])
            self.assertEqual(data["train"][0]["answer"], [4, 5, 2])
            dev.write_text(json.dumps([row, dict(flipped, answer="A")]))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                prepare(train, dev, Tokenizer(), 123, 1, 8)

    def test_pairing(self):
        x = dict(id=1, gold="A", pred="B")
        self.assertEqual(compare([x], [dict(x, pred="A")])["corrected"], 1)
        with self.assertRaises(ValueError):
            compare([x], [dict(x, id=2)])

    def test_export(self):
        root = ROOT / "results/week23_pipeline"
        result = json.loads((root / "week23_summary.json").read_text())
        pairs = [
            json.loads(line)
            for line in (root / "predictions.jsonl").read_text().splitlines()
        ]
        scores = compare([x["base"] for x in pairs], [x["sft"] for x in pairs])
        for k, v in scores.items():
            self.assertEqual(v, result["evaluation.benchmark"][k])
        data = result["data.prepare"]
        self.assertEqual(
            len(pairs) + sum(map(len, data["dev_excluded"].values())), data["dev_raw"]
        )
        self.assertEqual(
            len(set(data["train_ids"])), len(result["training.sft"]["loss"])
        )

    def test_invalid_or_tied_logits(self):
        from adaptstack.eval.pipeline import prediction

        for scores in ([1, 1], [0, float("nan")], [1, float("inf")], [1]):
            with self.assertRaises(ValueError):
                prediction(1, "A", scores, "AB")

    @unittest.skipUnless(os.getenv("ADAPTSTACK_METAL") == "1", "MLX Metal")
    def test_cast_before_projection(self):
        import mlx.core as mx
        from adaptstack.eval.pipeline import letter_logits, prediction

        hidden = mx.array([[1, 1]], dtype=mx.bfloat16)
        weights = mx.array([[1, 0], [1, 0.001]], dtype=mx.bfloat16)
        self.assertEqual((hidden @ weights.T).tolist(), [[1, 1]])
        scores = letter_logits(hidden, weights).tolist()[0]
        self.assertEqual(prediction(1, "B", scores, "AB")["pred"], "B")
