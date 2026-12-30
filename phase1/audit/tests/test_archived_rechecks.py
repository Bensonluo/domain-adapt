"""Reconstruct paired counts from archived scores, without weights or private inputs."""

import json
from pathlib import Path
import random
import sys
import unittest

AUDIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUDIT))

from paired_recheck import W20, summary  # noqa: E402


class ArchiveTests(unittest.TestCase):
    def test_preference_scores(self):
        for name, wins, total in (("base", [27, 34], 1), ("dpo", [29, 36], 2), ("ipo", [45, 55], 3)):
            scores = json.loads((AUDIT / f"length_{name}.json").read_text())
            self.assertEqual([r["index"] for r in scores], list(range(100)))
            self.assertEqual(sum(r["prefix"]["bucket"] != r["full"]["bucket"] for r in scores), 29)
            for key, count in zip(("prefix", "full"), wins):
                self.assertEqual(sum(r[key]["mean_margin"] > 0 for r in scores), count)
                self.assertEqual(sum(r[key]["sum_margin"] > 0 for r in scores), total)

    def test_changed_examples_and_pairing(self):
        replay = json.loads((W20 / "replay.json").read_text())
        changed = sorted(r["question_id"] for r in replay["changes"])
        self.assertEqual(len(set(changed)), 95)
        unchanged = [i for i in range(2000) if i not in changed]
        controls = random.Random(20).sample(unchanged, 95)
        for seed in (123, 456):
            order = changed + controls
            random.Random(seed).shuffle(order)
            for arm in ("legacy", "strict"):
                log = json.loads((W20 / f"sensitivity-{seed}-{arm}.json").read_text())
                self.assertEqual(log["order"], order)

    def test_paired_counts_and_intervals(self):
        stored = json.loads((AUDIT / "paired_recheck.json").read_text())
        # Checking full prompts separately requires the local source texts.
        stored["grpo"].pop("exact_prompt_overlap")
        self.assertEqual(summary(archive=True), stored)
