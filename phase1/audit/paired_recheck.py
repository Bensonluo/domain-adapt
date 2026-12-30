"""Verify fixed-checkpoint rescoring and paired label changes using original row order."""

import argparse
from pathlib import Path
import json
from reanalyse_week17_clean import normalize_question, paired_statistics

P1 = Path(__file__).resolve().parents[1]
W17 = P1 / "results/week17_grpo"
W20 = P1 / "results/week20_distill/selection_v2"


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def summary(archive=False):
    historical = json.loads(Path(__file__).with_name("week17_clean_reanalysis.json").read_text())
    excluded = historical["training_overlap"]["overlap_indices_zero_based"]
    if archive:
        gold = [r["gold"] for r in rows(W17 / "recheck/base.json.preds.jsonl")]
    else:
        data = P1 / "data/processed/cmexam"
        train = {r["prompt"] for r in rows(data / "grpo_train.jsonl")}
        stems = {normalize_question(p) for p in train}
        dev = rows(data / "holdout.jsonl")
        gold = [r["answer"] for r in dev]
        assert excluded == [
            i for i, r in enumerate(dev) if normalize_question(r["prompt"]) in stems
        ]
        assert not any(r["prompt"] in train for r in dev)
    keep = [i for i in range(len(gold)) if i not in excluded]
    assert len(gold) == 500 and len(keep) == 492
    arms = []
    prefix_matches = []
    for name, original in (
        ("base", "base_cmexam_holdout"),
        ("grpo", "mcq_base_fused/cmexam_holdout"),
    ):
        trial = rows(W17 / f"recheck/{name}.json.preds.jsonl")
        assert all(
            r["index"] == i
            and r["gold"] == gold[i]
            and r["correct"] == (r["pred"] == r["gold"])
            for i, r in enumerate(trial)
        )
        assert (
            len(trial) == 500
            and sum(r["correct"] for r in trial)
            == json.loads((W17 / f"recheck/{name}.json").read_text())["correct"]
        )
        prefix = rows(W17 / f"{original}.json.preds.jsonl")
        assert len(prefix) == 50 and all(r["gold"] == t["gold"] for r, t in zip(prefix, trial))
        prefix_matches.append(sum(r["pred"] == t["pred"] for r, t in zip(prefix, trial)))
        arms.append([r["correct"] for r in trial])

    def paired(a, b):
        return paired_statistics(a, b, 10000, 123)

    result = dict(
        shared_stems=excluded,
        original_prefix_matches=prefix_matches,
        all_items=paired(*arms),
        stem_excluded=paired(*[[arm[i] for i in keep] for arm in arms]),
    )
    if not archive:
        result["exact_prompt_overlap"] = 0
    ties = {}
    for seed in (123, 456):
        a, b = [
            json.loads((W20 / f"sensitivity-{seed}-{name}.json").read_text())
            for name in ("legacy", "strict")
        ]
        assert a["order"] == b["order"] and len(set(a["order"])) == 190
        for arm, trial in zip(("legacy", "strict"), (a, b)):
            assert trial["arm"] == arm and trial["seed"] == seed
            assert len(trial["loss"]) == 48 and len(trial["predictions"]) == 500
            assert all(
                r["id"] == i and r["gold"] == gold[i]
                for i, r in enumerate(trial["predictions"])
            )
        ties[str(seed)] = paired(
            *[[r["gold"] == r["pred"] for r in arm["predictions"]] for arm in (a, b)]
        )
    return dict(grpo=result, ties=ties)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true", help="Use saved labels and stem indices only")
    archive = parser.parse_args().archive
    values = summary(archive)
    print(values)
    target = Path(__file__).with_suffix(".json")
    if archive or target.exists():
        expected = json.loads(target.read_text())
        if archive:
            expected["grpo"].pop("exact_prompt_overlap")
        assert expected == values
    else:
        with target.open("x") as out:
            json.dump(values, out, indent=2)
