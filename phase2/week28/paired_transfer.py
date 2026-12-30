"""Re-grade original FP32 predictions by item, teacher advantage and cyclic order."""

from pathlib import Path
from collections import defaultdict
import json

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(file):
    return [json.loads(s) for s in (ROOT / file).read_text().splitlines()]


def analyze():
    sft = [r["sft"] for r in rows("week23_pipeline/predictions.jsonl")]
    gold = {r["id"]: r["gold"] for r in sft}
    assert len(gold) == len(sft) == 195

    def hits(data):
        assert len(data) == len(gold) and {r["id"]: r["gold"] for r in data} == gold
        return {r["id"] for r in data if r["pred"] == r["gold"]}

    arms = defaultdict(list)
    for row in rows("week28_stability/predictions.jsonl"):
        arms[row["arm"]].append(row)
    start, teacher = hits(sft), hits(arms["teacher-3B"])
    endings = {}
    for cap, sub in [(96, ""), (256, "cap256/")]:
        path = "week24_opd/" + sub
        arms[str(cap)] = rows(path + "predictions.jsonl")
        steps = rows(path + "steps.jsonl")
        assert len(steps) == 32
        endings[str(cap)] = sum(r["ended"] for r in steps)
    transfer = {}
    for arm, data in arms.items():
        if arm in endings or arm.startswith("3B-"):
            h = hits(data)
            transfer[arm] = dict(
                ok=len(h),
                gains=sorted(h - start),
                losses=sorted(start - h),
                rescued=sorted((teacher - start) & h),
                lost_student=sorted((start - teacher) - h),
            )
    orders = defaultdict(lambda: defaultdict(dict))
    for r in rows("week27_methods/rotation_predictions.jsonl"):
        group = orders[r["arm"]][r["id"]]
        assert r["shift"] not in group and r["gold"] == gold[r["id"]]
        group[r["shift"]] = r["pred"]
    rotation = {}
    for arm, by_id in orders.items():
        assert len(by_id) == 193 and all(
            set(v) == set(range(5)) for v in by_id.values()
        )
        counts = [sum(a == gold[q] for a in v.values()) for q, v in by_id.items()]
        rotation[arm] = dict(
            invariant=sum(len(set(v.values())) == 1 for v in by_id.values()),
            always_correct=counts.count(5),
            flips=sum(0 < n < 5 for n in counts),
        )
    return dict(
        sft=len(start),
        teacher=len(teacher),
        teacher_only=sorted(teacher - start),
        student_only=sorted(start - teacher),
        endings=endings,
        transfer=transfer,
        rotation=rotation,
    )


if __name__ == "__main__":
    result = analyze()
    print(result["rotation"], result["endings"])
    print({k: len(v["rescued"]) for k, v in result["transfer"].items()})
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        with target.open("x") as out:
            json.dump(result, out, indent=2)
