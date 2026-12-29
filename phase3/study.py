"""Run from repository root with PYTHONPATH=phase2/adaptstack/src:phase3."""

import json
import os
from collections import Counter
from pathlib import Path

from adaptstack.agent.task import cases, expert, grade

OUT = Path(os.getenv("P3_OUT", "phase3/results"))
CACHE = Path(os.getenv("P3_CACHE", "runs/adaptstack/p3"))
SEEDS = (123, 456, 789)


def write(path, records):
    path = OUT / path
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        if path.suffix == ".jsonl":
            for r in records:
                print(
                    json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                    file=f,
                )
        else:
            json.dump(records, f, indent=2, ensure_ascii=False, allow_nan=False)


def read(path):
    return [json.loads(line) for line in (OUT / path).read_text().splitlines()]


def dataset():
    sites = set()
    for part in ["train", "dev", "test", "new"]:
        group = cases(part)
        ids = {d.site for c in group for d in c.docs}
        assert len(ids) == 2 * len(group) and not sites & ids
        sites |= ids
        assert all(grade(c, expert(c)) == "ok" for c in group)
        write(f"week35/{part}.jsonl", [c.record() for c in group])


def baseline():
    from adaptstack.agent.policy import evaluate, load

    for arm in ("sft", "teacher", "base", "opd"):
        path = f"week36/{arm}.jsonl"
        if (OUT / path).exists():
            continue
        net = load(arm)
        rows = evaluate(net, cases("dev"), SEEDS)
        print(
            arm,
            Counter(x["reason"] for x in rows),
            sum(x["batch_s"] / x["batch_size"] for x in rows),
            flush=True,
        )
        write(path, rows)
        del net


if __name__ == "__main__":
    import sys

    {"35": dataset, "36": baseline}[sys.argv[1]]()
