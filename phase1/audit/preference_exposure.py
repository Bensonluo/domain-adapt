"""Replay historical selection and W15 eval tokenization. No model updates."""

import json
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
from build_preference_grouped_split import prompt_group_key

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return [
        json.loads(s)
        for s in (ROOT / f"data/processed/preference/{name}.jsonl")
        .read_text()
        .splitlines()
    ]


def groups(data):
    return {prompt_group_key(r, "default") for r in data}


def bucket(a, b):
    ratio = abs(a - b) / max(a, b)
    return "matched" if ratio < 0.2 else "mid" if ratio < 0.5 else "skewed"


def run():
    cfgs = [
        json.loads(p.read_text())
        for p in (ROOT / "results").glob("week1[56]*/*/run_config.json")
    ]
    assert len(cfgs) == 9 and all(
        (c["limit"], c["seed"], c["max_length"]) == (300, 123, 2048) for c in cfgs
    )
    tok = Tokenizer.from_file(
        str(ROOT / "results/week12_lora_cpt/50_50_fused/tokenizer.json")
    )
    train, dev = read("train_split"), read("holdout")
    result = dict(
        configs=len(cfgs),
        full_overlap=len(groups(train) & groups(dev)),
        used_overlap=len(groups(train[:300]) & groups(dev)),
        dev_groups=len(groups(dev)),
        grouped_dev_groups=len(groups(read("dev_grouped_v1"))),
        grouped_overlap=len(
            groups(read("train_grouped_v1")) & groups(read("dev_grouped_v1"))
        ),
    )
    for name, rows in [("used", train[:300]), ("holdout", dev)]:
        counts = Counter()
        for row in rows:
            p, a, b = [
                len(t.ids)
                for t in tok.encode_batch(
                    [row[k] for k in ("prompt", "chosen", "rejected")],
                    add_special_tokens=False,
                )
            ]
            k = 2048 - p
            assert k > 0
            before, after = bucket(a, b), bucket(min(k, a), min(k, b))
            counts["chosen_over"] += a > k
            counts["rejected_over"] += b > k
            counts["either_over"] += max(a, b) > k
            counts["changed"] += before != after
            counts[before + "->" + after] += 1
        result[name] = dict(n=len(rows), **counts)
    return result


if __name__ == "__main__":
    report = run()
    print(report)
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        assert json.loads(target.read_text()) == report
    else:
        with target.open("x") as out:
            json.dump(report, out, indent=2)
