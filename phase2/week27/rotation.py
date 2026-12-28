"""Paired option-order sensitivity at fixed weights with an unchanged instruction."""

import json
from collections import Counter

from adaptstack.core.io import write_json_atomic
from adaptstack.eval.pipeline import score
from adaptstack.training.distill.local import baseline
from adaptstack.training.distill.trials import CACHE, W27, write_rows

LETTERS = "ABCDE"


def rotate(row, shift):
    def move(letter):
        return LETTERS[(LETTERS.index(letter) + shift) % len(LETTERS)]

    return dict(
        row,
        option={move(k): v for k, v in row["option"].items()},
        answer=move(row["answer"]),
    )


def run():
    student, tok, data, initial, adapter = baseline()
    checkpoints = {
        "baseline": adapter,
        "sft-123": CACHE / "sft-123/step-32.safetensors",
        "opd-123": CACHE / "opd-123/step-32.safetensors",
    }
    saved = [
        json.loads(s) for s in (W27 / "predictions.jsonl").read_text().splitlines()
    ]
    # Moving an inclusive final option changes the meaning of the question.
    excluded = [
        r["id"]
        for r in data["dev"]
        if r["option"]["E"].strip() in {"以上都是", "以上均是"}
    ]
    labels = {x["id"]: x["answer"] for x in data["dev"] if x["id"] not in excluded}
    counts = {}
    output = []
    for arm, checkpoint in checkpoints.items():
        student.load_weights(str(checkpoint), strict=False)
        ref = (
            initial
            if arm == "baseline"
            else [
                x for x in saved if x["arm"] == arm and x["budget"] == "equal_prompts"
            ]
        )
        original = {r["id"]: r["pred"] for r in ref}
        counts[arm] = []
        for shift in range(5):
            items = [rotate(x, shift) for x in data["dev"]]
            hits = 0
            # Keep batch composition for the original order, exclude both rows from every count.
            for row in score(student, tok, items):
                i = row["id"]
                if i not in labels:
                    continue
                pred = LETTERS[(LETTERS.index(row["pred"]) - shift) % 5]
                if shift == 0 and pred != original[i]:
                    raise ValueError(f"Original order disagrees with {arm} on {i}")
                hits += pred == labels[i]
                output.append(
                    dict(
                        arm=arm,
                        shift=shift,
                        id=i,
                        gold=labels[i],
                        displayed=row["pred"],
                        pred=pred,
                    )
                )
            counts[arm].append(hits)
            print(arm, shift, hits, flush=True)
    train_ids = {r["id"] for r in data["train"][:32]}
    with open("phase1/data/processed/cmexam/train.jsonl") as source:
        targets = Counter(
            json.loads(s)["Answer"] for i, s in enumerate(source) if i in train_ids
        )
    write_rows(W27 / "rotation_predictions.jsonl", output)
    write_json_atomic(
        W27 / "rotation.json",
        dict(
            n=len(labels),
            excluded=excluded,
            train_labels=dict(targets),
            correct=counts,
            option_projection="float32",
            shifts=list(range(5)),
            mapping="displayed index = (original index + shift) mod 5; gold and pred in original order",
        ),
    )


if __name__ == "__main__":
    run()
