"""Single-choice data preparation. Keep source text local, export row IDs."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def key(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def prompt(row: dict[str, Any], explain: bool) -> str:
    instruction = "简要分析，再给出选项字母。" if explain else "只回答选项字母。"
    return "\n".join(
        [instruction, row["question"]] + [f"{k}. {v}" for k, v in sorted(row["option"].items())]
    )


def valid(item: dict[str, Any]) -> bool:
    opts = item["option"]
    return (
        bool(key(item["question"]))
        and sorted(opts) == list("ABCDE")
        and item["answer"] in opts
        and all(isinstance(x, str) and x.strip() for x in opts.values())
        and len({v.strip() for v in opts.values()}) == 5
    )


def prepare(
    source: Path, evaluation: Path, tokenizer: Any, seed: int, count: int, max_tokens: int
) -> dict[str, Any]:
    raw = json.loads(evaluation.read_text())
    dev = []
    skipped: dict[str, list[int]] = {"other_answers": [], "invalid_options": [], "duplicates": []}
    unique: dict[tuple[str, tuple[str, ...]], str] = {}
    for i, x in enumerate(raw):
        if len(x["answer"]) != 1:
            skipped["other_answers"].append(i)
            continue
        if not valid(x):
            skipped["invalid_options"].append(i)
            continue
        identity = (key(x["question"]), tuple(sorted(v.strip() for v in x["option"].values())))
        answer = x["option"][x["answer"]].strip()
        if identity in unique:
            if unique[identity] != answer:
                raise ValueError("Conflicting answer for repeated question")
            skipped["duplicates"].append(i)
            continue
        unique[identity] = answer
        dev.append(dict(id=i, question=x["question"], option=x["option"], answer=x["answer"]))
    if not dev:
        raise ValueError("Empty evaluation set")
    held = {key(x["question"]) for x in raw}
    seen: set[str] = set()
    excluded: Counter[str] = Counter()
    pool = []
    with source.open() as f:
        for i, line in enumerate(f):
            x = json.loads(line)
            row = dict(
                id=i,
                question=x["Question"],
                option={v["key"]: v["value"] for v in x["Options"]},
                answer=x["Answer"],
            )
            stem = key(row["question"])
            if stem in held:
                excluded["held_stem"] += 1
            elif not valid(row) or not (x.get("Explanation") or "").strip():
                excluded["invalid_or_no_explanation"] += 1
            elif stem in seen:
                excluded["repeated_stem"] += 1
            else:
                seen.add(stem)
                row["explanation"] = x["Explanation"].strip()
                pool.append(row)
    random.Random(seed).shuffle(pool)
    train = []
    for row in pool:
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(row, True)}],
            tokenize=True,
            add_generation_prompt=True,
        )
        target = tokenizer.encode(
            row["explanation"] + "\n答案：" + row["answer"], add_special_tokens=False
        )
        item = dict(id=row["id"], prefix=list(prefix), answer=target + [tokenizer.eos_token_id])
        if len(prefix) + len(target) + 1 > max_tokens:
            excluded["long_in_draw"] += 1
            continue
        train.append(item)
        if len(train) == count:
            break
    if len(train) != count:
        raise ValueError(f"Only {len(train)} eligible examples for requested {count}")
    return dict(
        train=train,
        dev=dev,
        audit=dict(
            excluded=dict(excluded),
            pool=len(pool),
            dev_count=len(dev),
            dev_stems=len({key(x["question"]) for x in dev}),
            dev_raw=len(raw),
            dev_excluded=skipped,
            train_ids=[x["id"] for x in train],
            inputs={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, evaluation)
            },
        ),
    )
