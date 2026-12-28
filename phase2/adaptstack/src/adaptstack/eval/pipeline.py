"""Score valid letter tokens at the end of the prompt. No reference in model input."""

import math
from typing import Any

from ..data.pipeline import prompt


def letter_logits(hidden: Any, weights: Any) -> Any:
    """Project only the selected rows. Casting the rounded dot product loses close ranks."""
    import mlx.core as mx

    return hidden.astype(mx.float32) @ weights.astype(mx.float32).T


def prediction(item: Any, gold: str, logits: list[float], labels: str) -> dict[str, Any]:
    if len(logits) != len(labels) or not all(map(math.isfinite, logits)):
        raise ValueError(f"Invalid option scores at {item}")
    best = max(logits)
    if logits.count(best) != 1:
        raise ValueError(f"Tied FP32 option scores at {item}")
    weights = [math.exp(x - best) for x in logits]
    total = sum(weights)
    return dict(
        id=item,
        gold=gold,
        pred=labels[logits.index(best)],
        probs=[round(w / total, 6) for w in weights],
    )


def score(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], labels: str = "ABCDE"
) -> list[dict[str, Any]]:
    import mlx.core as mx

    if any(sorted(r["option"]) != list(labels) or r["answer"] not in labels for r in rows):
        raise ValueError("Unexpected label set")
    ids = [tokenizer.encode(k, add_special_tokens=False) for k in labels]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Each answer label must be one token")
    letters = mx.array([i[0] for i in ids])
    encoded = [
        (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt(x, False)}],
                tokenize=True,
                add_generation_prompt=True,
            ),
            x,
        )
        for x in rows
    ]
    encoded.sort(key=lambda pair: len(pair[0]))
    results = []
    model.eval()
    for start in range(0, len(rows), 8):
        batch = encoded[start : start + 8]
        size = len(batch[-1][0])
        tokens = mx.array([list(x) + [tokenizer.eos_token_id] * (size - len(x)) for x, _ in batch])
        last = mx.array([len(x) - 1 for x, _ in batch])
        hidden = model.model(tokens)[mx.arange(len(batch)), last]
        head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
        logits = letter_logits(hidden, head.weight[letters]).tolist()
        for (_, row), values in zip(batch, logits, strict=True):
            results.append(prediction(row["id"], row["answer"], values, labels))
    return sorted(results, key=lambda x: x["id"])


def compare(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, int]:
    if not before or len({r["id"] for r in before}) != len(before):
        raise ValueError("Empty or duplicate prediction IDs")
    a = b = up = down = 0
    for x, y in zip(before, after, strict=True):
        if x["id"] != y["id"] or x["gold"] != y["gold"]:
            raise ValueError("Mismatched prediction rows")
        ok = x["pred"] == x["gold"]
        new = y["pred"] == y["gold"]
        a += ok
        b += new
        up += new and not ok
        down += ok and not new
    return dict(n=len(before), before=a, after=b, corrected=up, regressed=down)
