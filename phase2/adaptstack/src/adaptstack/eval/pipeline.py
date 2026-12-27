"""Score valid letter tokens at the end of the prompt. No reference in model input."""

from typing import Any

from ..data.pipeline import prompt


def score(model: Any, tokenizer: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import mlx.core as mx

    labels = "ABCDE"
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
        logits = hidden @ head.weight[letters].T
        probs = mx.softmax(logits.astype(mx.float32), axis=-1).tolist()
        for (_, row), dist in zip(batch, probs, strict=True):
            pred = labels[dist.index(max(dist))]
            results.append(
                dict(id=row["id"], gold=row["answer"], pred=pred, probs=[round(x, 6) for x in dist])
            )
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
