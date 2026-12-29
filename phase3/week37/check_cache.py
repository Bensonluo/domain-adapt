"""Score saved prefixes by full recomputation, independently of incremental inference."""

from statistics import mean
import mlx.core as mx
from study import write
from week37.paired_eval import evaluate_batch, load, CACHE, tasks, prefix, token_ids, FIELDS
from adaptstack.agent.policy import logits


def compare(fp32=False):
    net = load(str(CACHE / "v2-warm.safetensors"))
    if fp32:
        net[0].set_dtype(mx.float32)
    cs = tasks("dev")[:12]
    byid = {c.uid: c for c in cs}
    saved = evaluate_batch(net, cs)
    m, tok = net
    stats = []
    # Include actions late in a continuation as well as all citation and value fields.
    for field, symbols in enumerate(FIELDS):
        ids = token_ids(tok, symbols)
        items = []
        for r in saved:
            for t in r["tokens"]:
                if t["field"] != field:
                    continue
                turn = t["turn"]
                ids0 = prefix(tok, byid[r["uid"]], r["actions"][:turn])
                ids0 += token_ids(tok, r["actions"][turn][:field])
                items.append((ids0, t))
        errors = []
        swaps = 0
        for i in range(0, len(items), 12):
            batch = items[i : i + 12]
            p = mx.softmax(logits(m, [x[0] for x in batch], ids), axis=-1).tolist()
            for probs, (_, t) in zip(p, batch, strict=True):
                errors.append(max(abs(a - b) for a, b in zip(probs, t["p"], strict=True)))
                swaps += probs.index(max(probs)) != t["p"].index(max(t["p"]))
        stats.append(
            dict(
                field=field,
                n=len(items),
                mean_max=mean(errors),
                maximum=max(errors),
                top_changes=swaps,
            )
        )
        print(stats[-1], flush=True)
    return stats


if __name__ == "__main__":
    import sys

    fp32 = "--fp32" in sys.argv
    write("v2/cache-fp32.json" if fp32 else "v2/cache.json", compare(fp32))
