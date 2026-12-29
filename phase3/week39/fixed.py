"""Hold trajectories fixed to distinguish teacher behavior from policy-dependent visits."""

import mlx.core as mx
from adaptstack.agent.policy import evaluate, load, logits, play, prefix, token_ids
from study import CACHE, cases, read, write


def fixed():
    dev = cases("dev")
    warm = str(CACHE / "demo-123.safetensors")
    rows = read("week38/demo-123/dev.jsonl")[:60]
    for teacher in ["small", "strong", "base"]:
        net = load(dict(small=warm, strong="teacher", base="base")[teacher])
        table = []
        for plus in (False, True):
            for i in range(0, len(dev), 8):
                group = dev[i : i + 8]
                ids = token_ids(net[1], "ABCDE")
                inputs = [prefix(net[1], c, [], plus) for c in group]
                p = mx.softmax(logits(net[0], inputs, ids), axis=-1).tolist()
                for c, probs in zip(group, p, strict=True):
                    table.append(dict(uid=c.uid, extra=plus, p=probs))
        write(f"week39/{teacher}-fixed.jsonl", table)
        del net
    # Re-run identical warm trajectories with a single non-terminal student mistake replaced.
    net = load(warm)
    matched = []
    for c, r in zip(dev, rows, strict=True):
        a = r["actions"][0]
        if a not in ("A", "B", "C") or c.target in c.initial() or "ABC".index(a) + 1 == c.target:
            continue
        for mode, choice in [("original", a), ("corrected", "ABC"[c.target - 1])]:
            row = play(net, [c], 123, starts=[[choice]])[0]
            row["match"] = mode
            matched.append(row)
    write("week37/warm-pairs.jsonl", matched)
    print("matched", len(matched), flush=True)


def heldout():
    for key in (
        "demo-123",
        "full-123",
        "gate-123",
        "externalplus-123",
        "selfplus-123",
        "defer-123",
    ):
        net = load(str(CACHE / f"{key}.safetensors"))
        rows = evaluate(net, cases("test"), [123])
        write(f"week39/test-{key}.jsonl", rows)
        print(key, sum(r["reason"] == "ok" for r in rows), flush=True)
        del net


if __name__ == "__main__":
    fixed()
    heldout()
