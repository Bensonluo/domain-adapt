"""At fixed random draws, vary batch size and arithmetic on the four observed differences."""

import random

import mlx.core as mx
from adaptstack.agent.policy import load, play
from study import CACHE, cases, read, write


def run():
    net = load(str(CACHE / "demo-123.safetensors"))
    original = read("week39/test-demo-123.jsonl")
    single = [r for r in read("week41/test-small.jsonl") if r["mode"] == "small"]
    diff = [
        i
        for i, (a, b) in enumerate(zip(original, single, strict=True))
        if a["actions"] != b["actions"]
    ]
    data = cases("test")
    output = []
    for dtype in ("original", "fp32"):
        if dtype == "fp32":
            net[0].set_dtype(mx.float32)
        for i in diff:
            batch = data[(i // 8) * 8 : (i // 8 + 1) * 8]
            a = play(net, batch, 123)[i % 8]
            b = play(net, [data[i]], 123)[0]
            d = next(
                ((x, y) for x, y in zip(a["tokens"], b["tokens"]) if x["token"] != y["token"]), None
            )
            pair = dict(uid=a["uid"], dtype=dtype, batched=a["actions"], single=b["actions"])
            if d:
                x, y = d
                pair.update(
                    first_diff=[x, y],
                    draw=random.Random(f"123.{a['uid']}.{x['turn']}.{x['field']}").random(),
                )
            if dtype == "original":
                assert (
                    a["actions"] == original[i]["actions"] and b["actions"] == single[i]["actions"]
                )
            output.append(pair)
    write("week41/batching.jsonl", output)


if __name__ == "__main__":
    run()
