"""One visible-key correction after a wrong read, retaining the actual bad response and its cost."""

import mlx.core as mx
from study import read, write, CACHE
from week35.registry import tasks
from week37.paired_eval import evaluate_batch, load

if __name__ == "__main__":
    net = load(str(CACHE / "v2-warm.safetensors"))
    net[0].set_dtype(mx.float32)
    old = {(x["uid"], x["mode"], x["seed"]): x for x in read("v2/warm/test.jsonl")}
    cases = tasks("test")
    rows = []
    for i in range(0, len(cases), 12):
        for r in evaluate_batch(net, cases[i : i + 12], recover=True):
            x = old[r["uid"], r["mode"], r["seed"]]
            assert r["actions"][0] == x["actions"][0]
            if "forced_recovery" not in r:
                assert x["actions"] == r["actions"]
            rows.append(r)
    write("v2/recover.jsonl", rows)
    for m in ("natural", "right", "wrong"):
        group = [r for r in rows if r["mode"].startswith(m)]
        print(
            m,
            len(group),
            sum("forced_recovery" in r for r in group),
            sum(r["reason"] == "ok" for r in group),
        )
