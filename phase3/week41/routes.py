"""Time single-request inference. Reuse exactly the same traces across candidate routes."""

import sys
import time
from collections import Counter

import numpy as np
from adaptstack.agent.task import visible
from study import CACHE, OUT, cases, read, write

SMALL = str(CACHE / "demo-123.safetensors")
OPTIONS = ("small", "strong", "retry", "lookup", "escalate", "hybrid")


def measure(split):
    from adaptstack.agent.policy import load, play

    # Same prompt budget as the baseline, one unbatched request per attempt.
    items = cases(split)
    for model in ("small", "strong"):
        path = f"week41/{split}-{model}.jsonl"
        if (OUT / path).exists():
            continue
        net = load(SMALL if model == "small" else "teacher")
        play(net, cases("train")[:1], 998)
        records = []
        for c in items:
            for mode in ["small", "retry", "lookup"] if model == "small" else ["strong"]:
                start = time.perf_counter()
                query = c.clean() if mode == "lookup" else c
                r = play(net, [query], 456 if mode == "retry" else 123)[0]
                r.update(mode=mode, elapsed=time.perf_counter() - start, kind=c.kind)
                records.append(r)
        write(path, records)
        del net
        print(split, model, Counter(r["mode"] for r in records if r["reason"] == "ok"), flush=True)


def check(c, r):
    """Route using only observation metadata, not answer values or an outcome label."""
    docs = visible(c, r["actions"])
    hits = [i for i in docs if (c.docs[i - 1].site, c.docs[i - 1].version) == (c.site, c.version)]
    a = r["actions"][-1]
    if not hits:
        return "unseen"
    if a.startswith("E") and int(a[1]) not in hits:
        return "wrong_source"
    if a == "D":
        return "declined"
    if len(a) == 1:
        return "exhausted"
    return "submitted"


def paths(split):
    items = cases(split)
    records = {m: {} for m in ("small", "strong", "retry", "lookup")}
    for f in ("small", "strong"):
        for r in read(f"week41/{split}-{f}.jsonl"):
            records[r["mode"]][r["uid"]] = r
    return items, records


def route(split, policy, threshold):
    items, records = paths(split)
    rows = []
    for c in items:
        start = records["small"][c.uid]
        signal = check(c, start)
        uncertain = min(max(t["p"]) for t in start["tokens"]) < threshold
        if policy == "strong":
            steps = ["strong"]
        elif policy == "small" or (not uncertain and signal == "submitted"):
            steps = ["small"]
        else:
            mode = policy
            if policy == "hybrid":
                mode = "lookup" if signal in ["unseen", "wrong_source", "exhausted"] else "strong"
            if policy == "escalate":
                mode = "strong"
            steps = ["small", mode]
        attempts = [records[s][c.uid] for s in steps]
        final = attempts[-1]
        rows.append(
            dict(
                uid=c.uid,
                kind=c.kind,
                signal=signal,
                steps=steps,
                reason=final["reason"],
                actions=final["actions"],
                elapsed=sum(r["elapsed"] for r in attempts),
                calls=sum(1 + min(6, r["calls"]) for r in attempts),
                tokens=sum(len(r["tokens"]) for r in attempts),
                strong="strong" in steps,
                covered=final["reason"] != "budget",
            )
        )
    return rows


def metrics(rows):
    return dict(
        n=len(rows),
        ok=sum(r["reason"] == "ok" for r in rows),
        covered=sum(r["covered"] for r in rows),
        calls=sum(r["calls"] for r in rows),
        attempts=sum(len(r["steps"]) for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        strong=sum(r["strong"] for r in rows),
        seconds=sum(r["elapsed"] for r in rows),
        p95=float(np.percentile([r["elapsed"] for r in rows], 95)),
        by_kind=dict(Counter(r["kind"] for r in rows if r["reason"] == "ok")),
    )


def tune():
    curves = []
    for option in OPTIONS:
        for t in [0] if option in OPTIONS[:2] else [0, 0.65, 0.85]:
            rows = route("dev", option, t)
            curves.append(dict(policy=option, threshold=t, **metrics(rows)))
    best = max(
        (r for r in curves if r["policy"] not in OPTIONS[:2]),
        key=lambda r: (r["ok"], -r["attempts"], -r["seconds"]),
    )
    print("selected", best, flush=True)
    write("week41/dev.json", dict(selected=best, curves=curves))


def report():
    import json

    best = json.loads((OUT / "week41/dev.json").read_text())["selected"]
    summary = []
    for name in OPTIONS:
        t = best["threshold"] if name not in OPTIONS[:2] else 0
        rows = route("test", name, t)
        write(f"week41/test-{name}-routes.jsonl", rows)
        summary.append(dict(policy=name, threshold=t, **metrics(rows)))
    write("week41/test.json", summary)
    print([(r["policy"], r["ok"]) for r in summary])


if __name__ == "__main__":
    if "test" not in sys.argv:
        measure("dev")
        tune()
    measure("test")
    report()
