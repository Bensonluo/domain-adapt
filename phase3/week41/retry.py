"""Protect confirmed absence. Pair a retry and a lookup using the same second seed."""

import json
import random
from adaptstack.agent.task import Case, Document, KINDS, visible
from study import write, read, cases, OUT
from week41.routes import SMALL, check


def fresh():
    """Continue the original generator after its 396 cases, with distinct site pairs."""
    items = []
    for i in range(60):
        n = 396 + i
        rng = random.Random(89237 + n)
        site, version = f"站{100 + 2 * n}", rng.randint(2, 9)
        code, old, other = rng.sample("XYZ", 3)
        if (i // 6 + i % 6) % 5 == 0:
            code = "缺失"
        docs = [
            Document(site, version, code),
            Document(site, version - 1, old),
            Document(f"站{101 + 2 * n}", version, other),
        ]
        rng.shuffle(docs)
        items.append(Case(f"fresh-{i:03}", site, version, tuple(docs), KINDS[i % 6]))
    return items


def keep(c, actions):
    return actions[-1] == "D" and any(
        c.fetch(i) == f"{i}号 {c.site} v{c.version} 归档区=缺失" for i in visible(c, actions)
    )


def supplement(split):
    from adaptstack.agent.policy import load, play

    path = f"v2/routes/{split}.jsonl"
    if (OUT / path).exists():
        return
    model = load(SMALL)
    rows = []
    branches = [("lookup", 456), ("retry", 789), ("lookup", 789)]
    if split == "fresh":
        branches += [("retry", 123), ("retry", 456), ("lookup", 123)]
    for c in fresh() if split == "fresh" else cases(split):
        for mode, seed in branches:
            r = play(model, [c.clean() if mode == "lookup" else c], seed)[0]
            rows.append(dict(**r, mode=mode))
    write(path, rows)


def replay(split):
    raw = read(f"v2/routes/{split}.jsonl")
    if split != "fresh":
        raw += read(f"week41/{split}-small.jsonl")
    items = fresh() if split == "fresh" else cases(split)
    pool = {(r["uid"], r["seed"], "lookup" if r["mode"] == "lookup" else "retry"): r for r in raw}
    assert len(pool) == len(raw)
    results = []
    for first, second in [(123, 456), (456, 123), (123, 789), (456, 789), (789, 123), (789, 456)]:
        for mode in ("retry", "lookup"):
            for protect in (False, True):
                gain = loss = extra = initial = held = 0
                for c in items:
                    r = pool[c.uid, first, "retry"]
                    ok = r["reason"] == "ok"
                    initial += ok
                    if check(c, r) == "submitted":
                        continue
                    if protect and keep(c, r["actions"]):
                        held += 1
                        continue
                    extra += 1
                    passed = pool[c.uid, second, mode]["reason"] == "ok"
                    gain += passed and not ok
                    loss += ok and not passed
                results.append(
                    dict(
                        first=first,
                        second=second,
                        mode=mode,
                        protect=protect,
                        initial=initial,
                        gain=gain,
                        loss=loss,
                        extra=extra,
                        held=held,
                        final=initial + gain - loss,
                    )
                )
    return results


if __name__ == "__main__":
    for split in ("dev", "test", "fresh"):
        if (OUT / f"v2/routes/{split}.json").exists():
            assert replay(split) == json.loads((OUT / f"v2/routes/{split}.json").read_text())
            continue
        if split == "fresh" and not (OUT / "v2/routes/requests.jsonl").exists():
            write("v2/routes/requests.jsonl", [c.record() for c in fresh()])
        supplement(split)
        results = replay(split)
        print(split, results, flush=True)
        write(f"v2/routes/{split}.json", results)
