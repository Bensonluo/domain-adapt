"""Retest the first-read intervention with fresh draws and all cyclic directory orders."""

from dataclasses import replace
from study import CACHE, SEEDS, cases, write
from analysis import compare
from study import read
from week42.direct import directory_guard


def repeat():
    from adaptstack.agent.policy import load, play

    net = load(str(CACHE / "demo-123.safetensors"))
    records = []
    for s in SEEDS:
        for shift in (0, 1, 2):
            group = [replace(c, docs=c.docs[shift:] + c.docs[:shift]) for c in cases("new")]
            for j in range(0, len(group), 8):
                block = group[j : j + 8]
                before = play(net, block, s)
                after = play(net, block, s, policy=directory_guard)
                for a, b in zip(before, after, strict=True):
                    records.append(dict(uid=a["uid"], shift=shift, seed=s, before=a, after=b))
            print(
                s,
                shift,
                sum(x["before"]["reason"] == "ok" for x in records[-36:]),
                sum(x["after"]["reason"] == "ok" for x in records[-36:]),
                flush=True,
            )
    write("week42/rotation.jsonl", records)


def summary(rows):
    groups = {}
    for i in (0, 1, 2, None):
        selected = [r for r in rows if i is None or r["shift"] == i]

        def group(k):
            return [dict(r[k], seed=(r["seed"], r["shift"])) for r in selected]

        groups[str(i) if i is not None else "combined"] = dict(
            **compare(group("before"), group("after")),
            interventions=sum(
                r["before"]["actions"][0] != r["after"]["actions"][0] for r in selected
            ),
        )
    return groups


if __name__ == "__main__":
    repeat()
    write("week42/summary.json", summary(read("week42/rotation.jsonl")))
