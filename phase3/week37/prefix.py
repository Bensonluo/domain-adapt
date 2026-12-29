import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

import mlx.core as mx
from adaptstack.agent.policy import load, logits, play, prefix, token_ids
from adaptstack.agent.task import cases

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
docs = [c for c in cases("dev") if c.target not in c.initial()]


def runs():
    for key in ("demo", "full", "gate", "defer", "externalplus", "selfplus"):
        net = load(f"runs/adaptstack/p3/{key}-123.safetensors")
        for d in [0, 1, 2]:
            allrows = []
            for i in range(0, len(docs), 8):
                group = docs[i : i + 8]
                history = [["ABC"[(c.target - 1 + d) % 3]] for c in group]
                rs = play(net, group, 123, starts=history)
                for c, r in zip(group, rs, strict=True):
                    r["read_p"] = r["tokens"][0]["p"][c.target - 1]
                    r["next_ok"] = r["actions"][1] == "ABC"[c.target - 1]
                    r["truth"] = c.docs[c.target - 1].code
                    r["shift"] = d
                allrows.extend(rs)
            with (out / f"{key}-{d}.jsonl").open("x") as f:
                for r in allrows:
                    print(json.dumps(r, ensure_ascii=False), file=f)
            print(
                key,
                d,
                len(allrows),
                sum(r["reason"] == "ok" for r in allrows),
                sum(r["next_ok"] for r in allrows),
                round(mean(r["read_p"] for r in allrows), 4),
                Counter(r["reason"] for r in allrows),
                flush=True,
            )
        del net


def teacher():
    net = load("teacher")
    cases0 = cases("dev")
    for extra in (False, True):
        records = []
        for delta in (0, 1, 2):
            for i in range(0, len(cases0), 8):
                group = [
                    replace(c, docs=c.docs[delta:] + c.docs[:delta]) for c in cases0[i : i + 8]
                ]
                ids = token_ids(net[1], "ABCDE")
                inputs = [prefix(net[1], c, [], extra) for c in group]
                pp = mx.softmax(logits(net[0], inputs, ids), axis=-1).tolist()
                for c, p in zip(group, pp, strict=True):
                    records.append(
                        dict(
                            uid=c.uid,
                            extra=extra,
                            shift=delta,
                            p=p,
                            top="ABCDE"[p.index(max(p))],
                            target="ABC"[c.target - 1],
                            unseen=c.target not in c.initial(),
                        )
                    )
        with (out / f"teacher-{extra}.jsonl").open("x") as f:
            for r in records:
                print(json.dumps(r), file=f)
        print(
            "teacher",
            extra,
            Counter((r["target"], r["top"]) for r in records if r["unseen"]),
            flush=True,
        )


teacher()
runs()
