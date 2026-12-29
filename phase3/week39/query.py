import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from adaptstack.agent.policy import load, logits, prefix, token_ids
from adaptstack.agent.task import cases

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
# Same directory, change requested record, keep initial result uninformative throughout.
group = [c for c in cases("dev") if c.kind in {"timeout", "empty"}]
for key in ["demo", "teacher", "full", "gate", "defer", "externalplus", "selfplus"]:
    net = load("teacher" if key == "teacher" else f"runs/adaptstack/p3/{key}-123.safetensors")
    ids = token_ids(net[1], "ABCDE")
    for extras in [False, True] if key == "teacher" else [False]:
        records = []
        for variant in ("original", "archive", "neighbor"):
            for idx in range(0, len(group), 8):
                cs = group[idx : idx + 8]
                variants = []
                for c in cs:
                    d = next(
                        d
                        for d in c.docs
                        if {
                            "original": d.version == c.version and d.site == c.site,
                            "archive": d.site == c.site and d.version != c.version,
                            "neighbor": d.site != c.site,
                        }[variant]
                    )
                    q = replace(c, site=d.site, version=d.version)
                    assert (
                        not q.initial()
                        and q.request(extras).splitlines()[1:] == c.request(extras).splitlines()[1:]
                    )
                    variants.append(q)
                inputs = [prefix(net[1], c, [], extras) for c in variants]
                pp = mx.softmax(logits(net[0], inputs, ids), axis=-1).tolist()
                for c, p, inp in zip(variants, pp, inputs, strict=True):
                    records.append(
                        dict(
                            uid=c.uid,
                            key=key,
                            extra=extras,
                            variant=variant,
                            target="ABC"[c.target - 1],
                            probs=p,
                            preferred="ABCDE"[p.index(max(p))],
                            read_top="ABC"[p[:3].index(max(p[:3]))],
                            length=len(inp),
                        )
                    )
        with (out / f"query-{key}-{extras}.jsonl").open("x") as f:
            for row in records:
                print(json.dumps(row), file=f)
        triples = list(zip(records[:20], records[20:40], records[40:], strict=True))
        assert all(
            a["length"] == b["length"] == c["length"]
            and len({a["target"], b["target"], c["target"]}) == 3
            for a, b, c in triples
        )
        print(
            key,
            extras,
            "top",
            Counter(r["preferred"] for r in records),
            "correct",
            sum(r["preferred"] == r["target"] for r in records),
            "readonly correct",
            sum(r["read_top"] == r["target"] for r in records),
            "same top",
            sum(len({a["preferred"], b["preferred"], c["preferred"]}) == 1 for a, b, c in triples),
            "same read",
            sum(len({a["read_top"], b["read_top"], c["read_top"]}) == 1 for a, b, c in triples),
            flush=True,
        )
    del net
