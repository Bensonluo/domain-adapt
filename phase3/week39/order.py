import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import mlx.core as mx
from adaptstack.agent.policy import load, logits, prefix, token_ids
from adaptstack.agent.task import cases

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
allcases = cases("dev")
for name in ["teacher", "demo"]:
    m, t = load("teacher" if name == "teacher" else "runs/adaptstack/p3/demo-123.safetensors")
    ids = token_ids(t, "ABCDE")
    for mode in ["original", "swap", "masked", "reversed"]:

        def format_input(c, tokenizer=t, mode=mode):
            base = c.request(False)
            extra = c.request(True)[len(base) :]
            if mode == "swap":
                extra = extra.translate(str.maketrans("XYZ", "YZX"))
            elif mode == "masked":
                extra = extra.translate(str.maketrans("XYZ", "???"))
            elif mode == "reversed":
                extra = extra.split("：", 1)[0] + "：" + "；".join(c.fetch(i) for i in (3, 2, 1))
            inp = list(
                tokenizer.apply_chat_template(
                    [dict(role="user", content=base + extra)],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            return inp

        rows = []
        for idx in range(0, 60, 8):
            cs = allcases[idx : idx + 8]
            inp = [format_input(c) for c in cs]
            vals = mx.softmax(logits(m, inp, ids), axis=-1).tolist()
            for c, x, p in zip(cs, inp, vals):
                rows.append(
                    dict(
                        uid=c.uid,
                        model=name,
                        mode=mode,
                        unseen=c.target not in c.initial(),
                        length=len(x),
                        target=c.target,
                        p=p,
                        delta=len(x) - len(prefix(t, c, [], True)),
                    )
                )
        with (out / f"content-{name}-{mode}.jsonl").open("x") as f:
            for r in rows:
                print(json.dumps(r), file=f)
        g = [r for r in rows if r["unseen"]]
        print(
            name,
            mode,
            Counter(r["delta"] for r in rows),
            Counter("ABCDE"[r["p"].index(max(r["p"]))] for r in g),
            sum(r["p"].index(max(r["p"])) + 1 == r["target"] for r in g),
            round(mean(sum(r["p"][3:]) for r in g), 4),
            flush=True,
        )
    del m, t
