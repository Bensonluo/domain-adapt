"""Compare teacher signals before training the paired arms. Development prefixes only."""

from statistics import mean
import mlx.core as mx
from study import write
from week35.registry import FIELDS, tasks, next_action, wrong, solve
from week38.paired import WARM, load, logits, prefix, token_ids


def run(shifts=False):
    records = []
    for name in ("warm", "teacher"):
        m, t = load(str(WARM) if name == "warm" else name)
        ids = token_ids(t, FIELDS[0])
        conditions = (
            [("wrong", i) for i in (1, 2, 3)]
            if shifts
            else [(s, 1) for s in ("start", "wrong", "right", "ready")]
        )
        for stage, shift in conditions:
            cases = tasks("dev")
            if stage == "ready":
                cases = [c for c in cases if c.kind in ("timeout", "link")]
            histories = [
                dict(
                    start=[],
                    wrong=[wrong(c, shift)],
                    right=[c.key],
                    ready=solve(c)[:-1],
                )[stage]
                for c in cases
            ]
            lengths = []
            for extra in ("none", "preview", "reverse", "mask"):
                inputs = [
                    prefix(t, c, h, extra)
                    for c, h in zip(cases, histories, strict=True)
                ]
                if extra == "none":
                    base = inputs
                if extra == "preview":
                    lengths = list(map(len, inputs))
                if extra == "mask":
                    # Keep the chat suffix and the entire visible history intact.
                    for x, b in zip(inputs, base, strict=True):
                        end = t.convert_tokens_to_ids("<|im_end|>")
                        n = len(b) - b.index(end, b.index(end) + 1)
                        delta = len(x) - len(b)
                        assert delta > 0 and x[-n:] == b[-n:]
                        x[:] = b[:-n] + token_ids(t, "?") * delta + b[-n:]
                if extra in ("reverse", "mask"):
                    assert list(map(len, inputs)) == lengths
                probs = []
                for i in range(0, len(inputs), 12):
                    probs.extend(
                        mx.softmax(logits(m, inputs[i : i + 12], ids), axis=-1).tolist()
                    )
                for c, h, p, x in zip(cases, histories, probs, inputs, strict=True):
                    a = next_action(c.request(), c.observe(h))[0]
                    records.append(
                        dict(
                            model=name,
                            stage=stage,
                            **(dict(shift=shift) if shifts else {}),
                            extra=extra,
                            uid=c.uid,
                            history=h,
                            n=len(x),
                            rule=a,
                            p=p,
                            correct_p=p[FIELDS[0].index(a)],
                            top=FIELDS[0][p.index(max(p))],
                        )
                    )
                rows = records[-len(inputs) :]
                print(
                    name,
                    stage,
                    extra,
                    len(rows),
                    sum(r["rule"] == r["top"] for r in rows),
                    round(mean(r["correct_p"] for r in rows), 4),
                    flush=True,
                )
        del m, t
    write("v3/probe.jsonl" if shifts else "v2/probe.jsonl", records)


if __name__ == "__main__":
    run()
