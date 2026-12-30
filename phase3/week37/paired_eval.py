"""Batched inference. Share the initial forward across draws and forced starts for each task."""

import random
import sys
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache
from adaptstack.agent.policy import head, choose, letter_logits
from study import CACHE, OUT, SEEDS, write
from week35.registry import tasks, wrong, READ, FIELDS, LIMIT, next_action
from week38.paired import ARMS, CONTROLS, load, prefix, token_ids

DRAWS = (123, 456)
MODES = ("natural", "right", "wrong1", "wrong2", "wrong3")


def evaluate_batch(net, cs, dev=False, recover=False, *, modes=MODES, redirect=False):
    model, tok = net
    ids = [token_ids(tok, alpha) for alpha in FIELDS]
    root = [prefix(tok, c, []) for c in cs]
    size = max(map(len, root))
    pads = [size - len(x) for x in root]
    cache = [BatchKVCache(pads) for _ in model.layers]
    hidden = model.model(
        mx.array([[0] * p + x for p, x in zip(pads, root, strict=True)]), cache=cache
    )[:, -1]
    weight = head(model).weight
    initial = letter_logits(hidden, weight[mx.array(ids[0])]).tolist()
    results = []
    pending = []
    for mode in MODES[:1] if dev else modes:
        for seed in DRAWS[:1] if dev else DRAWS:
            for i, c in enumerate(cs):
                r = dict(uid=c.uid, mode=mode, seed=seed, actions=[], tokens=[])
                results.append(r)
                pending.append((i, c, r, root[i]))
    scores = [initial[i] for i, *_ in pending]
    while pending:
        indices = []
        increments = []
        nxt = []
        for (parent, c, r, ctx), values in zip(pending, scores, strict=True):
            a = r["actions"]
            field = len(a[-1]) if a and a[-1][0] == "E" else 0
            turn = len(a) - int(field > 0)
            if not a and r["mode"] != "natural":
                token = c.key if r["mode"] == "right" else wrong(c, int(r["mode"][-1]))
            elif (
                recover
                and turn == 1
                and field == 0
                and a[0] in tuple(READ)
                and a[0] != next_action(c.request(), [])
            ):
                token = next_action(c.request(), c.observe(a))
                r["forced_recovery"] = token
            else:
                u = random.Random(f"{r['seed']}.{c.uid}.{turn}.{field}").random()
                k, p = choose(values[: len(FIELDS[field])], u, 1.0)
                token = FIELDS[field][k]
                r["tokens"].append(dict(turn=turn, field=field, p=p, token=token))
                if redirect and not a and token in tuple(READ):
                    target = next_action(c.request(), [])
                    if target != token:
                        r["proposed"] = token
                        token = target
            if field:
                a[-1] += token
            else:
                a.append(token)
            if a[-1] in tuple(READ) and len(a) <= LIMIT:
                new = prefix(tok, c, a)
                assert new[: len(ctx)] == ctx
                next_field = 0
            elif a[-1][0] == "E" and len(a[-1]) < 3:
                new = ctx + [ids[field][FIELDS[field].index(token)]]
                next_field = field + 1
            else:
                r["reason"] = c.grade(a)
                continue
            indices.append(parent)
            increments.append(new[len(ctx) :])
            nxt.append((len(nxt), c, r, new, next_field))
        if not nxt:
            break
        # Reorder the active K/V rows. Each row has its own offset and right padding.
        idx = mx.array(indices)
        length = max(map(len, increments))
        right = [length - len(x) for x in increments]
        seq = mx.array([x + [0] * n for x, n in zip(increments, right, strict=True)])
        for layer in cache:
            layer.state = tuple(v[idx] for v in layer.state)
            layer.prepare(right_padding=right)
        h = model.model(seq, cache=cache)[
            mx.arange(len(nxt)), mx.array([len(x) - 1 for x in increments])
        ]
        for layer in cache:
            layer.finalize()
        selected = [ids[t[-1]] + [0] * (len(ids[0]) - len(ids[t[-1]])) for t in nxt]
        scores = (
            (
                h[:, None, :].astype(mx.float32)
                * weight[mx.array(selected)].astype(mx.float32)
            )
            .sum(-1)
            .tolist()
        )
        mx.eval([layer.state for layer in cache])
        pending = [x[:4] for x in nxt]
    return results


def evaluate(name):
    version = "v3" if name.split("-")[0] in CONTROLS else "v2"
    if all(
        (OUT / f"{version}/{name}/{split}.jsonl").exists() for split in ("dev", "test")
    ):
        return
    net = load(str(CACHE / f"{version}-{name}.safetensors"))
    net[0].set_dtype(mx.float32)
    mx.eval(net[0].parameters())
    for split in ("dev", "test"):
        dest = f"{version}/{name}/{split}.jsonl"
        if (OUT / dest).exists():
            continue
        rows = []
        cases = tasks(split)
        for i in range(0, len(cases), 12):
            rows.extend(evaluate_batch(net, cases[i : i + 12], split == "dev"))
        print(
            name,
            split,
            [sum(r["reason"] == "ok" for r in rows if r["mode"] == m) for m in MODES],
            flush=True,
        )
        write(dest, rows)


if __name__ == "__main__":
    names = sys.argv[1:] or ["warm"] + [f"{a}-{s}" for s in SEEDS for a in ARMS]
    for name in names:
        evaluate(name)
