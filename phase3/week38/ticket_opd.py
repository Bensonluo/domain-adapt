"""MLX experiment. Rebuild a public prompt at each tool boundary. No test labels for training."""

import json
import math
import random
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from adaptstack.agent.policy import (
    load,
    token_ids,
    logits,
    choose,
    digest,
    CFG,
    load_config,
)
from adaptstack.agent.distill import objective
from adaptstack.training.pipeline import load_student, save
from study import read, write, CACHE, OUT, SEEDS
from week37.tickets import render, public, swap, contract, expected

BATCH = 8
HISTORIES = ("", "1", "2", "12", "21")
ARMS = ("ce", "fixed", "online")
LR = 0.00025


def inputs(tok, c, history, view="full"):
    text, letters = render(public(c), history, view)
    ctx = list(
        tok.apply_chat_template(
            [dict(role="user", content=text)], tokenize=True, add_generation_prompt=True
        )
    )
    return ctx, letters


def requests(c, mode):
    if mode == "main":
        for h in HISTORIES:
            yield h, inputs_for(c, h)
    elif mode == "swapped":
        for h in HISTORIES:
            yield h, inputs_for(swap(c), h)
    elif mode == "wrong_text":
        # Replace the other item's evidence, preserving the customer's order and both titles.
        group = variants(c)
        for h in ("12", "21"):
            yield h, inputs_for(group, h)
    elif mode == "contract":
        if c["alternate"]:
            h = expected(c, "")
            yield h, inputs_for(contract(c), h)
    else:
        h = expected(c, "")
        yield h, inputs_for(c, h, mode)


def variants(c):
    from week37.tickets import TEST

    f = next(f for f in TEST if f.topic == c["group"])
    cards = [dict(r) for r in c["cards"]]
    cards[1 - c["target"]]["records"] = list(
        f.facts[("ABCD".index(c["other"]) + 1) % 4]
    )
    return {**c, "cards": cards}


def inputs_for(c, h, view="full"):
    return render(public(c), h, view)


def score(net, items, modes, histories=None):
    m, t = net
    # Repeated prefixes (especially the first turn) share a single real forward.
    groups = {}
    for mode in modes:
        for c in items:
            for h, (text, letters) in requests(c, mode):
                if histories is not None and histories.get(c["id"]) != h:
                    continue
                groups.setdefault((letters, text), []).append((c["id"], mode, h))
    rows = []
    for alpha in ("12", "ABCDR", "ABCD"):
        prompts = [text for letters, text in groups if letters == alpha]
        ids = token_ids(t, alpha)
        for i in range(0, len(prompts), BATCH):
            sub = prompts[i : i + BATCH]
            xs = [
                list(
                    t.apply_chat_template(
                        [dict(role="user", content=p)],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
                for p in sub
            ]
            probs = mx.softmax(logits(m, xs, ids), axis=-1).tolist()
            for text, p in zip(sub, probs, strict=True):
                for uid, mode, h in groups[alpha, text]:
                    rows.append(
                        dict(id=uid, view=mode, h=h, p=p, action=alpha[p.index(max(p))])
                    )
    return rows


def evaluate(name, net, controls):
    for split in ("dev", "test"):
        path = f"v4/{name}/{split}.jsonl"
        if (OUT / path).exists():
            continue
        cases = read(f"v4/{split}.jsonl")
        modes = ["main"]
        if split == "test" and controls:
            modes += [
                "swapped",
                "contract",
                "no_first",
                "no_update",
                "no_policy",
                "wrong_text",
            ]
        start = time.monotonic()
        output = score(net, cases, modes)
        write(path, output)
        print(name, split, len(output), round(time.monotonic() - start, 2), flush=True)


def table(name, split):
    return {
        (r["id"], r["h"]): r["p"]
        for r in read(f"v4/{name}/{split}.jsonl")
        if r["view"] == "main"
    }


def seed_model():
    cfg = load_config(CFG)
    # Same initialized adapter across arms, with the seed controlling the schedule and draws.
    model, tok = load_student(cfg)
    model.eval()
    return model, tok


def pack(pairs):
    width = max(len(x) for x, *_ in pairs)
    n = len(pairs)
    return (
        mx.array([x + [0] * (width - len(x)) for x, *_ in pairs]),
        mx.arange(n),
        mx.array([len(x) - 1 for x, *_ in pairs]),
        mx.array([ids + [0] * (5 - len(ids)) for _, ids, _, _ in pairs]),
        mx.array([a for _, _, a, _ in pairs]),
        mx.ones((n,)),
    )


def split_loss(model, batch, logp):
    # Give the routing forward the same shape at sampling and optimization.
    loss1, p1 = objective(model, batch[0], logp[::2] if logp is not None else None)
    loss2, p2 = objective(model, batch[1], logp[1::2] if logp is not None else None)
    return (loss1 + loss2) / 2, mx.stack([p1, p2], axis=1).reshape(-1, 5)


def step(net, opt, cases, teacher, fixed, seed, arm, step_idx, initial=None):
    model, t = net
    sampled = []
    route_inputs = [inputs(t, c, "")[0] for c in cases]
    if initial is None:
        route_scores = logits(model, route_inputs, token_ids(t, "12")).tolist()
    else:
        from adaptstack.agent.distill import distribution

        route_batch = pack([(x, token_ids(t, "12"), 0, None) for x in route_inputs])
        route_model = initial if arm.endswith("_fixed") else model
        route_scores = distribution(route_model, route_batch)[:, :2].tolist()
    pairs = []
    for c, values in zip(cases, route_scores, strict=True):
        uid = c["id"]
        u = random.Random(f"{seed}/{uid}").random()
        if arm == "fixed":
            p = fixed[uid, ""]
            h = "1" if u < p[0] else "2"
        else:
            k, p = choose(values, u, 1.0)
            h = "12"[k]
        sampled.append(dict(id=uid, u=u, p=p, read=h))
        # Every arm uses two targets per order. The second targets the action after the sampled read.
        for history in ("", h):
            x, alphabet = inputs(t, c, history)
            row = teacher[uid, history]
            pairs.append(
                (
                    x,
                    token_ids(t, alphabet),
                    alphabet.index(expected(c, history)) if arm == "ce" else 0,
                    row,
                )
            )
    batch = pack(pairs) if initial is None else (pack(pairs[::2]), pack(pairs[1::2]))
    logp = None
    if arm != "ce":
        # Cache immutable teacher evaluations keyed by the exact visited prefix.
        logp = mx.array(
            [
                [math.log(max(v, 1e-30)) for v in row] + [-1e9] * (5 - len(row))
                for *_, row in pairs
            ]
        )
    (loss, q), grad = nn.value_and_grad(
        model, objective if initial is None else split_loss
    )(model, batch, logp)
    norm = mx.sqrt(sum((g * g).sum() for _, g in tree_flatten(grad))).item()
    assert math.isfinite(norm) and math.isfinite(loss.item())
    opt.update(model, grad)
    mx.eval(model.trainable_parameters(), opt.state)
    return dict(
        step=step_idx,
        loss=loss.item(),
        norm=norm,
        rollout=sampled,
        student=q.tolist(),
        targets=[a for _, _, a, _ in pairs] if arm == "ce" else [r for *_, r in pairs],
    )


def train(arm, seed):
    name = f"{arm}-{seed}"
    dest = f"v4/{name}"
    file = CACHE / f"v4-{name}.safetensors"
    if (OUT / dest / "summary.json").exists():
        if not arm.startswith("fp32_") and not all(
            (OUT / dest / f"{part}.jsonl").exists() for part in ("dev", "test")
        ):
            evaluate(name, load(str(file)), False)
        return
    if file.exists():
        raise FileExistsError(file)
    cases = read("v4/train.jsonl")
    random.Random(seed).shuffle(cases)
    net = seed_model()
    initial = seed_model()[0] if arm.startswith(("matched_", "fp32_")) else None
    if arm.startswith("fp32_"):
        net[0].set_dtype(mx.float32)
        initial.set_dtype(mx.float32)
    opt = optim.Adam(learning_rate=LR)
    teacher = table("teacher", "train")
    fixed = table("base", "train")
    steps = []
    for i in range(0, len(cases), 4):
        steps.append(
            step(net, opt, cases[i : i + 4], teacher, fixed, seed, arm, i // 4, initial)
        )
    save(net[0], file)
    write(dest + "/steps.jsonl", steps)
    write(
        dest + "/summary.json",
        dict(
            arm=arm,
            seed=seed,
            init="Qwen2.5-1.5B-Instruct",
            init_seed=load_config(CFG).project.seed,
            lr=LR,
            bs=4,
            updates=len(steps),
            adapter=digest(file),
        ),
    )
    print(name, "trained", len(steps), flush=True)
    if not arm.startswith("fp32_"):
        evaluate(name, net, False)


def forward_check():
    """Hold inputs, adapters, seed and route logits implementation constant. No optimizer."""
    from adaptstack.agent.distill import distribution

    cases = read("v4/train.jsonl")
    random.Random(123).shuffle(cases)
    for dtype in ("native", "fp32"):
        dst = f"v4/{dtype}.jsonl"
        if (OUT / dst).exists():
            continue
        model, t = seed_model()
        if dtype == "fp32":
            model.set_dtype(mx.float32)
        result = []
        for i in range(0, len(cases), 4):
            items = cases[i : i + 4]
            b = pack(
                [
                    (inputs(t, c, "")[0], token_ids(t, "12"), c["target"], None)
                    for c in items
                ]
            )
            p = mx.softmax(distribution(model, b), axis=-1).tolist()
            (_, q), grad = nn.value_and_grad(model, objective)(model, b, None)
            mx.eval(q, grad)
            for c, x, y in zip(items, p, q.tolist(), strict=True):
                result.append(
                    dict(
                        id=c["id"],
                        u=random.Random(f"123/{c['id']}").random(),
                        plain=x[:2],
                        autodiff=y[:2],
                    )
                )
        write(dst, result)
        print(dtype, len(result), flush=True)
        del model, t, grad


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    if "retrain" in sys.argv:
        for arm in ("base", "fp32_fixed", "fp32_online"):
            if arm != "base":
                train(arm, 789)
            name = "fp32_base" if arm == "base" else arm + "-789"
            net = (
                seed_model()
                if arm == "base"
                else load(str(CACHE / f"v4-{name}.safetensors"))
            )
            net[0].set_dtype(mx.float32)
            for part in ("test", "fresh"):
                dst = f"v4/{name}/{part}.jsonl"
                if (OUT / dst).exists():
                    continue
                items = read(f"v4/{part}.jsonl")
                first = score(net, items, ["main"], {c["id"]: "" for c in items})
                second = score(
                    net, items, ["main"], {r["id"]: r["action"] for r in first}
                )
                last = score(
                    net,
                    items,
                    ["main"],
                    {
                        r["id"]: r["h"] + ("2" if r["h"] == "1" else "1")
                        for r in second
                        if r["action"] == "R"
                    },
                )
                write(dst, first + second + last)
                print(name, part, len(first + second + last), flush=True)
            del net
        return
    if "precision" in sys.argv:
        forward_check()
        return
    if "normalized" in sys.argv:
        from week37.fresh import normalize

        cases = [normalize(c) for c in read("v4/fresh.jsonl")]
        for name in ("base", "teacher"):
            dst = f"v4/{name}/normalized.jsonl"
            if (OUT / dst).exists():
                continue
            prior = {(r["id"], r["h"]): r for r in read(f"v4/{name}/fresh.jsonl")}
            cache = {(r["id"], r["h"]): r for r in read(f"v4/{name}/checks.jsonl")}
            orig = read("v4/fresh.jsonl")
            net = load(name)
            rows = [prior[c["id"], ""] for c in cases]
            active = {r["id"]: r["action"] for r in rows}
            for _ in range(2):
                ready = []
                changed = []
                for c, before in zip(cases, orig, strict=True):
                    uid = c["id"]
                    if uid not in active:
                        continue
                    h = active[uid]
                    if (uid, h) in cache:
                        ready.append(cache[uid, h])
                    elif inputs_for(c, h) == inputs_for(before, h):
                        ready.append(prior[uid, h])
                    else:
                        changed.append(c)
                ready += score(net, changed, ["main"], active)
                rows += ready
                active = {
                    r["id"]: r["h"] + ("2" if r["h"] == "1" else "1")
                    for r in ready
                    if r["action"] == "R"
                }
            write(dst, rows)
            print(name, len(rows), flush=True)
            del net
        return
    if "independent" in sys.argv:
        from week37.fresh import independent_sources

        cases = independent_sources()
        if not (OUT / "v4/independent.jsonl").exists():
            write("v4/independent.jsonl", cases)
        assert read("v4/independent.jsonl") == cases
        for name in ("base", "teacher"):
            dst = f"v4/{name}/independent.jsonl"
            if not (OUT / dst).exists():
                net = load(name)
                write(
                    dst,
                    score(
                        net, cases, ["main"], {c["id"]: expected(c, "") for c in cases}
                    ),
                )
                print(name, dst, flush=True)
                del net
        return
    if "checks" in sys.argv:
        from week37.fresh import confirmations, normalize

        cases = confirmations()
        if not (OUT / "v4/checks.jsonl").exists():
            write("v4/checks.jsonl", cases)
        assert cases == read("v4/checks.jsonl")
        for name in ("base", "teacher"):
            net = load(name)
            dst = f"v4/{name}/checks.jsonl"
            if not (OUT / dst).exists():
                # Only the first action after seeing the correct record is evaluated here.
                probe = cases + [
                    normalize(c) for c in read("v4/fresh.jsonl") if c["gold"] == "D"
                ]
                rows = score(
                    net, probe, ["main"], {c["id"]: expected(c, "") for c in probe}
                )
                write(dst, rows)
                print(name, dst, len(rows), flush=True)
            del net
        return
    if "matched" in sys.argv:
        for seed in SEEDS:
            for arm in ("matched_fixed", "matched_online"):
                train(arm, seed)
                name = f"{arm}-{seed}"
                dst = f"v4/{name}/fresh.jsonl"
                if not (OUT / dst).exists():
                    net = load(str(CACHE / f"v4-{name}.safetensors"))
                    write(dst, score(net, read("v4/fresh.jsonl"), ["main"]))
                    del net
        return
    if "factorial" in sys.argv:
        from week37.fresh import factorial

        net = load("teacher")
        for split in ("request", "records"):
            dst = f"v4/teacher/{split}.jsonl"
            if not (OUT / dst).exists():
                items = [factorial(c, split) for c in read("v4/test.jsonl")]
                src = "fresh" if split == "request" else "test"
                first = [
                    r
                    for r in read(f"v4/teacher/{src}.jsonl")
                    if r["view"] == "main" and not r["h"]
                ]
                second = score(
                    net, items, ["main"], {r["id"]: r["action"] for r in first}
                )
                last = score(
                    net,
                    items,
                    ["main"],
                    {
                        r["id"]: r["h"] + ("2" if r["h"] == "1" else "1")
                        for r in second
                        if r["action"] == "R"
                    },
                )
                write(dst, first + second + last)
                print("teacher", split, flush=True)
        return
    if "fresh" in sys.argv:
        names = ["base", "teacher"] + [
            f"{arm}-{seed}" for seed in SEEDS for arm in ARMS
        ]
        for name in names:
            dst = f"v4/{name}/fresh.jsonl"
            if (OUT / dst).exists():
                continue
            if name in ("base", "teacher"):
                net = load(name)
            else:
                file = CACHE / f"v4-{name}.safetensors"
                assert (
                    digest(file)
                    == json.loads((OUT / f"v4/{name}/summary.json").read_text())[
                        "adapter"
                    ]
                )
                net = load(str(file))
            output = score(net, read("v4/fresh.jsonl"), ["main"])
            write(dst, output)
            print(name, "fresh", len(output), flush=True)
            del net
        return
    for name in ("base", "teacher"):
        net = load(name)
        path = f"v4/{name}/train.jsonl"
        if not (OUT / path).exists():
            write(path, score(net, read("v4/train.jsonl"), ["main"]))
        evaluate(name, net, True)
        del net
    if "train" in sys.argv:
        for seed in SEEDS:
            for arm in ARMS:
                train(arm, seed)


if __name__ == "__main__":
    main()
