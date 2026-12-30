"""Train on generated suffixes or frozen warm-start suffixes after identical starting histories."""

import random
import math
import sys
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from adaptstack.agent.distill import objective, distribution
from adaptstack.agent.policy import (
    load,
    logits,
    choose,
    token_ids,
    CFG,
    TEACHER,
    load_config,
)
from adaptstack.training.distill.opd import check_tokens, digest
from adaptstack.training.pipeline import save
from study import CACHE, OUT, SEEDS, write
from week35.registry import FIELDS, LIMIT, READ, next_action, solve, tasks, wrong

WARM = CACHE / "v2-warm.safetensors"
ARMS = ("fixed", "online", "decision", "raw", "preview", "natural", "forward", "repair")
CONTROLS = ("rule_ce", "uniform", "dose10")
N = 24
B = 4


def prefix(tok, c, h, extra="none"):
    prompt = c.request()
    if extra != "none":
        docs = [f"{a} {body}" for a, body in zip(READ, c.bodies, strict=True)]
        if extra == "reverse":
            docs.reverse()
        text = "\n预览仅供参考，仍需读取。\n" + "\n".join(docs)
        prompt += text
    messages = [dict(role="user", content=prompt)]
    for a, body in c.observe(h):
        messages.extend(
            [
                dict(role="assistant", content=a),
                dict(role="user", content=f"{a}号 {body}。下一动作？"),
            ]
        )
    return list(
        tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    )


def play(net, items, histories, seed):
    model, tok = net
    paths = [list(h) for h in histories]
    ids = [token_ids(tok, alpha) for alpha in FIELDS]
    active = list(range(len(items)))
    traces = [[] for _ in items]
    while active:
        rows = {i: prefix(tok, items[i], paths[i]) for i in active}
        actions = {i: "" for i in active}
        pending = active
        for j, alpha in enumerate(FIELDS):
            if not pending:
                break
            scores = logits(model, [rows[i] for i in pending], ids[j]).tolist()
            for i, values in zip(pending, scores, strict=True):
                turn = len(paths[i])
                u = random.Random(f"{seed}.{items[i].uid}.{turn}.{j}").random()
                k, p = choose(values, u, 1.0)
                traces[i].append(dict(turn=turn, field=j, p=p, token=alpha[k]))
                actions[i] += alpha[k]
                rows[i].append(ids[j][k])
            pending = [i for i in pending if actions[i][0] == "E"]
        for i in active:
            paths[i].append(actions[i])
        active = [
            i for i in active if len(paths[i]) <= LIMIT and actions[i] in tuple(READ)
        ]
    return [
        dict(uid=c.uid, seed=seed, actions=a, reason=c.grade(a), tokens=t)
        for c, a, t in zip(items, paths, traces, strict=True)
    ]


def pack(tok, items, paths, starts, arm, extra="none"):
    seqs = []
    keys = []
    ids = [token_ids(tok, alpha) for alpha in FIELDS]
    width = len(READ) + 4
    for b, (c, path, start) in enumerate(zip(items, paths, starts, strict=True)):
        assert path[: len(start)] == start
        seq = []
        for i in range(len(start), len(path)):
            ctx = prefix(tok, c, path[:i], extra)
            assert ctx[: len(seq)] == seq
            seq = ctx
            guide = next_action(c.request(), c.observe(path[:i]))
            for j, t in enumerate(path[i]):
                k = FIELDS[j].index(t)
                # A sampled E may be premature. Do not supervise an impossible field.
                valid = path[i][:j] == guide[:j] and j < len(guide)
                rule = FIELDS[j].index(guide[j]) if valid else -1
                active = int(
                    arm in ("raw", "preview")
                    or (valid and (arm != "decision" or j == 0))
                )
                keys.append((b, i, j, len(seq) - 1, k, rule, active))
                seq.append(ids[j][k])
        seqs.append(seq)
    size = max(map(len, seqs))
    b, i, j, pos, labels, rule, active = zip(*keys)
    data = (
        mx.array([s + [0] * (size - len(s)) for s in seqs]),
        mx.array(b),
        mx.array(pos),
        mx.array([ids[f] + [0] * (width - len(ids[f])) for f in j]),
        mx.array(labels),
        mx.array(active),
    )
    return data, keys


def forward_kl(model, data, logp):
    scores = distribution(model, data)
    terms = (mx.exp(logp) * (logp - nn.log_softmax(scores, axis=-1))).sum(axis=-1)
    return (terms * data[-1]).sum() / data[-1].sum(), mx.softmax(scores, axis=-1)


def step(net, teacher, opt, items, starts, rows, arm):
    student, tok = net
    paths = [r["actions"] for r in rows]
    data, keys = pack(tok, items, paths, starts, arm)
    info = {}
    logp = None
    if arm == "rule_ce":
        # On-policy prefixes, public action labels. Masked targets use a safe gather index.
        labels = mx.array([max(0, k[5]) for k in keys])
        data = (*data[:4], labels, data[-1])
    if teacher or arm == "uniform":
        teacher_data = data
        if arm == "preview":
            teacher_data, tkeys = pack(teacher[1], items, paths, starts, arm, "preview")
            assert [k[:3] + k[4:] for k in keys] == [k[:3] + k[4:] for k in tkeys]
            info["teacher_offset"] = [k[3] for k in tkeys]
        if arm == "uniform":
            scores = mx.where(data[3] > 0, 0.0, -1e9)
        else:
            scores = distribution(teacher[0], teacher_data)
        lp = nn.log_softmax(scores, axis=-1)
        logp = lp
        if arm not in ("raw", "preview"):
            rules = mx.array([key[5] for key in keys])[:, None]
            # A soft expert target retains full support. Inactive positions keep the raw distribution.
            blended = mx.logaddexp(
                lp + math.log(0.2),
                mx.where(mx.arange(len(FIELDS[0])) == rules, math.log(0.8), -1e9),
            )
            logp = mx.where(rules >= 0, blended, lp)
        info.update(teacher=mx.exp(logp).tolist(), raw=mx.exp(lp).tolist())
    loss_fn = forward_kl if arm == "forward" else objective
    (loss, p), grads = nn.value_and_grad(student, loss_fn)(student, data, logp)
    norm = mx.sqrt(sum((v * v).sum() for _, v in tree_flatten(grads))).item()
    assert math.isfinite(loss.item()) and math.isfinite(norm) and norm > 1e-5
    opt.update(student, grads)
    mx.eval(student.trainable_parameters(), opt.state)
    return dict(
        loss=loss.item(),
        norm=norm,
        ids=[c.uid for c in items],
        starts=starts,
        actions=paths,
        samples=[r.get("tokens", []) for r in rows],
        positions=keys,
        student=p.tolist(),
        **info,
    )


def train(arm, seed):
    warm = arm == "warm"
    name = "warm" if warm else f"{arm}-{seed}"
    version = "v3" if arm in CONTROLS else "v2"
    dest = f"{version}/{name}"
    path = CACHE / f"{version}-{name}.safetensors"
    if (OUT / dest / "summary.json").exists():
        assert path.exists()
        return
    if path.exists():
        raise FileExistsError(path)
    data = tasks("train")
    rng = random.Random(seed)
    rng.shuffle(data)
    steps = len(data) // B if warm else N
    lr = 0.001 if warm else 0.00025
    begin = "sft" if warm else str(WARM)
    net = load(begin)
    teacher = (
        None if warm or arm in ("repair", "rule_ce", "uniform") else load("teacher")
    )
    opt = optim.Adam(learning_rate=lr)
    history = []
    frozen = []
    if arm == "fixed":
        for i in range(steps):
            subset = data[i * B : (i + 1) * B]
            starts = initial(subset, i)
            frozen.append(play(net, subset, starts, seed + i))
    for i in range(steps):
        subset = data[i * B : (i + 1) * B]
        starts = (
            [[] for _ in subset] if warm or arm == "natural" else initial(subset, i)
        )
        if arm == "dose10":
            starts = sparse(starts, i)
        if warm or arm == "repair":
            rows = [
                dict(actions=solve(c, start))
                for c, start in zip(subset, starts, strict=True)
            ]
        elif frozen:
            rows = frozen[i]
        else:
            rows = play(net, subset, starts, seed + i)
        r = step(net, teacher, opt, subset, starts, rows, arm)
        r.update(
            step=i,
            before=i,
            after=i + 1,
            sample_version=None if warm or arm == "repair" else 0 if frozen else i,
        )
        history.append(r)
        if (i + 1) % 6 == 0:
            print(name, i + 1, round(r["loss"], 4), r["actions"], flush=True)
    save(net[0], path)
    write(f"{dest}/steps.jsonl", history)
    write(
        f"{dest}/summary.json",
        dict(
            seed=seed,
            arm=arm,
            updates=steps,
            bs=B,
            lr=lr,
            adapter=digest(path),
            initial="sft" if warm else digest(WARM),
            teacher=TEACHER if teacher else None,
            guide_mass=0
            if arm in ("raw", "preview")
            else 1
            if warm or arm in ("repair", "rule_ce")
            else 0.8,
            **(
                {
                    "target": {
                        "rule_ce": "rule",
                        "uniform": "rule+uniform",
                        "dose10": "rule+teacher",
                    }[arm]
                }
                if arm in CONTROLS
                else {}
            ),
        ),
    )


def sparse(starts, step):
    # Take 10 of the same 48 forced starts, before observing any outcomes.
    return [h if (2 * step + i - 2) % 5 == 0 else [] for i, h in enumerate(starts)]


def initial(items, step):
    return [
        [],
        [],
        [wrong(items[2], 1 + step % 3)],
        [wrong(items[3], 1 + (step + 1) % 3)],
    ]


if __name__ == "__main__":
    check_tokens(Path(load_config(CFG).base_model), Path(TEACHER))
    CACHE.mkdir(exist_ok=True, parents=True)
    train("warm", 123)
    for seed in SEEDS:
        for key in sys.argv[1:]:
            if key not in ARMS + CONTROLS:
                raise ValueError(key)
            train(key, seed)
