"""Multi-token trials on a fixed prompt order with explicit rollout versions."""

import json
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from ...core.io import write_json_atomic
from ...eval.pipeline import score
from ..pipeline import answer_logits, save
from .local import RUN, baseline, sample
from .trials import CACHE, W27, W28, config, interval, teacher_for, write_rows


def divergence(q, p, kind):
    if kind == "reverse":
        return (mx.exp(q) * (q - p)).sum(-1)
    if kind == "forward":
        return (mx.exp(p) * (p - q)).sum(-1)
    if kind == "js":
        m = mx.logaddexp(q, p) - np.log(2.0).item()
        return (divergence(q, m, "reverse") + divergence(m, p, "forward")) / 2
    raise ValueError(kind)


def objective(student, x, start, p, kind):
    q = nn.log_softmax(answer_logits(student, x, start)[0], axis=-1)
    values = divergence(q, p, kind)
    return values.mean(), values, -(mx.exp(q) * q).sum(-1).mean()


def norm(grads):
    return mx.sqrt(sum((g * g).sum() for _, g in tree_flatten(grads)))


def probe(student, teacher, kinds):
    out = []
    grad = nn.value_and_grad(student, objective)
    for idx in (0, 1, 4, 15):
        case = json.loads((RUN / f"week24_opd/rollout-{idx:03}.json").read_text())
        start = len(case["prompt"])
        x = mx.array([case["prompt"] + case["response"]])
        p = nn.log_softmax(answer_logits(teacher, x, start)[0], axis=-1)
        for kind in kinds:
            (value, trace, entropy), g = grad(student, x, start, p, kind)
            out.append(
                dict(
                    step=idx,
                    kind=kind,
                    loss=value.item(),
                    grad_norm=norm(g).item(),
                    entropy=entropy.item(),
                    by_token=trace.tolist(),
                )
            )
    return out


def train(student, tok, teacher, items, kind, block, seed, cap, lr):
    grad = nn.value_and_grad(student, objective)
    opt = optim.Adam(learning_rate=lr)
    history = []
    for base in range(0, len(items), block):
        queue = []
        for j, row in enumerate(items[base : base + block], base):
            t = perf_counter()
            answer = sample(student, tok, row["prefix"], cap, seed + j)
            queue.append((row, answer, perf_counter() - t))
        for row, answer, sampling in queue:
            t = perf_counter()
            start = len(row["prefix"])
            x = mx.array([row["prefix"] + answer])
            p = nn.log_softmax(answer_logits(teacher, x, start)[0], axis=-1)
            mx.eval(p)
            a = perf_counter()
            (value, trace, entropy), g = grad(student, x, start, p, kind)
            gnorm = norm(g)
            opt.update(student, g)
            mx.eval(student.trainable_parameters(), opt.state, value, trace, entropy, gnorm)
            end = perf_counter()
            if not np.isfinite(value.item()) or not 0 < gnorm.item() < np.inf:
                raise ValueError("Invalid gradient or loss")
            history.append(
                dict(
                    update=len(history),
                    sample_version=base,
                    train_id=row["id"],
                    tokens=len(answer),
                    eos=answer[-1] in tok.eos_token_ids,
                    loss=value.item(),
                    grad_norm=gnorm.item(),
                    entropy=entropy.item(),
                    sample_s=sampling,
                    teacher_s=a - t,
                    update_s=end - a,
                    by_token=trace.tolist(),
                )
            )
    return history


def run():
    cfg = config("week27_methods")
    settings = cfg["trajectory"]
    stability = config("week28_stability")
    model, tok, data, before, adapter = baseline()
    items = data["train"][: settings["steps"]]
    records, teachers = {}, {}
    preds = []
    CACHE.mkdir(exist_ok=True, parents=True)
    for size in stability["teachers"]:
        teacher, tt = teacher_for(size)
        teach = score(teacher, tt, data["dev"])
        teachers[size] = dict(
            **interval(before, teach),
            mismatches=sum(a["pred"] != b["pred"] for a, b in zip(before, teach, strict=True)),
        )
        preds.extend(dict(arm=f"teacher-{size}", **r) for r in teach)
        variants = [("online", "reverse", 1)]
        if size == "3B":
            model.load_weights(str(adapter), strict=False)
            probes = probe(model, teacher, stability["divergences"])
            variants = [(mode, "reverse", n) for mode, n in settings["modes"].items()]
            variants.extend(
                ("online", kind, 1) for kind in stability["divergences"] if kind != "reverse"
            )
        for seed in cfg["seeds"]:
            for mode, kind, block in variants:
                name = f"{size}-{mode}-{kind}-{seed}"
                model.load_weights(str(adapter), strict=False)
                mx.reset_peak_memory()
                rows = train(
                    model, tok, teacher, items, kind, block, seed, settings["cap"], cfg["lr"]
                )
                peak = mx.get_peak_memory()
                save(model, CACHE / (name + ".safetensors"))
                after = score(model, tok, data["dev"])
                preds.extend(dict(arm=name, **r) for r in after)
                records[name] = dict(
                    teacher=size,
                    seed=seed,
                    mode=mode,
                    loss=kind,
                    block=block,
                    peak_bytes=peak,
                    tokens=sum(x["tokens"] for x in rows),
                    ended=sum(x["eos"] for x in rows),
                    seconds=sum(x["sample_s"] + x["teacher_s"] + x["update_s"] for x in rows),
                    history=rows,
                    **interval(before, after),
                )
                print(
                    name,
                    records[name]["tokens"],
                    records[name]["after"],
                    records[name]["changed"],
                    flush=True,
                )
                write_json_atomic(CACHE / "trajectories-progress.json", records)
                write_rows(CACHE / "trial-predictions.jsonl", preds)
        del teacher
        mx.clear_cache()
    write_rows(W28 / "predictions.jsonl", preds)
    write_json_atomic(
        W28 / "statistics.json",
        dict(probes=probes, teachers=teachers, arms=records, option_projection="float32"),
    )
    write_json_atomic(
        W27 / "refresh.json",
        {k: v for k, v in records.items() if v["teacher"] == "3B" and v["loss"] == "reverse"},
    )


if __name__ == "__main__":
    run()
