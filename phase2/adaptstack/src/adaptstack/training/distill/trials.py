"""Paired experiments. Only the constrained answer experiment uses five-way logits."""

import argparse
import json
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
import yaml

from ...core.io import write_json_atomic
from ...data.pipeline import prompt
from ...eval.pipeline import compare, score
from ..pipeline import save
from .local import EXPERIMENTS, MODELS, RESULTS, RUN, baseline
from .opd import check_tokens

CACHE = RUN / "trials"
W27 = RESULTS / "week27_methods"
W28 = RESULTS / "week28_stability"
W30 = RESULTS / "week30_hybrid"


def config(name):
    return yaml.safe_load((EXPERIMENTS / (name + ".yaml")).read_text())


def interval(before, after):
    counts = compare(before, after)
    diff = np.array(
        [
            int(b["pred"] == b["gold"]) - int(a["pred"] == a["gold"])
            for a, b in zip(before, after, strict=True)
        ]
    )
    rng = np.random.default_rng(491)
    lo, hi = np.percentile(rng.choice(diff, (2000, len(diff))).mean(1) * 100, [2.5, 97.5])
    return dict(
        **counts,
        delta_pp=float(diff.mean() * 100),
        paired_bootstrap_pp=[float(lo), float(hi)],
        changed=[x["id"] for x, y in zip(before, after, strict=True) if x["pred"] != y["pred"]],
    )


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)


def teacher_for(size):
    name = MODELS / f"Qwen2.5-{size}-Instruct"
    check_tokens(MODELS / "Qwen2.5-1.5B-Instruct", name)
    model, tok = mlx_lm.load(str(name.resolve()))
    model.freeze()
    model.eval()
    return model, tok


def log_letters(model, x, letters):
    """Training objective in the original model dtype. Evaluation uses FP32 projection."""
    h = model.model(x)[:, -1, :]
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    return nn.log_softmax((h @ head.weight[letters].T).astype(mx.float32), axis=-1)[0]


def answer_objective(model, x, letters, kind, targets, tp, w):
    q = log_letters(model, x, letters)
    if kind in ("sft", "rs_sft", "rs_teacher"):
        return -q[targets[0]]
    if kind == "offline_kd":
        return (mx.exp(tp) * (tp - q)).sum()
    if kind == "opd":
        return (mx.exp(q) * (q - tp)).sum()
    # One on-policy update. At ratio 1 the clipped and unclipped derivatives agree.
    actions, advantages, old = targets
    ratio = mx.exp(q[actions] - old)
    pg = -mx.minimum(ratio * advantages, mx.clip(ratio, 0.8, 1.2) * advantages).mean()
    if kind == "grpo":
        return pg
    if kind == "hybrid":
        return (1 - w) * pg + w * (mx.exp(q) * (q - tp)).sum()
    raise ValueError(kind)


def constrained(reselect=False):
    cfg = config("week27_methods")
    mix = config("week30_hybrid")
    model, tok, data, before, adapter = baseline()
    teacher, _ = teacher_for("3B")
    letters = mx.array([tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"])
    items = data["train"][: cfg["steps"]]
    selected = {x["id"] for x in items}
    with open("phase1/data/processed/cmexam/train.jsonl") as source:
        raw = {i: json.loads(line) for i, line in enumerate(source) if i in selected}
    tasks = []
    for row in items:
        x = raw[row["id"]]
        obj = dict(question=x["Question"], option={d["key"]: d["value"] for d in x["Options"]})
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt(obj, False)}],
            tokenize=True,
            add_generation_prompt=True,
        )
        tasks.append((row["id"], mx.array([list(ids)]), "ABCDE".index(x["Answer"])))
    # Offline KD caches the teacher on fixed prompts once, with time accounted separately.
    mx.eval(log_letters(teacher, tasks[0][1], letters), log_letters(model, tasks[0][1], letters))
    cached = []
    for _, x, _ in tasks:
        t = perf_counter()
        tp = log_letters(teacher, x, letters)
        mx.eval(tp)
        cached.append((tp, perf_counter() - t))
    grad = nn.value_and_grad(model, answer_objective)
    stats = {}
    paths = {}
    # Deterministic arms share prompts and have no stochastic draws.
    for seed in cfg["seeds"]:
        for name in ["rs_teacher"] if reselect else cfg["answers"] + ["hybrid"]:
            if seed != cfg["seeds"][0] and name in ("sft", "offline_kd", "opd"):
                continue
            label = f"{name}-{seed}"
            model.load_weights(str(adapter), strict=False)
            opt = optim.Adam(learning_rate=cfg["lr"])
            rng = np.random.default_rng(seed)
            history = []
            paths[label] = []
            for i, (item_id, x, y) in enumerate(tasks):
                t = perf_counter()
                tp, offline_time = cached[i]
                if name in ("opd", "hybrid"):
                    tp = log_letters(teacher, x, letters)
                    mx.eval(tp)
                details = {}
                # rs_sft is the historical gold-label control. Only rs_teacher selects a draw.
                target = (y,)
                if name in ("rs_sft", "rs_teacher", "grpo", "hybrid"):
                    q = log_letters(model, x, letters)
                    probs = np.exp(np.array(q, dtype=np.float64))
                    actions = rng.choice(5, cfg["group"], p=probs / probs.sum())
                    hits = (actions == y).astype(float)
                    details = dict(
                        rewards=hits.tolist(),
                        variance=float(hits.var()),
                        fallback=bool(name == "rs_sft" and not hits.any()),
                    )
                    if name == "rs_teacher":
                        chosen = int(actions[np.argmax(np.asarray(tp)[actions])])
                        target = (chosen,)
                        details.update(
                            candidates=actions.tolist(), selected=chosen, correct=chosen == y
                        )
                    elif name != "rs_sft":
                        ids = mx.array(actions.tolist())
                        target = (
                            ids,
                            mx.array(((hits - hits.mean()) / (hits.std() + 1e-8)).tolist()),
                            mx.stop_gradient(q[ids]),
                        )
                val, grads = grad(model, x, letters, name, target, tp, mix["hybrid_kl_weight"])
                opt.update(model, grads)
                mx.eval(model.trainable_parameters(), opt.state, val)
                dt = perf_counter() - t
                if not np.isfinite(val.item()):
                    raise ValueError("Non-finite update")
                history.append(
                    dict(
                        step=i + 1,
                        id=item_id,
                        seconds=dt,
                        loss=val.item(),
                        teacher_correct=int(mx.argmax(tp).item()) == y,
                        **details,
                    )
                )
                p = CACHE / label / f"step-{i + 1}.safetensors"
                p.parent.mkdir(exist_ok=True, parents=True)
                save(model, p)
                paths[label].append(p)
            times = np.cumsum([h["seconds"] for h in history])
            stats[label] = dict(
                name=name,
                seed=seed,
                steps=len(history),
                history=history,
                sampled_tokens=sum(len(h.get("rewards", [])) for h in history),
                teacher_calls=len(tasks)
                if name in ("opd", "offline_kd", "hybrid", "rs_teacher")
                else 0,
                offline_s=sum(x[1] for x in cached) if name in ("offline_kd", "rs_teacher") else 0,
                elapsed_s=float(times[-1]),
            )
            print("trained", label, round(times[-1], 3))
    # Select the last complete update within the shortest observed online training time.
    budget = (
        json.loads((W27 / "statistics.json").read_text())["online_budget_s"]
        if reselect
        else min(s["elapsed_s"] for s in stats.values())
    )
    predictions = []
    for label, s in stats.items():
        times = np.cumsum([h["seconds"] for h in s["history"]])
        stop = int(np.searchsorted(times, budget + 1e-9, side="right"))
        full = None
        for mode, n in [("equal_prompts", len(times)), ("time_limit", stop)]:
            if mode == "time_limit" and stop == len(times) and full is not None:
                rows = full
            elif n == 0:
                rows = before
            else:
                model.load_weights(str(paths[label][n - 1]), strict=False)
                rows = score(model, tok, data["dev"])
            if mode == "equal_prompts":
                full = rows
            s[mode] = dict(
                **interval(before, rows), updates=n, seconds=float(times[n - 1]) if n else 0
            )
            predictions.extend(dict(arm=label, budget=mode, **r) for r in rows)
        print("eval", label, s["equal_prompts"]["after"], stop, s["time_limit"]["after"])
        write_json_atomic(
            CACHE / ("reselect-progress.json" if reselect else "answer-progress.json"), stats
        )
    if reselect:
        write_rows(W27 / "reselect_predictions.jsonl", predictions)
        write_json_atomic(
            W27 / "reselect.json",
            dict(
                arms=stats,
                online_budget_s=budget,
                option_projection="float32",
                selector="highest cached teacher probability among student draws; no gold fallback",
            ),
        )
        return
    write_rows(W27 / "predictions.jsonl", predictions)
    write_json_atomic(
        W27 / "statistics.json",
        dict(
            arms=stats,
            online_budget_s=budget,
            option_projection="float32",
            unit="one answer decision per prompt; group candidates separately counted",
            offline_teacher="precomputed once, excluded from online time",
        ),
    )
    combined = {k: v for k, v in stats.items() if v["name"] in mix["controls"] + ["hybrid"]}
    for s in combined.values():
        groups = [h for h in s["history"] if "rewards" in h]
        s["all_wrong"] = sum(not any(g["rewards"]) for g in groups)
        s["zero_variance"] = sum(g["variance"] == 0 for g in groups)
        s["teacher_wrong_ids"] = [h["id"] for h in s["history"] if not h["teacher_correct"]]
    write_json_atomic(
        W30 / "statistics.json",
        dict(
            arms=combined,
            online_budget_s=budget,
            option_projection="float32",
            kl_weight=mix["hybrid_kl_weight"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reselect", action="store_true")
    constrained(parser.parse_args().reselect)
