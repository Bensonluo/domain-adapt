"""Measure teacher payloads and fixed-length decoding on the local device."""

import gc
import json
import platform
from statistics import mean, median
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from adaptstack.core.io import write_json_atomic
from adaptstack.eval.pipeline import score
from adaptstack.training.distill.local import RESULTS, RUN, baseline
from adaptstack.training.distill.trials import config, interval, teacher_for, write_rows
from adaptstack.training.pipeline import answer_logits
from mlx_lm.models.cache import make_prompt_cache


def compression(student, teacher, cases, cfg):
    mx.random.seed(cfg["seed"])
    rows = []
    for case in cases:
        start = len(case["prompt"])
        x = mx.array([case["prompt"] + case["response"]])
        q, p = [
            nn.log_softmax(answer_logits(m, x, start)[0], axis=-1)
            for m in (student, teacher)
        ]
        # The saved prefixes may belong to older policies. Draw anew under q at each prefix.
        ids = mx.random.categorical(q, axis=-1)
        gap = (q - p)[mx.arange(q.shape[0]), ids]
        f = (mx.exp(p) * (p - q)).sum(-1)
        r = (mx.exp(q) * (q - p)).sum(-1)
        stats = dict(forward=f, reverse=r, sample=gap, sample_abs=mx.abs(gap - r))
        for k in cfg["top_k"]:
            support = mx.argpartition(-p, k - 1, axis=-1)[:, :k]
            a, b = [mx.take_along_axis(logits, support, axis=-1) for logits in (p, q)]
            mass = mx.exp(a).sum(-1)
            part = (mx.exp(a) * (a - b)).sum(-1)
            stats[f"mass{k}"] = mass
            stats[f"partial{k}"] = part
            stats[f"abs{k}"] = mx.abs(part - f)
        mx.eval(stats)
        rows.extend(
            dict(zip(stats, v, strict=True))
            for v in zip(*(z.tolist() for z in stats.values()), strict=True)
        )
    means = {k: mean(v[k] for v in rows) for k in rows[0]}
    return dict(
        positions=len(rows),
        means=means,
        vocab=q.shape[-1],
        bytes_per_position={
            "full": 4 * q.shape[-1],
            "sample": 4,
            **{f"top{k}": 8 * k for k in cfg["top_k"]},
        },
        payload="FP32 logprob plus int32 index for sparse top-k only, before serialization",
    )


def generate(model, inputs, length):
    x = inputs
    cache = make_prompt_cache(model)
    start = perf_counter()
    for _ in range(length):
        x = mx.argmax(model(x, cache=cache)[:, -1, :], axis=-1)[:, None]
        mx.eval(x)
    return perf_counter() - start


def profile(teacher, tok, dev, cases, cfg):
    rows = []
    size = cfg["prefix"]
    for b in cfg["batch"]:
        prompts = [r["prompt"][-size:] for r in cases[:b]]
        if len(prompts) != b or min(map(len, prompts)) != size:
            raise ValueError("Insufficient fixed length prompts")
        inputs = mx.array(prompts)
        for n in cfg["length"]:
            generate(teacher, inputs, n)
            mx.reset_peak_memory()
            times = [generate(teacher, inputs, n) for _ in range(cfg["repeats"])]
            rows.append(
                dict(
                    batch=b,
                    length=n,
                    seconds=times,
                    tokens_per_s=b * n / median(times),
                    peak_gb=mx.get_peak_memory() / 1e9,
                )
            )
    return rows, score(teacher, tok, dev)


def run():
    mx.set_cache_limit(1024**3)
    cfg = config("week29_efficiency")
    cases = [
        json.loads((RUN / f"week24_opd/rollout-{i:03}.json").read_text())
        for i in cfg["rollouts"]
    ]
    student, _, data, _, _ = baseline()
    teacher, tok = teacher_for("3B")
    stats = compression(student, teacher, cases, cfg)
    print(stats, flush=True)
    del student
    gc.collect()
    mx.clear_cache()
    precision = str(teacher.model.embed_tokens.weight.dtype)
    direct, before = profile(teacher, tok, data["dev"], cases, cfg)
    # Leave embeddings and any separate output projection unchanged.
    nn.quantize(
        teacher,
        group_size=cfg["group_size"],
        bits=cfg["bits"],
        class_predicate=lambda path, m: isinstance(m, nn.Linear) and path != "lm_head",
    )
    mx.eval(teacher.parameters())
    gc.collect()
    mx.clear_cache()
    quant, after = profile(teacher, tok, data["dev"], cases, cfg)
    steps = [
        json.loads(line)
        for line in (RESULTS / "week24_opd/steps.jsonl").read_text().splitlines()
    ]
    timing = {
        k: sum(x[k] for x in steps)
        for k in ("sample_s", "teacher_s", "update_s", "answer_tokens")
    }
    result = dict(
        device=mx.device_info().get("device_name") or platform.machine(),
        option_projection="float32",
        precision=precision,
        config=cfg,
        compression=stats,
        unquantized=direct,
        quantized=quant,
        quality=interval(before, after),
        week24_seconds=timing,
        timing="warm prefill plus fixed-length greedy decoding, including EOS, fresh cache",
    )
    write_rows(
        RESULTS / "week29_efficiency/predictions.jsonl",
        [dict(bf16=a, int4=b) for a, b in zip(before, after, strict=True)],
    )
    write_json_atomic(RESULTS / "week29_efficiency/profile.json", result)
    print(result["quality"])


if __name__ == "__main__":
    run()
