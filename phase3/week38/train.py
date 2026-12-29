"""Common-start, fresh student rollouts for every KL update."""

import random
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from adaptstack.agent.distill import rollout, update
from adaptstack.agent.policy import CFG, TEACHER, evaluate, load, load_config
from adaptstack.training.distill.opd import check_tokens, digest
from adaptstack.training.pipeline import save
from study import CACHE, OUT, SEEDS, cases, write

WARM = "demo-123"
ARMS = ("full", "gate", "self", "selfplus", "externalplus")


def train(arm, seed, steps=32, bs=2, lr=0.00025, name=None, initial=None, fp32=False):
    demo = arm == "demo"
    if arm not in (*ARMS, "demo", "defer", "base", "baseplus"):
        raise ValueError(arm)
    begin = initial or ("sft" if demo else str(CACHE / (WARM + ".safetensors")))
    key = name or f"{arm}-{seed}"
    week = 38 if arm in ("demo", "full", "gate", "defer") else 39
    folder = f"week{week}/{key}"
    if (OUT / folder / "summary.json").exists():
        return
    net = load(begin)
    other = begin if arm.startswith("self") else ("base" if arm.startswith("base") else "teacher")
    teacher = None if demo else load(other)
    if teacher:
        teacher[0].freeze()
    extra = arm.endswith("plus")
    if fp32:
        net[0].set_dtype(mx.float32)
        teacher[0].set_dtype(mx.float32)
        mx.eval(net[0].parameters(), teacher[0].parameters())
    opt = optim.Adam(learning_rate=lr)
    data = cases("train")
    random.Random(seed).shuffle(data)
    if steps * bs > len(data):
        raise ValueError("training split too small")
    path = CACHE / (key + ".safetensors")
    if path.exists():
        raise FileExistsError(path)
    history = []
    version = 0
    mx.reset_peak_memory()
    for step in range(steps):
        group = data[step * bs : (step + 1) * bs]
        now = time.perf_counter()
        sample = rollout(net, group, seed + step, demo)
        elapsed = time.perf_counter() - now
        r = update(net, teacher, opt, group, sample, arm, extra)
        r.update(step=step, sample_s=elapsed, sample_version=step, update_version=step + 1)
        r["policy_before"] = version
        version += int(not r["skipped"])
        r["policy_after"] = version
        history.append(r)
        if (step + 1) % 10 == 0:
            print(key, step + 1, r["actions"], round(r["loss"], 4), flush=True)
    peak = mx.get_peak_memory()
    save(net[0], path)
    write(folder + "/steps.jsonl", history)
    del net, teacher
    # Reload the adapter to measure the independently operating student.
    net = load(str(path))
    if fp32:
        net[0].set_dtype(mx.float32)
    rows = evaluate(net, cases("dev"), SEEDS if demo else [123])
    write(folder + "/dev.jsonl", rows)
    results = Counter(r["reason"] for r in rows)
    write(
        folder + "/summary.json",
        dict(
            arm=arm,
            seed=seed,
            steps=steps,
            bs=bs,
            lr=lr,
            initial=begin,
            fp32=fp32,
            adapter=digest(path),
            peak_bytes=peak,
            reasons=results,
            extra=extra,
            teacher=None if demo else other,
            version=steps,
            updates=version,
        ),
    )
    print(key, results, "calls", sum(r["calls"] for r in rows), flush=True)


if __name__ == "__main__":
    check_tokens(Path(load_config(CFG).base_model), Path(TEACHER))
    CACHE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "warm":
        train("demo", 123, 40, 5, 0.001)
    else:
        for seed in SEEDS:
            for arm in sys.argv[1:]:
                train(arm, seed)
