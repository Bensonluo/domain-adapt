"""Bounded asynchronous rollout with a separate MLX worker and immutable snapshots."""

import json
import time
from multiprocessing import get_context

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from adaptstack.agent.distill import rollout, update
from adaptstack.agent.policy import evaluate, load
from adaptstack.training.pipeline import save
from mlx.utils import tree_flatten, tree_unflatten
from study import CACHE, OUT, cases, write

START = str(CACHE / "demo-123.safetensors")
SNAPSHOTS = CACHE / "isolated" if OUT.name == "isolated" else CACHE
DATA = cases("train")[80:96]
N = len(DATA)
clock = time.perf_counter


def generate(net, i):
    start = clock()
    sample = rollout(net, [DATA[i]], 456 + i)
    return sample, clock() - start


def producer(incoming, outgoing):
    sampler = load(START)
    generate(sampler, 0)
    outgoing.put("ready")
    while True:
        req = incoming.get()
        if req is None:
            return
        i, v, path = req
        sampler[0].load_weights(path, strict=False)
        sample, seconds = generate(sampler, i)
        outgoing.put((i, v, sample, seconds))


def apply(net, teacher, opt, i, sample):
    return update(net, teacher, opt, [DATA[i]], sample, "full")


def run(depth):
    root = SNAPSHOTS / f"queue{depth}"
    root.mkdir(parents=True, exist_ok=False)
    net = load(START)
    teacher = load("teacher")
    optimizer = optim.Adam(learning_rate=0.00025)
    if depth:
        ctx = get_context("spawn")
        tasks, out = ctx.Queue(depth), ctx.Queue(depth)
        worker = ctx.Process(target=producer, args=(tasks, out))
        worker.start()
        if out.get(timeout=150) != "ready":
            raise RuntimeError("rollout worker did not initialize")
    # Warm both scoring and gradient paths, discard optimizer and changed LoRA.
    apply(net, teacher, optim.Adam(learning_rate=0.00025), 0, generate(net, 0)[0])
    net[0].load_weights(START, strict=False)
    mx.eval(net[0].parameters())
    mx.reset_peak_memory()
    rows = []
    begin = clock()
    try:
        if depth:
            for i in range(depth):
                tasks.put((i, 0, START))
        for i in range(N):
            t = clock()
            if depth:
                job, v, sample, sample_s = out.get(timeout=120)
                assert job == i and v <= i
                if i + depth < N:
                    tasks.put((i + depth, i, START if i == 0 else str(root / f"{i}.safetensors")))
            else:
                v = i
                sample, sample_s = generate(net, i)
            wait = clock() - t
            step = apply(net, teacher, optimizer, i, sample)
            save(net[0], root / f"{i + 1}.safetensors")
            if i == 7:
                mx.save_safetensors(
                    str(root / "adam.safetensors"), dict(tree_flatten(optimizer.state))
                )
            rows.append(
                dict(
                    i=i,
                    sample_version=v,
                    lag=i - v,
                    wait=wait,
                    sample_s=sample_s,
                    wall_s=clock() - t,
                    elapsed=clock() - begin,
                    **step,
                )
            )
        peak = mx.get_peak_memory()
    finally:
        if depth:
            tasks.put(None, timeout=15)
            worker.join(120)
            assert worker.exitcode == 0
    write(f"week40/q{depth}.jsonl", rows)
    # Cold restore of the learner and a separate sample from its exact dispatched version.
    step = 8
    recovered = load(str(root / f"{step}.safetensors"))
    opt = optim.Adam(learning_rate=0.00025)
    opt.state = tree_unflatten(list(mx.load(str(root / "adam.safetensors")).items()))
    assert opt.step.item() == step
    v = rows[step]["sample_version"]
    sample, _ = generate(load(str(root / f"{v}.safetensors")), step)
    check = apply(recovered, teacher, opt, step, sample)
    target = mx.load(str(root / f"{step + 1}.safetensors"))
    diff = max(
        float(mx.max(mx.abs(p - target[k])).item())
        for k, p in tree_flatten(recovered[0].trainable_parameters())
    )
    report = dict(
        sample=sample[0],
        same=sample[0] == rows[step]["actions"],
        step=step,
        restored_loss=check["loss"],
        loss=rows[step]["loss"],
        max_error=diff,
        learner_peak=peak,
        p95=float(np.percentile([r["wall_s"] for r in rows], 95)),
    )
    print(depth, rows[-1]["elapsed"], report, flush=True)
    write(f"week40/resume{depth}.json", report)
    assert report["same"] and diff < 1e-5


def compare():
    limit = min(
        json.loads((OUT / f"week40/q{d}.jsonl").read_text().splitlines()[-1])["elapsed"]
        for d in [0, 1, 3]
    )
    for depth in [0, 1, 3]:
        steps = [json.loads(r) for r in (OUT / f"week40/q{depth}.jsonl").read_text().splitlines()]
        n = sum(s["elapsed"] <= limit for s in steps)
        for k in sorted({n, N}):
            model = load(str(SNAPSHOTS / f"queue{depth}/{k}.safetensors"))
            rows = evaluate(model, cases("dev"), [123])
            write(f"week40/q{depth}-{k}.jsonl", rows)
            print(depth, k, sum(r["reason"] == "ok" for r in rows), flush=True)
            del model


if __name__ == "__main__":
    for depth in [0, 1, 3]:
        if not (OUT / f"week40/resume{depth}.json").exists():
            run(depth)
    compare()
