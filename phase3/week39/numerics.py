"""Compare sampling, packed inference and differentiated logits at fixed weights."""

import mlx.core as mx
import mlx.nn as nn
from adaptstack.agent.distill import distribution, pack
from adaptstack.agent.policy import load
from adaptstack.training.distill.opd import reverse_kl
from mlx.utils import tree_flatten
from study import CACHE, cases, write


def inspect():
    src = str(CACHE / "demo-123.safetensors")
    a = load(src)
    b = load(src)
    b[0].freeze()
    results = []
    for precision in ["original", "float32"]:
        if precision == "float32":
            for m, _ in (a, b):
                m.set_dtype(mx.float32)
                mx.eval(m.parameters())
        for s in [123, 456, 789]:
            import random

            data = cases("train")
            random.Random(s).shuffle(data)
            data = data[:2]
            from adaptstack.agent.distill import rollout

            actions, traces = rollout(a, data, s)
            inp, keys = pack(a[1], data, actions)
            live = [t["p"] for tr in traces for t in tr]
            live = mx.array([p + [0.0] * (5 - len(p)) for p in live])
            p = nn.log_softmax(distribution(b[0], inp), axis=-1)
            q = nn.log_softmax(distribution(a[0], inp), axis=-1)
            mx.eval(p, q)

            def probe(model, features, reference):
                z = distribution(model, features)
                return reverse_kl(z, reference).mean(), mx.softmax(z, axis=-1)

            (loss, back), grads = nn.value_and_grad(a[0], probe)(a[0], inp, p)
            norm = mx.sqrt(sum((v * v).sum() for _, v in tree_flatten(grads)))

            def delta(x, y):
                return mx.max(mx.abs(x - y)).item()

            r = dict(
                precision=precision,
                seed=s,
                actions=actions,
                packed_vs_live=delta(mx.exp(q), live),
                frozen_vs_student=delta(mx.exp(p), mx.exp(q)),
                backward_vs_student=delta(back, mx.exp(q)),
                loss=loss.item(),
                grad_norm=norm.item(),
            )
            print(r, flush=True)
            results.append(r)
    write("week39/numerics.jsonl", results)


if __name__ == "__main__":
    inspect()
