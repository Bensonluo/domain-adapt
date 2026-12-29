"""Identity control: identical logits on both sides have zero KL and zero gradient."""

import random

import mlx.core as mx
import mlx.nn as nn
from adaptstack.agent.distill import distribution, pack, rollout
from adaptstack.agent.policy import load
from adaptstack.training.distill.opd import reverse_kl
from mlx.utils import tree_flatten
from study import CACHE, SEEDS, cases, write


def zero(model, inp):
    x = distribution(model, inp)
    return reverse_kl(x, mx.stop_gradient(nn.log_softmax(x, axis=-1))).mean()


def check():
    net = load(str(CACHE / "demo-123.safetensors"))
    logs = []
    for s in SEEDS:
        d = cases("train")
        random.Random(s).shuffle(d)
        actions, _ = rollout(net, d[:2], s)
        packed, _ = pack(net[1], d[:2], actions)
        loss, g = nn.value_and_grad(net[0], zero)(net[0], packed)
        norm = mx.sqrt(sum((v * v).sum() for _, v in tree_flatten(g)))
        logs.append(dict(seed=s, loss=loss.item(), norm=norm.item(), updated=False))
    write("week39/identity.json", logs)
    print(logs, flush=True)


if __name__ == "__main__":
    check()
