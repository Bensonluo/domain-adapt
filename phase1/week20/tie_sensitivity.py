"""Matched stress test on changed selections, not a rerun of the historical 3-epoch sweep."""

import json
import random
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
from mlx_lm.tuner.lora import LoRALinear
from adaptstack.eval.pipeline import letter_logits, prediction, compare
from adaptstack.training.pipeline import save

ROOT = Path("phase1/results")
W20 = ROOT / "week20_distill"
DEST = W20 / "selection_v2"
BASE = ROOT / "week12_lora_cpt/50_50_fused"
mx.set_cache_limit(1024**3)


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def loss(net, x, b, offsets, y):
    states = net.model(x)[b, offsets]
    logits = net.model.embed_tokens.as_linear(states).astype(mx.float32)
    return nn.losses.cross_entropy(logits, y).mean()


def grade(net, tok):
    net.eval()
    options = "ABCDE"
    ids = mx.array([tok.encode(a, add_special_tokens=False)[0] for a in options])
    assert ids.tolist() == list(range(32, 37))
    evals = rows(Path("phase1/data/processed/cmexam/holdout.jsonl"))
    scores = []
    for start in range(0, len(evals), 12):
        batch = evals[start : start + 12]
        seqs = [tok.encode(r["prompt"], add_special_tokens=False) for r in batch]
        width = max(map(len, seqs))
        x = mx.array([s + [0] * (width - len(s)) for s in seqs])
        h = net.model(x)[mx.arange(len(seqs)), mx.array([len(s) - 1 for s in seqs])]
        vs = letter_logits(h, net.model.embed_tokens.weight[ids]).tolist()
        for i, (v, r) in enumerate(zip(vs, batch, strict=True)):
            scores.append(prediction(start + i, r["answer"], v, options))
    return scores


def run():
    old = rows(W20 / "data/rs_teacher_sft.jsonl")
    new = rows(DEST / "strict_sft.jsonl")
    assert all(
        a["question_id"] == b["question_id"] == i and a["prompt"] == b["prompt"]
        for i, (a, b) in enumerate(zip(old, new, strict=True))
    )
    changed = [i for i in range(len(new)) if new[i]["completion"] != old[i]["completion"]]
    assert len(changed) == 95
    other = random.Random(20).sample([i for i in range(len(new)) if i not in changed], 95)
    for seed in (123, 456):
        order = changed + other
        random.Random(seed).shuffle(order)
        for name, items in (("legacy", old), ("strict", new)):
            path = DEST / f"sensitivity-{seed}-{name}.json"
            if path.exists():
                continue
            model, tok = mlx_lm.load(str(BASE.resolve()))
            model.freeze()
            mx.random.seed(seed)
            for layer in model.layers[-8:]:
                for proj in ("q_proj", "v_proj"):
                    linear = getattr(layer.self_attn, proj)
                    setattr(layer.self_attn, proj, LoRALinear.from_base(linear, r=16, scale=2.0))
            optimizer = optim.Adam(learning_rate=2e-5)
            fn = nn.value_and_grad(model, loss)
            history = []
            for pos in range(0, len(order), 4):
                seqs, labels, offsets, b = [], [], [], []
                for j, idx in enumerate(order[pos : pos + 4]):
                    r = items[idx]
                    p = tok.encode(r["prompt"], add_special_tokens=False)
                    c = tok.encode(r["completion"], add_special_tokens=False) + [tok.eos_token_id]
                    seqs.append(p + c[:-1])
                    labels.extend(c)
                    b.extend([j] * len(c))
                    offsets.extend(range(len(p) - 1, len(p) + len(c) - 1))
                width = max(map(len, seqs))
                x = mx.array([s + [0] * (width - len(s)) for s in seqs])
                value, grads = fn(model, x, mx.array(b), mx.array(offsets), mx.array(labels))
                optimizer.update(model, grads)
                mx.eval(optimizer.state, model.trainable_parameters())
                history.append(value.item())
                if len(history) % 12 == 0:
                    print(seed, name, len(history), round(value.item(), 4), flush=True)
            result = grade(model, tok)
            print(seed, name, sum(r["pred"] == r["gold"] for r in result), flush=True)
            cache = Path("runs/week20_ties")
            cache.mkdir(exist_ok=True, parents=True)
            save(model, cache / f"{seed}-{name}.safetensors")
            with path.open("x") as out:
                json.dump(
                    dict(arm=name, seed=seed, order=order, loss=history, predictions=result),
                    out,
                    indent=2,
                )
            del model
        print(
            compare(
                *(
                    json.loads((DEST / f"sensitivity-{seed}-{a}.json").read_text())["predictions"]
                    for a in ("legacy", "strict")
                )
            )
        )


if __name__ == "__main__":
    run()
