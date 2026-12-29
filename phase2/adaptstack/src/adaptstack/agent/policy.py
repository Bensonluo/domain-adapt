"""Grouped categorical decoding with a real autoregressive model on every policy turn."""

import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm

from ..config import load_config
from ..eval.pipeline import letter_logits
from ..training.distill.opd import digest
from ..training.pipeline import load_student
from .task import ALPHABETS, LIMIT, grade, verify_record

SFT = Path("runs/adaptstack/medical-6f8b03f4116f/sft.safetensors")
OPD = Path("runs/adaptstack/week24_opd/opd.safetensors")
CFG = "phase2/adaptstack/configs/medical_sft.yaml"
TEACHER = "models/adaptstack/Qwen2.5-3B-Instruct"
mx.set_cache_limit(1024**3)


def load(name):
    if name == "teacher":
        model, tok = mlx_lm.load(str(Path(TEACHER).resolve()))
        model.freeze()
    elif name == "base":
        model, tok = mlx_lm.load(str(Path(load_config(CFG).base_model).resolve()))
    else:
        model, tok = load_student(load_config(CFG))
        if name in ("sft", "opd"):
            file, week, field = (
                (SFT, "23_pipeline", "adapter_sha256")
                if name == "sft"
                else (OPD, "24_opd", "end_sha256")
            )
            summary = json.loads(
                Path(f"phase2/results/week{week}/week{week[:2]}_summary.json").read_text()
            )
            if digest(file) != summary[field]:
                raise ValueError("Phase 2 adapter mismatch")
        else:
            file = Path(name)
        model.load_weights(str(file), strict=False)
    model.eval()
    mx.eval(model.parameters())
    return model, tok


def token_ids(tok, alphabet):
    ids = [tok.encode(k, add_special_tokens=False) for k in alphabet]
    if any(len(x) != 1 for x in ids):
        raise ValueError("unsafe action tokenization")
    return [x[0] for x in ids]


def prefix(tok, case, history, privileged=False):
    messages = [dict(role="user", content=case.request(privileged))]
    for a in history:
        slot = 1 + "ABC".index(a)
        messages.extend(
            [
                dict(role="assistant", content=a),
                dict(role="user", content="工具结果：" + case.fetch(slot) + "。下一动作？"),
            ]
        )
    return list(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def head(model):
    return model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head


def logits(model, rows, ids):
    size = max(map(len, rows))
    batch = mx.array([s + [0] * (size - len(s)) for s in rows])
    hidden = model.model(batch)[mx.arange(len(rows)), mx.array([len(s) - 1 for s in rows])]
    return letter_logits(hidden, head(model).weight[mx.array(ids)])


def choose(values, u, temp):
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite action logits")
    z = [math.exp((x - max(values)) / temp) for x in values]
    p = [v / sum(z) for v in z]
    for i, v in enumerate(p):
        u -= v
        if u <= 0:
            return i, p
    return len(p) - 1, p


def play(net, items, seed, *, starts=None, temp=1.0, privileged=False, policy=None):
    """Common random numbers keyed by task, turn and field. No initial action forced by default."""
    model, tok = net
    actions = [list(a) for a in starts] if starts is not None else [[] for c in items]
    if len(actions) != len(items):
        raise ValueError("history mismatch")
    log = [[] for c in items]
    ids = [token_ids(tok, a) for a in ALPHABETS]
    active = [i for i, a in enumerate(actions) if not a or a[-1] in ("A", "B", "C")]
    while active:
        rows = {i: prefix(tok, items[i], actions[i], privileged) for i in active}
        partial = {i: "" for i in active}
        pending = active
        for field, alphabet in enumerate(ALPHABETS):
            if not pending:
                break
            scores = logits(model, [rows[i] for i in pending], ids[field]).tolist()
            nxt = []
            for i, v in zip(pending, scores, strict=True):
                turn = len(actions[i])
                u = random.Random(f"{seed}.{items[i].uid}.{turn}.{field}").random()
                j, p = choose(v, u, temp)
                a = alphabet[j]
                if policy and field == 0:
                    a = policy(items[i], actions[i], a)
                log[i].append(
                    dict(
                        turn=turn, field=field, token=a, n=len(rows[i]), p=[round(x, 7) for x in p]
                    )
                )
                partial[i] += a
                rows[i].append(ids[field][alphabet.index(a)])
                if partial[i][0] == "E":
                    nxt.append(i)
            pending = nxt
        for i in active:
            actions[i].append(partial[i])
        active = [
            i for i in active if actions[i][-1] in ("A", "B", "C") and len(actions[i]) <= LIMIT
        ]
    return [
        dict(
            uid=c.uid,
            kind=c.kind,
            seed=seed,
            actions=a,
            reason=grade(c, a),
            tokens=t,
            **verify_record(c, a),
        )
        for c, a, t in zip(items, actions, log, strict=True)
    ]


def evaluate(net, items, seeds, batch=8, **kw):
    rows = []
    for seed in seeds:
        for start in range(0, len(items), batch):
            t = time.perf_counter()
            chunk = play(net, items[start : start + batch], seed, **kw)
            elapsed = time.perf_counter() - t
            for r in chunk:
                r["batch_s"] = round(elapsed, 6)
                r["batch_size"] = len(chunk)
            rows.extend(chunk)
    return rows
