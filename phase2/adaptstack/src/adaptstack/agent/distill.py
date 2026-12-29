"""Loss only at generated action tokens. Gather hidden states before projection."""

import math
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ..training.distill.opd import reverse_kl
from .policy import head, play, prefix, token_ids
from .task import ALPHABETS, expert, visible


def encode(tok, case, actions, privileged=False):
    # Each decision has its own prefix. Compare with the packed training sequence.
    seq = []
    indices = []
    for i, a in enumerate(actions):
        ctx = prefix(tok, case, actions[:i], privileged)
        if seq != ctx[: len(seq)]:
            raise ValueError("turn prefix not preserved")
        seq = ctx
        for j, k in enumerate(a):
            indices.append((len(seq) - 1, j, ALPHABETS[j].index(k), i))
            seq.append(token_ids(tok, k)[0])
    return seq, indices


def pack(tok, items, actions, privileged=False, critical=False):
    examples = [encode(tok, c, a, privileged) for c, a in zip(items, actions, strict=True)]
    length = max(len(seq) for seq, _ in examples)
    seqs = mx.array([s + [0] * (length - len(s)) for s, _ in examples])
    batch = []
    offset = []
    label = []
    legal = []
    mask = []
    turns = []
    ids = [token_ids(tok, a) for a in ALPHABETS]
    for b, (_, idx) in enumerate(examples):
        for pos, j, k, i in idx:
            batch.append(b)
            offset.append(pos)
            label.append(k)
            legal.append(ids[j] + [0] * (5 - len(ids[j])))
            # All tool choices and the stop/submit gate. No privileged data in selection.
            mask.append(int(not critical or j == 0))
            turns.append([b, i, j])
    return (
        seqs,
        mx.array(batch),
        mx.array(offset),
        mx.array(legal),
        mx.array(label),
        mx.array(mask),
    ), turns


def distribution(model, inputs):
    seqs, b, pos, ids, _, _ = inputs
    h = model.model(seqs)[b, pos].astype(mx.float32)
    w = head(model).weight[ids].astype(mx.float32)
    scores = (w * h[:, None, :]).sum(axis=-1)
    return mx.where(ids > 0, scores, -1e9)


def objective(model, inputs, logp):
    logits = distribution(model, inputs)
    terms = nn.losses.cross_entropy(logits, inputs[4]) if logp is None else reverse_kl(logits, logp)
    mask = inputs[-1]
    return (terms * mask).sum() / mask.sum(), mx.softmax(logits, axis=-1)


def rollout(net, items, seed, demo=False):
    if demo:
        return [expert(c) for c in items], []
    rows = play(net, items, seed)
    return [r["actions"] for r in rows], [r["tokens"] for r in rows]


def update(net, teacher, optimizer, items, sample, mode, extra=False):
    student, tok = net
    actions, traces = sample
    inputs, keys = pack(tok, items, actions, critical=mode == "gate")
    mx.eval(*inputs)
    t = time.perf_counter()
    logp = None
    if teacher:
        teacher_inputs, tkeys = (
            pack(teacher[1], items, actions, privileged=True) if extra else (inputs, keys)
        )
        if tkeys != keys:
            raise ValueError("misaligned teacher")
        scores = distribution(teacher[0], teacher_inputs)
        if mode == "defer":
            # An unread target cannot support either a refusal or a submission.
            # Finite penalty keeps support for all student actions under reverse KL.
            penalties = []
            for b, i, j in keys:
                c = items[b]
                missing = not any(
                    (c.docs[n - 1].site, c.docs[n - 1].version) == (c.site, c.version)
                    for n in visible(c, actions[b][:i])
                )
                penalties.append([0.0, 0.0, 0.0, 6.0, 6.0] if missing and j == 0 else [0.0] * 5)
            scores = scores - mx.array(penalties)
        logp = nn.log_softmax(scores, axis=-1)
        mx.eval(logp)
    mid = time.perf_counter()
    (loss, student_p), grads = nn.value_and_grad(student, objective)(student, inputs, logp)
    norm = mx.sqrt(sum((v * v).sum() for _, v in tree_flatten(grads)))
    if not math.isfinite(loss.item()) or not (0 <= norm.item() < math.inf):
        raise ValueError("nonfinite")
    skipped = norm.item() < 1e-5
    if not skipped:
        optimizer.update(student, grads)
    mx.eval(student.trainable_parameters(), optimizer.state)
    end = time.perf_counter()
    row = dict(
        skipped=skipped,
        student=student_p.tolist(),
        ids=[c.uid for c in items],
        actions=actions,
        traces=traces,
        positions=keys,
        teacher_s=mid - t,
        update_s=end - mid,
        loss=loss.item(),
        norm=norm.item(),
        active=inputs[-1].tolist(),
        offset=inputs[2].tolist(),
        targets=inputs[4].tolist(),
        context_tokens=sum(
            len(encode(tok, c, a)[0]) - sum(map(len, a))
            for c, a in zip(items, actions, strict=True)
        ),
    )
    if teacher:
        row["teacher"] = mx.exp(logp).tolist()
        row["teacher_offset"] = teacher_inputs[2].tolist()
    return row
