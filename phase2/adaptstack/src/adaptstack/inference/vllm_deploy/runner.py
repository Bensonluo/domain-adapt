"""Replay Week 24 token IDs against an OpenAI-compatible local vLLM teacher."""

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

from ...core.io import write_json_atomic

ROOT = Path("runs/adaptstack")
ENDPOINT = "http://127.0.0.1:49325/v1/completions"


def request(sequences, topk=0):
    body = dict(
        model="teacher",
        prompt=sequences,
        max_tokens=1,
        temperature=1.0,
        add_special_tokens=False,
        return_token_ids=True,
        prompt_logprobs=topk,
    )
    req = urllib.request.Request(
        ENDPOINT, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.load(response)
    choices = sorted(result["choices"], key=lambda c: c["index"])
    if [c["index"] for c in choices] != list(range(len(sequences))):
        raise ValueError("Unexpected response indices")
    return choices


def positions(choice, sequence, start):
    rows = choice["prompt_logprobs"]
    if choice["prompt_token_ids"] != sequence or len(rows) != len(sequence) or rows[0] is not None:
        raise ValueError("Changed prefix or position alignment")
    if not 0 < start < len(sequence):
        raise ValueError("Missing prompt or response")
    return [
        r.get(str(token), {}).get("logprob") if r else None
        for r, token in zip(rows[start:], sequence[start:], strict=True)
    ]


def run():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    from ...training.pipeline import answer_logits

    model, tok = mlx_lm.load(str(Path("models/adaptstack/Qwen2.5-3B-Instruct").resolve()))
    cases = []
    for i in (0, 1, 4, 15):
        row = json.loads((ROOT / f"week24_opd/rollout-{i:03}.json").read_text())
        start = len(row["prompt"])
        seq = row["prompt"] + row["response"]
        logits = answer_logits(model, mx.array([seq]), start)[0]
        ref = nn.log_softmax(logits, axis=-1)[mx.arange(len(seq) - start), mx.array(seq[start:])]
        cases.append(
            dict(
                step=i,
                seq=seq,
                start=start,
                reference=ref.tolist(),
                eos=seq[-1] in tok.eos_token_ids,
            )
        )
    runs = []
    for batch in (1, 4):
        errors, traces = [], []
        start_time = time.monotonic()
        for offset in range(0, len(cases), batch):
            part = cases[offset : offset + batch]
            choices = request([x["seq"] for x in part])
            for x, choice in zip(part, choices, strict=True):
                values = positions(choice, x["seq"], x["start"])
                diff = [
                    abs(a - b) if b is not None and math.isfinite(b) else None
                    for a, b in zip(x["reference"], values, strict=True)
                ]
                errors.extend(d for d in diff if d is not None)
                traces.append(
                    dict(
                        step=x["step"],
                        n=len(diff),
                        eos=x["eos"],
                        first=diff[0],
                        last=diff[-1],
                        abs_error=diff,
                    )
                )
                write_json_atomic(
                    ROOT / f"parity/b{batch}-{x['step']}.json", dict(input=x, response=choice)
                )
        total = sum(t["n"] for t in traces)
        runs.append(
            dict(
                batch=batch,
                seconds=time.monotonic() - start_time,
                valid=len(errors),
                expected=total,
                coverage=len(errors) / total,
                mean_abs=sum(errors) / len(errors) if errors else None,
                max_abs=max(errors, default=None),
                traces=traces,
            )
        )
        print({k: v for k, v in runs[-1].items() if k != "traces"})
    write_json_atomic(
        Path("phase2/results/week25_serving/parity.json"),
        dict(
            teacher="Qwen2.5-3B-Instruct",
            temperature=1,
            metric="absolute logprob error (nats)",
            reference="MLX direct forward",
            service="vLLM Metal",
            runs=runs,
        ),
    )
    if any(r["coverage"] != 1 for r in runs):
        raise RuntimeError("Missing teacher positions; see parity.json")


def top20():
    """One request per trace. Compare the same support rule as the Week 26 update."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    from ...training.distill.local import baseline
    from ...training.distill.trials import teacher_for
    from ...training.pipeline import answer_logits

    student, *_ = baseline()
    teacher, _ = teacher_for("3B")
    records = []
    for step in (0, 1, 4, 15):
        case = json.loads((ROOT / f"week24_opd/rollout-{step:03}.json").read_text())
        start = len(case["prompt"])
        seq = case["prompt"] + case["response"]
        choice = request([seq], 20)[0]
        if any(x is None for x in positions(choice, seq, start)):
            raise ValueError("Missing observed token")
        q, p = [
            nn.log_softmax(answer_logits(m, mx.array([seq]), start)[0], axis=-1)
            for m in (student, teacher)
        ]
        support = mx.argpartition(-p, 19, axis=-1)[:, :20]
        rows = choice["prompt_logprobs"][start:]
        for pos, (a, b, local, row) in enumerate(
            zip(np.asarray(p), np.asarray(q), np.asarray(support), rows, strict=True), 1
        ):
            top = sorted(row.items(), key=lambda item: -item[1]["logprob"])[:20]
            if len(top) != 20:
                raise ValueError("Incomplete Top-20")
            ids = [int(k) for k, _ in top]
            v = np.array([r["logprob"] for _, r in top])
            records.append(
                dict(
                    step=step,
                    position=pos,
                    overlap=len(set(ids) & set(local)),
                    below_cutoff=int(sum(a[ids] < a[local].min())),
                    mass=float(np.exp(v).sum()),
                    service=float(np.sum(np.exp(v) * (v - b[ids]))),
                    direct=float(np.sum(np.exp(a[local]) * (a[local] - b[local]))),
                    full=float(np.sum(np.exp(a) * (a - b))),
                )
            )
    report = dict(
        positions=len(records),
        k=20,
        batch=1,
        exact_sets=sum(r["overlap"] == 20 for r in records),
        mean_overlap=float(np.mean([r["overlap"] for r in records])),
        mean_mass=float(np.mean([r["mass"] for r in records])),
        mae_nats={
            k: float(np.mean([abs(r[k] - r["full"]) for r in records]))
            for k in ("direct", "service")
        },
        records=records,
    )
    write_json_atomic(Path("phase2/results/week25_serving/top20.json"), report)
    print({k: v for k, v in report.items() if k != "records"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top20", action="store_true")
    if parser.parse_args().top20:
        top20()
    else:
        run()
