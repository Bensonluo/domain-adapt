"""Compare two teacher signals and restart a synchronous MLX student."""

import json
import urllib.request
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from adaptstack.core.io import write_json_atomic
from adaptstack.inference.vllm_deploy.runner import positions, request
from adaptstack.training.distill.local import CFG, RESULTS, RUN, baseline, sample
from adaptstack.training.pipeline import answer_logits, save
from bridge import signal
from mlx.utils import tree_flatten, tree_unflatten


def selected_logp(model, seq, start, selected):
    logq = nn.log_softmax(answer_logits(model, seq, start)[0], axis=-1)
    return mx.take_along_axis(logq, selected, axis=-1)


def objective(model, seq, start, selected, derivative):
    return (selected_logp(model, seq, start, selected) * derivative).sum()


def service_metrics():
    keys = (
        "request_inference_time_seconds_sum",
        "request_queue_time_seconds_sum",
        "request_inference_time_seconds_count",
    )
    values = dict.fromkeys(keys, 0.0)
    with urllib.request.urlopen(
        "http://127.0.0.1:49325/metrics", timeout=10
    ) as response:
        for line in response.read().decode().splitlines():
            if not line.startswith("vllm:"):
                continue
            key = line.split()[0].split("{", 1)[0].removeprefix("vllm:")
            if key in values:
                values[key] += float(line.split()[-1])
    return np.array([values[k] for k in keys])


def step(model, tok, opt, row, version, settings, loss):
    t = perf_counter()
    prefix = row["prefix"]
    reply = sample(
        model, tok, prefix, settings["max_new_tokens"], settings["seed"] + version
    )
    seq = prefix + reply
    a = perf_counter()
    pg = loss["use_policy_gradient"]
    k = 0 if pg else loss["topk"]
    metrics = service_metrics()
    start_rpc = perf_counter()
    out = request([seq], k)[0]
    rpc = perf_counter() - start_rpc
    inference, queue, requests = service_metrics() - metrics
    if requests != 1:
        raise RuntimeError("Expected one isolated vLLM request")
    b = perf_counter()
    actual = positions(out, seq, len(prefix))
    if any(v is None for v in actual):
        raise ValueError("Teacher missed a sampled token")
    if pg:
        ids = [[v] for v in reply]
        values = [[v] for v in actual]
    else:
        rows = out["prompt_logprobs"][len(prefix) :]
        top = [
            sorted(((int(i), p["logprob"]) for i, p in r.items()), key=lambda z: -z[1])[
                :k
            ]
            for r in rows
        ]
        if any(len(r) != k for r in top):
            raise ValueError("Incomplete teacher support")
        ids = [[i for i, _ in r] for r in top]
        values = [[v for _, v in r] for r in top]
    args = (mx.array([seq]), len(prefix), mx.array(ids))
    q = np.asarray(selected_logp(model, *args), dtype=np.float32)
    value, derivative, error, negative = signal(q, values, ids, prefix, reply, loss)
    grad = nn.value_and_grad(model, objective)
    _, grads = grad(model, *args, mx.array(derivative))
    opt.update(model, grads)
    mx.eval(opt.state, model.trainable_parameters())
    end = perf_counter()
    p = np.array(values)
    q = np.asarray(q, dtype=float)
    ref = (q - p).mean() if pg else np.maximum(0, (np.exp(p) * (p - q)).sum(-1)).mean()
    if not np.isclose(ref, value, atol=2e-5, rtol=1e-5):
        raise ValueError("Local reference disagrees")
    return dict(
        policy_version=version,
        next_version=version + 1,
        train_id=row["id"],
        prompt=len(prefix),
        tokens=len(reply),
        loss=value,
        reference_error=abs(float(ref) - value),
        grad_error=error,
        negative_terms=negative,
        sample_s=a - t,
        teacher_rpc_s=rpc,
        teacher_engine_s=float(inference),
        queue_s=float(queue),
        transport_and_api_s=float(rpc - inference - queue),
        update_s=end - b,
    ), reply


def run():
    cfg = yaml.safe_load((CFG / "verl_opd.yaml").read_text())
    settings = cfg["local"]
    gkd = cfg["distillation"]["distillation_loss"]
    paths = RESULTS / "week26_training"
    records, resume = {}, {}
    for loss in [gkd, gkd | settings["pg_override"]]:
        name = loss["loss_mode"]
        model, tok, data, _, _ = baseline()
        opt = optim.Adam(learning_rate=settings["learning_rate"])
        saved = RUN / ("verl-" + name)
        saved.mkdir(exist_ok=True)
        n = settings["checkpoint_after"]
        rows = []
        for v in range(settings["steps"]):
            record, reply = step(model, tok, opt, data["train"][v], v, settings, loss)
            rows.append(record)
            if v == n - 1:
                save(model, saved / "student.safetensors")
                mx.save_safetensors(
                    str(saved / "adam.safetensors"), dict(tree_flatten(opt.state))
                )
                (saved / "version.json").write_text(
                    json.dumps(dict(next_version=v + 1, seed=settings["seed"]))
                )
            if v == n:
                expected = record, reply
                target = {
                    k: np.array(v)
                    for k, v in tree_flatten(model.trainable_parameters())
                }
        records[name] = rows
        model, tok, data, _, _ = baseline()
        model.load_weights(str(saved / "student.safetensors"), strict=False)
        opt = optim.Adam(learning_rate=settings["learning_rate"])
        opt.state = tree_unflatten(
            list(mx.load(str(saved / "adam.safetensors")).items())
        )
        meta = json.loads((saved / "version.json").read_text())
        v = meta["next_version"]
        if int(opt.step.item()) != v or meta["seed"] != settings["seed"]:
            raise ValueError("Policy version mismatch")
        restored, tokens = step(model, tok, opt, data["train"][v], v, settings, loss)
        delta = max(
            float(np.max(np.abs(target[k] - np.array(p))))
            for k, p in tree_flatten(model.trainable_parameters())
        )
        resume[name] = dict(
            version=v,
            reply_match=tokens == expected[1],
            original=expected[0]["loss"],
            restarted=restored["loss"],
            max_weight_error=delta,
        )
        print(name, resume[name])
        if (
            not resume[name]["reply_match"]
            or not np.isclose(restored["loss"], expected[0]["loss"], atol=1e-5)
            or delta > 1e-5
        ):
            raise ValueError("Resume changed the next update")
    write_json_atomic(
        paths / "run_summary.json",
        dict(
            student="MLX local LoRA",
            teacher="vLLM Metal",
            runtime="verl 0.10.0 distillation_loss on CPU, synchronous MLX student",
            timing="RPC minus engine and queue includes HTTP, serialization and API processing",
            runs=records,
        ),
    )
    write_json_atomic(paths / "resume.json", resume)


if __name__ == "__main__":
    run()
