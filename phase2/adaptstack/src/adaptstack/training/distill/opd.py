"""MLX on-policy distillation with exact conditional KL on sampled prefixes."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import yaml

from ...config import load_config
from ...core.io import write_json_atomic
from ...data.pipeline import prepare
from ...eval.pipeline import compare, score
from ..pipeline import answer_logits, load_student, save


def check_tokens(student: Path, teacher: Path) -> None:
    for file, fields in [
        ("tokenizer.json", ["model", "added_tokens", "normalizer", "pre_tokenizer"]),
        ("tokenizer_config.json", ["chat_template", "eos_token", "bos_token"]),
        ("config.json", ["vocab_size"]),
    ]:
        a, b = (json.loads((p / file).read_text()) for p in (student, teacher))
        for field in fields:
            if a.get(field) != b.get(field):
                raise ValueError(f"Tokenizer mismatch: {field}")


def reverse_kl(logits: Any, teacher_logp: Any) -> Any:
    import mlx.core as mx
    import mlx.nn as nn

    logq = nn.log_softmax(logits, axis=-1)
    return (mx.exp(logq) * (logq - mx.stop_gradient(teacher_logp))).sum(axis=-1)


def loss(model: Any, seq: Any, start: int, teacher_logp: Any) -> Any:
    return reverse_kl(answer_logits(model, seq, start), teacher_logp).mean()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config_path: Path, extended: bool = False) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm
    from mlx.utils import tree_flatten
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    settings = yaml.safe_load(config_path.read_text())
    if extended:
        settings["max_new_tokens"] = 256
        settings["output"] += "_256"
    cfg = load_config(settings["baseline"])
    teacher_dir = Path(settings["teacher"])
    check_tokens(Path(cfg.base_model), teacher_dir)
    source = Path("phase2/results/week23_pipeline")
    prev = json.loads((source / "week23_summary.json").read_text())
    start_adapter = Path(cfg.project.output_dir) / prev["run_id"] / "sft.safetensors"
    if prev["config"] != cfg.to_dict() or digest(start_adapter) != prev["adapter_sha256"]:
        raise ValueError("SFT baseline mismatch")
    before = [
        json.loads(line)["sft"] for line in (source / "predictions.jsonl").read_text().splitlines()
    ]
    student, tok = load_student(cfg)
    student.load_weights(str(start_adapter), strict=False)
    teacher, tt = mlx_lm.load(str(teacher_dir.resolve()))
    teacher.freeze()
    teacher.eval()
    if tree_flatten(teacher.trainable_parameters()):
        raise RuntimeError("Teacher is trainable")
    data = cfg.data
    inputs = prepare(
        Path(data.corpus_path),
        Path(data.clean["backend_options"]["evaluation"]),
        tok,
        cfg.project.seed,
        data.sft["target_examples"],
        data.sft["backend_options"]["max_tokens"],
    )
    if any(prev["data.prepare"][k] != v for k, v in inputs["audit"].items()):
        raise ValueError("Data changed since SFT")
    if not 1 <= settings["steps"] <= len(inputs["train"]) or settings["max_new_tokens"] < 2:
        raise ValueError("Invalid rollouts or token cap")
    cache = Path(settings["output"])
    cache.mkdir(exist_ok=True, parents=True)
    mx.random.seed(settings["seed"])
    sampler = make_sampler(temp=1.0)
    gradient = nn.value_and_grad(student, loss)
    optimizer = optim.Adam(learning_rate=settings["learning_rate"])
    steps = []
    student.eval()
    t0 = time.monotonic()
    for step, item in enumerate(inputs["train"][: settings["steps"]]):
        prompt = item["prefix"]
        tokens = []
        start = time.monotonic()
        for token, _ in generate_step(
            mx.array(prompt), student, max_tokens=settings["max_new_tokens"], sampler=sampler
        ):
            tokens.append(token)
            if token in tok.eos_token_ids:
                break
        sampled = time.monotonic()
        seq = mx.array([prompt + tokens])
        teacher_logp = nn.log_softmax(answer_logits(teacher, seq, len(prompt)), axis=-1)
        mx.eval(teacher_logp)
        scored = time.monotonic()
        if teacher_logp.shape[1] != len(tokens):
            raise ValueError("Answer positions shifted")
        value, grads = gradient(student, seq, len(prompt), teacher_logp)
        norm = mx.sqrt(sum(mx.sum(g * g) for _, g in tree_flatten(grads)))
        if not math.isfinite(value.item()) or not 0 < norm.item() < math.inf:
            raise ValueError("Invalid gradient or divergence")
        optimizer.update(student, grads)
        mx.eval(student.trainable_parameters(), optimizer.state)
        updated = time.monotonic()
        steps.append(
            dict(
                policy_version=step,
                next_version=step + 1,
                train_id=item["id"],
                answer_tokens=len(tokens),
                ended=tokens[-1] in tok.eos_token_ids,
                kl=value.item(),
                grad_norm=norm.item(),
                sample_s=sampled - start,
                teacher_s=scored - sampled,
                update_s=updated - scored,
            )
        )
        if (step + 1) % 4 == 0:
            print("OPD", step + 1, len(tokens), round(value.item(), 4), flush=True)
        with (cache / f"rollout-{step:03}.json").open("w") as out:
            json.dump({"prompt": prompt, "response": tokens}, out)
    elapsed = time.monotonic() - t0
    final = cache / "opd.safetensors"
    save(student, final)
    if digest(start_adapter) == digest(final):
        raise ValueError("Student did not change")
    teacher_scores = score(teacher, tt, inputs["dev"]) if extended else []
    del teacher, student, teacher_logp, tt
    student, tok = load_student(cfg)
    student.load_weights(str(final), strict=False)
    after = score(student, tok, inputs["dev"])
    counts = compare(before, after)
    dest = Path("phase2/results/week24_opd")
    if extended:
        dest = dest / "cap256"
        write_json_atomic(
            dest / "teacher.json",
            dict(
                counts=compare(before, teacher_scores),
                predictions=teacher_scores,
                option_projection="float32",
            ),
        )
    write_json_atomic(
        dest / "week24_summary.json",
        dict(
            config=settings,
            baseline=prev["run_id"],
            start_sha256=prev["adapter_sha256"],
            end_sha256=digest(final),
            counts=counts,
            option_projection="float32",
            peak_bytes=mx.get_peak_memory(),
            train_seconds=elapsed,
            total_tokens=sum(x["answer_tokens"] for x in steps),
            ended=sum(x["ended"] for x in steps),
            teacher_frozen=True,
            objective="mean conditional KL(student || teacher) per sampled completion",
        ),
    )
    for filename, rows in [("steps", steps), ("predictions", after)]:
        with (dest / (filename + ".jsonl")).open("w") as out:
            for row in rows:
                print(json.dumps(row), file=out)
    print(counts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    run(Path("phase2/adaptstack/configs/medical_opd.yaml"), parser.parse_args().extended)
