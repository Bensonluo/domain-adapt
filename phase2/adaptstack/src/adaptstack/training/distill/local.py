"""Shared local inputs for the paired distillation trials."""

import json
from pathlib import Path

from ...config import load_config
from ...data.pipeline import prepare
from ..pipeline import load_student
from .opd import digest

RUN = Path("runs/adaptstack")
RESULTS = Path("phase2/results")
MODELS = Path("models/adaptstack")
CFG = Path("phase2/adaptstack/configs")
EXPERIMENTS = Path("phase2/adaptstack/experiments")


def baseline():
    import mlx.core as mx

    mx.set_cache_limit(1024**3)
    cfg = load_config(CFG / "medical_sft.yaml")
    root = RESULTS / "week23_pipeline"
    report = json.loads((root / "week23_summary.json").read_text())
    adapter = RUN / report["run_id"] / "sft.safetensors"
    if cfg.to_dict() != report["config"] or digest(adapter) != report["adapter_sha256"]:
        raise ValueError("Week 23 checkpoint changed")
    student, tok = load_student(cfg)
    student.load_weights(str(adapter), strict=False)
    student.eval()
    data = prepare(
        Path(cfg.data.corpus_path),
        Path(cfg.data.clean["backend_options"]["evaluation"]),
        tok,
        cfg.project.seed,
        cfg.data.sft["target_examples"],
        cfg.data.sft["backend_options"]["max_tokens"],
    )
    if any(report["data.prepare"][k] != v for k, v in data["audit"].items()):
        raise ValueError("Week 23 split changed")
    pairs = [json.loads(x)["sft"] for x in (root / "predictions.jsonl").read_text().splitlines()]
    if [(x["id"], x["answer"]) for x in data["dev"]] != [(x["id"], x["gold"]) for x in pairs]:
        raise ValueError("Unpaired development set")
    return student, tok, data, pairs, adapter


def sample(model, tok, prefix, cap, seed):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(seed)
    out = []
    for t, _ in generate_step(
        mx.array(prefix), model, max_tokens=cap, sampler=make_sampler(temp=1.0)
    ):
        out.append(t)
        if t in tok.eos_token_ids:
            break
    return out
