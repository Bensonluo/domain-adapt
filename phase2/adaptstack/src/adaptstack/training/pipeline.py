"""Local Qwen2.5 LoRA experiments with the Week 22 stage contracts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig
from ..core.io import write_json_atomic
from ..core.registry import StageRegistry
from ..core.types import ArtifactRef, RunContext, StageResult
from ..data.pipeline import prepare
from ..eval.pipeline import compare, score


def load_student(config: ExperimentConfig) -> tuple[Any, Any]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.tuner.lora import LoRALinear

    mx.random.seed(config.project.seed)
    model, tok = mlx_lm.load(str(Path(config.base_model).resolve()))
    model.freeze()
    opts = config.training["sft"].options
    rank = opts["lora_rank"]
    for layer in model.layers[-opts["backend_options"]["layers"] :]:
        for name in ("q_proj", "v_proj"):
            linear = getattr(layer.self_attn, name)
            new = LoRALinear.from_base(linear, r=rank, scale=opts["lora_alpha"] / rank)
            setattr(layer.self_attn, name, new)
    return model, tok


def answer_logits(model: Any, sequence: Any, start: int) -> Any:
    import mlx.core as mx

    hidden = model.model(sequence[:, :-1])[:, start - 1 :]
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(hidden).astype(mx.float32)
    return model.lm_head(hidden).astype(mx.float32)


def sft_loss(model: Any, sequence: Any, start: int) -> Any:
    import mlx.nn as nn

    return nn.losses.cross_entropy(
        answer_logits(model, sequence, start), sequence[:, start:]
    ).mean()


def save(model: Any, path: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.trainable_parameters()))
    if not params or any(not name.endswith(("lora_a", "lora_b")) for name in params):
        raise RuntimeError("Unexpected trainable parameter set")
    mx.save_safetensors(str(path), params)


def train_sft(model: Any, cfg: ExperimentConfig, data: list[dict[str, Any]]) -> list[float]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    options = cfg.training["sft"].options
    grad = nn.value_and_grad(model, sft_loss)
    optimizer = optim.Adam(learning_rate=options["learning_rate"])
    model.train()
    losses = []
    for _ in range(options["epochs"]):
        for item in data:
            seq = mx.array([item["prefix"] + item["answer"]])
            loss, grads = grad(model, seq, len(item["prefix"]))
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state, loss)
            losses.append(float(loss.item()))
            if len(losses) % 16 == 0:
                print("SFT", len(losses), round(losses[-1], 4), flush=True)
    return losses


class LocalStage:
    def __init__(self, name: str, config: ExperimentConfig, state: dict[str, Any]) -> None:
        self.name, self.config, self.state = name, config, state
        self.kind = name.split(".")[0]

    def run(self, context: RunContext) -> StageResult:
        import mlx.core as mx

        cfg, state = self.config, self.state
        root = context.run_dir
        start = time.monotonic()
        print(self.name, flush=True)
        report: dict[str, Any] = {}
        if self.name == "data.prepare":
            root.mkdir(exist_ok=True, parents=True)
            model, tok = load_student(cfg)
            state.clear()
            state.update(model=model, tok=tok)
            data = cfg.data
            state.update(
                prepare(
                    Path(data.corpus_path),
                    Path(data.clean["backend_options"]["evaluation"]),
                    tok,
                    cfg.project.seed,
                    data.sft["target_examples"],
                    data.sft["backend_options"]["max_tokens"],
                )
            )
            report = state["audit"]
            report["answer_tokens"] = sum(len(x["answer"]) for x in state["train"])
            report["lengths"] = [[len(x["prefix"]), len(x["answer"])] for x in state["train"]]
            if cfg.evaluation.enabled:
                state["base"] = score(model, tok, state["dev"])
        elif self.name == "training.sft":
            report["loss"] = train_sft(state["model"], cfg, state["train"])
            save(state["model"], root / "sft.safetensors")
        elif self.name == "evaluation.benchmark":
            state.pop("model")
            model, tok = load_student(cfg)
            model.load_weights(str(root / "sft.safetensors"), strict=False)
            rows = score(model, tok, state["dev"])
            report.update(compare(state["base"], rows))
            report["option_projection"] = "float32"
            report["benchmark"] = cfg.evaluation.benchmarks[0]
            with (root / "predictions.jsonl").open("w") as out:
                for x, y in zip(state["base"], rows, strict=True):
                    print(json.dumps({"base": x, "sft": y}), file=out)
        else:
            raise ValueError(self.name)
        report.update(seconds=round(time.monotonic() - start, 3), peak_bytes=mx.get_peak_memory())
        path = root / (self.name + ".json")
        write_json_atomic(path, report)
        print(self.name, report["seconds"], report.get("after", ""), flush=True)
        outputs = [ArtifactRef(self.name, str(path), "metrics")]
        if self.name == "training.sft":
            outputs.append(ArtifactRef("sft", str(root / "sft.safetensors"), "adapter"))
        return StageResult(
            self.name, "completed", tuple(outputs), metrics={"seconds": report["seconds"]}
        )


def registry(config: ExperimentConfig) -> StageRegistry:
    if [k for k, v in config.training.items() if v.enabled] != ["sft"]:
        raise ValueError("The MLX baseline expects SFT alone")
    if config.data.clean.get("dedup_method") != "normalized_stem_and_options":
        raise ValueError("Unknown development-set deduplication method")
    if config.tracking.backend != "local" or config.tracking.mode == "online":
        raise ValueError("The MLX baseline supports local offline tracking")
    if config.evaluation.enabled and config.evaluation.benchmarks != ("cmb_val_single",):
        raise ValueError("Local backend supports cmb_val_single")
    stages = StageRegistry()
    state: dict[str, Any] = {}
    for name in ("data.prepare", "training.sft", "evaluation.benchmark"):
        stages.register(name, lambda n=name: LocalStage(n, config, state))
    return stages
