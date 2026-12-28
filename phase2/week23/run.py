"""Train the configured model or export a completed run without repeating training."""

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

from adaptstack.config import load_config
from adaptstack.core.io import write_json_atomic
from adaptstack.eval.pipeline import compare
from adaptstack.pipeline import PipelineRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config("phase2/adaptstack/configs/medical_sft.yaml")
    runner = PipelineRunner(cfg)
    root = Path(cfg.project.output_dir) / f"{cfg.project.domain}-{cfg.digest[:12]}"
    if not args.export_only:
        runner.run()
    summary = json.loads((root / "run_summary.json").read_text())
    if summary["config_digest"] != cfg.digest or summary["mode"] != "execution":
        raise ValueError("Run does not match the requested training configuration")
    report = {n: json.loads((root / (n + ".json")).read_text()) for n in runner.plan()}
    if report["evaluation.benchmark"].get("option_projection") != "float32":
        raise ValueError(
            "Cached run predates FP32 option scoring. Use the archived BF16 export."
        )
    predictions = root / "predictions.jsonl"
    pairs = [json.loads(x) for x in predictions.read_text().splitlines()]
    counts = compare([x["base"] for x in pairs], [x["sft"] for x in pairs])
    if any(report["evaluation.benchmark"][k] != v for k, v in counts.items()):
        raise ValueError("Inconsistent evaluation counts")
    report.update(
        config=cfg.to_dict(),
        run_id=root.name,
        versions={k: version(k) for k in ("mlx", "mlx-lm", "transformers")},
        adapter_sha256=hashlib.sha256(
            (root / "sft.safetensors").read_bytes()
        ).hexdigest(),
    )
    dest = Path("phase2/results/week23_pipeline")
    write_json_atomic(dest / "week23_summary.json", report)
    shutil.copyfile(predictions, dest / "predictions.jsonl")
    print(counts)


if __name__ == "__main__":
    main()
