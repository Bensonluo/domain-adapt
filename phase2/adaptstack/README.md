# AdaptStack

AdaptStack is a domain-adaptation methodology and toolchain for small language
models. It organizes the full lifecycle—data preparation, continued
pretraining (CPT), supervised fine-tuning (SFT), preference alignment,
inference, and evaluation—behind explicit, replaceable interfaces.

The project is intentionally **domain-agnostic**. Medical adaptation is the
first research track; a legal configuration demonstrates that domain-specific
behavior belongs in configuration and plugins rather than orchestration code.

> The local MLX track runs Qwen2.5 LoRA SFT and on-policy distillation.
> See the [baseline](../week23/README.md) and [OPD run](../week24/README.md)
> for model paths, commands, measured results and scope.

### Multi-turn evidence checks · 0.2.0rc1

The local candidate adds a synthetic registry, a terminal-state scorer and an MLX
policy for constrained tool calls. The [experiment index](../../phase3/README.md)
links the raw trials, paired interventions, notebooks and technical supplement.
For the isolated scoring path, see the [wheel smoke test](../../phase3/week43/README.md).

## Why AdaptStack?

General training frameworks answer “can this model be trained?” AdaptStack
focuses on “how should a domain-adaptation experiment be designed, evaluated,
and reproduced?” It can integrate tools such as Transformers, TRL,
LLaMA-Factory, Unsloth, vLLM, or bespoke trainers behind stable stage contracts.

## Architecture

```text
src/adaptstack/
├── data/          # L1: raw → clean → task datasets
├── training/      # L2: CPT → SFT → DPO/GRPO/Distill
├── inference/     # L3: RAG, serving, quantization interfaces
├── eval/          # L4: benchmark, judge, and human-eval interfaces
├── core/          # stage contracts, registry, context, manifests
├── tracking/      # experiment tracking boundary
├── config.py      # strict YAML configuration
├── pipeline.py    # deterministic orchestration
└── cli.py         # doctor, plan, and run commands
```

See [Architecture](docs/architecture.md) and
[Module interfaces](docs/module-interfaces.md) for the contracts.

## Quick start

```bash
cd phase2/adaptstack
python -m venv .venv
. .venv/bin/activate
pip install -e .

adaptstack doctor
adaptstack plan --config configs/medical.yaml
adaptstack run --config configs/medical.yaml --dry-run
```

Without installation, the repository script works directly:

```bash
python scripts/train.py --config configs/medical.yaml --show-plan
python scripts/train.py --config configs/medical.yaml --dry-run
python scripts/train.py --config configs/legal.yaml --dry-run \
  --output artifacts/legal-smoke
```

Dry-run writes one atomic JSON manifest per stage plus a run summary. It never
loads a model, contacts a tracker, or downloads data. The original medical
and legal examples describe plans. For local execution from the repository
root, run `bash phase2/week23/run_week23.sh` and then
`bash phase2/week24/run_week24.sh`. The first uses the configured stage
registry. The second reuses its saved adapter and split in an online loop.

## Configuration

Every experiment defines:

- project/domain identity and output location;
- base model and data preparation policy;
- individually enabled CPT, SFT, DPO, GRPO, and distillation stages;
- benchmark evaluation and experiment tracking policy.

Shared methodology fields are strictly validated. Backend-specific escape-hatch
settings must be placed under an explicit `backend_options` mapping.

The same pipeline planner is used for
[`medical.yaml`](configs/medical.yaml) and [`legal.yaml`](configs/legal.yaml).

## Development

```bash
python -m unittest discover -s tests -v
python -m compileall -q src scripts demo tests
```

Read [CONTRIBUTING.md](CONTRIBUTING.md) before adding a backend. New components
must preserve offline dry-run behavior and add provenance fields to artifacts.

## Replay and analysis

The [offline replay](demo/index.html) compares matched predictions and recorded
training trajectories. It runs directly in a browser. To rebuild the page
from the repository root, run `bash phase2/week32/run_week32.sh`.
The [notebooks](notebooks/) and [technical report](../paper/main.pdf) cover the
seven comparisons. See [Week 25](../week25/README.md) for local vLLM Metal setup
and [Week 26](../week26/README.md) for the CPU verl loss and MLX update loop.

Run the three examples from the repository root with a Python 3.10+ environment.

```bash
python -m pip install -e "./phase2/adaptstack[report]"
mkdir -p runs/adaptstack/notebooks
python -m nbconvert --execute --to notebook --output-dir="$PWD/runs/adaptstack/notebooks" phase2/adaptstack/notebooks/*.ipynb
```

[SFT](notebooks/sft.ipynb) reconstructs the split and compares the two scoring precisions.
[OPD](notebooks/opd.ipynb) traces teacher support and policy versions.
[Analysis](notebooks/analysis.ipynb) uses NumPy to reproduce paired intervals and the five option orders.
The examples read saved records and require no model downloads. The report additionally uses pdfLaTeX and BibTeX.

The optional Gradio dependency retains its own constraint. The static replay
uses only the Python standard library to build. From the repository root:

```bash
python phase2/adaptstack/demo/app.py --serve
```

Review [SECURITY.md](SECURITY.md) before exposing the demo or adding a networked
integration.

## Safety and limitations

AdaptStack is research software. The scaffold does not provide medical or legal
advice, and generated outputs must not be used for clinical or legal decisions.
Real evaluations must disclose judge identity, dataset provenance, uncertainty,
and known leakage risks.

## License

MIT
