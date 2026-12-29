# Changelog

## 0.2.0rc1 · local candidate

- Added a synthetic evidence registry with alternative valid read paths and an auditable terminal-state scorer.
- Added MLX rollout and conditional KL training over constrained action tokens. The policy and teacher can receive different evidence. Only generated actions enter the loss.
- Added [paired replays, routing comparisons and recovery checks](../../phase3/README.md) in the research workspace. [Installation and licensing](../../phase3/week43/README.md) cover the local wheel and the separate model dependencies.

## 0.1.0.dev0 · local research build

- Added Qwen2.5 LoRA adaptation and response-only online distillation on MLX. The data split, adapter and prediction IDs link the experiments to Week 23.
- Added local vLLM Metal scoring, CPU evaluation of the verl distillation losses, and checkpoint recovery checks.
- Compared supervision, rollout freshness, divergence, teacher choice, compression, reward mixing and transfer. The original label-fallback run remains alongside the corrected candidate-only retest.
- Added paired predictions, a self-contained replay, three executable analysis notebooks and the [technical report](../paper/main.pdf).
- Recomputed option projections in FP32 at fixed weights. The [original BF16 results](../results/original_bf16/) and [item-level ties](../results/week27_methods/ties.csv) accompany the new scores.
- Added a five-order sensitivity analysis, service Top-20 replay, per-item quantization results and executable notebook checks.

For the execution order and model inputs, see the [Phase 2 index](../README.md). Weights, raw questions, trainer state and generated service responses stay in local caches. This entry describes the working tree. No package or checkpoint has been published.
