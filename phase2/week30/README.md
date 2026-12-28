# Week 30：选项反向 KL 与可验证奖励

> 目标：比较选项反向 KL、GRPO 与组合训练在相同预算下的互补性。
> 状态：完成逐题、奖励方差与时间预算对照

### Day 1–2

复用实验 1 的单方法基线，核对每题候选数、奖励、教师调用数与训练步数。

### Day 3–4

实验 6 在同一 SFT 起点比较单方法与组合。记录组合权重、奖励方差、全错组和教师错误。

### Day 5

按等决策次数和等在线时间分别比较。检查组合能否纠正单方法的错误，或放大错误教师信号。

## 任务清单

- [x] w30-1 统一单方法的比较条件
- [x] w30-2 实验 6 运行组合训练
- [x] w30-3 复核冲突样本与计算代价

## 实验记录与复测

组合组的 32 道训练题中有 28、29、28 组奖励方差为零，包括全错和全对两类。在这些位置，组内相对奖励无法给出方向。只看全错率会低估这一现象。

[原始评分](../results/original_bf16/week30_hybrid/statistics.json)下，种子 123 的 GRPO 与组合都答对 108 题，改善和退化分别为 7/5 与 4/2。选项点积的舍入影响了这一对照。固定权重和训练预算，以 FP32 复测后两者分别为 109、108 题，得失分别为 6/6、2/3。当前与 GRPO 同为 109 题的是选项反向 KL，改善和退化各 1 题。

GRPO 与组合在 32 次决策外各采样 128 个动作，解析 KL 直接枚举五个选项。按 1.446 秒预算，种子 123 的 GRPO 与组合分别更新 17 和 9 次，答对 107 与 106 题。逐组重算奖励方差，组合有 28 组无方差，其中 11 组全错、17 组全对。这里的反向 KL 仅作用于首个字母，完整的多 token OPD 见 [Week 28](../week28/README.md)。详细预算和反例见[分歧记录](../results/week30_hybrid/disagreements.md)。

## 执行

默认检查 Week 27 共用的基线及组合记录。追加 `--rerun` 重新运行单字母对照。

```bash
bash phase2/week30/run_week30.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week30/validate_week30.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week30/validate_week30.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week30/tests -v
```

## 交付物

- `adaptstack/experiments/week30_hybrid.yaml`
- `results/week30_hybrid/statistics.json`
- `results/week30_hybrid/disagreements.md`

## 自测题

1. 同组奖励相同时还有什么监督？
2. 何时教师偏好与正确答案不一致？
3. 两条方法共享哪些计算开销？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
