# Week 30：OPD 与可验证奖励

> 目标：比较 OPD、GRPO 与组合训练在相同预算下的互补性。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

复用实验 1 的单方法基线，核对每题候选数、奖励、教师调用数与训练步数。

### Day 3–4

实验 6 在同一 SFT 起点比较单方法与组合。记录组合权重、奖励方差、全错组和教师错误。

### Day 5

按等 token 和等时间分别比较。检查组合能否纠正单方法的错误，或放大错误教师信号。

## 任务清单

- [ ] w30-1 统一单方法的比较条件
- [ ] w30-2 实验 6 运行组合训练
- [ ] w30-3 复核冲突样本与计算代价

## 执行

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

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
