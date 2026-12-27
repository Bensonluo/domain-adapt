# Week 27：蒸馏方法对照实验

> 目标：在相同学生、任务和评测上，比较不同监督信号与轨迹刷新方式。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

实验 1 以同一 SFT 检查点为起点，比较继续 SFT、固定数据 Logit KD、筛选式 SFT、OPD 与 GRPO。记录候选数、筛选回退和各自的训练预算。

### Day 3–4

实验 2 固定教师和逐 token 损失，分别使用初始学生轨迹、定期刷新、每次更新后刷新。记录有效 token 与轨迹版本。

### Day 5

按题配对比较正负变化，列出区间与种子间波动。区分等训练 token 和等运行时间下的结果。

## 任务清单

- [ ] w27-1 实验 1 对比监督方式
- [ ] w27-2 实验 2 对比轨迹刷新频率
- [ ] w27-3 复核逐题差异与训练预算

## 执行

```bash
bash phase2/week27/run_week27.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week27/validate_week27.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week27/validate_week27.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week27/tests -v
```

## 交付物

- `adaptstack/experiments/week27_methods.yaml`
- `results/week27_methods/predictions.jsonl`
- `results/week27_methods/statistics.json`

## 自测题

1. 筛选造成的样本数变化会怎样影响比较？
2. 哪些对照能单独反映刷新频率的作用？
3. 单次训练的题目区间能否反映种子波动？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
