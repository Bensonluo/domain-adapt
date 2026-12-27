# Week 29：训练效率与系统优化

> 目标：衡量教师监督的计算与传输成本，比较分布压缩和量化带来的质量变化。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

实验 5 在同一批前缀上对比全词表、Top-20、Top-50 和采样 token 的 logprob。报告保留概率质量、估计偏差、显存与通信量。

### Day 3–4

固定模型和生成配置，测批量、权重量化和序列长度对吞吐的影响。控制实际生成长度，区分提前截断和计算加速。

### Day 5

拆分采样、教师前向和反向传播耗时，选取瓶颈复测批量或量化设置。按硬件分列质量与成本。

## 任务清单

- [ ] w29-1 实验 5 量化教师信号压缩代价
- [ ] w29-2 比较量化、批量与序列长度
- [ ] w29-3 分析吞吐、峰值内存与质量取舍

## 执行

```bash
bash phase2/week29/run_week29.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week29/validate_week29.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week29/validate_week29.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week29/tests -v
```

## 交付物

- `adaptstack/experiments/week29_efficiency.yaml`
- `results/week29_efficiency/profile.json`
- `results/week29_efficiency/tradeoffs.md`

## 自测题

1. Top-K 重新归一化改变了哪个分布？
2. 何时教师打分成为主要瓶颈？
3. 如何测量每个有效回答 token 的计算成本？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
