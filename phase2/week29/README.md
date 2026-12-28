# Week 29：训练效率与系统优化

> 目标：衡量教师监督的计算与传输成本，比较分布压缩和量化带来的质量变化。
> 状态：完成信号压缩、定长吞吐和教师质量复测

### Day 1–2

实验 5 在同一批前缀上对比全词表、Top-20、Top-50 和采样 token 的 logprob。报告保留概率质量、估计偏差、显存与通信量。

### Day 3–4

固定模型和生成配置，测批量、权重量化和序列长度对吞吐的影响。控制实际生成长度，区分提前截断和计算加速。

### Day 5

拆分采样、教师前向和反向传播耗时，选取瓶颈复测批量或量化设置。按硬件分列质量与成本。

## 任务清单

- [x] w29-1 实验 5 量化教师信号压缩代价
- [x] w29-2 比较量化、批量与序列长度
- [x] w29-3 分析吞吐、峰值内存与质量取舍

## 实验记录与复测

同一批 174 个位置上，Top-20 和 Top-50 平均保留教师概率的 89.23% 与 93.40%。未归一化的前向 KL 部分和相对全词表的平均绝对误差分别为 0.103 与 0.053 nat。

生成长度变化会混淆吞吐比较。固定预填充和解码长度、每次重建缓存后，批量 2、长度 48 时，量化教师吞吐由 54.93 增至 110.92 token/s，CMB 答对数从 121 降至 109。这里测量教师解码，Week 24 的主要耗时仍在学生采样。跨进程并发会影响时间和可用内存，本次测试单独执行。

**复测记录**　原表混合了权重量化和末层评分精度两个因素，并且只有汇总差异。[原始记录](../results/original_bf16/week29_efficiency/profile.json)为 121 → 110，改善 11、退化 22，95% 区间 [−11.28, 0.00] 个百分点。两组统一 FP32 选项投影，补入[成对预测](../results/week29_efficiency/predictions.jsonl)。48 道题改变选择，其中 10 道改善、22 道退化，另有 16 道更换错项，区间变为 [−11.79, −1.01]。吞吐沿用原来三次计时的中位数，内存取三次中的峰值。

[代价分析](../results/week29_efficiency/tradeoffs.md) · [原始计时](../results/week29_efficiency/profile.json)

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
- `results/week29_efficiency/predictions.jsonl`
- `results/week29_efficiency/tradeoffs.md`

## 自测题

1. Top-K 重新归一化改变了哪个分布？
2. 何时教师打分成为主要瓶颈？
3. 如何测量每个有效回答 token 的计算成本？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
