# Week 28：OPD 机制与训练稳定性

> 目标：定位教师信号在哪些题目、哪些生成位置对学生有效，分析训练退化的可能原因。
> 状态：完成两位教师、三种散度和三个种子的比较

### Day 1–2

实验 3 先在相同前缀上比较正向 KL、反向 KL 和 JSD 的梯度，再分别在线训练，分开解释局部差异和策略漂移。

### Day 3–4

实验 4 固定学生、题目和采样预算，更换教师。先量化教师准确率、分歧率与词表兼容性，再判断能力差距和错误传递。

[Week 24](../week24/README.md) 原始评分下的两道退化题（142、255）与教师错误选项一致。复测保留这两个案例，加入同一开发集的第 126、160 题，并比较两位教师与学生的整体分歧。

### Day 5

对照长度、熵、截断率及梯度范数，回放退化样本。一次调整一个变量，记录复测结果与仍未排除的解释。

## 任务清单

- [x] w28-1 实验 3 比较分布损失
- [x] w28-2 实验 4 比较教师能力差距
- [x] w28-3 分析异常轨迹与复测结果

## 实验记录与复测

在第 0 步同一条前缀上，反向 KL、正向 KL 和 JSD 的梯度范数分别为 42.46、14.89、0.83。改用第 4 步轨迹，正向 KL 梯度反而更大。每步采样训练后，三组得分范围分别为 106–108、105–108、104–108。梯度尺度没有给出一致的答题排序。

CMB 142 在更换教师后仍可能转向同一个错误选项。复测加入另外两组种子和对照题，区分教师选项、学生转向和最终正确性。3B 教师答对 121/195，0.5B 答对 63/195。两个反向 KL 学生组最高分别为 108 和 107 题。18 组训练的最高 MLX 内存为 10.10 GB。

**复测记录**　[原始评分](../results/original_bf16/week28_stability/)中第 126 题由 A 转向正确的 D，曾被计作蒸馏改善。SFT 的 A 与 D 恰好并列。按 FP32 重新评分后起点已选 D，3B 反向 KL 种子 123 反而改为 A。第 142 题在两位教师分别选择 C、B 的情况下，种子 456 的学生均选择 C，单题趋同不足以定位错误来源。

逐步检查 18 组共 288 次更新的提示顺序、策略版本、EOS 和回答位置均值。3B 逐步刷新时，反向、正向、JSD 分别有 8、10、7 条回答自然结束，各组分母均为 48。第一个前缀上的梯度只描述局部变化。案例表中的均值从单步记录重算，反向组种子 456 的平均熵为 2.0846 nat，按两位小数记为 2.08。

[梯度和反例](../results/week28_stability/case_studies.md) · [逐题预测](../results/week28_stability/predictions.jsonl) · [统计与回答轨迹](../results/week28_stability/statistics.json)

## 执行

默认复核 Week 27 共享结果。追加 `--rerun` 可重新训练 18 组。

```bash
bash phase2/week28/run_week28.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week28/validate_week28.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week28/validate_week28.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week28/tests -v
```

## 交付物

- `adaptstack/experiments/week28_stability.yaml`
- `results/week28_stability/statistics.json`
- `results/week28_stability/case_studies.md`

- `results/week28_stability/predictions.jsonl`

## 自测题

1. 交换 KL 方向如何改变长尾 token 的权重？
2. 相同词表大小能保证 token 对齐吗？
3. 如何区分提前停止和真正的推理效率提升？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 教师优势能否转移

**问题和原因**　总分差 12 题，未指出哪些题可用于观察教师特有的优势。

**调整**　[按题号与标签核对](paired_transfer.py)，比较 3B 教师、SFT、两种长度和三种刷新方式，另查前向 KL 与 JS。

**复测**　3B 教师独对的 31 题在 9 个反向 KL 运行和 6 个前向 KL / JS 运行中均未转对。[逐题得失](paired_transfer.json) 仍保留其他改对与改错题。样本为同一批反复查看的开发题。
