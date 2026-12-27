# Week 28：OPD 机制与训练稳定性

> 目标：定位教师信号在哪些题目、哪些生成位置对学生有效，分析训练退化的可能原因。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

实验 3 先在相同前缀上比较正向 KL、反向 KL 和 JSD 的梯度，再分别在线训练，分开解释局部差异和策略漂移。

### Day 3–4

实验 4 固定学生、题目和采样预算，更换教师。先量化教师准确率、分歧率与词表兼容性，再判断能力差距和错误传递。

[Week 24](../week24/README.md) 的两道退化题均与教师错误选项一致。保留这两道题用于回放，同时在独立题目上检查教师与学生分歧的方向，区分个例与整体趋势。

### Day 5

对照长度、熵、截断率及梯度范数，回放退化样本。一次调整一个变量，记录复测结果与仍未排除的解释。

## 任务清单

- [ ] w28-1 实验 3 比较分布损失
- [ ] w28-2 实验 4 比较教师能力差距
- [ ] w28-3 分析异常轨迹与复测结果

## 执行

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

## 自测题

1. 交换 KL 方向如何改变长尾 token 的权重？
2. 相同词表大小能保证 token 对齐吗？
3. 如何区分提前停止和真正的推理效率提升？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
