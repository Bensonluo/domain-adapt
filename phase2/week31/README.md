# Week 31：领域适配与跨域验证

> 目标：检验医疗任务上的变化能否延伸到新题型、第二领域和通用能力。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

实验 7 固定模型选择与解码设置，在未参与调参的 MedQA 四选题上评测，和 CMB 开发结果分列。

### Day 3–4

在法律题与通用题上比较原始学生、SFT 和 OPD；再用独立法律训练数据复跑，分开报告零样本迁移与流程复用。

### Day 5

按题目配对统计改善、退化和不变样本。选取分歧案例复核，分别记录自动判分、模型评审和可获得的人工复核。

## 任务清单

- [ ] w31-1 实验 7 评测医疗任务迁移
- [ ] w31-2 复用法律配置并检查通用能力保持
- [ ] w31-3 核对分歧样本与跨域结论

## 执行

```bash
bash phase2/week31/run_week31.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week31/validate_week31.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week31/validate_week31.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week31/tests -v
```

## 交付物

- `adaptstack/configs/legal.yaml`
- `adaptstack/experiments/week31_transfer.yaml`
- `results/week31_transfer/statistics.json`
- `results/week31_transfer/domain_boundary.md`

## 自测题

1. 中英文题库差异引入了哪些变量？
2. 换数据重训与不重训迁移分别验证什么？
3. 平均分改善时哪些能力可能退化？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
