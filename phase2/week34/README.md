# Week 34：Phase 2 复盘与成果沉淀

> 目标：整理实验结论、纠错过程和工程决策，为下一阶段选出最有价值的改进问题。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

按七组问题汇总配置、逐题结果、统计区间及成本，标明仍有分歧的结论。

### Day 3–4

复盘一次真实的异常或反例，记录判断依据、改动与复测。归纳医疗和跨域应用边界，整理已有社区反馈。

### Day 5

准备 30 分钟技术分享，串联 Week 20 的观察、在线训练、效率取舍和跨域结果。按影响与验证成本提出 Phase 3 实验。

## 任务清单

- [ ] w34-1 整理成果与证据索引
- [ ] w34-2 分析适用范围与反例
- [ ] w34-3 准备 30 分钟技术分享
- [ ] w34-4 完成复盘并衔接 Phase 3

## 执行

```bash
bash phase2/week34/run_week34.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week34/validate_week34.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week34/validate_week34.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week34/tests -v
```

## 交付物

- `results/week34_retrospective/deliverables.md`
- `results/week34_retrospective/domain_boundary.md`
- `results/week34_retrospective/talk_outline.md`
- `results/week34_retrospective/phase2_summary.md`

## 自测题

1. 哪个判断因复测而改变？
2. 在哪些条件下更简单的方法已经足够？
3. 下一次实验最值得消除哪一项不确定性？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
