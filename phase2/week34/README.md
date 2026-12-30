# Week 34：Phase 2 复盘与成果沉淀

> 目标：整理实验结论、纠错过程和工程决策，为下一阶段选出最有价值的改进问题。
> 状态：阶段复盘、成果索引与 30 分钟技术分享已完成

### Day 1–2

按七组问题汇总配置、逐题结果、统计区间及成本，标明仍有分歧的结论。

### Day 3–4

复盘一次真实的异常或反例，记录判断依据、改动与复测。归纳医疗和跨域应用边界，整理已有社区反馈。

### Day 5

准备 30 分钟技术分享，串联 Week 20 的观察、在线训练、效率取舍和跨域结果。按影响与验证成本提出 Phase 3 实验。

## 任务清单

- [x] w34-1 整理成果与证据索引
- [x] w34-2 分析适用范围与反例
- [x] w34-3 准备 30 分钟技术分享
- [x] w34-4 完成复盘并衔接 Phase 3

## 实验记录与复测

从第 142 题回看教师分歧，再对照法律 SFT 之后的 1 道改善题和 7 道退化题，可以发现仅凭选项变化很难定位学生在哪一步出错。下一阶段优先在合成资料库上构造检索过期、证据缺失与重新查询的配对场景，分别测终态、引用和恢复能力。

**分享复测**　旧讲稿以同为 110 题开场，并用净少 6 题指代全部退化。前者依赖旧投影，后者忽略了改善。改为从 SFT 出发依次回放选项反向 KL 和 GRPO 的 32 步结果。种子 123 下均为 109 题，但改善和退化分别为 1/1 与 6/6。再切换法律独立训练，净少 6 题来自 1/7。按交付索引复核周目录、技术报告、示例和原始记录链接。

[阶段复盘](../results/week34_retrospective/phase2_summary.md) · [逐周入口](../results/week34_retrospective/deliverables.md) · [反例](../results/week34_retrospective/domain_boundary.md) · [技术分享](../results/week34_retrospective/talk_outline.md)。社区材料尚未公开，暂无外部反馈。

## 执行

执行入口核对 Week 25–34 的交付路径和索引链接，不重复训练。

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

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 从总分到部署选择

**问题和原因**　均分未揭示固定题上教师能帮助到谁。

**调整**　将教师独对、学生独对、选项稳定性纳入 [阶段结论](../README.md)。

**复测**　3B 比学生多答对 12 题，同时会失去学生独对的 19 题。需要观察的信号是同一题的增减和生成成本。
