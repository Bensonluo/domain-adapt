# Week 18：Distillation 理论

> 方法学纠错见 [`CORRECTIONS.md`](CORRECTIONS.md)。蒸馏、合成数据和 on-policy 的优劣均是条件性问题，不能脱离 teacher、reward、预算和验证成本外推。

> 目标: 理解三种蒸馏方法，精读 3 篇核心论文。
> 预计时间: 10-14 小时

> **思考锚点**: "为什么大模型的回答比小模型好？小模型学大模型的回答能学到什么？学不到什么？"

---

## 论文精读

### 1. DistilBERT (Sanh 2019)
- 链接: https://arxiv.org/abs/1910.01108
- 核心贡献: 结合教师软标签、掩码语言建模和表示对齐
- 关注点: Knowledge distillation loss (KL divergence on logits)、Layer loss

### 2. Self-Instruct (Wang 2022)
- 链接: https://arxiv.org/abs/2212.10560
- 核心贡献: 合成数据生成范式
- 关注点: 种子指令 → 大模型生成新指令 → 过滤 → 训练

### 3. Zephyr 7B (Tunstall 2023)
- 链接: https://arxiv.org/abs/2310.16944
- 核心贡献: 先用示范回答训练，再利用教师对多个候选的排序优化偏好
- 关注点: AI Feedback（AIF）与蒸馏式直接偏好优化（dDPO）

---

## 监督目标和前缀来源

回答、表示和逐词分布描述学生学什么。On-policy 描述训练时由哪一个策略产生当前前缀。两项可以组合，例如学生采样后既可用教师分布监督，也可筛选完整回答。

| 对照 | 前缀来源 | 学习信号 | 主要成本与适用条件 |
|---|---|---|---|
| 回答蒸馏 | 固定示范 | 教师生成的文本，用交叉熵拟合 | 生成与验证示范，见 Week 19 |
| 表示蒸馏 | 可选固定或学生生成 | 隐状态或其映射之间的距离 | 需要中间激活及层间对齐 |
| 离线 logit KD | 固定训练回答 | 教师 Top-20 内的条件分布 | 离线提取和保存 logits，见 Week 20 A |
| 单轮拒绝采样 | 固定学生生成八个候选 | 按分数或规则选回答，再做 SFT | 候选生成、筛选与回退，见 Week 20 B |
| 在线逐 token 蒸馏 | 当前学生生成 | 教师在同一前缀下的动作分布 | 学生采样、教师前向与更新，见 [Week 24](../../phase2/week24/README.md) |

[监督与采样方式对照](../notes/week18_distillation_comparison.md) · [GKD 原文](https://arxiv.org/abs/2306.13649)

---

## 交付物

- [x] [`../notes/week18_distilbert.md`](../notes/week18_distilbert.md) — 论文精读笔记（triple loss + 初始化 ablation + feature distillation 本质）
- [x] [`../notes/week18_self_instruct.md`](../notes/week18_self_instruct.md) — 论文精读笔记（四步自举 + 合成数据 trade-off）
- [x] [`../notes/week18_zephyr.md`](../notes/week18_zephyr.md) — 论文精读笔记（dSFT + AIF + dDPO 三步管线）
- [x] [`../notes/week18_distillation_comparison.md`](../notes/week18_distillation_comparison.md) — 监督与采样方式对比表 + 决策框架 + 自测题解答
- [x] 3 篇论文 PDF（对照用）— 本地 `papers/` 阅读副本，公开入口见本周论文笔记

---

## 自测题

1. **Response distillation 和普通 SFT 有什么区别？**
2. **Feature distillation 为什么要加 projection layer？**
3. **On-policy distillation 为什么可能更有效、但通常更贵？**

> 答案: 1) response distillation 与 SFT 常共享交叉熵训练形式，但数据来源和监督信息不同；hard target 不是固定“1 bit”，信息量取决于词表、序列和条件分布。模型生成可扩展，但生成、筛选和事实验证同样有成本。2) teacher/student hidden size 不同时通常需要 projection 或其他对齐方式；架构相同则可能不需要。3) on-policy 方法让 student 在自身分布上采样，可能改善分布匹配，但收益取决于探索、reward、迭代和预算；它不必然最好，也不保证超过 teacher。多轮生成、打分和在线采样通常使其更贵。详见 [comparison 第六节](../notes/week18_distillation_comparison.md)。

---

## 验收清单

- [x] 3 篇论文精读完成（DistilBERT / Self-Instruct / Zephyr）
- [x] 完成 Response、Feature 与 On-Policy 对照，补充固定前缀 KD 和单轮筛选
- [x] 能解释每种方法的适用场景 → 见 [comparison 第四节](../notes/week18_distillation_comparison.md)
