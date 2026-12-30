# Growing Big

LLM Domain Adaptation & Model Distillation — 计划执行仓库

## 项目路线

| 阶段 | 周次 | 主题 |
|---|---|---|
| [Phase 0](phase0/) | W1–8 | Transformer、LoRA、SFT 与评估基础 |
| [Phase 1](phase1/README.md) | W8.5–21 | 数据工程、CPT、偏好优化、蒸馏与合成数据 |
| [Phase 2](phase2/README.md) | W22–34 | AdaptStack 领域后训练与 On-Policy Distillation（OPD） |
| [Phase 3](phase3/README.md) | W35–44 | 多轮 OPD、证据核对、错误恢复与推理成本 |

Phase 2 从 [Week 20 的实验复盘](phase1/week20/CORRECTIONS.md) 出发，比较固定训练数据、筛选学生回答和在学生生成过程中提供逐 token 反馈三种路线。各周记录方法选择、实验结果、遇到的问题和调整过程。

Phase 3 从一次超时任务追踪模型如何读取证据、误引和恢复。沿着 [轨迹诊断](phase3/week37/README.md)、[多轮蒸馏](phase3/week38/README.md) 和 [教师选择](phase3/week39/README.md)，可以对照外部校正和自主恢复。[第二轮配对任务](phase3/week35/README.md)让同一目录对应四个请求，跟踪学生在错读、转单和超时后的下一步。

[96 件模拟工单与同案改写](phase3/demo/index.html#tickets) · [同题轮换与调用前校正](phase3/demo/index.html#rotation) · [离线交互回放](phase3/demo/index.html) · [技术报告增补](phase3/paper/addendum.pdf) · [三个 Notebook](phase3/notebooks/) · [工程复盘与分享](phase3/week44/README.md)
