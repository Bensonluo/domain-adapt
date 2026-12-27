# Phase 2：AdaptStack 整合阶段

> Week 22–34 | AdaptStack 领域后训练 + On-Policy Distillation（OPD）+ 七组实验 + Demo + 技术报告

[Week 20](../phase1/week20/CORRECTIONS.md) 中的离线 Logit KD 和一轮筛选式 SFT 分别探索了软监督和学生采样。Phase 2 将两者连接起来，研究在当前学生生成的前缀上，教师逐 token 反馈能带来多少收益，以及额外的计算成本。

医疗单选题用于建立基线，多步回答用于观察前缀变化，法律任务用于区分能力迁移和流程复用。原有数据、训练、推理、评估四层架构保持不变，在线采样与教师评分在蒸馏阶段内循环调用。

本目录沿用 Phase 0/1 的组织方式：每一周是 `weekXX/` 同级目录，周内包含
README、运行脚本、验证器和测试；共享项目代码位于 `adaptstack/`，数据、结果、
笔记和公共工具位于 Phase 2 根目录。

## 目录

```text
phase2/
├── adaptstack/          # Phase 2 持续迭代的开源项目
├── data/                # Phase 2 输入与处理中间数据
├── notes/               # 调研、决策和复盘笔记
├── results/             # 按周保存真实实验结果
├── utils/               # 分周共享验证工具
├── week22/ ... week34/  # 与 phase0/phase1 一致的周目录
└── requirements.txt
```

## 分周计划

按当前周清单，Week 22–24 已完成 12 项，阶段共 45 项。后续排期随复测和设备条件调整。

| 周 | 主题 | 当前状态 |
|---|---|---|
| Week 22 | AdaptStack 架构、接口、README 和项目骨架 | 已完成 |
| [Week 23](week23/README.md) | 后训练数据与评估基础设施 | 本地基线已完成 |
| [Week 24](week24/README.md) | OPD 算法与最小实现 | 本地 OPD 已跑通 |
| [Week 25](week25/README.md) | 在线教师服务与数值对齐 | 计划中 |
| [Week 26](week26/README.md) | 后训练工程与策略同步 | 计划中 |
| [Week 27](week27/README.md) | 蒸馏方法对照实验 | 计划中 |
| [Week 28](week28/README.md) | OPD 机制与训练稳定性 | 计划中 |
| [Week 29](week29/README.md) | 训练效率与系统优化 | 计划中 |
| [Week 30](week30/README.md) | OPD 与可验证奖励 | 计划中 |
| [Week 31](week31/README.md) | 领域适配与跨域验证 | 计划中 |
| [Week 32](week32/README.md) | 可视化 Demo 与实验分析 | 计划中 |
| [Week 33](week33/README.md) | 开源项目与技术报告 | 计划中 |
| [Week 34](week34/README.md) | Phase 2 复盘与成果沉淀 | 计划中 |

周次表示执行顺序。Week 25–26 的服务验证与同步训练可按设备排期，Week 27 的本地对照可先使用 Week 24 的实现。Week 28–31 按异常和复测需求调整时长，沿用同一组题目、检查点与运行记录。

## 七组对照实验

| 组别 | 周次 | 研究问题 | 主要对照 |
|---|---|---|---|
| 1 | W27 | 教师逐 token 反馈有多少增量？ | 同一 SFT 起点，继续 SFT、离线 KD、筛选式 SFT、OPD、GRPO |
| 2 | W27 | 刷新学生轨迹的价值有多大？ | 固定、定期刷新、每步刷新 |
| 3 | W28 | 损失方向如何影响更新？ | 正向 KL、反向 KL、JSD |
| 4 | W28 | 教师能力差距怎样影响迁移？ | 固定学生，改变教师，按答题能力与分歧分层 |
| 5 | W29 | 压缩教师信号节约多少资源？ | 全词表、Top-20、Top-50、采样 token 的 logprob |
| 6 | W30 | 稠密监督与结果奖励如何互补？ | OPD、GRPO、二者组合 |
| 7 | W31 | 哪些能力可以迁移？ | 医疗新题、法律零样本与重训、通用能力保持 |

实验 1 比较完整训练方案。实验 2 单独改变轨迹来源，实验 3 先固定前缀再比较损失。实验 5 将截断分布与采样估计分开报告。实验 6 复用实验 1 中预算一致的运行。

每组记录输入版本、变化项、种子、有效 token、耗时与峰值内存。按题目 ID 配对报告改善和退化，分别描述抽题误差与训练波动。异常记录沿用每周复盘格式，说明现象、可能原因、调整和复测结果。

[Phase 3](../phase3/README.md) 以多轮工具任务复测领域适配后的行为。

## 一步一步执行

```bash
# 查看当前周说明、运行与测试
sed -n '1,240p' phase2/week22/README.md
bash phase2/week22/run_week22.sh
phase1/.venv/bin/python phase2/week22/validate_week22.py --scope complete
phase1/.venv/bin/python -m unittest discover -s phase2/week22/tests -v

# Week 23 数据与基线入口
sed -n '1,240p' phase2/week23/README.md
bash phase2/week23/run_week23.sh

# Week 24 在线蒸馏与生成长度复测
bash phase2/week24/run_week24.sh
bash phase2/week24/run_week24.sh --extended
```

Week 25–34 为计划，现有占位脚本返回退出码 3。训练输入和本地环境见 [Week 23](week23/README.md)。
