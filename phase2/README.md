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
├── paper/               # 技术报告、引用与数据图表
├── results/             # 按周保存真实实验结果
├── utils/               # 分周共享验证工具
├── week22/ ... week34/  # 与 phase0/phase1 一致的周目录
└── requirements.txt
```

## 分周计划

Week 22–34 的 45 项本地任务已完成。七组实验在 M3 Max 上运行，训练使用 MLX，服务联调使用 vLLM Metal 和 verl 损失函数。分布式 Trainer、公开部署和预印本投稿未执行。

[成果索引](results/week34_retrospective/deliverables.md) · [交互回放](adaptstack/demo/index.html) · [技术报告](paper/main.pdf) · [复盘](results/week34_retrospective/phase2_summary.md)

| 周 | 主题 | 当前状态 |
|---|---|---|
| Week 22 | AdaptStack 架构、接口、README 和项目骨架 | 已完成 |
| [Week 23](week23/README.md) | 后训练数据与评估基础设施 | 本地基线已完成 |
| [Week 24](week24/README.md) | OPD 算法与最小实现 | 本地 OPD 已跑通 |
| [Week 25](week25/README.md) | 在线教师服务与数值对齐 | 174 个位置的采样词与 Top-20 已复测 |
| [Week 26](week26/README.md) | 后训练工程与策略同步 | verl 损失联调与本机恢复已完成 |
| [Week 27](week27/README.md) | 蒸馏方法对照实验 | 筛选、刷新、精度与选项轮换已复测 |
| [Week 28](week28/README.md) | OPD 机制与训练稳定性 | 18 组多 token 对照已完成 |
| [Week 29](week29/README.md) | 训练效率与系统优化 | 压缩、量化与定长计时已完成 |
| [Week 30](week30/README.md) | 选项反向 KL 与可验证奖励 | 奖励分歧与两种预算已比较 |
| [Week 31](week31/README.md) | 领域适配与跨域验证 | 2131 道迁移题与法律独立训练已完成 |
| [Week 32](week32/README.md) | 可视化 Demo 与实验分析 | 本地回放、Chrome 和容器已验证 |
| [Week 33](week33/README.md) | 开源项目与技术报告 | 7 页技术报告与发布材料已完成 |
| [Week 34](week34/README.md) | Phase 2 复盘与成果沉淀 | 复盘与 30 分钟分享已完成 |

Week 25–26 复用同一教师服务，Week 27 同时生成 Week 28 和 Week 30 的对照，Week 31 使用 Week 24 的固定模型做迁移验证。

[原始实验记录](results/original_bf16/)保留 BF16 评分。当前表格统一用 FP32 计算末层选项得分，训练权重与采样记录保持不变。[评分与轮换复测](week27/README.md)说明两次结果的差异。[三个 Notebook](adaptstack/notebooks/)可离线复算基线、轨迹和配对结果。

## 七组对照实验

| 组别 | 周次 | 研究问题 | 主要对照 |
|---|---|---|---|
| 1 | W27 | 首个选项位置的监督方式怎样影响答案？ | 同一 SFT 起点，继续 SFT、离线 KD、筛选式 SFT、选项反向 KL、GRPO |
| 2 | W27 | 刷新学生轨迹的价值有多大？ | 固定、定期刷新、每步刷新 |
| 3 | W28 | 损失方向如何影响更新？ | 正向 KL、反向 KL、JSD |
| 4 | W28 | 教师能力差距怎样影响迁移？ | 固定学生，改变教师，按答题能力与分歧分层 |
| 5 | W29 | 压缩教师信号节约多少资源？ | 全词表、Top-20、Top-50、采样 token 的 logprob |
| 6 | W30 | 五选项分布与组内奖励如何互补？ | 选项反向 KL、GRPO、二者组合 |
| 7 | W31 | 哪些能力可以迁移？ | 医疗新题、法律零样本与重训、通用能力保持 |

实验 1 在单字母任务中比较监督信号。实验 2 单独改变轨迹来源，实验 3 先固定前缀再比较损失。实验 5 将截断分布与采样估计分开报告。实验 6 复用实验 1 中预算一致的运行。

配置和结果记录输入版本、变化项、种子与有效 token。多 token 训练与定长吞吐实验另列峰值内存，选项对照分别固定决策次数和在线训练时间。按题目 ID 配对报告改善和退化，分别描述抽题误差与训练波动。异常记录沿用每周复盘格式，说明现象、可能原因、调整和复测结果。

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

训练输入和本地环境见 [Week 23](week23/README.md)。模型任务依次运行。Week 25–26 的服务从 [独立终端](week25/README.md) 启动，完成后关闭再做后续对照。

```bash
# 本地结果复核，无需加载模型
bash phase2/week34/run_week34.sh
PYTHONPATH=phase2/adaptstack/src .venv/bin/python -m pytest -q phase2

# 在已安装 verl 与 MLX 的 Mac 上追加数值测试
ADAPTSTACK_METAL=1 ADAPTSTACK_VERL=1 PYTHONPATH=runs/adaptstack/verl-lib:phase2/adaptstack/src .venv/bin/python -m pytest -q phase2

# 重新生成回放和技术报告
bash phase2/week32/run_week32.sh
bash phase2/week33/run_week33.sh
```

## 同一题上的优势转移

[逐题统计](week28/paired_transfer.json) · [重算脚本](week28/paired_transfer.py) · [顺序回放](adaptstack/demo/index.html#rotation)

195 题中，教师独对 31 题，SFT 独对 19 题。两次长度实验以及 15 个 3B 教师短程运行均未把前 31 题转对。换一组测量方式，193 题五次轮换中，起点有 100 题的正确性发生变化。比较平均增益时需要同时保留题号、顺序和得失方向。这里测到的是答案排序，长解释的质量还需要单独测量。
