# Week 33：开源项目与技术报告

> 目标：整理可独立复现的示例，用技术报告说明七组实验的设计、结果与适用范围。
> 状态：技术报告、三个 notebook 与本地发布材料已完成

### Day 1–2

整理依赖、快速开始、配置说明与版本记录。准备 SFT、OPD 和实验分析三个 notebook，检查从新环境运行的路径。

### Day 3–4

撰写 6–8 页技术报告，解释基线、损失、系统取舍和失败案例。按实验记录生成图表，标明数据版本与重复次数。

### Day 5

核对结果与引用，构建预印本。准备模型卡、数据卡、项目介绍和社区分享稿，区分本地材料、公开链接与实际反馈。

## 任务清单

- [x] w33-1 整理可复现版本和三个示例
- [x] w33-2 完成方法与实验章节
- [x] w33-3 构建报告并核对图表
- [x] w33-4 准备开源与社区发布材料

## 实验记录与复测

[7 页技术报告](../paper/main.pdf)从候选筛选、选项精度与教师成本展开。原报告中继续 SFT 和选项反向 KL 同为 110 题，评分精度变化后分别为 111 和 109。第 3 页保留两种口径，图 1 读取 Week 27 复测数据。第 5 页比较种子 123 下均为 109 的 GRPO 与选项反向 KL，第 7 页用五种排列复查位置影响。再次编译后逐页检查了图、表、引文和分页。

### 示例为什么需要复算

旧版只检查净分、最大滞后或引用现成区间，漏掉一条正误不变的预测、两组总分同时偏移等情况都可能通过。三份示例按独立问题组织，保留从头运行的输出。

- [SFT](../adaptstack/notebooks/sft.ipynb) 从 128 组长度重算 10,851 个监督位置，复原 195 道开发题，再对照第 126 题的并列得分。
- [OPD](../adaptstack/notebooks/opd.ipynb) 从 Top-20 截断与训练恢复进入 18 组轨迹，核对 288 次更新的采样版本和逐位置均值，按种子比较固定与在线采样。
- [分析](../adaptstack/notebooks/analysis.ipynb) 从逐题预测复算 61 组配对统计与区间，另算在线与固定轨迹的 3 组直接对照和 1 组教师量化对照，再核对五种顺序下的 2,895 条记录。

旧 Jupyter 启动器指向先前路径，改用当前解释器的模块入口。三个示例均在独立内核中从头运行。另在内存中分别改动监督量、预测行数、采样版本、单步损失、区间、成对总分和重复 ID，七种异常均被检出。[构建记录](../results/week33_release/build_report.md)包含命令、依赖和复核范围。模型卡、数据卡与社区分享稿均为本地材料。

## 执行

从仓库根目录执行。构建需 Matplotlib、pdfLaTeX 和 BibTeX。SFT 和 OPD 使用 Python 标准库，分析示例使用 NumPy。

```bash
.venv/bin/python -m pip install -e "./phase2/adaptstack[report]"
bash phase2/week33/run_week33.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week33/validate_week33.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week33/validate_week33.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week33/tests -v
```

## 交付物

- `adaptstack/CHANGELOG.md`
- `adaptstack/notebooks/sft.ipynb`
- `adaptstack/notebooks/opd.ipynb`
- `adaptstack/notebooks/analysis.ipynb`
- `paper/main.tex`
- `paper/references.bib`
- `paper/figures`
- `results/week33_release/build_report.md`
- `results/week33_release/model_card.md`
- `results/week33_release/dataset_card.md`
- `results/week33_release/release_notes.md`
- `paper/main.pdf` 与 `paper/figures/plot.py`

## 自测题

1. 最小复现需要哪些模型与数据？
2. 一张表中的数字可以追溯到哪次运行？
3. 哪些材料具备再分发条件？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 报告与三个可执行示例

**问题和原因**　原摘要缺少逐题迁移与同题顺序稳定性。

**调整**　技术报告补充 31 题追踪，三个示例分别从原始文件计算独对题、自然停止与轮换翻转。

**复测**　各 Notebook 按单独命名空间从头执行，重算结果与 [独立脚本](../week28/paired_transfer.py) 对照。
