# Week 33：开源项目与技术报告

> 目标：整理可独立复现的示例，用技术报告说明七组实验的设计、结果与适用范围。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

整理依赖、快速开始、配置说明与版本记录。准备 SFT、OPD 和实验分析三个 notebook，检查从新环境运行的路径。

### Day 3–4

撰写 6–8 页技术报告，解释基线、损失、系统取舍和失败案例。按实验记录生成图表，标明数据版本与重复次数。

### Day 5

核对结果与引用，构建预印本。准备模型卡、数据卡、项目介绍和社区分享稿，区分本地材料、公开链接与实际反馈。

## 任务清单

- [ ] w33-1 整理可复现版本和三个示例
- [ ] w33-2 完成方法与实验章节
- [ ] w33-3 构建报告并核对图表
- [ ] w33-4 准备开源与社区发布材料

## 执行

```bash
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

## 自测题

1. 最小复现需要哪些模型与数据？
2. 一张表中的数字可以追溯到哪次运行？
3. 哪些材料具备再分发条件？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
