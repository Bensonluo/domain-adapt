# Phase 2 成果与复现入口

先从 [交互回放](../../adaptstack/demo/index.html) 查看第 142 题，再看[复盘](phase2_summary.md)和[技术报告](../../paper/main.pdf)。复现实验时先准备 Week 23、24 的本地缓存。Week 27 的同组运行供 Week 28、30 复用。各周结果使用 FP32 选项投影，[原始 BF16 记录](../original_bf16/)和[两版对照](../week27_methods/projection.csv)保留复测前的数据。

| 周次 | 主要问题 | 配置、结果或分析 |
|---|---|---|
| [22](../../week22/README.md) | 四层架构 | [AdaptStack](../../adaptstack/README.md) |
| [23](../../week23/README.md) | 固定数据与 SFT 起点 | [训练和划分](../week23_pipeline/week23_summary.json) · [逐题](../week23_pipeline/predictions.jsonl) |
| [24](../../week24/README.md) | 学生生成与逐位置反馈 | [96 上限](../week24_opd/week24_summary.json) · [256 上限](../week24_opd/cap256/week24_summary.json) |
| [25](../../week25/README.md) | 同前缀评分偏差 | [服务入口](../../week25/serve.sh) · [174 个位置](../week25_serving/parity.json) · [Top-20](../week25_serving/top20.json) |
| [26](../../week26/README.md) | verl 损失与同步恢复 | [配置](../../adaptstack/configs/verl_opd.yaml) · [训练](../week26_training/run_summary.json) · [恢复](../week26_training/resume.json) |
| [27](../../week27/README.md) | 实验 1、2，监督与时效 | [配置](../../adaptstack/experiments/week27_methods.yaml) · [配对统计](../week27_methods/statistics.json) · [筛选复测](../week27_methods/reselect.json) · [刷新](../week27_methods/refresh.json) · [并列](../week27_methods/ties.csv) · [轮换](../week27_methods/rotation.json) |
| [28](../../week28/README.md) | 实验 3、4，损失与教师 | [配置](../../adaptstack/experiments/week28_stability.yaml) · [逐位置](../week28_stability/statistics.json) · [案例](../week28_stability/case_studies.md) |
| [29](../../week29/README.md) | 实验 5，压缩与效率 | [配置](../../adaptstack/experiments/week29_efficiency.yaml) · [计时](../week29_efficiency/profile.json) · [取舍](../week29_efficiency/tradeoffs.md) · [量化配对](../week29_efficiency/predictions.jsonl) |
| [30](../../week30/README.md) | 实验 6，组合奖励 | [配置](../../adaptstack/experiments/week30_hybrid.yaml) · [逐组](../week30_hybrid/statistics.json) · [分歧](../week30_hybrid/disagreements.md) |
| [31](../../week31/README.md) | 实验 7，跨域迁移 | [配置](../../adaptstack/experiments/week31_transfer.yaml) · [逐题](../week31_transfer/predictions.jsonl) · [区间](../week31_transfer/statistics.json) · [反例](../week31_transfer/domain_boundary.md) |
| [32](../../week32/README.md) | 回放与成本比较 | [案例](../week32_demo/insights.md) · [容器与浏览器](../week32_demo/deployment_report.md) |
| [33](../../week33/README.md) | 技术报告与复现 | [技术报告](../../paper/main.pdf) · [SFT](../../adaptstack/notebooks/sft.ipynb) · [OPD](../../adaptstack/notebooks/opd.ipynb) · [分析](../../adaptstack/notebooks/analysis.ipynb) · [构建](../week33_release/build_report.md) · [模型卡](../week33_release/model_card.md) · [数据卡](../week33_release/dataset_card.md) · [分享稿](../week33_release/release_notes.md) |
| [34](../../week34/README.md) | 结论与下一阶段 | [适用范围](domain_boundary.md) · [技术分享](talk_outline.md) · [后续实验](../../../phase3/README.md) |
