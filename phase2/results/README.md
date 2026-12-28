# Phase 2 results

真实产物按 `results/weekXX_主题/` 保存。未运行的实验不创建占位结果；结果目录用于保存
配置、指标、日志摘要和来源信息。

## 如何对照原始记录与复测

[original_bf16](original_bf16/) 按周保留 20 份评分调整前的 JSON 与 JSONL，沿用原文件名和目录结构。Week 23、24、27–31 的当前目录采用 FP32 选项投影。训练权重、采样轨迹和原计时未改动。Week 25 的采样词校验与 Week 26 的两轮训练仍在原目录。新增 Top-20、量化逐题结果与轮换不覆盖历史记录。

- [投影对照](week27_methods/projection.csv)列出 66 组原始和复测分数。`baseline` 指 Week 23 的 SFT，`base` 指原始学生，`opd-123` 是五选项反向 KL，`OPD96` 和 `OPD256` 才对应 Week 24 的两次多 token 训练。`-time` 表示在线训练时间上限。
- [并列明细](week27_methods/ties.csv)保留 252 次原最高分并列。对同一隐藏状态和候选权重行，分别用原精度、FP32 和 FP64 计算末层点积。132 次选择发生变化，FP32 与 FP64 的首选相同。18,112 次判定中包含跨方法重复计入的题目。Week 31 的教师选项按复测后的分歧题重新生成，未计入上述 66 组。
- [轮换记录](week27_methods/rotation_predictions.jsonl)的 `displayed` 为轮换后的字母，`pred` 和 `gold` 均为原顺序。[分析示例](../adaptstack/notebooks/analysis.ipynb)按题号核对还原结果。
- 结果路径中的 `before`、`after` 区分参照组与实验组。同一次评分的净变化等于 `corrected − regressed`，`changed` 还包含两次都答错但选项不同的记录。

[逐周索引](week34_retrospective/deliverables.md) · [技术报告](../paper/main.pdf)
