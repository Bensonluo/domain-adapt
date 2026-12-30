# Week 16 纠错记录

## C16-01：IPO 评价存在目标同构

- 原问题：IPO 优化 length-normalized / mean-logp 后，又主要用 mean-logp win rate 判断 IPO 成功。
- 为什么错：评价指标与优化目标同构会机械性偏向 IPO，不能证明偏好质量或泛化更好。
- 修复：IPO 仅记为方向性信号；确认实验使用与目标不同构的盲评/任务 outcome，并扩大 grouped holdout。

补充：2026-08-28 审计发现该周沿用的历史 preference split 有 50 个 prompt 组交叉。前 300 对实际交叉 0 组，后续设计采用 grouped v1。

## C16-02：噪声结论外推过度

- 原问题：在模型几乎不泛化、单 seed 的设置下概括“DPO 没有噪声免疫”。
- 修复：只报告该数据和噪声注入方式下的观测；噪声鲁棒性需多强度、多 seed 和独立质量指标。

## C16-03：IPO 后续设计采用独立任务指标

- 修复：确认规范明确要求 `independent_outcome_metric=cmexam_accuracy`、grouped prompt overlap=0，并由 `phase1/confirmation/validate_specs.py` 拒绝旧 random split 或目标同构替代指标。历史 Week 16 结果仍对应原切分与评价指标。

## 复核记录 · 训练输入与评估截断

**问题和原因**　旧审计针对完整 1,299 对，九个配置均先按原顺序取前 300 对。这两个范围对应不同的交叉风险。

**调整**　按 [输入复核脚本](../audit/preference_exposure.py) 重建训练子集，按评估脚本分别编码提示和回答，比较 2,048 上限前后的长度分桶。

**复测**　[结果](../audit/preference_exposure.json) 显示完整池与开发集交叉 50 组，实际子集交叉 0 组，分组新版也为 0。按该编码口径，训练 190/300 对超限，开发 57/100 对超限，29 对换档。原本相近的 10 对增加到 13 对，其中 3 对源于截断。

## 复核记录 · 固定权重比较完整回答

**问题和原因**　截断不仅改变分桶，也改变参与评分的 token。

**调整**　[重新评分](../audit/rescore_preference.py) 使用相同的 Qwen3 分词、BF16 权重和 FP32 归一化。对每个回答一次因果前向，分别取前 2,048 上下文和完整回答的分数，避免两次运行引入差异。

**复测**　100 对中，mean-WR 的胜出数依次为 [基座](../audit/length_base.json) 27→34、[DPO β=0.3](../audit/length_dpo.json) 29→36、[IPO](../audit/length_ipo.json) 45→55。sum-WR 分别保持 1、2、3。原截断后 matched 的 IPO 6/13，在自然长度 matched 中为 5/10。两组分母变化，不能直接把比例变化视为训练收益。
