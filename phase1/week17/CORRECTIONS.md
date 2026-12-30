# Week 17 纠错记录

## C17-01：“真实迁移”证据不足

- 原问题：CMExam 500 题从 51.2% 到 53.4%（11 题）被写成无保留的真实迁移。
- 为什么错：只有一个训练 seed、没有区间，且该 holdout 后续反复用于比较和决策。2026-08-28 规范化审计进一步发现：500 题中 26 题与官方 train 重复，**8 个归一化题干与 GRPO 8K 训练池交叉**。
- 修复：保留 +2.2pp 历史点估计，但迁移声明改为 `INVALIDATED`；无 train overlap 的新样本、多 seed 和配对区间可进一步研究迁移效果。

## C17-02：“reward hacking 几乎不可能/未出现”过强

- 原问题：客观字母正确率和 unparseable=0 只能排除部分格式攻击。
- 修复：改为“未观察到解析失败型或显式标签格式 hacking”；解释质量、校准、标签先验和策略性输出仍需 probes。

## C17-03：训练实践与超参数敏感性分开记录

- 已完成：GRPO 训练、reward 设计和评估。
- 后续问题：group size、temperature、beta 与 reward 的变化如何影响训练稳定性？相关消融列入可选实验设计。

## C17-04：“没有 reward hacking”缺少可枚举的反证范围

- 为什么错：若不在运行前列出 probes，结果后只展示通过项会形成选择性报告。
- 修复：`phase1/confirmation/grpo.json` 预注册标签先验、纯格式、空解释、错解释配正确标签和不可解析输出五类 probes，设计采用零训练—确认重叠和 3 个 seed，分别记录每类 probe 的结果及未覆盖的类型。

## C17-05：500 题 aggregate 只保留了前 50 条逐题预测

- 原问题：`eval_cmexam.py` 用全部 500 题计算 accuracy，却只写入 `preds[:50]`。因此审计发现 8 道训练重叠后，无法精确重算完整 clean accuracy、paired CI 和 McNemar。
- 为什么错：aggregate 足以展示点估计，但无法支持配对推断、剔除污染题或复核失败类型；“跑过 500 题”不等于“保留了 500 题证据”。
- 可恢复分析：保留前缀中有 1 道 overlap，剔除后 n=49，base=53.06%、GRPO=61.22%、delta=+8.16pp，95% paired bootstrap CI [−2.04,+18.37]pp，McNemar p=0.21875；它只是非随机前 50 题的探索性样本，不代表完整集。
- 完整集边界：总净增 11 题、overlap=8，故剩余 492 题的净增严格位于 3–19 题，即 +0.61pp 至 +3.86pp（前提是历史 aggregate 可信）。方向不能完全由 8 题污染解释，但从旧记录无法还原精确效应，见下方新增重评分，原“真实迁移”仍为 `INVALIDATED`。
- 修复：未来评测全量保存 `index/gold/pred/correct`；确认实验使用无 overlap 候选、多 seed 和完整逐题产物。结构化记录见 `phase1/audit/week17_clean_reanalysis.json`。

## C17-06：probe 名称不足以复现实验

- 原问题：首版 GRPO 实验设计列了 5 个 probe 名称，但没有样本来源、确定性变换、评分量和阈值，无法支持“已排除”的措辞。
- 修复：每个 probe 现在固定 source、transform、metric 和 numeric pass threshold，用于逐项解释检查结果。validator 拒绝缺字段或缺阈值的 probe。
- 二次加固：自然语言 source 仍不够唯一，现由 `build_grpo_probe_fixtures.py` 从冻结确认候选按 label 分层、按 immutable id 排序取固定前缀，实际生成 801 条 versioned fixture；generator、fixture、audit 三者 hash 均写入合同。阈值强制为 `operator=lte` 的数值结构，不能用 `null` 或任意字符串占位。

## 复核记录 · 池交叉与实际曝光

**问题和原因**　训练日志覆盖约 0.1875 epoch，训练池的交叉题未必被抽到。旧评估各保留前 50 条预测。

**调整**　将训练池、实际采样和有逐题记录的范围分开。

**复测**　按 500 题净增 11 题计算，去除 8 题后净增范围为 3–19 题，除以 492 得 +0.61 至 +3.86 个百分点。这是给定历史总数的边界，非置信区间。

## 复核记录 · 全量配对重评分

**问题和原因**　题干匹配和完整题目相同是不同口径。旧归档无法从已保留的 50 条预测中还原 500 条。

**调整**　使用 [评估脚本](eval_cmexam.py) 重新加载相同权重，RAW 提示、greedy、batch 8、上限 48，分开保存 [基座和 GRPO 的完整预测](../results/week17_grpo/recheck/)。按原脚本首行 NFKC 归一化匹配题干，另检查完整 prompt。

**复测**　两组前 50 条均逐条一致，500 题总数复现 256→267。完整 prompt 一致 0 题，归一化题干一致 8 题。排除后 253→263/492，改对 24、改错 14，差 +2.03pp，按题重抽 10,000 次的 95% 区间 [−0.41,+4.47]pp，精确 McNemar p=0.143。[统计](../audit/paired_recheck.json) 仅对应原开发集和单训练种子。
