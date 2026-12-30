# Week 20 纠错记录

## C20-01：logit KD 不等价于所有 feature distillation

- 原问题：将跨框架无法方便做 hidden-state matching 改写为“现代生成式 LLM feature distill 等价于 logit KD”。
- 为什么错：这是本项目实现约束下的选择，不是方法定义上的等价。
- 修复：命名为 `logit-level knowledge distillation`；hidden-state feature distillation 仅标为本轮未实现。

## C20-02：从单 seed 多臂 winner 推出普适规律

- 原问题：“soft label 保知识、hard label 毁知识”“纯 KL 最佳、丢掉 hard CE”由同一 dev 上六臂点估计得出。
- 为什么错：存在多重比较、winner's curse，hard/soft 条件也不是完全同构控制。
- 修复：`kd_pure` 只称开发集点估计 winner；机制结论标 `UNVERIFIED`，按统一数据/token budget、多 seed 重跑。

## C20-03：proxy reward 失败被过早称为 reward hacking

- 原问题：`rs_teacher` 仅比 base 少 1/500，便归因 teacher judge 反噬。
- 修复：教师评分加正确性破平在本次运行未改善目标任务，proxy mismatch 是一种可能解释；一题差异也可能来自运行波动，尚不足以归因于 reward hacking。

## C20-04：on-policy 范围不准确

- 原问题：一轮 best-of-N + rejection-sampling SFT 被外推为一般 on-policy distillation。
- 修复：当前方法统一称“一轮 student-sampled rejection-sampling SFT”；不外推到迭代 GKD、RL 或完整 on-policy 家族。

## C20-05：蒸馏确认比较已预注册

- 修复：`phase1/confirmation/distillation.json` 只比较预先锁定的 `alpha=[1,0.5,0]`，主比较是 soft KL vs hard CE，使用 paired bootstrap、McNemar 和 Holm 校正。规范已通过校验但尚未运行，不能把它写成机制结论。

## 复核记录 · 教师盲评与同分选择

**问题和原因**　评分阶段不提供 gold，历史排序的第二键却是 correct。教师首 token 与 Week 19 完整回答也使用不同提示和解析方式。

**调整**　运行 `phase1/.venv/bin/python phase1/week20/replay_selection.py`，按共享分词表复算首词匹配率并重建 [严格盲选语料](../results/week20_distill/selection_v2/strict_sft.jsonl)，同分只按字母位置、长度和原顺序选择。

**复测**　[16,000 条评分回放](../results/week20_distill/selection_v2/replay.json) 逐条复现原 2,000 个选择。最高分并列 1,063 题，236 题混有对错。移除正确性后 95 题换选，正确数 1,267→1,172。至少一个正确候选 1,559 题，mcq 与 both 各回退 441 题。原始 Top-1 按首字符匹配 1,785 题，按完整单字母匹配 1,784 题。本项测量样本变化，下游影响另做配对短训。

## 复核记录 · 重训敏感性

**问题和原因**　样本正确率变化只说明选择改变，不能代替下游成绩。

**调整**　[配对短训](tie_sensitivity.py) 使用 95 个改选和随机 95 个未变样本，在同一 Qwen3-1.7B 起点按种子 123、456 重置 LoRA。最后 8 层 Q/V，r16、scale 2、Adam 2e−5，batch 4，一轮 48 步，回答及 EOS 参与损失。两侧共享题序，评估同 500 题 RAW 提示的 A–E 首字母 FP32 排名。

**复测**　历史排序与严格盲选分别为 261→264（改对 9、改错 6）与 261→265（改对 10、改错 6）。差值 +0.6pp [−1.0,+2.2] 和 +0.8pp [−0.8,+2.4]。[训练轨迹](../results/week20_distill/selection_v2/) 与 [区间](../audit/paired_recheck.json) 单独保存。改选样本占比从 4.75% 放大到 50%，评估方式也与原六臂生成不同，不能直接外推到原 2,000 条训练。

## 复核记录 · 归档复算与原模型核对

**问题和原因**　采样脚本本身计入原来源摘要，修改说明文字也会使采样输入校验失败。原 30B 教师权重目前不在本机模型目录，评分和 logits 两项输入来源无法重新计算。

**调整**　保留原采样脚本和清单，解释集中在周文档。[重放脚本](replay_selection.py) 先核对三份输出与原始清单，再按分词表和评分逐题重建。

**复测**　样本、评分、logits 三份归档输出摘要一致。原采样输入、六臂权重与评估记录通过核对，六臂汇总与开发集成绩一致。完整来源校验仍报告评分与 logits 两个教师权重缺失项，本轮沿用存档输出。
