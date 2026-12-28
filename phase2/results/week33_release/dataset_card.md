# 数据卡 · 训练与配对评测

| 来源 | 子集与用途 | 处理 |
|---|---|---|
| [CMExam](https://arxiv.org/abs/2306.03030) | 本地 processed 训练集，128 条 SFT | 排除 CMB 同题干、缺解释、无效选项与重复题干，种子 123 打乱，长度上限 256。对照取前 32 或 16 条 |
| [CMB](https://huggingface.co/datasets/FreedomIntelligence/CMB) | CMB-Exam/CMB-val/CMB-val-merge.json，开发集 280 → 195 | 保留有效五选单选题，按规范化题干与选项集合去重 |
| [MedQA](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | phrases_no_exclude_test.jsonl，1273 道英文四选题 | 固定官方答案键，按 A–D 比较，输入指令沿用中文模板 |
| [CMMLU](https://github.com/haonan-li/CMMLU) | 三门法律科目与世界史、计算机科学 | 法律 dev 用于独立训练。test 用于答题评测，划分见[跨域记录](../week31_transfer/domain_boundary.md) |

[选项轮换](../week27_methods/rotation.json)使用 CMB 的 193 题共同子集。去掉 136、151 两道末项含“以上”指代的题，每个选项在 A–E 各出现一次。预测还原到原始字母后再计分，五种顺序复用同一题号。

Week 31 按题干做 NFKC 规范化、大小写折叠及标点清理，先排除与 128 道医疗训练题、195 道 CMB 开发题及先前保留题目重合的行，再移除空选项与重复选项。顺序为 MedQA、法律 test、通用 test、法律 dev。法律训练保留 14/15 题，法律与通用评测分别保留 497/504 和 361/365 题。此检查覆盖字面重复，语义近似和预训练接触情况仍不确定。题目顺序与版本变化会影响行号，因此复核预测时同时比较题号与答案。

[Week 23 输入与抽样记录](../week23_pipeline/week23_summary.json) · [Week 31 科目与划分](../../adaptstack/experiments/week31_transfer.yaml)。原始题干、选项、解释和生成文本保留在本机。结果文件包含行号、答案字母、概率与汇总指标。数据使用和再分发分别遵循各来源条款。
