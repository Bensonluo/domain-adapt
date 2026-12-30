# Phase 1 交付物清单

本清单汇总已经完成的材料、实验及后续可继续研究的问题。各次运行的配置、结果和数据来源可从对应路径查看。

机器可读索引：[`artifact_registry.json`](artifact_registry.json)。
评估数据记录：[`audit/benchmark_registry.json`](audit/benchmark_registry.json)；使用背景见 [评估数据与后续验证](audit/blind-test-protocol.md)。

| 模块 | 已交付材料 | 结果与后续研究方向 |
|---|---|---|
| CPT 数据与配置 | `week10/`、`results/week12_*`：数据处理、训练配置和真实语料实验 | 初次统计约 1,414 万 token。按 [Qwen3 分词](week10/token_report_qwen3.json) 复算，50/50 可打包 11,069,440 token，原 1B–3B 扩展未执行 |
| CPT 配比 | `results/week12_lora_cpt/sweep_summary.json`：三比例对比 | 单 seed 下观察到正 gain；50/50 用作后续基线，比例差异的稳定性可进一步测试 |
| 偏好数据 | `week14/pref_qc_report.json`、`audit/preference_split_audit.json`：质量分析与重新分组切分 | 历史完整训练池交叉 50 组，[实际前 300 对](audit/preference_exposure.json) 与新版分组切分均交叉 0 组 |
| DPO beta sweep | `results/week15_dpo/sweep_summary.json`：三组 beta 结果 | 开发集长度接近的样本从原长 10 对变为截断后 13 对，估计受分桶方式影响 |
| DPO failure modes / IPO | `results/week16_*`：失败模式与 IPO 对比 | [IPO 固定权重复算](audit/length_ipo.json) 中 mean-WR 由截断的 45/100 变为完整回答的 55/100，sum-WR 均为 3/100 |
| GRPO | `results/week17_grpo/grpo_summary.json`、`audit/week17_clean_reanalysis.json`：训练与历史重分析 | [固定权重重新评估](audit/paired_recheck.json) 排除 8 个相同题干后，253→263/492，完整提示交叉 0 条 |
| Response distillation | `results/week19_distill/distill_summary.json`：三臂对比 | teacher explanation 出现积极信号；长度、风格等因素可分别研究 |
| Logit KD / rejection sampling | `results/week20_distill/week20_summary.json`、lineage：多臂实验与来源记录 | [重放评分与两种子短训](week20/CORRECTIONS.md) 记录 95 次改选及重新训练后的逐题变化 |
| Synthetic replacement | `results/week21_synthetic/week21_summary.json`、lineage：生成、质检和替代实验 | 点估计 −0.8pp；区间尚不支持 −2pp margin 下的非劣效，抽检为非临床 AI 复核 |
| Synthetic clean confirmation data | `audit/week21_clean_replacement_audit.json`：两臂清理后的训练数据 | hash、标签、token 预算和零重叠已检查；新数据尚未重训 |
| 后续实验设计 | `confirmation/*.json`、`confirmation/validate_specs.py` | 五类设计与配置检查已完成，实验尚未执行 |
| 修订与验证记录 | `audit/completion-review.md`、`audit/run_all.sh` | 已记录 25 项单测及三类 validator 的通过结果 |

## 实验追溯

索引关联问题、运行、数据版本、模型、配置、seed、checkpoint、逐题预测和汇总结果，方便解释结果或复现实验。历史运行中缺少的信息在相应条目中说明，Week 17 原始归档各有 50 条预测，[新增两组各 500 条预测](results/week17_grpo/recheck/) 用于复算配对区间。
