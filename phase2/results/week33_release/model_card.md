# 模型卡 · Qwen2.5 领域适配实验

**用途**　分析小规模领域后训练怎样改变选项排序、采样轨迹与分布损失。评测来自考试数据，指标为选项命中率。没有评测真实诊疗、法律咨询或自由回答质量。

**权重关系**　[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) → Week 23 医疗 SFT → Week 24 OPD（32 步，96 token 上限）。Week 27–30 从同一 SFT 分支做独立对照。法律对照从原始学生另起。冻结教师为 [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) 和 [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 的同系列 Instruct 版本。

**训练**　最后四层的 q_proj 与 v_proj，LoRA rank 8，alpha 16。医疗 SFT 使用 128 条带解释的样本，Adam 学习率 0.0001。多 token 蒸馏在学生回复位置计算分布损失，学习率 0.00005。推理时选项数取决于数据集。原始和适配后的模型使用相同的评测提示。

**表现**　CMB 开发子集 195 题，原始学生、SFT、Week 24 OPD 分别答对 107、109、105 题。固定三者在 MedQA 四选测试题上分别答对 590、592、589 题。两组评测均在末层选项点积前将输入转换为 FP32。[原始 BF16 投影](../original_bf16/)分别为 107、106、104 和 595、595、591。权重与训练轨迹相同。其他训练种子、上限和对照结果见[实验索引](../week34_retrospective/deliverables.md)。

**适用范围**　跨语言、选项顺序、长度上限与题目来源均可能影响结果。未校验训练前语料的题目覆盖。权重和适配器均保存在本机，复现需分别取得各模型并核对相应许可。项目代码许可单独见 [LICENSE](../../adaptstack/LICENSE)。
