# Week 23：后训练数据与评估基础设施

> 目标：建立可复用的医疗单选题基线，区分模型原有能力、监督微调收益和后续蒸馏增量。
> 状态：已完成本地基线训练与重载评测

### Day 1–2

从 Phase 1 的 CMExam 训练集提取单选题与解析。按规范化题干隔离训练与评测，检查重复、选项和答案映射，保存样本 ID 与排除原因。

### Day 3–4

固定提示模板与解码方式，分别评测原始学生和 SFT 学生。CMB 验证集用于开发，MedQA 四选题留作后续迁移评测。

### Day 5

以 YAML 记录数据、模型与随机种子，核对 loss mask、适配器重载和逐题差异。将同一 SFT 检查点交给 Week 24。

## 任务清单

- [x] w23-1 清洗 CMExam 并核对切分
- [x] w23-2 建立按题目 ID 对齐的评测
- [x] w23-3 训练并保存 SFT 基线
- [x] w23-4 复核预测、时间与内存记录

## 实验记录

固定训练权重，采用 FP32 选项投影复测后，基座与 SFT 分别答对 107/195 和 109/195（54.87% 和 55.90%）。第 142、160 题由错转对，其余题目正误不变。后续对照采用这组结果。

**原始 BF16 评分**　Qwen2.5-1.5B-Instruct 在 CMB 开发子集上答对 107/195 题（54.87%）。对 CMExam 做一次小规模 SFT 后答对 106/195 题（54.36%），其中 1 题由错转对，2 题由对转错。[原始逐题记录](../results/original_bf16/week23_pipeline/predictions.jsonl)保留这次差一题的结果。

- 从 CMExam 训练集移除与 CMB 规范化题干相同的 5 条记录。过滤缺少解析或选项不完整的记录并按题干去重后，候选池有 42,479 条。
- seed 123 打乱后依序取 128 条完整样本。提示与回答合计上限 256 token，超长样本跳过。监督范围为解析、答案和结束符，共 10,851 token。
- 最后 4 层的 Q/V 投影使用 LoRA，rank 8，alpha 16。Adam 学习率 0.0001，单样本更新 128 步。训练阶段耗时 10.23 秒，进程 MLX 峰值约 3.87 GB。
- 评测固定为只输出字母的提示，比较首位置 A–E 的条件概率。训练使用解析提示，评测仅反映选项排序。样本编号按原始文件从 0 开始。

### 纠错与复测

首轮按行计分，280 条记录中有 40 条多选、12 条第五选项为空，剩余 228 行。基座和 SFT 分别答对 123 与 122 行。复核发现相同题目被重复计入，导致这部分样本的权重偏高。

复测按规范化题干与排序后的选项文本去重，核对正确选项的文本一致后保留首条。去掉 33 条重复记录，得到 195 道题、191 个题干。题干相同但选项不同的记录保留。两次训练的适配器摘要相同。当前隔离能识别题干重合，语义改写仍可能存在。

**评分精度复测**　原评分中 SFT 的第 39、126、160、180 题出现最高分并列，按字母顺序选择第一项。第 126 题的 A 和 D 均为 22.5，点积后再转为 FP32 已无法恢复差值。将末层隐藏向量和候选权重行在点积前转为 FP32，D 比 A 高 0.07465。四题中三题的判定由错转对，第 39 题从一个错项换到另一个错项。复测沿用原权重，还补录了每条训练样本的提示与回答长度。[SFT 示例](../adaptstack/notebooks/sft.ipynb)可重算监督量、排除记录和两轮得失。

[配置、排除明细与损失](../results/week23_pipeline/week23_summary.json) · [逐题预测](../results/week23_pipeline/predictions.jsonl)

## 执行

从仓库根目录运行。实测环境为 Apple Silicon、Python 3.12 与 MLX。沿用 Phase 1 的 `phase1/data/processed/cmexam/train.jsonl`，本地模型与原始数据保存在 Git 忽略目录。

```bash
.venv/bin/python -m pip install -e 'phase2/adaptstack[mlx]'
.venv/bin/python phase2/week23/fetch.py 1.5B
.venv/bin/python phase2/week23/fetch.py cmb
```

训练与评测

```bash
bash phase2/week23/run_week23.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week23/validate_week23.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week23/validate_week23.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week23/tests -v
```

## 交付物

- `adaptstack/src/adaptstack/data/pipeline.py`
- `adaptstack/src/adaptstack/training/pipeline.py`
- `adaptstack/src/adaptstack/eval/pipeline.py`
- `adaptstack/configs/medical_sft.yaml`
- `results/week23_pipeline/week23_summary.json`
- `results/week23_pipeline/predictions.jsonl`

## 自测题

1. 选项重排后怎样识别同一道题？
2. 固定候选评分能反映自由生成时的哪些能力？
3. 总分相同的两次评测，哪些题的答案发生了变化？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 把评分变化与训练变化拆开

**问题和原因**　输出头 BF16 舍入影响相近选项，跨精度比较会把重评分当作新增训练收益。

**调整**　保留 BF16 文件，在相同权重上按 FP32 选项分数重算，再按题号对齐教师。

**复测**　SFT 106→109/195。3B 教师 121/195，教师独对 31 题，学生独对 19 题。[逐题清单](../week28/paired_transfer.json) 可定位差异。
