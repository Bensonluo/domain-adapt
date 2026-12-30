# Week 24：OPD 算法与最小实现

> 目标：验证当前学生生成的多步回答能否在相同前缀上获得逐 token 教师反馈，并完成连续参数更新。
> 状态：已完成本地在线更新和长度上限复测

### Day 1–2

加载 Week 23 的 SFT 适配器和冻结教师。核对词表、特殊符号与对话模板，保留推理过程、结束符和截断位置。

### Day 3–4

学生采样后，教师沿同一串 token 前向计算。只在回答位置计算 KL(学生 ∥ 教师)，固定采样前缀，逐位置归一化。

### Day 5

检查首尾位置、提示掩码、梯度与教师冻结状态。学生更新后重新采样，保存每步策略版本、KL、长度和重载评测。

## 任务清单

- [x] w24-1 实现学生多步采样
- [x] w24-2 对齐教师和学生的逐位置分布
- [x] w24-3 验证反向 KL 与 LoRA 更新
- [x] w24-4 复核更新后的采样和评测

## 实验记录

从 [Week 23 的 SFT 学生](../week23/README.md) 开始，分别进行两次 32 步的在线蒸馏。固定两次训练的权重，采用与 Week 23 一致的 FP32 选项投影。两次在 CMB 的 195 道开发题上均答对 105 题，较 SFT 少 4 题。冻结的 3B 教师答对 121 题。

| 生成上限 | 自然结束 | 回答 token | 训练时间 | MLX 峰值 | 由错转对 | 由对转错 |
|---|---|---|---|---|---|---|
| 96 | 3/32 | 2,862 | 35.99 秒 | 9.96 GB | 0 | 4 |
| 256 | 8/32 | 6,901 | 79.71 秒 | 10.65 GB | 0 | 4 |

两次均从同一适配器重新启动。使用 SFT 训练顺序中的前 32 个提示，只传入题干与选项。学生为 Qwen2.5-1.5B-Instruct，教师为 Qwen2.5-3B-Instruct。每步用当前学生在温度 1 下生成一条回答。教师在相同前缀上计算全词表分布，学生以 Adam 更新 LoRA，学习率 0.00005，seed 123。

对长度为 T 的已采样回答，损失取各位置 KL(学生 ∥ 教师) 的均值。梯度只经过学生在这些固定前缀上的条件分布。首个回答 token 对应最后一个提示位置的输出，采样到的结束符参与计算，达到上限的回答不额外补结束符。每步更新后重新采样，区别于 Week 20 的单轮候选筛选。

### 纠错与复测

第一轮 29/32 条轨迹触及上限。若回答尚未给出最终选项，教师只能反馈已生成的部分。第二轮只调整生成上限，仍有 24 条触及上限。训练时间增至约 2.2 倍，两轮总分一致，3 道题的首选字母不同。训练 token 数与采样路径同时变化，尚无法单独估计截断的影响。

| CMB 原始行号（从 0 开始） | 标准答案 | SFT | OPD 96 | OPD 256 | 教师 |
|---|---|---|---|---|---|
| 39 | D | B | B | A | D |
| 126 | D | D | A | A | E |
| 142 | E | E | C | C | C |
| 160 | C | C | B | C | C |
| 180 | D | D | B | B | A |
| 255 | B | B | B | A | A |

**评分复测**　[原始 BF16 记录](../results/original_bf16/week24_opd/)中，两轮逐题相同，均为 104/195，相对原 SFT 的 106 题只在 142、255 退化，两题与教师选择一致。由于接近的选项得分被舍入为并列，改用 FP32 点积后，96 与 256 两轮在 160 和 255 各得失一题，39 变换错项。长度调整对个别题的影响在总分中相互抵消。

复测中教师在 SFT 答错的题中答对 31 题，同时在 SFT 答对的题中答错 19 题。第 142 题两轮均选 C，与教师相同，第 126 题两轮均选 A，与教师不同。评测题未直接用于训练，选项一致只能提示可能的错误迁移。[Week 27](../week27/README.md) 比较刷新方式，[Week 28](../week28/README.md) 通过换教师复核这一解释。

单种子、小样本、首字母评分限制了结论的范围。自然结束率仅指训练采样，回答是否完整、推理是否正确还需要单独评估。

[首轮逐步记录](../results/week24_opd/steps.jsonl) · [复测逐步记录](../results/week24_opd/cap256/steps.jsonl) · [复测结果](../results/week24_opd/cap256/week24_summary.json) · [教师逐题结果](../results/week24_opd/cap256/teacher.json)

## 执行

在 Week 23 的本地环境中运行，保留对应的 SFT 权重和结果目录。两轮轨迹与适配器分别写入 `runs/adaptstack/week24_opd` 和 `runs/adaptstack/week24_opd_256`。

```bash
.venv/bin/python phase2/week23/fetch.py 3B
bash phase2/week24/run_week24.sh
bash phase2/week24/run_week24.sh --extended
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week24/validate_week24.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week24/validate_week24.py --scope complete
ADAPTSTACK_METAL=1 .venv/bin/python -m unittest discover -s phase2/week24/tests -v
```

## 交付物

- `adaptstack/src/adaptstack/training/distill/opd.py`
- `adaptstack/configs/medical_opd.yaml`
- `results/week24_opd/week24_summary.json`
- `results/week24_opd/steps.jsonl`
- `results/week24_opd/predictions.jsonl`
- `results/week24_opd/cap256/`

## 自测题

1. 为何只生成一个选项字母很难研究前缀漂移？
2. 回答首 token 的分布对应哪个输入位置？
3. KL 下降时任务准确率为何可能持平？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 长回答能传递多少可见增益

**问题和原因**　训练生成解释，评估比较答案字母。分数相同仍可能在不同题上得失。

**调整**　固定 195 道开发题，以教师独对的 31 题检查两种生成上限，并逐步读取 EOS。

**复测**　96、256 token 下各 105/195，自然结束分别 3/32 和 8/32，两次均未救回这 31 题。只衡量字母选择，解释质量需要独立评分。
