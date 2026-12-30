# Week17：GRPO 实战（MCQ 答对率 reward，on-policy RL 落地）

> 方法学纠错见 [`CORRECTIONS.md`](CORRECTIONS.md)。+2.2pp 为单 seed 的 development-set 点估计；当前只排除了已检查的解析/格式型 hacking。
>
> 重新评估两组各 500 题，完整提示与 8K 训练池交叉 0 条。排除 8 个相同归一化题干后，253→263/492，+2.03pp [−0.41,+4.47]。见 [配对结果](../audit/paired_recheck.json)。

> 目标：把 GRPO stub 填成能跑的 on-policy RL，产出 **GRPO vs DPO 对比** + reward hacking 诊断。
>
> **思考锚点**："reward 上升但质量真的变好了吗？怎么区分真实提升和 reward hacking？" —— 本周用**客观 MCQ 答对率**降低主观 reward 风险，但仍需检查格式投机、标签先验、解释质量和未覆盖行为。

---

## 关键决策（全部查证 + 实测，见 plan + [`phase1/week14/trl_source_notes.md`](../week14/trl_source_notes.md)）

| 决策 | 选择 | 依据 |
|---|---|---|
| reward | **MCQ 答对率** | 开放式 reward 区分度和验证成本更高；MCQ reward 客观且易解析，但仍可能受格式、标签先验和任务窄化影响 |
| base | [`50_50_fused`](../results/week12_lora_cpt/50_50_fused)（**非 stub 过时的 week11_cpt_pure**） | 与 DPO（Week 15–16）共享起点，评估分别报告 |
| 数据 | **CMExam**（[`fzkuji/CMExam`](https://huggingface.co/datasets/fzkuji/CMExam)，68K 简体医学选择题）→ 8K train + 500 holdout（test split，与训练池有 8 个归一化题干交叉） | 小数据 hf-mirror 可下；纯简体；客观答案可校验 |
| loss | **`dapo`**（TRL v1.8.0 默认） | 按有效生成 token 总数归一化，长度仍影响每条回答的贡献。源码 grpo_trainer.py L2949 |
| KL | **`beta=0`**（不加载 ref，L888-894，省 3.4GB） | 组内基线用于估计相对优势（L2394-2418），本次未加参考策略 KL 约束 |
| LoRA | **`peft_config=` 传 Trainer，不自己 wrap**（L411-416 预 wrap 会报错） | 源码确认，与 DPO 不同 |
| 栈 | **TRL+MPS**（非 MLX-GRPO） | smoke 实测 MPS 不崩（见下"风险解除"）|

---

## ⚠️ 三个实测发现（写代码前没想到，跑 smoke/learncheck 才抓到）

### 1. 用本机 smoke test 检查 MPS 兼容性

环境选型时参考了 TRL [#4692](https://github.com/huggingface/trl/issues/4692)（M4 Max GRPO `mps_matmul` LLVM crash）和 PyTorch [#180776](https://github.com/pytorch/pytorch/issues/180776)（MPS bf16 `F.linear` 数值异常）中的兼容性风险。**DPO 能运行不能直接证明 GRPO 可运行**：DPO 不含 generation rollout，而 GRPO 每步进行 on-policy generate，因此单独执行本机 smoke test。

**smoke 实测（max_steps=2）**：未崩溃、reward 非 NaN（0.5）、`frac_reward_zero_std=0`（组内 reward 有差异，可计算 advantage）→ **继续采用本机 TRL+MPS+GRPO 路线**。环境兜底 `MTL_TIMEOUT=0`+`PYTORCH_ENABLE_MPS_FALLBACK=1` 仍保留。

### 2. Qwen3 是 thinking 模型 → completion 不终止（改 prompt 预算）

smoke 发现 `clipped_ratio=1`、`mean_terminated_length=0`：所有 completion 撞 256 上限，无 EOS。直接 generate 探针定位三种格式：
- **RAW `…答案：`** → 首字符即答案字母（"C 2.下列…"），其后 ramble 编新题，不终止 ✅ reward 可用
- chat 模板 → 触发 `<think>` 长推理，256 token 跑不完 ❌
- chat + `enable_thinking=False` → 输出冗长解释，不出字母 ❌

**结论**：RAW 格式首字符即答案（reward 抓首字母），ramble 不影响 reward → `max_completion_length 256→48`（答案=token#1，48 够捕获，比 256 快 ~5×，dapo 已长度归一）。

### 3. `lr=1e-6` 不学 → `1e-5`（grad_norm 健康但零漂移）

learncheck（50 步）`lr=1e-6`：`grad_norm≈1.2` 健康、advantage 正确（±0.5/1.5），但 reward **零趋势**。算账：50 步 LoRA 漂移 ~5e-5 ≈ adapter 幅度 0.1%，太弱。LoRA-GRPO 文档范围 1e-5~2e-5（LoRA 需比 full-FT 高 lr，同 DPO 用 5e-6 之理）。换 `1e-5` → reward 0.383→0.562 干净上升。

> **损失与梯度**　这次运行的 `loss≈1e-9`。插桩 `_compute_loss` 确认：dapo 把 per-token loss 求和后除以全局 token 数，而 advantage 是组内去均值的（同组 Σadvantage=0），on-policy `coef_1≈1` 时求和≈0；不同 token 的对数概率梯度并不相同，带权后仍可能产生非零更新。梯度范数和训练 reward 分开检查。

---

## 结果（mcq_base：lr=1e-5, G=4, beta=0, loss=dapo, max_completion_length=48, 1500 步）

### ① 训练侧（CMExam train 8K，reward 曲线）

| 训练段 | 前25% | 25–50% | 50–75% | 后25% |
|---|---|---|---|---|
| mean reward | 0.454 | 0.479 | **0.557** | 0.551 |

**train reward +0.097（0.454→0.551）**，后半段趋于平稳。

### ② CMExam holdout 答对率（500，与训练池有 8 个归一化题干交叉，GRPO 新增指标）

| 模型 | accuracy | unparseable |
|---|---|---|
| base (50_50_fused) | 0.512 | 0% |
| **GRPO mcq_base** | **0.534** | 0% |
| **Δ** | **+0.022（+2.2pp）** | — |

训练 reward +0.097，开发集准确率 +0.022。两侧 unparseable 均为 0，说明抽取器可以解析这些输出，无法据此分离记忆、推理与格式校准的贡献。

### ③ CMMLU（遗忘检查）

| | medical_cn | general_cn |
|---|---|---|
| base | 0.5663 | 0.6675 |
| GRPO | 0.5687 | 0.6725 |
| **Δ** | **+0.0024** | **+0.005** |

**全在本项目经验波动带（±0.04）内，当前 development 子集未观察到明显下降**。这不证明未测能力没有退化。

（汇总 [`grpo_summary.json`](../results/week17_grpo/grpo_summary.json)，原始 loss_log / run_config / scores 在 [`phase1/results/week17_grpo/`](../results/week17_grpo/)）

---

## GRPO vs DPO 对比（结构性，非单指标）

DPO（week15/16）和 GRPO 优化的是**不同信号**，不能压成单一指标比大小，按轴对比：

| 轴 | DPO（week15/16） | GRPO（week17） |
|---|---|---|
| **信号类型** | logprob 胜率（chosen vs rejected，**代理**信号） | MCQ 答对率（**客观**，答对即答对） |
| **信号强度** | 弱：sumWR≈0（长度偏差，chosen 更长必赢 Σlogp） | 强且干净：train reward +0.097，holdout +0.022 |
| **数据需求** | 偏好对（构建 1,399 对，训练使用 300 对） | prompt + reward 函数（8000 MCQ） |
| **机制** | 离线对比（无 generation） | on-policy generation + group baseline |
| **遗忘** | medical Δ −0.006（week15 β=0.3） | medical Δ **+0.002**（略正） |
| **holdout 泛化** | meanWR 0.29（β=0.3）/ 0.45（ipo，指标与训练目标相关） | 答对率 +2.2pp（开发集点估计） |
| **主要风险** | 长度偏差（week16 三大发现之一） | reward hacking（本周只检查了解析/格式型风险；unparseable=0） |
| **beta/KL 作用** | β 是核心（week16 极端 β 不对称） | 本次 beta=0，使用组内相对优势 |

**结果解读**　训练 reward 上升，固定权重重新评估后排除 8 个相同题干，净增 10/492，区间包含零。GRPO 的选择题判分与 DPO 的偏好胜率反映不同任务，跨任务迁移可另取独立样本检验。

---

## 验收清单

- [x] GRPO 训练跑通（TRL+MPS+PEFT，smoke 风闸 + 1500 步正式跑）
- [x] Domain-specific reward function（MCQ 答对率，正确签名，10 单测过）
- [x] GRPO vs DPO 完整对比（结构性 8 轴表）
- [x] reward hacking 初步诊断：未观察到解析失败型或显式格式 hacking；其他行为风险尚未排除
- [x] ≥1 个人 insight：**「loss≈0 ≠ 不学习」**（dapo 归一化假象 vs policy gradient 非零梯度的区分）+ 讨论选择校准与知识变化的可辨性+ **「DPO 先例对 GRPO 不成立」**（generation rollout 路径才触发 MPS corruption）
- [x] CMExam 数据闭环（68K 下载 → 8K/500 切分 → train → holdout 客观 eval）

---

## 衔接（week18+ stretch）

本周验证了 GRPO 在 MPS 上的训练与评估流程。可进一步比较以下设置。
- **thinking-mode GRPO**：本周关掉 thinking（RAW 短 completion）。开 thinking + 大预算（max_completion_length 1024+）让模型推理后答题 —— 更贴 Qwen3 本性，可与当前 +2.2pp 点估计比较（RL 强化推理链而非仅首字母）。
- **ablation sweep**：num_generations 4→8/16（advantage 估计更稳）、temperature（降 `frac_reward_zero_std`，本周 0.4-0.6 浪费）、beta>0（加 KL 锚，验 week16 β 教训在 GRPO 是否复现）。
- **60K 全量**：本周 8K 子集验机制；全量 + 更多步可能推高 plateau（本周 50% 后就 plateau，故优先级低于 thinking-mode）。
- **model-based reward**：out（付费 + 外发数据违反隐私）。

本周产物：`phase1/results/week17_grpo/{mcq_base,mcq_base_fused,base_hf,base_cmexam_holdout.json,grpo_summary.json,domain_gain.json,forgetting.json}` + 代码 [`train_grpo.py`](train_grpo.py)/[`reward_functions.py`](reward_functions.py)/[`prepare_cmexam.py`](prepare_cmexam.py)/[`eval_cmexam.py`](eval_cmexam.py)/[`run_grpo.sh`](run_grpo.sh)。
