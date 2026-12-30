# Week 20: 蒸馏深度大专题 — 离线 Logit KD 与单轮拒绝采样 SFT

> 方法学纠错见 [`CORRECTIONS.md`](CORRECTIONS.md)。本周实际覆盖 logit-level KD 与一轮 student-sampled rejection-sampling SFT；单 seed 多臂 winner 不构成普适机制结论。

> 本周围绕两个核心问题展开：
> 1. 在固定前缀上，教师 Top-20 内重新归一化的概率，能给回答级监督补充哪些信号？
> 2. 固定学生的八个候选，正确性筛选、评分排序及其组合分别选出哪些样本？

同 base(`week12_lora_cpt/50_50_fused`)、同数据(CMExam 2000 train)、同 eval 口径(CMExam holdout + CMMLU medical/general),与 week19 real/distill + week17 GRPO **并列展示开发集结果**。

---

[改选样本与配对短训](CORRECTIONS.md)　去掉同分排序的正确性条件后，95/2,000 题换选。两次配对短训分别多答对 3、4 题，区间包含零。

## 实验设置与选择依据

| 维度 | 选择 | 依据 |
|---|---|---|
| Teacher | **Qwen3-30B-A3B-Instruct-2507-MLX-4bit**,mlx_lm 直跑 | week19 验证稳定(~15 tok/s,训练答案匹配率 0.8645);bnb 4bit 不支持 Apple Silicon MPS(CUDA-only)→ MLX 是唯一稳定路径 |
| Student / base | Qwen3-1.7B,`week12_lora_cpt/50_50_fused` | 与 week15/17/19 同口径,delta 可比 |
| 框架 | torch + PEFT-LoRA(r16/α32/all-linear)+ MPS + bf16 | 与 week17/19 同栈;**fuse 走 PEFT `merge_and_unload`**(`run_dpo_eval.py:merge_lora`) |
| Eval | CMMLU:`week15/run_dpo_eval.py`;CMExam holdout:`week17/eval_cmexam.py` | base: CMExam 0.512 / 医 0.5663 / 通 0.6675 |

★ **vocab 一致性**:teacher(151936, qwen3_moe)== student(151936, qwen3)→ 离线 logit KD token 对齐可行(核心前提,实测 2000 条 0 mismatch)。

★ **两 venv**:student 训练/generate/eval 用 `phase1/.venv`(torch/transformers/trl/peft);teacher logits/judge 用 `独立 MLX 环境`(mlx_lm)。

---

## Part A:离线 Top-20 Logit KD

### 为什么 logit KD 而非 hidden state

中间层表征对齐通常需要处理层映射和维度投影。本轮 MLX 教师与 HF 学生采用离线 logits 交换，避免跨运行时维护中间层映射。

**本项目在跨框架约束下选择 logit-level KD**（Hinton KD on token logits）：学习 teacher 每个 token 位置的 soft 概率分布，而非只学习 argmax/hard target。它是本轮可行的蒸馏实现，不等价于全部 hidden-state feature distillation。

### KD loss(`kd_loss.py`,5 单测过)

```
L = α · CE(student, gold_token) + (1−α) · T² · KL_restricted(teacher_topk ‖ student_topk)
```
- CE:标准 next-token(prompt mask)
- KL restricted:teacher/student 分布都在 top-K(K=20)token 上 renormalize;**fp32 算**(bf16 数值不稳)
- 温度 T:两边 logits/T 后 softmax,梯度补偿 T²(Hinton)

### 三臂(对照 week19 distill hard-label)

| 臂 | α | T | 含义 |
|---|---|---|---|
| `kd_t2` | 0.5 | 2 | 经典 Hinton KD |
| `kd_t5` | 0.5 | 5 | 更软,暴露更多 dark knowledge |
| `kd_pure` | 0.0 | 2 | 纯 KL 不学 hard,看 soft 单独够不够 |
| 对照 week19 distill | 1.0 | — | 纯 CE on teacher argmax(hard label),已有结果 |

---

## Part B: 学生采样与拒绝采样 SFT

### 设计

本周所谓 on-policy 路线具体是：student 在**自己分布**上生成 → 外部信号（teacher judge / rule reward）筛选 → 一轮 rejection-sampling SFT。它可能改善 student 分布匹配，但不等同于完整 RL/GKD，也不保证优于或超过 teacher。

当时采用 MLX 离线评分与单轮 SFT，另存可选 DPO 偏好对。后续 [Week 24](../../phase2/week24/README.md) 在学生轨迹上计算逐 token 教师分布与 KL。

### 流程

1. `generate_student_samples.py` — student N=8/question 采样(temp=0.8,~16000 条,resume)
2. `judge_with_teacher.py` — teacher 30B 盲评 1-5(RLAIF,不给 gold 产生软信号,resume)
3. `prepare_onpolicy_data.py` — best-of-N 选择 → 3 SFT 数据 + dpo 偏好对(单测过)
4. train 3 SFT 臂(复用 week19 `train_distill_sft.py`)

### 三 SFT 臂(选择信号对比)

| 臂 | 选择信号 | 含义 |
|---|---|---|
| `rs_mcq` | rule correctness(letter==gold) | = GRPO 同信号,客观;全错回退 teacher 保 N=2000 |
| `rs_teacher` | 教师盲评，历史同分项优先正确答案 | 评分未提供 gold，排序使用了 gold |
| `rs_both` | correct ∩ teacher 精排 | rule 兜底 + teacher 精排 |
| `dpo_onpolicy`(stretch) | best vs worst 偏好对 | on-policy preference learning(week15 DPO 栈) |

---

## 文件

| 文件 | Part | 用途 |
|---|---|---|
| `extract_teacher_logits.py` | A | teacher MLX forward 存 top-K raw logits(resume) |
| `kd_loss.py` | A | α·CE + (1-α)·T²·KL restricted(fp32,5 单测) |
| `train_logit_kd.py` | A | Trainer + 自定义 compute_loss/collator + PEFT-LoRA |
| `run_feature.sh` | A | 三 KD 臂 detached 编排(train→fuse→eval→summarize) |
| `generate_student_samples.py` | B | student N=8 sampling(HF,temp=0.8,resume) |
| `judge_with_teacher.py` | B | teacher MLX judge 1-5 盲评(resume) |
| `prepare_onpolicy_data.py` | B | best-of-N → 3 SFT + dpo 数据(单测过) |
| `run_onpolicy.sh` | B | Part B detached 编排 |
| `run_cmmlu_eval.py` | 共享 | CMMLU evaluator 包装，合并新旧 arm 指标而不互相覆盖 |
| `artifact_lineage.py` / `week20_lineage.json` | 共享 | SHA-256 串联 input→adapter→fused→eval，阻止陈旧产物误复用 |
| `summarize_week20.py` | 共享 | 汇总 → `week20_summary.json` + 大对照表(含 week19/GRPO) |
| `validate_week20.py` | 共享 | 只读完整性门禁: 唯一 ID、数据规模、checkpoint/eval、summary 对账 |
| `tests/test_week20.py` | 共享 | KD loss、judge 解析、partial-resume DPO、validator 回归测试 |
| `distill_feature.py` / `distill_on_policy.py` | — | 入口别名(指向真脚本,清掉旧 `[YOUR CODE]` stub) |

产物根:`phase1/results/week20_distill/{kd_t2,kd_t5,kd_pure,rs_mcq,rs_teacher,rs_both}/`(adapter)+ `{variant}_fused/`(HF)+ `data/` + `week20_summary.json`

---

## 运行与快速检查

```bash
# Part A（训练题首位置 Top-1 首字符匹配 1785/2000，完整字母匹配 1784/2000）
bash phase1/week20/run_feature.sh            # kd_t2/t5/pure → fuse → eval → summarize

# Part B
bash phase1/week20/run_onpolicy.sh           # generate → judge → prepare → train → eval → summarize

# 结果(任一 run 完成后刷新)
phase1/.venv/bin/python phase1/week20/summarize_week20.py \
    --sweep phase1/results/week20_distill \
    --runs kd_t2 kd_t5 kd_pure rs_mcq rs_teacher rs_both

# 归档复算，使用现有分词表与原始记录，无需加载模型
phase1/.venv/bin/python phase1/week20/replay_selection.py
python3 phase1/audit/paired_recheck.py --archive

# 完整来源检查还读取原教师、学生与六组实验的权重文件
phase1/.venv/bin/python phase1/week20/validate_week20.py --scope complete
phase1/.venv/bin/python -m unittest discover -s phase1/week20/tests -v
```

`run_feature.sh` / `run_onpolicy.sh` 会在关键阶段自动调用数据完整性检查，失败时返回非零状态。两脚本从自身位置解析仓库根目录；如目录布局不同，可用
`WEEK20_PYTHON`、`WEEK20_TEACHER_PYTHON`、`WEEK20_TEACHER`、`WEEK20_BASE`、
`WEEK20_SWEEP`、`WEEK20_LINEAGE` 环境变量覆盖默认路径。

---

## 结果

> **离线 KD 和单轮拒绝采样 SFT**(`run_feature.sh` + `run_onpolicy.sh` → `week20_summary.json`,六臂齐全)。
> 同 base(50_50_fused)/同 2000 CMExam 题/同 eval,与 week19 response + week17 GRPO 逐字段对比。
> Part B 全流程 16.2h:generate 5.6h(N=8×2000)→ judge 7.07h(16000 样本,1.59s/sample 实测)→ prepare → 3×SFT(63min/臂)→ fuse+eval+summarize。judge 分布 `[1:44.9%, 2:25.5%, 3:12.3%, 4:6.3%, 5:11.0%]` mean 2.13(parsed 16000/16000,非全-3,区分度好)。fallback:rs_mcq/rs_both 22.1%(correct 覆盖 0.779),rs_teacher 0%。

| 臂 | CMExam | Δ | CMMLU医 | Δ | CMMLU通 | Δ |
|---|---|---|---|---|---|---|
| base | 0.512 | — | 0.5663 | — | 0.6675 | — |
| kd_t2 (α.5 T2) | 0.524 | +0.012 | 0.5687 | +0.002 | 0.6850 | +0.018 |
| kd_t5 (α.5 T5) | 0.528 | +0.016 | 0.5625 | −0.004 | 0.6775 | +0.010 |
| **kd_pure (α0 T2)** | **0.544** | **+0.032** | 0.5675 | +0.001 | **0.6875** | **+0.020** |
| rs_mcq (rule) | 0.524 | +0.012 | 0.5763 | +0.010 | 0.6625 | −0.005 |
| rs_teacher (judge) | 0.510 | −0.002 | 0.5713 | +0.005 | 0.6800 | +0.013 |
| **rs_both (rule∩judge)** | 0.518 | +0.006 | **0.5787** | **+0.012** | 0.6700 | +0.003 |
| real(w19 hard) | 0.536 | +0.024 | 0.5413 | **−0.025** | 0.6625 | −0.005 |
| distill(w19 hard) | 0.530 | +0.018 | 0.5650 | −0.001 | 0.6750 | +0.008 |
| GRPO(w17) | 0.534 | +0.022 | 0.5687 | +0.002 | 0.6725 | +0.005 |

### Part A 结构性 insight(数据定稿)

1. **★ soft-KL 臂呈现更稳定的方向性信号**：week19 real(hard CE on gold)在当前 CMMLU 医学 dev 上为 **−0.025**，三臂 KD 为 ±0.004。由于数据目标、训练条件和 seed 未形成严格因果对照，这支持“soft targets 可能减少附带退化”的假设，但尚未验证“soft 保知识、hard 毁知识”这一普适机制。

2. **★ `kd_pure` 是当前 development set 的点估计 winner**：CMExam **0.544(+0.032)**、通识 0.6875(+0.020)、医学 +0.001。这个结果可用于选择确认实验候选，但单 seed、多臂比较存在 winner's curse；在严格同数据/token budget、多 seed 确认前，不给出“应丢掉 hard CE”的一般建议。

3. **当前 sweep 中 alpha 信号大于温度信号**：T2 vs T5 在 α=0.5 下互有胜负，而 α=0 的点估计更高。由于没有 seed 重复，不能确认温度次要或 alpha 是稳定主轴。

### Part B 结构性 insight(数据定稿)

1. **不同目标的开发集结果**　kd_pure 的 CMExam 增益为 +3.2pp，三种单轮筛选为 +1.2、+0.6、−0.2pp。rs_both 的医学 CMMLU 为 0.5787（+1.2pp）。训练前缀和监督方式同时变化，无法单独归因于采样策略。覆盖率描述候选池，不能推导学生能力上限。

2. **评分与排序**　历史 rs_teacher 在 CMExam 上少答对 1/500。教师看不到 gold，但同分时优先正确候选。取消该条件后，95 题改选。六臂分数来自原始训练，改选影响见 [复测记录](CORRECTIONS.md)。

3. **★ correct 池里 letter 恒为 gold，两个臂主要改变解释文本**：rs_mcq 与 rs_both 的 chosen-letter 分布相同。两臂 CMExam 接近与设计一致；但 CMMLU 医学仅相差约 0.25pp，不能据此判断 judge 重排的解释质量更好。解释质量需要独立盲评。

---

## 不在范围(边界)

- hidden-state distill（本轮因跨框架实现成本未做，不代表方法本身不可行）
- TRL 原生 DistillationTrainer / GKD(VLLMClient 绑 vLLM + 偏 on-policy,MLX teacher 对接风险高 + 与 week19 off-policy 不可干净对照)
- N>2000 / 全量(机制验通优先于规模)
- teacher 换外部 API(隐私冲突,本地 30B MLX 已够)
