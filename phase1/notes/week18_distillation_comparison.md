# Week 18：三种蒸馏方法对比 + 3 篇论文串联

> 把 3 篇论文（DistilBERT / Self-Instruct / Zephyr）串成**蒸馏方法的全景图**，
> 给出"什么场景该用哪种蒸馏"的决策框架，并解答 README 的自测题。
>
> 配套精读笔记：[week18_distilbert.md](week18_distilbert.md) · [week18_self_instruct.md](week18_self_instruct.md) · [week18_zephyr.md](week18_zephyr.md)
> PDF 阅读副本保存在本地 `phase1/week18/papers/`，公开链接见 [Week 18](../week18/README.md)。

---

## 一、监督信号与采样方式

图中前两列描述监督目标，第三列描述前缀来源。下文另列固定前缀的 logit KD 和采样后筛选作为对照。

```
            Hinton 2015 (知识蒸馏奠基)
            "soft label 携带 dark knowledge"
                      │
          ┌───────────┼───────────────────────┐
          ▼           ▼                       ▼
     Response      Feature                 On-Policy
     蒸馏          蒸馏                    蒸馏
   "学输出"       "学内部表示"            "学策略"
      │              │                       │
      │         DistilBERT (2019)            │
      │         triple loss: L_ce            │
      │         + L_mlm + L_cos              │
      │         (response+feature 混合)       │
      │              │                       │
      ├──────────────┘                       │
      │                                      │
   Self-Instruct (2022)              GKD (2023)
   "学输出文本"                      "student 生成前缀 → teacher
   合成数据自举                       提供条件分布"
   (response 的数据层)                (on-policy, 见 Week 24)
      │
   Zephyr (2023)
   "学输出 + 学偏好"
   dSFT (response) + dDPO (偏好)
   (response 的对齐层)


关键脉络:
  - Feature (DistilBERT): 有 teacher 权重 → 学深层表示
  - Response (Self-Instruct/Zephyr): 只有 teacher API → 学输出
  - On-policy (GKD): 学生自行生成前缀，在访问过的状态学习教师分布
  成本取决于生成长度、前向次数、监督位置和更新预算。
```

---

## 二、三种蒸馏方法详解

### 1. Response Distillation（响应蒸馏）

```
做法: 大模型生成输出 → 小模型当 ground truth 学
      (本质上是用 teacher 的输出做 SFT)

代表: Self-Instruct (造数据) / Alpaca / Vicuna / Zephyr 的 dSFT 阶段

学什么: teacher 的"输出文本" (只学成品)
        student 看不到 teacher 的内部状态、不确定性、推理过程

成本取决于文本生成、数据清洗与质量复核。教师回答可以携带显式解释。

优点:
  + 不需要 teacher 权重 (黑盒 API 就行)
  + 实现简单 (就是 SFT)
  + 可以通过 API 获取教师回答

缺点:
  - 学不到 teacher 的内部表示
  - 教师错误可能进入训练数据。Week 19 的 2,000 条回答中有 271 条与标准答案不符。
  - 学生和教师相对表现需在同一评估集上比较。
```

### 2. Feature Distillation（特征蒸馏）

```
做法: 对齐 teacher 和 student 的中间层表示 (hidden states)
      student 不仅学输出，还学"内部特征"

代表: DistilBERT (triple loss 的 L_cos)
      后续: TinyBERT (加更多层对齐) / MiniLM / attention 蒸馏

学什么: teacher 的"中间层激活方向"
        (不只学结论，学得出结论的中间过程)

成本来自获取和存储中间激活，以及必要的层间对齐。

为什么需要 projection layer (自测题 2 的核心):
  teacher 和 student 维度往往不同 (如 teacher 768d, student 384d)
  → 没法直接算 hidden state 的距离
  → 加一个可学习的线性层 W: student_dim → teacher_dim
  → 对齐的是 W·h_student 和 h_teacher
  DistilBERT 不需要 projection, 因为它故意保持 hidden size 不变 (都 768)
  → 这是它"只砍层数不砍宽度"设计的一个副产品

优点:
  + 可以利用单个答案之外的内部表示。
  + 可与回答目标组合。独立增益可在同一模型和预算下增减表示项来测量。

缺点:
  - 需要 teacher 权重 (白盒) —— 闭源模型用不了
  - 工程复杂 (要对齐多层 + 加 projection)
```

### 3. On-Policy Distillation

[GKD](https://arxiv.org/abs/2306.13649) 讨论示范前缀与学生实际生成前缀之间的分布差异。令 `h_t = (x, y_<t)`，从学生策略生成回答，在同一前缀上比较学生与教师的下一词分布。前向 KL 以教师分布加权，反向 KL 以学生分布加权。采样前缀是否刷新、分布覆盖范围和梯度计算方式分别影响实现。

同样从学生采样出发，Week 20 B 用规则或教师分数选择整条回答，接下来在已选文本上做交叉熵训练。R1 相关笔记中的拒绝采样、在线偏好优化与策略梯度也是可比较的更新路径。它们分别使用入选文本、偏好对或奖励，不能仅凭学生采样推断用了逐 token KL。

---

## 三、监督与采样方式对比

| 方法 | 前缀 | 监督与常见目标 | 资源与适用场景 |
|---|---|---|---|
| Response | 示范回答 | 文本交叉熵，见 Zephyr 的 dSFT | 可通过 API 收集领域问答，验证错误率和风格偏差 |
| Feature | 固定或学生生成 | 中间表示 MSE 或余弦距离，见 DistilBERT | 可读取对应层，适合研究压缩 |
| 离线 KD | 固定训练回答 | 给定前缀的 soft target，Week 20 A 在 Top-20 内归一化 | 支持缓存教师分布，需核对分词和截断 |
| 单轮拒绝采样 SFT | 学生一次生成 | Best-of-N 选出的文本 | 对照不同排序与回退，见 Week 20 B |
| On-policy KD | 当前学生生成 | 逐 token KL 或其他分布距离 | 采样及教师前向随更新重复，可直接观察错读后分布 |

相对收益可在同一评估集上检验。对于本项目，教师生成的训练回答、学生开发集胜率和部署成本分别记录，保留各自分母。

---

## 四、决策框架：什么场景用哪种

```
蒸馏目标是什么？
│
├─ 「将大模型压缩为可部署的小模型」
│   └─ 是否可获取 teacher 权重?
│       ├─ 有 → Feature distillation (DistilBERT 范式)
│       │       triple loss: response + MLM + feature
│       └─ 没有(只有 API) → Response (SFT 在 teacher 输出上)
│
├─ 「提升小模型的对话与指令跟随能力」
│   └─ Response distillation
│       数据层: Self-Instruct 自举造指令
│       训练层: SFT on teacher 输出 (Alpaca/Vicuna 路线)
│
├─ 「使小模型输出更符合人类偏好」
│   └─ Response + 偏好蒸馏 (Zephyr 范式)
│       dSFT (示范数据) → AIF (GPT-4 打分) → dDPO
│       不需人工标注, 不需 PPO
│
└─ 「提升模型的 reasoning 能力(数学/代码)」
    └─ 按可用反馈选择更新方式
        可验算结果 → 规则 reward 或 rejection sampling → SFT
        可查询教师下一词分布 → 学生采样 → 逐前缀蒸馏
```

**领域任务的应用参考**：

路线选择主要取决于可访问的教师信息、目标任务与运行预算。能够访问 hidden state 的方案可增加表示对齐目标；只有 API 输出时可采用文本或偏好反馈；采样式方案还涉及候选生成、评分和迭代成本。
- **压缩部署** → Feature（有权重）或 Response（只有 API）
- **领域对话** → Self-Instruct 造领域数据 + SFT
- **领域对齐** → Zephyr 范式（领域 dSFT + AIF + dDPO）
- **领域推理** → R1 范式（GRPO + 规则 reward）—— 见 week13

---

## 五、3 篇论文一句话串讲（知识脉络）

```
1. DistilBERT (2019) — 蒸馏的"技术底座"
   回答"怎么蒸": triple loss = response(L_ce) + 自身(L_mlm) + feature(L_cos)
   论文报告整体模型保留约 97% 的基准表现，参数规模减少约 40%。各损失项贡献另看消融。
   前提: 有 teacher 权重 (白盒)。

2. Self-Instruct (2022) — 蒸馏的"数据方法"
   回答"数据从哪来": 让 LM 自举造指令数据 (175 种子 → 52K 指令)
   由人工种子扩展指令，保留数据过滤与验证环节。
   催生 Alpaca/Vicuna 整条"用 GPT 蒸馏开源模型"的路线。

3. Zephyr (2023) — 蒸馏的"对齐落地"
   回答"蒸什么 + 全流程": 把 SFT + 对齐 都蒸馏化
   dSFT (示范数据) + AIF (GPT-4 打分) + dDPO
   7B 蒸馏模型在 MT-Bench 中高于 Llama 2 Chat 70B，展示了利用教师反馈进行对齐的路线。

三者递进:
  技术 (DistilBERT) → 数据 (Self-Instruct) → 对齐 (Zephyr)
  从"有 teacher 权重"到"只有 API"的范式迁移
  从"压缩模型"到"传承对齐"的目标升级
```

---

## 六、README 自测题解答

### Q1: Response distillation 和普通 SFT 有什么区别？

```
表面看: 两者都是"拿 (输入, 输出) 对做监督学习", loss 都是交叉熵。
        从训练算法角度，几乎没区别。

核心区别在「数据来源 + 学到什么」:

  普通 SFT:
    - 数据来源: 人工标注 / 已有数据集 (如 SUPERNI)
    - 学的是: 人类写的"标准答案"
    - 天花板: 人工标注质量 + 数量 (贵、有限)

  Response distillation:
    - 数据来源: teacher 模型生成 (Self-Instruct 自举 / teacher 直接答)
    - 学的是: teacher 的"输出分布"(不只 hard label, 还可拿 soft label)
    - 天花板与 teacher、生成策略和验证质量相关；数据可扩展但并非无限或无成本

一句话:
  Response distillation = 用 teacher 输出替代人工标注的 SFT。
  训练流程一样, 但数据从"人工"换成"模型生成",
  可扩大语料规模，同时引入生成、筛选和验证成本。

进阶区别 (带 soft label 时):
  纯 SFT 学 hard target；其信息量取决于词表、序列和条件分布，不是固定 1 bit；
  Response distillation 可以学 teacher 的 soft label (logits 分布),
  携带"类间关系"的 dark knowledge, 比人工标注信息量大。
  (这是 DistilBERT L_ce 和普通 SFT 的本质差异)
```

### Q2: Feature distillation 为什么要加 projection layer？

```
问题根源: teacher 和 student 的 hidden state 维度通常不同。

  例: teacher (BERT-base) hidden = 768d
      student (更小的模型) hidden = 384d

  要对齐它们 (算距离/相似度), 必须先映射到同一空间。

不加 projection 会怎样?
  → 维度不匹配时不能直接计算逐坐标距离 (768 vs 384)
  → 或者强行要求 student 维度 = teacher 维度
    (但这限制了 student 的压缩空间, 不能砍宽度)

projection layer 的作用:
  加一个可学习的线性层 W: R^student_dim → R^teacher_dim

    对齐目标: W · h_student  ≈  h_teacher
              (projected)      (teacher)

  W 随 student 一起训练, 学一个"最佳映射"。
  对齐的是"投影后的 student 表示"和"teacher 表示"的方向/距离。

为什么用投影而非强制等维:
  - 解耦 student 架构和 teacher 架构 (student 可以任意窄)
  - 投影层参数少, 开销小
  - 投影本身可学, 自动找到两个空间的最优对齐

DistilBERT 的特例 (为什么它不用 projection):
  DistilBERT 故意保持 hidden size = 768 (和 BERT 相同), 只砍层数
  → student/teacher 维度天然一致 → 直接算 cosine, 不需投影
  → 这是它"只减层数不减宽度"设计决策的一个副产品

后续工作 (TinyBERT 等):
  要同时砍层数 + 砍宽度 → 维度不同 → 可用 projection 对齐维度
```

### Q3: On-policy distillation 为什么可能更有效、但通常更贵？

```
固定示范主要覆盖示范者访问的前缀。学生采样还会进入自身造成的错误状态。
在这些状态查询教师可以增加纠错监督。实际收益取决于教师在错误状态的动作质量。
例如 Week 39 中，预览正文增加了继续读取次数，但三个未读主槽内的首选命中从 57 降到 53/144。

计算成本分为四项
  1. 学生生成的 token 数与刷新频率。
  2. 候选条数。Best-of-N 和 GRPO 可用多条采样，逐前缀 KL 也能在单条轨迹上计算。
  3. 反馈计算。规则验证、奖励模型和教师条件分布分别计费。
  4. 训练更新。有效监督位置数、词表覆盖范围和批量均会影响时间与内存。

在固定预算下，可先记录示范模型的结果，再增加在线反馈，按同一组题比较新增成功与损失。
原设想的先 SFT 再 GRPO 也可作为另一条实验路线，单列其奖励和采样开销。
```

---

## 七、与整体学习路径的衔接

Week 9–12 给出 CPT 基线，Week 13–17 研究偏好训练与组内奖励。Week 18 将示范压缩、合成数据和偏好对齐联系起来。Week 19–21 分别测试回答蒸馏、离线 KD 与单轮筛选、合成样本替代。后续 [Week 24](../../phase2/week24/README.md) 直接比较学生轨迹上的分布，[Week 38](../../phase3/week38/README.md) 继续区分规则目标、教师反馈和错读起点。

原有的同题教师与学生比较、CPT 与 DPO 的顺序组合可沿用这些对照。不同周采用的模型和评估集各有变化，跨周分数放在各自基线上解释。

---

## 八、待深入的问题（留给实战）

- [ ] response distillation 在垂域的效果：用 GPT-4 造领域指令 vs 人工标注，ROI 对比？
- [ ] 蒸馏数据的"多样性 vs 质量"在垂域的权衡（Self-Instruct 平台期出现在 16K，垂域是否类似？）
- [ ] 能否把 feature distillation（需要权重）和 response distillation（只需 API）结合？混合蒸馏策略。
- [ ] Zephyr 的 AIF 在垂域的可行性：GPT-4 对领域回答的打分可靠吗？（可能不如通用领域）
- [ ] on-policy distillation 在垂域 reasoning 的应用（逐词反馈与规则奖励如何分别用于医疗和法律任务）
