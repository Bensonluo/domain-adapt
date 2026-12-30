# Phase 3：多轮任务与后训练系统

> Week 35–44 | 10 周实验及本地复现材料已完成 · AdaptStack 0.2.0rc1

[离线回放](demo/index.html) · [技术报告增补](paper/addendum.pdf) · [训练、推理与回归设计](week44/README.md) · [30 分钟分享](week44/talk.md) · [技术文章](week44/articles.md) · [运行与复核](#运行与复核)

## 规则能查对编号，换成顾客的说法呢？

[工单回放](demo/index.html#tickets) · [任务与规则](week37/README.md) · [17 次训练](week38/README.md) · [政策与双来源复测](week39/README.md) · [结果](results/v4/audit.json)

12 项模拟业务政策，每项 8 件，覆盖同单多件、口语指代、政策例外和冲突记录。熟悉词表的规则完成 88/96。只改顾客说法完成 50 件，只改跟进完成 25 件，两处都改完成 10 件。3B 双改写完成 32 件，统一标点后完成 31 件。只换政策时，48 个案例里只在一个案例的两版政策下都判对。下文保留原查档实验的满分结果与逐次修改依据。

## 同一个目录，换一个请求会怎样？

第一轮的规则能完成 100/100。更有解释力的发现是，遮住请求也能完成最初的 396 题。候选里重复次数最多的站点和版本正好就是目标。第二轮把每份目录配成四种请求，加入重试、更正指针、同值异源和无法核实的记录。保留集上，固定查 A 完成 18/72，按请求执行的规则完成 72/72。

[第二轮任务](week35/registry.py) · [逐条样本](results/v2/test.jsonl) · [训练对照](week38/README.md) · [按目录配对统计](results/v2/summary.json) · [离线比较](demo/index.html#paired)

同一个示范学生，72 题各抽样两次，自然完成 80/144。先指定读对，学生完成 100/144。指定先读错误槽位，保留返回的正文或超时，学生自主续写合计完成 0/432。由[外部流程补查一次](week42/README.md)，指定错读后完成 237/432。自然运行仅触发 10 次，多完成 4 次。

八组训练各做三次。固定轨迹与在线刷新都只在 1,296 次指定错读中完成 7 次。加入纠错示范后，相对示范起点，指定错读后的成功率提高 3.63 个百分点，自然运行却降低 24.07 个百分点。把两个结果放到一起，才能判断新的训练方式有没有改善整条流程。详见 [Week 38](week38/README.md)。

## 第一轮 · 从一次超时开始

站 556 v4 的初检超时。学生第一次拒答，学会用工具后又读成了旧版。只改首次读取的文档，学生就能自己给出正确引用。沿着 [dev-028 的六条路径](week44/README.md)可以看到，在哪一步提供什么信息，会改变后续的决定。

| 问题 | 观察 | 可执行 Notebook |
|---|---|---|
| 能从哪里恢复？ | 180 次尝试中，强制首次读对新增 46 次成功，也损失 11 次。损失全部出现在初检已有目标正文的任务上。 | [轨迹诊断](notebooks/trajectory_diagnosis.ipynb) |
| 为什么蒸馏后会提前结束？ | 3B 教师在缺证决策上给停止动作约 92% 的概率。保留集批量 8 时，多轮示范、完整动作与每轮决策组分别完成 24、14、12 题。 | [多轮 OPD](notebooks/multiturn_opd.ipynb) |
| 有限预算如何分配？ | 单请求重试使成功数从 23/100 升至 40/100，隔离 P95 从 0.340 升至 0.626 秒。另测首次读取校正，在 36 道新增任务上由 10 题升至 26 题。 | [路由与回归](notebooks/routing_tradeoffs.ipynb) |

以上为合成资料库、结构化动作空间的本地实验。训练表和路由表使用不同批量，基线差异见 [Week 41](week41/README.md)。目录校正依赖公开且唯一的站点与版本。**补测的规则基线**利用固定字段格式，在 100 题上全部成功，额外读取 66 次，未调用模型。这个对照说明了哪些工作可交给确定性流程，也界定了多轮训练实验的适用范围。详见 [Week 42](week42/README.md)。原始轨迹、训练日志、精度与隔离复测分别保存在 [results](results/) 下。

## 总览

Phase 2 研究教师反馈能否改变学生的回答。Phase 3 追踪这种改变能否帮助模型在工具调用出错、检索结果不全时恢复任务。

首个场景为合成资料库中的证据核对。模型根据请求检索文档、核对版本并提交带引用的记录。评分器检查最终字段、出处、版本及缺证时的处理。工具在本地模拟，保留不同的有效调用顺序。模型沿用前期医疗适配器，评测使用虚构站点和归档区，不涉及真实诊疗。

周次为建议顺序。Week 35–38 先定位错误，随后按瓶颈决定投入。教师经常误导学生时优先做 Week 39，采样等待时间较长时优先做 Week 40，时延或调用成本较高时优先做 Week 41。复测、发布准备与技术写作随实验进展安排。

## 分周计划

| 周 | 主题 | 交付物 |
|---|---|---|
| [Week 35](week35/README.md) | 领域任务与可执行评测 | 任务样本、工具接口、终态评分测试 |
| [Week 36](week36/README.md) | 多轮基线与可靠性 | 逐步轨迹、任务分数与复测分布 |
| [Week 37](week37/README.md) | 轨迹诊断与评估校准 | 反事实回放与评分分歧记录 |
| [Week 38](week38/README.md) | 多轮 OPD 与错误恢复 | 错误恢复对照和轨迹样例 |
| [Week 39](week39/README.md) | 教师选择与自蒸馏 | 教师选择与额外信息消融 |
| [Week 40](week40/README.md) | 训练推理协同与吞吐 | 同步与异步性能记录、恢复结果 |
| [Week 41](week41/README.md) | 推理预算与模型路由 | 质量与成本曲线、路由案例 |
| [Week 42](week42/README.md) | 应用验证与回归复测 | 复现脚本、修复差异与回归报告 |
| [Week 43](week43/README.md) | AdaptStack v0.2 与外部复现准备 | v0.2 候选版本、复现记录与变更说明 |
| [Week 44](week44/README.md) | 方法复盘与技术分享 | 技术档案、报告增补与后续问题 |

## Month 9：多轮任务与可验证反馈

<a id="w35"></a>
### Week 35：领域任务与可执行评测

> 目标：从单题准确率走向有状态的任务完成率

#### 任务清单

- [x] w35-1　Day 1–2　从 Phase 2 选一个知识查证失败案例，构造合成资料库、检索工具与可核对的记录。
- [x] w35-2　Day 3–4　定义输入、证据出处、预期状态和允许的替代路径，按来源拆分开发与保留集。
- [x] w35-3　Day 5　重放成功、误引、证据不足三类轨迹，核对评分器能否区分。

**交付物**　任务样本、工具接口、终态评分测试

**自测题**　答案相同但引用错误时如何评分？

---

<a id="w36"></a>
### Week 36：多轮基线与可靠性

> 目标：比较 SFT、OPD 和带检索流程在同一任务上的可靠性

#### 任务清单

- [x] w36-1　Day 1–2　固定工具版本、生成预算和调用次数，记录基座模型与适配模型的轨迹。
- [x] w36-2　Day 3–4　区分证据未检出、工具参数错误、引用错误与停止过早。
- [x] w36-3　Day 5　同题重复运行，比较一次成功率、连续成功率和每次成功的调用成本。

**交付物**　逐步轨迹、任务分数与复测分布

**自测题**　何时单次成功会掩盖不稳定性？

---

<a id="w37"></a>
### Week 37：轨迹诊断与评估校准

> 目标：定位最早改变任务结果的决策

#### 任务清单

- [x] w37-1　Day 1–2　抽取失败与成功对照，重放到同一前缀。
- [x] w37-2　Day 3–4　替换一次检索或工具调用，再从该处继续采样，观察最终状态。
- [x] w37-3　Day 5　比较规则、模型评审与可获得的人工复核，保留分歧和样本覆盖。

**交付物**　反事实回放与评分分歧记录

**自测题**　如何区分上游检索错误和下游推理错误？

---

<a id="w38"></a>
### Week 38：多轮 OPD 与错误恢复

> 目标：检验每轮动作选择和后续字段上的监督如何影响错读恢复

#### 任务清单

- [x] w38-1　Day 1–2　复用 Week 37 失败类型，区分自然失败和人为注入的干扰。
- [x] w38-2　Day 3–4　比较全部动作字段与每轮首个动作 token 的监督，屏蔽工具返回和环境文本的损失。
- [x] w38-3　Day 5　按干扰类型复测恢复率、额外步数和正常任务退化。

**交付物**　错误恢复对照和轨迹样例

**自测题**　哪部分梯度对应学生能够控制的动作？

---

## Month 10：教师信号、系统效率与应用验证

<a id="w39"></a>
### Week 39：教师选择与自蒸馏

> 目标：分别衡量教师检查点和额外上下文对学生决策的影响

#### 任务清单

- [x] w39-1　Day 1–2　以外部教师为参照。构造同模型可见额外证据的教师，学生保持原始输入。
- [x] w39-2　Day 3–4　对比额外证据、外部教师和无额外监督，隔离评测答案。
- [x] w39-3　Day 5　按分歧题统计首选动作与实际完成情况，分析不同教师的有效信息能否互补。

**交付物**　教师选择与额外信息消融

**自测题**　教师移除后能否独立完成新任务？

---

<a id="w40"></a>
### Week 40：训练推理协同与吞吐

> 目标：判断异步采样能否改善单位时间的任务表现

#### 任务清单

- [x] w40-1　Day 1–2　从 Week 26 的同步路径采集耗时分布与资源利用率。
- [x] w40-2　Day 3–4　改变队列深度，记录策略版本差、无效样本和教师等待。
- [x] w40-3　Day 5　比较固定预算下的任务成功率与尾延迟，复测中断恢复。

**交付物**　同步与异步性能记录、恢复结果

**自测题**　吞吐提高时有效训练样本是否增加？

---

<a id="w41"></a>
### Week 41：推理预算与模型路由

> 目标：比较小模型重试、检索和转交强模型的代价

#### 任务清单

- [x] w41-1　Day 1–2　按错误类型建立固定小模型与固定强模型基线。
- [x] w41-2　Day 3–4　在开发集调整停止、重试与升级条件，记录每条路径的调用成本。
- [x] w41-3　Day 5　用保留集比较质量、覆盖率和 P95 延迟，检查困难任务是否被系统性放弃。

**交付物**　质量与成本曲线、路由案例

**自测题**　固定预算下该追加一次检索还是一次生成？

---

<a id="w42"></a>
### Week 42：应用验证与回归复测

> 目标：验证一项真实改动能否稳定修复目标错误

#### 任务清单

- [x] w42-1　Day 1–2　从复现记录或实际反馈中选一个高频问题，固定回归样本。
- [x] w42-2　Day 3–4　分别评估调整数据、工具或模型中最小的一项改动。
- [x] w42-3　Day 5　回放旧任务和新增任务，记录改善、退化与恢复方案。

**交付物**　复现脚本、修复差异与回归报告

**自测题**　新策略对哪些旧样本产生副作用？

---

## Month 11 起：迭代与技术分享

<a id="w43"></a>
### Week 43：AdaptStack v0.2 与外部复现准备

> 目标：整理能够独立运行和复核的版本

#### 任务清单

- [x] w43-1　Day 1–2　从干净环境复跑一条短链路，记录实际依赖与资源。
- [x] w43-2　Day 3–4　整理模型、数据、配置和工具版本，核对许可、脱敏与复现说明。
- [x] w43-3　Day 5　准备版本说明和反馈入口，按实际情况记录外部复现与发布进度。

**交付物**　v0.2 候选版本、复现记录与变更说明

**自测题**　哪些差异来自环境和模型版本？

---

<a id="w44"></a>
### Week 44：方法复盘与技术分享

> 目标：用完整案例呈现从单题训练到多轮系统的取舍

#### 任务清单

- [x] w44-1　Day 1–2　用同一案例串联错误发现、假设、干预和复测。
- [x] w44-2　Day 3–4　整理训练、推理和版本回归三套系统设计，标注实测与估算。
- [x] w44-3　Day 5　更新 30 分钟分享、技术文章及报告附录，根据仍有争议的结果选择下一步。

**交付物**　技术档案、报告增补与后续问题

**自测题**　哪条证据改变了原来的工程决策？

---

## 方法参考

- [τ-bench](https://arxiv.org/abs/2406.12045) 提供工具交互和任务终态评测的设计参考。
- [多轮智能体评估实践](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) 讨论如何区分轨迹、任务结果与评分器误差。
- [PivotOPD](https://arxiv.org/abs/2609.40285) 提出围绕关键错误和后续恢复进行多轮蒸馏，适合作为 Week 38 的对照思路。
- [verl 异步训练文档](https://verl.readthedocs.io/en/latest/advance/fully_async.html) 用于核对具体版本的采样和训练接口。

## 运行与复核

以下命令从仓库根目录执行。直接打开 [index.html](demo/index.html) 可离线对照第一轮开发集 60 题的 13 种路径和第二轮保留集 72 条请求的五种起点。页面读取已保存的实验数据，无需启动服务。技术报告可以用 `pdflatex` 从 [addendum.tex](paper/addendum.tex) 单独编译。

### 只读取已保存结果

使用 Python 3.12、NumPy、PyYAML 与 pytest，从任务定义重建终态，复算配对差值、掩码、已保存的求导前向 KL、队列恢复、分流和目录轮换。三个 Notebook 使用标准库和 NumPy 读取、复算结果，执行命令另需 Jupyter、nbconvert 和 Python 内核。输出写入独立目录，保留原来的执行结果。

```bash
PYTHONPATH=phase2/adaptstack/src:phase3 .venv/bin/python -m pytest -q phase3/tests
.venv/bin/python -m nbconvert --execute --to notebook --output-dir="$(mktemp -d)" phase3/notebooks/*.ipynb
```

[Week 43](week43/README.md) 给出独立安装候选包和复核 180 条轨迹的最短路径。默认测试复核日志及其对应关系，不重新执行模型训练。包含可选 Metal、verl 的跨阶段联合测试使用 [Week 26](../phase2/week26/README.md) 的本地依赖。

### 从模型重跑

模型目录为 `models/adaptstack/Qwen2.5-1.5B-Instruct` 与 `models/adaptstack/Qwen2.5-3B-Instruct`。使用 [Week 23](../phase2/week23/README.md) 与 [Week 24](../phase2/week24/README.md) 的原始适配器。配置和位置见 [policy.py](../phase2/adaptstack/src/adaptstack/agent/policy.py)。程序按 Phase 2 存档核对两份适配器。权重、优化器与运行缓存单独存放。完整复跑需要 MLX 与本地模型，软件版本见 [Week 43](week43/README.md)。未准备权重时，可直接运行上面的复核命令。

以下各组依次执行。子 shell 使用新的结果和检查点目录，路径在开始时打印。JSON 和 JSONL 以新建方式写入，同名结果会保留。两次队列实验使用不同快照目录，复测时保持设备空闲。首轮历史计时曾与其他任务共享硬件，顺序重跑可比较动作和质量，时长随设备负载变化。

```bash
(
  set -e
  work=$(mktemp -d)
  echo "$work"
  export PYTHONPATH=phase2/adaptstack/src:phase3 HF_HUB_OFFLINE=1
  export P3_OUT="$work/results" P3_CACHE="$work/cache"
  mkdir -p "$P3_CACHE"
  py=.venv/bin/python
  "$py" phase3/study.py 35
  "$py" phase3/week35/examples.py
  "$py" phase3/study.py 36
  "$py" phase3/week37/diagnose.py
  "$py" phase3/week38/train.py warm
  "$py" phase3/week38/train.py full gate self selfplus externalplus defer
  "$py" phase3/week39/numerics.py
  "$py" phase3/week39/retest.py
  "$py" phase3/week39/control.py
  "$py" phase3/week39/fixed.py
  "$py" phase3/week39/teacher_size.py
  "$py" phase3/week39/paired.py
  "$py" phase3/analysis.py
  "$py" phase3/week40/queue_run.py
  P3_OUT="$work/results/isolated" "$py" phase3/week40/queue_run.py
  "$py" phase3/week41/routes.py
  "$py" phase3/week41/latency.py
  "$py" phase3/week41/batching.py
  "$py" phase3/week42/regression.py
  "$py" phase3/week42/direct.py
  "$py" phase3/week42/rotation.py
)
```

[统计程序](analysis.py) 以任务和采样种子配对。训练日志中初版仅保留采样与教师分布，后续增加求导前向的学生分布和跳过更新标志。[更新核对](results/week39/updates.json) 区分循环次数与执行次数。[首轮队列](results/week40/) 和 [隔离复测](results/isolated/week40/) 分开记录。周次明细保留各轮所用配置、原始样本、修正原因和复测差异。


### 第二轮与第一轮追加复测

[第一轮复算](week37/verify.py)直接读取存档，包括 2,040 条追加探查记录。第二轮实验的训练、评测和分目录统计依次运行。下列子进程在新目录写入结果，保留仓库原始文件。已有模型及 Phase 2 的 SFT 适配器用于训练，结果目录无需预置 v1 日志。

```bash
export PYTHONPATH=phase2/adaptstack/src:phase3 HF_HUB_OFFLINE=1
.venv/bin/python phase3/week37/verify.py
(
  set -e
  work=$(mktemp -d)
  echo "$work"
  export P3_OUT="$work/results" P3_CACHE="$work/cache"
  py=.venv/bin/python
  "$py" phase3/week35/registry.py
  "$py" phase3/week38/paired.py
  "$py" phase3/week39/probe.py
  "$py" phase3/week38/paired.py fixed online decision raw preview natural forward repair
  "$py" phase3/week37/check_cache.py
  "$py" phase3/week37/check_cache.py --fp32
  "$py" phase3/week37/paired_eval.py
  "$py" phase3/week42/recover.py
  "$py" phase3/week38/results.py
)
```

第一轮已有权重的诊断脚本以新目录为参数。复测使用默认本地缓存中的 v1 检查点。队列、路由与指针复测同时需要旧记录与第二轮权重，以下独立复制所需输入。队列计时与其他模型任务分开运行。

```bash
(
  set -e
  export PYTHONPATH=phase2/adaptstack/src:phase3 HF_HUB_OFFLINE=1
  py=.venv/bin/python
  work=$(mktemp -d)
  echo "$work"
  "$py" phase3/week37/prefix.py "$work/review"
  "$py" phase3/week39/query.py "$work/review"
  "$py" phase3/week39/order.py "$work/review"
  "$py" phase3/week37/verify.py "$work/review"
  export P3_OUT="$work/results" P3_CACHE="$work/cache"
  mkdir -p "$P3_OUT" "$P3_CACHE"
  cp -R phase3/results/week41 "$P3_OUT/"
  cp runs/adaptstack/p3/{demo-123,v2-warm,v2-fixed-123,v2-online-123}.safetensors "$P3_CACHE/"
  "$py" phase3/week40/repeat.py
  "$py" phase3/week41/retry.py
  "$py" phase3/week42/sensitivity.py
)
```

第一轮原始结果、第一轮追加探查和第二轮实验分别位于各周结果目录、[review](results/review/) 和 [v2](results/v2/)。v2 下的 timing、routes 与 order.jsonl 沿用第一轮任务格式。routes 下的 fresh 记录另含 60 道新请求。第二轮配对任务按目录和槽位编号，模型提示不包含任务 ID。

## 追加复测

[Week 37 同题轮换](week37/README.md) · [Week 38 监督与错读比例](week38/README.md) · [Week 39 教师探针](week39/README.md) · [回放](demo/index.html#rotation) · [逐项复算](results/v3/audit.json)

只改展示顺序，三种轮换的成功数为 36、22、39，原序为 80/144。给教师预览正文后，指定错读时下一步命中由 3 增至 38/144，限定到三个未读主槽时由 57 降到 53。更常继续读与选对目标可以分开测量。在公开键唯一的条件下，规则直接解析可完成全部请求。保留模型续写并在调用前仅改写错读请求，80/144 提升到 88/144，读数 175→174。

以下使用已有 v2 示范权重和本地模型，每次写入独立目录。原训练结果与新增结果分别保存在 v2、v3。只需复算现有数据时，执行最后一行即可。

```bash
export PYTHONPATH=phase3:phase2/adaptstack/src HF_HUB_OFFLINE=1
(
  set -e
  work=$(mktemp -d)
  export P3_OUT="$work/results" P3_CACHE="$work/cache"
  mkdir -p "$P3_OUT" "$P3_CACHE"
  cp -R phase3/results/v2 "$P3_OUT/"
  cp runs/adaptstack/p3/v2-warm.safetensors "$P3_CACHE/"
  .venv/bin/python -m week37.counterfactual
  .venv/bin/python -c 'from week39.probe import run; run(True)'
  .venv/bin/python -m week38.paired rule_ce uniform dose10
  .venv/bin/python -m week37.paired_eval {rule_ce,uniform,dose10}-{123,456,789}
  .venv/bin/python -m week39.paired_audit
)
.venv/bin/python -m pytest -q phase3/tests/test_paired.py
```

<a id="tickets-run"></a>

## 工单复现 · v4

从仓库根目录运行。归档复算使用现有 JSONL，只在汇总文件缺失时新建。重跑实验需要本地 Qwen2.5 1.5B 与 3B Instruct、MLX 和 Metal。训练与评测使用新目录，保留原始归档。

```bash
export PYTHONPATH=phase3:phase2/adaptstack/src HF_HUB_OFFLINE=1
.venv/bin/python -m week39.ticket_audit
.venv/bin/python -m pytest -q phase3/tests/test_tickets.py
.venv/bin/python phase3/demo/build.py

(
  set -e
  work=$(mktemp -d)
  export P3_OUT="$work/results" P3_CACHE="$work/cache"
  .venv/bin/python -m week37.tickets
  .venv/bin/python -m week37.fresh
  for run in train fresh factorial checks independent normalized matched precision retrain
  do
    .venv/bin/python -m week38.ticket_opd "$run"
  done
  .venv/bin/python -m week39.ticket_audit
  echo "$work"
)
```

每个模型目录的 test、fresh 分别保存原版与同案改写。main 记录按工单 ID 和已读顺序查表，空串为首读决策，1、2 为只读一件，12、21 为两种补查顺序。原生精度主组枚举所有前缀，FP32 复测和单项改写只保留自然路径。A/B/C/D 依次为办理、不予办理、补充信息和人工核查，R 为改查另一件。规则只读公开字段，评分时才核对目标与动作。部分旧实验也使用 fresh 作为文件名，v4 中的 fresh 专指同一工单改写。
