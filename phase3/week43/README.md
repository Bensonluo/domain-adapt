# Week 43 · AdaptStack 0.2.0rc1 复现记录

> 本地候选版本。模型、数据和工具版本的边界分别记录。尚未对外发布，也未收到独立复现结果。

### Day 1–2 · 最小复现

在仓库根目录准备 Python 3.12 和构建环境。构建时拷贝源码到独立目录，使构建缓存与训练记录分离。当前记录使用 setuptools 81.0.0、pip 26.1。以下命令为新建环境示例，每次使用新目录。

```bash
work=$(mktemp -d)
mkdir "$work/build"
cp -R phase2/adaptstack/{src,README.md,LICENSE,pyproject.toml} "$work/build/"
.venv/bin/python -m pip wheel --no-build-isolation --no-deps --no-index "$work/build" -w "$work/dist"
.venv/bin/python -m venv "$work/clean"
uv pip install --offline --python "$work/clean/bin/python" "$work"/dist/*.whl
"$work/clean/bin/python" -I phase3/week43/smoke.py
```

首次尝试受依赖缓存锁权限影响，未完成安装。复测使用可读写的本地离线缓存。解释器隔离模式下验证导入路径来自新环境，安装 0.2.0rc1 与 PyYAML 6.0.5。对医疗 SFT 的 180 条原始轨迹逐一重建终态，成功 15 次；独立生成 36 个新增任务的示范轨迹均能通过核验。[初次安装记录](../results/week43/install.json) 中耗时仅对应脚本内部核对，不含安装、导入和模型训练。没有离线依赖缓存时，在干净环境中用 pip 安装 wheel 并获取 PyYAML 即可。

### Day 3–4 · 模型、数据与许可

- [AdaptStack 源码许可](../../phase2/adaptstack/LICENSE)为 MIT。wheel 包含状态环境、采样与更新代码。周实验驱动、实验记录、Notebook 和报告随项目目录单独使用。
- 学生 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE) 标注 Apache 2.0，教师 [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) 标注 Qwen Research。模型文件、适配器和优化器状态均未打包。训练依赖本地权重和 Phase 2 适配器。使用者分别核对所需模型的条款。
- 任务数据由 [task.py](../../phase2/adaptstack/src/adaptstack/agent/task.py) 确定性生成，包含虚构站点、版本、区码和初检条件。无患者资料、临床建议或原始考试题。模型输入与评分真值分别构建。
- 完整实验在 M3 Max、64 GiB 统一内存上执行。MLX 0.31.2、mlx-lm 0.31.3、Transformers 5.7.0、NumPy 2.4.4。独立环境只验证轻量链路。模型前向的批量和精度可能影响边界决策，见 [Week 41](../week41/README.md)。

### Day 5 · 复现材料

[变更说明](../../phase2/adaptstack/CHANGELOG.md) · [轨迹诊断](../notebooks/trajectory_diagnosis.ipynb) · [多轮蒸馏](../notebooks/multiturn_opd.ipynb) · [路由与成本](../notebooks/routing_tradeoffs.ipynb) · [回放页](../demo/index.html)

复现差异可以通过 [项目问题列表](https://github.com/Bensonluo/domain-adapt/issues) 反馈。最有用的定位信息是软件版本、任务 ID、采样种子、第一处不同的动作和期望终态。当前未进行外部投稿、打标签或包发布。

**Notebook 复测**　旧虚拟环境的 Jupyter 启动脚本仍指向仓库迁移前的解释器位置。改用当前解释器执行 `python -m nbconvert`。补入教师分歧与目录轮换后，三本 Notebook 分别从新内核顺序执行，保留样本、计算与检查结果。离线 Chrome 下以 390 和 1366 像素宽度检查初始案例、条件筛选、空结果、交换、下一题、重置及成本图。

**联合复核**　Phase 3 的 20 项测试覆盖原始轨迹、干预、训练掩码与损失、恢复、路由和回归。开启本地 Metal 和已有 verl 库后，Phase 2 与 Phase 3 联合运行通过 94 项、13 个子测试，无跳过。Week 28 导入依赖时出现 SWIG 类型的弃用警告。30 个适配器的本地文件摘要与训练记录一致。

```bash
ADAPTSTACK_METAL=1 ADAPTSTACK_VERL=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=phase2/adaptstack/src:phase3:runs/adaptstack/verl-lib \
  .venv/bin/python -m pytest -q -rs phase2 phase3
```

**最终复测**　修正辅助可见性函数的读取边界后，再次从源码构建 wheel 并安装至另一个空环境。[独立运行记录](../results/week43/final.json) 中 180 条终态与原记录一致，36 条参考路径均通过。

- [x] w43-1　干净环境执行短链路
- [x] w43-2　模型、配置、数据与许可说明
- [x] w43-3　候选版说明和反馈入口

### 第二轮复核 · 从逐条记录重算报告

**发现与原因**　原三本 Notebook 有 14 个代码单元，部分展示直接使用汇总字段。汇总与原始记录若同时出错，仅比较最终分数很难定位。保留原有演示，补入以下计算。使用标准库和 NumPy 读取实验记录，执行无需模型权重。

| Notebook | 独立重建与交叉检查 |
|---|---|
| [轨迹诊断](../notebooks/trajectory_diagnosis.ipynb) | 重建 900 条终态与按题区间，重新筛选主动错读的 25 题，拆分初检补证和移除干扰。v2 对照首选、实际抽样和外部补查成本 |
| [多轮蒸馏](../notebooks/multiturn_opd.ipynb) | 区分训练与 FP32 复测。原有 928 个蒸馏批次中 448 个可用求导前向分布复算。v2 从训练日志检查更新版本、掩码和损失，从评测轨迹重算目录配对差及区间 |
| [路由与成本](../notebooks/routing_tradeoffs.ipynb) | 从首轮可见资料恢复触发条件，核对二次动作、额外尝试和得失，重算 36 题配对区间。补入四秒预算、指针变换与 60 道新请求 |

**执行复测**　每本 9 个代码单元，分别启动新内核顺序执行两次，两轮的执行序号和逐单元文本输出一致。独立运行环境中的 0.2.0rc1 仍能重建 180 条历史终态并通过 36 个生成案例。本轮沿用已安装的候选包。v2 任务生成器、模型复测脚本和结果保存在仓库的周目录与 [results/v2](../results/v2/)，未加入该 wheel。

**联合复测**　Phase 3 的 31 项测试覆盖两轮记录。与 Phase 2 联合运行通过 105 项测试和 13 个子测试，无跳过，Week 28 的 SWIG 导入仍有两项弃用警告。原有 164 份结果与 30 个适配器逐文件校验一致。第二轮 25 份适配器与各自训练摘要一致，共 636 次更新，保留集 18,000 条模型轨迹，另有 720 条补查对照。离线回放逐条检查第一轮 780 条和第二轮 3,600 条路径。Chrome 在 390 和 1366 像素宽度均可切换起点、训练方式与补查，未观察到页面溢出。

[运行命令](../README.md#运行与复核) · [第二轮复核用例](../tests/test_paired.py) · [原始检查](../tests/test_study.py)

## 复核记录 · 本地复现范围

**问题和原因**　已有发布包记录对应早期快照。

**调整**　在源仓库保留原包复测数据，补齐 [三组新实验和回放命令](../README.md#追加复测)。

**复测**　三份 Notebook 共 30 个代码单元各用独立内核执行两次，输出与归档一致。新增检查覆盖训练位置、采样动作、规则目标与逐条损失，逐条核对 1,872 条轮换与改路记录在回放中的展示。联合运行通过 106 项及 13 个子测试，未跳过。Week 28 导入仍有两项 SWIG 弃用警告。

## 工单复算 · v4

**发现与调整**　同案改写复用编号，直接累加会重复计算样本。三份 Notebook 按同一编号和读取历史匹配，以原版、单项改写、双改写和标点修正区分条件。原版动作和前几轮分析保留在原位置。仅复算归档时无需加载权重，Notebook 从仓库目录执行。

| Notebook | 代码单元 | 新复核内容 |
|---|---:|---|
| [轨迹诊断](../notebooks/trajectory_diagnosis.ipynb) | 13 | 还原 3B 查询，复核标题顺序上限、政策切换、两方意见与字面判异 |
| [多轮蒸馏](../notebooks/multiturn_opd.ipynb) | 12 | 逐种子比较实际首读、自然得失、普通和求导前向，单列 FP32 复训 |
| [路由与成本](../notebooks/routing_tradeoffs.ipynb) | 12 | 从逐步动作复算读取成本、无依据放行和误拒，比较规则与模型一致时的覆盖和正确数 |

**复测**　共 37 个代码单元，各用独立内核执行两次，输出与归档一致。Phase 2 与 Phase 3 联合运行通过 111 项及 13 个子测试，Week 28 仍有两项 SWIG 弃用警告。[新增检查](../tests/test_tickets.py) 从训练记录复算 272 次更新的目标与损失，验证输入可见范围、成对样本、动作和交互回放。17 份本地适配器与训练摘要逐一核对一致。复现步骤见[运行说明](../README.md#tickets-run)。
