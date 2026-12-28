# Week 25：在线教师服务与数值对齐

> 目标：将本地同前缀计算作为参照，定位独立服务引入的差异。
> 状态：本机 vLLM Metal 服务已验证，单条与合批均覆盖 174 个位置

### Day 1–2

用 Week 24 的短轨迹构造固定输入，包含结束符、长短样本和跨批次填充。

### Day 3–4

对照 vLLM 返回的 prompt logprob 与本地参考值，核查首位置、缺失值和温度。

### Day 5

逐位置比较概率误差与返回覆盖率，复测不同批量，整理可重放的请求和响应。

## 任务清单

- [x] w25-1 导出固定轨迹与参考值
- [x] w25-2 接入 vLLM 教师评分
- [x] w25-3 复测覆盖率与数值偏差

## 实验记录与复测

以 Week 24 的第 0、1、4、15 步为固定输入。四条回答分别长 4、96、21、53 个 token，含三条自然结束轨迹与一条达到上限的轨迹。MLX 和服务均使用 Qwen2.5-3B-Instruct，温度为 1。

| 每请求轨迹数 | 有效位置 | 对数概率 MAE | 最大绝对误差 |
|---|---|---|---|
| 1 | 174/174 | 0.04192 | 0.21290 |
| 4 | 174/174 | 0.03970 | 0.24865 |

首个生成位置容易与提示末位混淆。服务端 prompt_logprobs 在输入首位返回空值，位置 i 记录第 i 个 token 在此前前缀下的概率。本地 logits 相应取 i−1。直接传入 token ID 并逐条检查返回 ID，按实际长度切分。合批后平均误差略低但最大误差略高。覆盖完整与数值一致是两个独立问题，当前比较没有单独隔离精度和内核因素。

[逐位置误差](../results/week25_serving/parity.json) 中保留首尾位置。含原始 token 的请求与响应在本机 `runs/adaptstack/parity/`。

### 从采样词扩展到 Top-20

成功取回采样词的 logprob，仍可能遗漏蒸馏使用的高概率词。原因是服务返回的采样词可位于前 20 名之外。复测逐个请求同样的四条轨迹，按概率取前 20 项，并以相同位置的 MLX 全词表前向 KL 为参照。学生固定在 Week 23 检查点，比较截零前的部分和。

[174 个位置](../results/week25_serving/top20.json)中有 99 个位置的两组词集合完全一致，平均重合 19.53 项。服务端前 20 项的概率之和平均为 89.23%。本地截断和服务端截断的平均绝对误差分别为 0.10346、0.11792 nat。后者同时包含截断、入选词差异与数值变化。另按原请求逐条复算上表，两种批量的平均和最大误差均与首次记录一致。

## 执行

在独立 Python 3.12 环境 `runs/adaptstack/vllm-env` 安装 [vLLM Metal](https://github.com/vllm-project/vllm-metal) 0.36.0 与对应的 macOS arm64 vLLM 0.36.0+cpu 包。此处由 Metal 插件执行模型计算。服务环境使用 MLX 0.32.5、[mlx-lm 4cfc647](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052)，与训练环境分开。训练端沿用 Week 23 环境。先执行 `bash phase2/week25/serve.sh`，另开终端运行下列命令。Week 26 复用该服务。

```bash
bash phase2/week25/run_week25.sh
bash phase2/week25/run_week25.sh --top20
```

首次配置服务端可使用下列命令。两份发布包对应 Python 3.12 与 macOS 15 及以上的 Apple Silicon，单独指定 mlx-lm 的源码版本。

```bash
uv venv --python 3.12 runs/adaptstack/vllm-env
echo 'mlx-lm @ https://github.com/ml-explore/mlx-lm/archive/4cfc6478473b0668ede3eb0cc93f2a9181a15052.zip' > runs/adaptstack/metal-overrides.txt
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.0.0+g4cfc647 uv pip install \
  --python runs/adaptstack/vllm-env/bin/python --override runs/adaptstack/metal-overrides.txt \
  'https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0%2Bcpu-cp311-abi3-macosx_11_0_arm64.whl' \
  'https://github.com/vllm-project/vllm-metal/releases/download/v0.36.0/vllm_metal-0.36.0-cp312-cp312-macosx_15_0_arm64.whl'
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week25/validate_week25.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week25/validate_week25.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week25/tests -v
```

## 交付物

- `adaptstack/src/adaptstack/inference/vllm_deploy/runner.py`
- `results/week25_serving/parity.json`
- `results/week25_serving/top20.json`
- `week25/serve.sh`

## 自测题

1. 首个回答 token 对应哪个前缀？
2. Top-K 未覆盖采样 token 时可计算什么？
3. 如何区分精度与模板差异？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
