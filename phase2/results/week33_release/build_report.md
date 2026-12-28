# 报告与示例复现

## 环境与入口

- 本地实验环境为 Apple Silicon M3 Max，统一内存 64 GiB，Python 3.12、MLX 0.31.2、mlx-lm 0.31.3、transformers 5.7.0。输入准备从 [Week 23](../../week23/README.md) 开始。教师运行在独立 vLLM Metal 环境，verl 的损失函数在 CPU 上计算。
- 初版三个示例曾以纯 Python 复核。当前 [SFT](../../adaptstack/notebooks/sft.ipynb) 和 [OPD](../../adaptstack/notebooks/opd.ipynb) 的计算单元仍只依赖标准库。[分析](../../adaptstack/notebooks/analysis.ipynb) 使用 NumPy 重现训练脚本的随机数生成与百分位数。回放页仍可用标准库构建。完整模型训练使用已有的本地模型环境。
- 报告构建使用 Matplotlib、pdfLaTeX、BibTeX、Latin Modern 与 booktabs。原有 nbconvert 启动文件保留了旧解释器路径，改为当前环境的模块入口运行。构建辅助文件写入本地运行目录。

```bash
.venv/bin/python -m pip install -e "./phase2/adaptstack[report]"
mkdir -p runs/adaptstack/notebooks
.venv/bin/python -m nbconvert --execute --to notebook --output-dir="$PWD/runs/adaptstack/notebooks" phase2/adaptstack/notebooks/*.ipynb
bash phase2/week33/run_week33.sh
```

## 核对结果

[技术报告](../../paper/main.pdf) 共 7 页。图 1 在构建时读取 Week 27 的 statistics 与 refresh 记录，同页左图按改善和退化分别计数，右图按相同种子连接三个刷新频率。逐页复核标题、图例、表格、引用与来源。正文涉及的论文、数据集和框架说明见[参考文献](../../paper/references.bib)。

三份示例分别从新 Jupyter 内核执行，保留结果和执行顺序。周测试也会逐个执行计算单元，使用独立命名空间。将监督量置零、删除一条未改变正误的预测、更改中间采样版本、扰动非首组损失、替换区间、同时增加前后总分、追加重复 ID，七个内存样例均触发对应检查。原始文件保持不变。

第 2 页汇总 66 组投影对照，第 3 页记录候选规则与刷新实验，第 4 页分析梯度与教师，第 5 页讨论压缩和奖励，第 6 页列出迁移与服务复测，第 7 页对照五种选项顺序。配对区间由同题差值抽样，独立复算覆盖 30 组方法与预算、20 组轨迹及教师、11 组跨域对照。另按相同种子直接配对在线与固定轨迹，复现第 3 页三个区间，并从 [Week 29](../week29_efficiency/tradeoffs.md) 逐题记录重算教师量化区间。

报告保留了无增益与退化结果，并区分首选字母评分、多步采样、服务联调和法律独立训练。当前版本仅为本地技术报告。
