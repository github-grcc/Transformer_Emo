# Transformer 文本情感二分类

本项目对应翻转课堂任务二：用 PyTorch 实现文本预处理、自注意力特征提取和全连接二分类，
比较全连接网络、CNN 与 Transformer，并展示注意力热力图。

**确定方案：不使用 BERT 或预训练词向量；三个模型从零训练。**
**自注意力不能只调现成库。** 课程允许手写单头自注意力或逐行拆解官方 API；本组选择手写方案。可以用 PyTorch 的 `Linear`、矩阵乘法、`softmax` 等基础算子，但必须自己实现并注释 Q/K/V 投影、缩放点积、PAD 掩码、归一化和 V 的加权求和，不能用一次 `MultiheadAttention` 调用代替。架构细节见 workflow §4.3。

- [使用说明](docs/使用说明.md)：Windows/Linux 环境配置、常用命令和排错。
- [实现流程与架构规格](workflow.md)：三模型结构、接口、实验协议和分工。
- [课程要求](refs/翻转课堂2.md)：提交和展示要求。
- [正式实验数据包](dataset/processed/emotion_binary_dedup_v1.zip) · [冻结清单](dataset/reports/emotion_binary_dedup_v1.json) · [去重前的映射审计](dataset/reports/data_report.md)。

## 队友解压后从这里开始

1. 进入解压后的 `Transformer_Emo` 目录（与本 README 同级）。在 Python 3.14 下运行 `python -m unittest discover -s src/data_map -v`；数据测试只用标准库，不用联网，也不用装 PyTorch。系统命令名为 `python3` 时用它替换 `python`。
2. 正式实验直接读取 `dataset/processed/emotion_binary_dedup_v1/` 中的三个 JSONL，无需再解压内层数据包或重新下载。`raw/emotion/` 是原始版，`processed/emotion_binary/` 是去重前映射版，两者留作复核，不作为模型输入。
3. 安装训练额外依赖后运行 `python -m unittest discover -s src -v`，再按“训练、评估与推理”一节跑三个模型。当前算法代码、训练入口、评估、推理和注意力可视化均已实现。

## 当前进度

| 模块 | 状态 |
|---|---|
| uv / Python 3.14 环境与数据处理依赖 | 已完成；已验证 CPython 3.14.10 |
| 训练依赖（CPU PyTorch 2.9.1 + matplotlib） | 已完成；三种子验证 |
| 原始数据下载、surprise 过滤、二分类映射 | 已实现并运行 |
| 数量、类别比例、重复与冲突审计 | 已实现并运行 |
| 实验用去重版本 | 已冻结并打包，三个模型使用同一版本 |
| 分词、词表、batch | 已实现；只从冻结版 train 建词表 |
| FC、CNN、Transformer | 已实现，统一 `logits [B,2]` 接口 |
| 训练、评估、checkpoint、推理与可视化 | 已实现；CPU 三种子已验证 |
| Tkinter 图形界面 | 已实现：单句推理、池化切换、注意力连接图/热力图、模型对比 |
| 3 seed 正式对比 | 已完成：seed 42 / 123 / 2026 |
| Transformer 池化消融 | 已完成：mean / max / attention |

`requirements.txt` 只包含数据处理依赖；训练额外依赖见 `requirements-train.txt`（CPU 版 PyTorch 2.9.1 + matplotlib），不会影响只做数据处理的环境。

## 模型方案

三模型共用同一数据、词表与分词规则，分别训练自己的 embedding 和模型参数。

| 模型 | 结构 | 句级特征维度 |
|---|---|---:|
| FC 基线 | Embedding → masked mean → Linear(64,64) → ReLU → Dropout → Linear(64,2) | 64，MLP 前 |
| TextCNN | Embedding → kernel=3/4/5 的 Conv1d，各 32 通道 → ReLU → masked max → 拼接 → Dropout → Linear(96,2) | 96 |
| Transformer | Embedding + 位置编码 → 1 层单头 Encoder → masked mean → Dropout → Linear(64,2) | 64 |

统一输出 logits `[B,2]`，类别为 `0=Negative`、`1=Positive`。
CNN 的 padding/短句处理、Transformer mask、训练配置及公平对比规则见 [workflow.md](workflow.md)。
这些是统一起点配置；本机 CPU 三种子结果见下文。

## 数据集与当前统计

使用 [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) 的 `split` 配置，
固定 revision 为 `cab853a1dbdf4c42c2b3ef2173804746df8825fe`。
来源配置保存在 [source.json](src/data_map/source.json)。

| 原始类别 | 原始编号 | 二分类处理 |
|---|---:|---|
| sadness / anger / fear | 0 / 3 / 4 | Negative = 0 |
| joy / love | 1 / 2 | Positive = 1 |
| surprise | 5 | 排除 |

选择该数据集是因为文本短、已有官方划分，适合比较三种轻量模型。surprise 可能正面也可能负面，因此排除。原始 20,000 条中排除 719 条后，**去重前的映射版为 19,281 条**：

| 集合 | 原始 | 删除 surprise | 保留 | 占总量 | Negative | Positive | 正类占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 16,000 | 572 | 15,428 | 80.02% | 8,762 | 6,666 | 43.21% |
| validation | 2,000 | 81 | 1,919 | 9.95% | 1,037 | 882 | 45.96% |
| test | 2,000 | 66 | 1,934 | 10.03% | 1,080 | 854 | 44.16% |

数量和类别比例合理，无需为精确 8:1:1 重划，也不强制正负类 1:1。
这是从情绪类别派生的极性任务，不是数据集官方原生二分类标注。

### 交给组员的数据：emotion_binary_dedup_v1

以大小写折叠并合并空白后的文本为键，全局去重；优先保留 test，其次 validation，最后 train，同集合保留原行号最小者。没有重划、改写原文或改变标签。映射版有 16 组跨集合重复，冻结版在此规则下集合内、跨集合重复均为 0；不排除语义近似句。

| 文件（JSONL） | 去重删除 | 最终条数 | Negative | Positive | 用途 |
|---|---:|---:|---:|---:|---|
| train.jsonl | 38 | 15,390 | 8,751 | 6,639 | 建词表、训练 |
| validation.jsonl | 4 | 1,915 | 1,036 | 879 | 选配置与 checkpoint |
| test.jsonl | 0 | 1,934 | 1,080 | 854 | 模型冻结后评估 |

**最终共 19,239 条。** 直接使用 `dataset/processed/emotion_binary_dedup_v1/`，或解压上面的 ZIP（内含相同的三个文件和校验清单）。每行一个 JSON 对象，模型输入只取 `text`，监督目标取整数 `label`；其余字段仅用于回溯，不作为输入。读取不依赖 PyTorch：

```python
import json
from pathlib import Path

data = Path("dataset/processed/emotion_binary_dedup_v1")  # 也可指向解压目录
with (data / "train.jsonl").open(encoding="utf-8") as f:
    train = [json.loads(line) for line in f]
texts = [r["text"] for r in train]
labels = [r["label"] for r in train]  # 0=Negative, 1=Positive
```

## 环境初始化

先安装 [uv](https://docs.astral.sh/uv/)，在仓库根目录执行：

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python"
uv venv --python 3.14 .venv
uv pip sync --python .venv/bin/python requirements.txt
.venv/bin/python --version
```

可选 `source .venv/bin/activate` 激活环境；下面命令使用显式解释器路径，无需激活。
已存在可用 `.venv` 时直接同步依赖，不必重复创建。
`requirements.in` 声明直接依赖，`requirements.txt` 固定直接和间接依赖版本。

训练额外依赖（CPU 版 PyTorch 2.9.1 + matplotlib，已验证 Python 3.14）：

```bash
uv pip install --python .venv/bin/python -r requirements-train.txt \
  --index-strategy unsafe-best-match
.venv/bin/python -m unittest discover -s src -v
```

有 CUDA 的机器可先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应版本，再单独安装 `matplotlib`；训练入口默认 `auto`，没有 GPU 时自动回退 CPU。

需要更新数据处理依赖时：

```bash
uv pip compile requirements.in --python .venv/bin/python --output-file requirements.txt
uv pip sync --python .venv/bin/python requirements.txt
uv pip check --python .venv/bin/python
```

## 运行现有数据流程

```bash
# 首次联网下载固定版本的官方 split，生成数据和报告。
.venv/bin/python -m src.data_map.prepare

# 已有原始 JSONL 和 manifest 时，离线校验并重建。
.venv/bin/python -m src.data_map.prepare --offline

# 上面两种 prepare 方式任选一种；再从映射版离线生成冻结数据、清单和 ZIP。
.venv/bin/python -m src.data_map.freeze

# 数据逻辑测试，不访问网络。
.venv/bin/python -m unittest discover -s src/data_map -v
```

- `--output-dir /absolute/path`：选择另一输出目录，适合独立实验。
- `--revision COMMIT`：显式覆盖来源版本，报告记录实际 commit；不能与 `--offline` 同用。
- 离线重建会核对原始文件 SHA-256 和固定源版本；损坏的原始数据会被拒绝。
- 同目录重跑会重新生成同名输出；不要手工编辑生成文件。
- `prepare` 生成保留重复的映射版；`freeze` 校验输入版本与哈希后另行去重，不覆盖映射版。两步均不分词、不建词表、不重采样。
- 未知标签、空文本、原始样本数量或 schema 异常会报错停止。

已完成验证：数据单元测试、逐样本映射及 split/顺序核对、离线重建哈希一致性、
原始文件篡改检测，以及依赖兼容性检查。

## 训练、评估与推理

```bash
# 1. 建词表并输出长度、UNK、截断统计；训练入口也会自动复用/重建。
.venv/bin/python -m src.data_map.build_vocab

# 2. 训练三个模型。默认 seed=42、CPU 8 线程、最多 10 epoch，
#    验证 Macro-F1 连续 3 轮不升则早停。
.venv/bin/python -m src.train --model fc --device cpu
.venv/bin/python -m src.train --model cnn --device cpu
.venv/bin/python -m src.train --model transformer --device cpu

# 3. 评估 checkpoint，保存指标和逐样本预测。
.venv/bin/python -m src.evaluate --checkpoint artifacts/transformer_seed42.pt --device cpu

# 4. 命令行或交互推理。
.venv/bin/python -m src.predict --checkpoint artifacts/transformer_seed42.pt \
  --text "i feel happy and full of hope" --text "i am not happy at all"

# 5. 生成 test 集正类、负类和误判/含否定词样本的注意力热力图。
.venv/bin/python -m src.visualize_attention \
  --checkpoint artifacts/transformer_seed42.pt --device cpu
```

- 词表、文本统计和 checkpoint 写入 `artifacts/`；指标、历史、逐样本预测和热力图写入 `results/<model>/seed<seed>/`。
- 分词保留标点和否定词，不做停用词/词干处理；标点附着会增加词形稀疏性，报告中需说明这一局限。
- checkpoint 内含词表、分词规则、标签映射、数据哈希、种子、最佳 epoch 和验证指标，推理不会重新建词表。
- `--seed 123`、`--max-epochs`、`--batch-size`、`--learning-rate`、`--num-threads` 可用于复现实验。
- train 入口自动在最佳验证 checkpoint 上评估一次 test；`evaluate` 可重复评估其他 split 或机器。
- 单元测试覆盖动态 padding、CNN 短句/无效窗口、Transformer PAD key、attention 行和、三模型 PAD 不变性、checkpoint 加载前后预测一致性。
- 图形界面：`.venv/bin/python -m src.gui`，支持输入句子选模型、切换 Transformer 池化、查看概率、切换自注意力连接图/热力图、对比三个模型及池化变体指标。

### 三种子正式结果（seed 42 / 123 / 2026）

在本机 AMD Ryzen 7 6800HS、CPU 8 线程、`torch 2.9.1+cpu`、batch 64 下训练；
表中是验证集选模后的 test 指标，数值为三个 seed 的 **均值 ± 样本标准差（n=3）**。

| 模型 | Accuracy | Macro-F1 | Negative F1 | Positive F1 | 训练耗时（秒） | 总参数量 |
|---|---:|---:|---:|---:|---:|---:|
| FC | 0.9607 ± 0.0041 | 0.9602 ± 0.0041 | 0.9646 ± 0.0037 | 0.9559 ± 0.0047 | 5.92 ± 0.75 | 644,290 |
| CNN | 0.9895 ± 0.0020 | 0.9893 ± 0.0020 | 0.9906 ± 0.0018 | 0.9882 ± 0.0022 | 15.19 ± 4.59 | 664,866 |
| Transformer | 0.9700 ± 0.0056 | 0.9697 ± 0.0056 | 0.9730 ± 0.0054 | 0.9663 ± 0.0057 | 20.10 ± 0.13 | 673,602 |

三个模型都明显高于多数类基线 0.5584；本机 CPU 上单次训练均远低于 10 分钟。
训练计时从首个训练 batch 到最后一轮验证结束，包含逐 epoch 验证，不含 checkpoint 写盘和测试评估。
CNN 在三个 seed 上均高于 Transformer（Macro-F1 均值 0.9893 对 0.9697），结果按实测记录，不预设 Transformer 一定更优。
每个 seed 的完整指标、预测和训练历史在 `results/{model}/seed{seed}/`；三种子 transformer 的注意力图也保存在对应目录。

### Transformer 池化消融

保持 embedding、编码器、数据、训练协议不变，只替换句级池化方式：

| 池化方式 | Accuracy | Macro-F1 | 相对 mean 的 Macro-F1 |
|---|---:|---:|---:|
| mean（主方案） | 0.9700 ± 0.0056 | 0.9697 ± 0.0056 | — |
| max | 0.9759 ± 0.0051 | 0.9756 ± 0.0051 | +0.0059 |
| attention | 0.9741 ± 0.0060 | 0.9738 ± 0.0060 | +0.0041 |

- max 在三个 seed 上都优于 mean；attention 有两个 seed 优于 mean，但 seed 2026 变差；
- attention pooling 多 65 个参数（总参数量 673,667），max 与 mean 参数量相同；
- 三种池化仍都低于 CNN 的 Macro-F1 0.9893，说明差距不只来自池化；
- 主方案仍保留 mean pooling，以上仅作为消融，不参与正式模型选择。

消融 checkpoint 和结果：

```text
artifacts/transformer_max_seed{42,123,2026}.pt
artifacts/transformer_attention_seed{42,123,2026}.pt
results/transformer_max/seed{42,123,2026}/
results/transformer_attention/seed{42,123,2026}/
```

复现示例：

```bash
python -m src.train --model transformer --device cpu --seed 42 --pooling max
python -m src.train --model transformer --device cpu --seed 42 --pooling attention
```

## 仓库与输出结构

```text
README.md
workflow.md
.python-version
requirements.in
requirements.txt
requirements-train.in
requirements-train.txt
configs/default.json
refs/翻转课堂2.md
src/
  __init__.py
  config.py                    # JSON 配置读取与校验
  runtime.py                   # 设备选择、随机种子、线程
  metrics.py                   # Accuracy / Macro-F1 / 混淆矩阵
  checkpoint.py                # checkpoint 保存与加载
  inference.py                 # 批量推理与 Predictor
  train.py                     # 训练、验证选模、测试评估入口
  evaluate.py                  # checkpoint 评估与预测落盘
  predict.py                   # 命令行/交互推理
  visualize_attention.py       # 注意力热力图
  gui.py                       # Tkinter 图形界面
  data_map/
    __init__.py
    source.json
    prepare.py
    test_prepare.py
    freeze.py
    test_freeze.py
    text.py                    # 分词、词表、编码、统计
    dataset.py                 # Dataset、动态 padding、DataLoader
    build_vocab.py             # 只从 train 建词表
    test_text.py
  models/
    __init__.py
    common.py                  # 统一 embedding 初始化与 masked mean
    fc.py
    cnn.py
    attention.py               # 手写单头缩放点积注意力
    encoder.py                 # 单层编码器
    transformer.py
    test_models.py
  test_dataset.py
  test_metrics.py
  test_pipeline.py
artifacts/                     # 词表、文本统计、checkpoint；不提交 Git
results/                       # history、指标、逐样本预测、热力图
dataset/
  raw/emotion/                 # 原始六分类 JSONL、manifest、数据卡；不提交 Git
  processed/emotion_binary/    # 当前二分类映射版 JSONL；不提交 Git
  processed/emotion_binary_dedup_v1/     # 正式实验输入，三个 JSONL
  processed/emotion_binary_dedup_v1.zip  # 可离线分发给组员
  reports/
    data_report.md
    data_report.json
    duplicate_audit.json
    emotion_binary_dedup_v1.json  # 各 split 统计、哈希、删除与保留 ID 对照
```

每份原始和二分类数据均按 train / validation / test 分别保存。
二分类 JSONL 每行包含 `sample_id`、`text`、`label`、`label_name`、`original_label`、`original_emotion`。
`sample_id` 如 `train:123`，其中行号来自过滤前的原始集合，用于回溯，不是标签特征。

数据报告记录类别比例、原始与导出文件哈希、来源 commit、检查阈值及审计结论。
重复组详情保存样本 ID 和文本摘要哈希，不重复存储原文。
重复生成时时间戳可变化；相同原始输入应生成相同的数据文件哈希。

## 后续开发与展示

算法代码和三种子实验已完成；下一步是展示材料：

- seed 42 / 123 / 2026 的均值和标准差已汇总在上文；
- 每个 seed 的完整 Accuracy、Macro-F1、每类指标、混淆矩阵、参数量和 CPU 耗时在 `results/`；
- 用 `visualize_attention.py` 或 GUI 固定 3 个测试样本，整理热力图和错误分析；
- 补充 PPT、分工表和演示视频，按课程要求打包。

训练须支持纯 CPU，不要求组员有 GPU。训练入口默认 `auto`：仅在 PyTorch 检测到支持的 GPU 后优先使用它，否则回退 CPU；保留显式 `cpu` 模式供计时。现场可加载 checkpoint 和配套词表演示。
三模型比较至少报告 Accuracy、Macro-F1、每类 Recall、参数量、训练耗时和硬件环境。

课程要求「CPU 10 分钟内可训练完成」。报告逐模型披露 CPU 型号、线程数、配置、实际轮数及实测耗时，注明该机器上是否达到 10 分钟要求；不推断其他 CPU 的速度。有可用 GPU 时按相同配置另测并列出型号与耗时；没有则标记未测。GPU 结果不代替 CPU 实验。

提交材料包括 12–15 页 PPT、可运行且带注释的 PyTorch 代码、三模型对比、至少 3 个样例的注意力热力图、
分工说明表；演示视频可作备用。按课程要求打包为「组名+翻转课堂2+Transformer.zip」。

## Git 初始化指南

以下是手动操作指南，尚未执行初始化、提交、建立远程仓库或推送。
交接包不含 `.git` 历史。仅在需要新建仓库时，才在可写的解压目录执行以下命令；读取数据不需要初始化 Git。

```bash
git init -b main
git status --short
# 如有需要，仅配置本仓库身份。
git config user.name "你的名字"
git config user.email "你的邮箱"
git add .gitignore .python-version requirements.in requirements.txt requirements-train.in requirements-train.txt \
  configs README.md workflow.md src refs dataset/reports results
git diff --cached --stat
git commit -m "Implement emotion classifiers, training pipeline and attention visualization"
```

创建远程仓库后，把下面占位符替换为真实地址：

```bash
git remote add origin <你的仓库URL>
git push -u origin main
```

`.gitignore` 已排除虚拟环境、缓存、原始/处理后数据、`artifacts/` 及 `.env`。
`results/` 体积较小，默认保留指标、逐样本预测和热力图，便于组内汇总；提交前可按需要再排除。
数据报告和处理代码可以提交；数据集授权信息见下载的数据卡，不给原始数据擅自附加代码许可证。

## 参考

- [Emotion 数据集](https://huggingface.co/datasets/dair-ai/emotion)
- [Hugging Face Datasets 加载文档](https://huggingface.co/docs/datasets/en/loading)
- [uv 依赖锁定与同步](https://docs.astral.sh/uv/pip/compile/)
