# 项目实现流程与架构设计

本文是任务二「Transformer 编码器实现文本情感二分类」的实施规格，面向全组交接。
数据下载、标签映射、审计和去重版导出已完成；分词/词表/batch、三个模型、训练评估、推理和注意力可视化也已实现，并通过单元测试与 seed 42/123/2026 的 CPU 验证。下文保留实现规格，状态见 §8。
环境初始化和现有命令见 [README](README.md)，课程原始要求见 [任务文档](refs/翻转课堂2.md)。

## 1. 已确定的技术路线

- 不使用预训练 BERT、BERT tokenizer 或预训练词向量；三个模型均从零训练。
- 主模型使用轻量 Transformer Encoder，手写单头自注意力。
- 句级 feature 使用 masked mean pooling；主方案不引入 `[CLS]`、`[SEP]`。
- 两个对照模型为平均词嵌入加 MLP 的全连接基线，以及多卷积核 TextCNN。
- 三个模型共用数据版本、分词、词表、标签映射和评估规则。
- 纯 CPU 是必须支持的训练路径；默认自动检测，PyTorch 检测到可用 GPU 时优先加速，否则使用 CPU。现场可加载 checkpoint 做推理和注意力展示。
- 本机已安装 CPU 版 PyTorch 2.9.1 和 matplotlib，完成 seed 42/123/2026 三种子验证；尚未配置 GPU。

```mermaid
flowchart TD
    A[原始六分类数据] --> B[排除 surprise 并映射正负标签]
    B --> C[数据审计与实验版本冻结]
    C --> D[统一分词 / 训练集词表 / 截断与 padding]
    D --> E[词嵌入]
    E --> F[平均池化 + MLP]
    E --> G[多卷积核 CNN + 最大池化]
    E --> H[位置编码 + Transformer Encoder + 平均池化]
    F --> I[二分类 logits]
    G --> I
    H --> I
    I --> J[统一训练与验证选模]
    J --> K[测试集评估 / 注意力热力图 / 演示]
```

图中词嵌入表示相同的配置与初始化规则；三个模型分别持有并训练自己的参数。

## 2. 数据阶段：已完成部分与后续要求

### 2.1 标签与划分

数据源为 `dair-ai/emotion` 的 `split` 配置，固定 revision 见
[src/data_map/source.json](src/data_map/source.json)。

| 原始类别 | 原始编号 | 二分类处理 |
|---|---:|---|
| sadness | 0 | Negative = 0 |
| joy | 1 | Positive = 1 |
| love | 2 | Positive = 1 |
| anger | 3 | Negative = 0 |
| fear | 4 | Negative = 0 |
| surprise | 5 | 排除 |

这是基于原始情绪类别派生的极性标注，不是官方原生二分类标签。
保留官方 split 归属与行顺序，不为精确 8:1:1 重划，不强制类别配平。

| 集合 | 原始条数 | 删除 surprise | 保留条数 | 占总量 | Negative | Positive | 正类占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 16,000 | 572 | 15,428 | 80.02% | 8,762 | 6,666 | 43.21% |
| validation | 2,000 | 81 | 1,919 | 9.95% | 1,037 | 882 | 45.96% |
| test | 2,000 | 66 | 1,934 | 10.03% | 1,080 | 854 | 44.16% |

过滤后共 19,281 条，数量及类别分布通过项目初筛，无需重新划分或重采样。
完整统计、阈值与文件哈希见 [数据报告](dataset/reports/data_report.md)。

### 2.2 正式训练数据：emotion_binary_dedup_v1（已冻结）

当前映射版发现 42 组重复文本：集合内额外重复行 train 24 条、validation 2 条、test 0 条；
跨集合重复 16 组，其中 train/test 9 组、train/validation 5 组、validation/test 2 组。
原六分类标签存在 41 组冲突，但映射后没有正负标签冲突。
审计键为 `casefold + 合并空白`；导出原文未修改。

正式实验读取 `dataset/processed/emotion_binary_dedup_v1/` 的三个 JSONL，不使用上一节的映射版。离线导出入口为 `python -m src.data_map.freeze`，先核对来源版本及映射文件 SHA-256，再按下列规则处理：

1. 同一归一化文本只留一行：test > validation > train；同集合保留原行号最小者。保留记录的 split、顺序、文本和标签不变。
2. 正负标签不同则中止导出，报告冲突样本 ID，交由人工核查；不根据预测结果改标签。
3. 训练集删除 38 行，验证集删除 4 行，测试集不变。最终 train / validation / test 为 **15,390 / 1,915 / 1,934**，三个集合合起来的归一化重复组为 0；未做语义近重复检测。

[冻结清单](dataset/reports/emotion_binary_dedup_v1.json)记录删除和保留的 ID、原因、各类计数及输入输出哈希。[组员数据包](dataset/processed/emotion_binary_dedup_v1.zip)包含三份数据和清单。三个模型只从此版本的 train 建词表，标签和原始情绪字段不作为输入特征。

## 3. 统一文本处理与 batch 接口（已实现）

### 3.1 分词与词表

建议第一版使用小写化后按空白分词，不删停用词、不词干化，保留否定词。
原始 `text` 不变；处理规则封装为同一函数用于训练、验证、测试和推理。
空白分词会保留词上的标点，需在报告中说明其局限，后续若调整应统一更新全部模型输入。

- 仅从最终训练集统计词频；验证集、测试集不参与词表学习。
- `<PAD>=0`、`<UNK>=1`，总词表上限候选为 10,000，包含两个特殊 token。
- 其余词按词频降序排列，同频按字符串升序，保证编号确定。
- 保留词的最低频次候选为 1；未收录词映射为 `<UNK>`。
- 最大长度候选为 64，按训练集长度 P50/P95/P99 和截断比例确定最终值。
- 第一版采用保留前 `max_length` 个 token 的截断规则；报告其可能丢失句尾情绪的局限。
- 验证、测试只统计长度、UNK 比例和截断比例，不据此迭代选择配置。
- 数据准备阶段遇到空文本报错；交互推理阶段提示输入有效文本。
- 保存词表、分词规则、最大长度、标签映射及其哈希。

### 3.2 动态 padding

每个 batch 右侧补齐至 `max(本批最长有效长度, 5)`，且不超过最终最大长度；配置要求 `max_length >= 5`。
最小长度 5 为 CNN 最大卷积核提供合法输入，不改变有效 token 的数量。
训练集可打乱；验证和测试保持顺序且不丢弃尾部 batch。

| 字段 | 类型 / 形状 | 约定 |
|---|---|---|
| input_ids | LongTensor `[B,L]` | PAD 编号为 0 |
| attention_mask | BoolTensor `[B,L]` | True 表示真实 token，False 表示 PAD |
| labels | LongTensor `[B]` | 0=Negative，1=Positive |
| sample_ids | 长度 B 的字符串列表 | 回溯原始 split 和行号 |
| tokens / texts | 辅助元数据 | 热力图与错误分析使用，不传给损失函数 |

不使用 token_type_ids。模型内部若调用 mask 语义相反的 API，必须显式转换。

## 4. 三种模型的实现规格（已实现）

记批大小为 B，批内长度为 L，词表大小为 V，embedding 维度为 D=64。
统一使用随机初始化、可训练的 `Embedding(V,64,padding_idx=0)`，PAD 向量保持为零。
三个模型分别训练，不共享已训练的 embedding。所有模型返回未归一化 logits `[B,2]`。

### 4.1 全连接基线：平均词嵌入 + MLP

```text
input_ids [B,L]
→ Embedding [B,L,64]
→ Masked Mean Pooling [B,64]
→ Linear(64,64) → ReLU → Dropout(0.1)
→ Linear(64,2)
→ logits [B,2]
```

池化按有效位置逐维平均：`f = sum(mask * embedding, dim=1) / sum(mask, dim=1)`。
`f` 是 64 维句级特征，随后 MLP 完成分类。分母应至少为 1，同时数据入口拒绝空样本。

该模型不加入位置编码，也没有上下文交互层；在有效 token 集合相同时，对词序置换不敏感。
这是「平均词嵌入 + 全连接网络」基线，不是把长度 L 的向量矩阵直接展开拼接。
选用池化可固定分类头输入尺寸、支持不同句长，并避免参数量随最大长度直接增长。

### 4.2 CNN 基线：多卷积核 TextCNN

```text
input_ids [B,L]
→ Embedding [B,L,64]
→ transpose [B,64,L]
→ 并行 Conv1d(in_channels=64, out_channels=32, kernel_size=k)
   k ∈ {3,4,5}，stride=1，padding=0
→ ReLU，每支输出 [B,32,L-k+1]
→ 有效窗口 Masked Global Max Pooling，每支 [B,32]
→ concatenate [B,96]
→ Dropout(0.1)
→ Linear(96,2)
→ logits [B,2]
```

三个卷积核分别处理连续 3、4、5 个 token 的窗口。每个分支有 32 个可学习卷积滤波器，
池化保留每个通道的最大激活；拼接得到 96 维句级特征。

**padding 和短句规则必须显式实现：**

1. 对长度为 n 的真实文本，分支 k 的有效窗口数为 `max(n-k+1,0)`。
2. 仅全由真实 token 构成的窗口参与最大池化；包含 PAD 的窗口统一视为无效。
3. 无效窗口的激活在最大池化前置为负无穷，防止卷积 bias 或 padding 窗口影响结果。
4. 当 n < k 时，该分支直接返回全零 `[32]` 特征，不能把负无穷传入分类器。
5. 实现时要避免对全无效窗口做不安全的归约；测试输出、梯度均为有限值。

代价：长度小于 3 的句子三个分支均为零，预测主要依赖分类头 bias。
数据统计应记录长度 1、2、3、4 的样本比例；若这一限制明显影响任务，可在验证阶段预先设计含 kernel=1 的替代配置，
但不能看过测试结果再修改主方案。

### 4.3 Transformer 主模型：编码器 + 平均池化

```text
input_ids [B,L]
→ Embedding [B,L,64] + 固定正弦位置编码
→ 1 层 Transformer Encoder
→ 上下文特征 H [B,L,64]
→ Masked Mean Pooling [B,64]
→ Dropout(0.1)
→ Linear(64,2)
→ logits [B,2]
```

**实现边界（对照课程硬性要求）：** 课程允许手写极简单头自注意力，或逐行拆解官方 API 内部逻辑。本组选择前者：不得用 `nn.MultiheadAttention`、`scaled_dot_product_attention` 或 `nn.TransformerEncoderLayer` 一次调用代替下面的注意力计算。`Linear`、矩阵乘法、`masked_fill`、`softmax`、`Dropout`、`LayerNorm` 等基础算子可以使用。组员 4 在核心计算行旁标注对应步骤，组员 2 用同一段代码解释 Q/K/V、权重分配和全局关联。

Encoder 使用单头缩放点积注意力、残差连接、LayerNorm 和逐位置 FFN：

```text
Q = X Wq, K = X Wk, V = X Wv
scores = Q Kᵀ / sqrt(64)
scores 的 PAD key 列置为负无穷
A = softmax(scores, dim=-1)
Z = Dropout(A) V Wo
X1 = LayerNorm(X + Dropout(Z))
FFN(X1) = Linear(128,64)(ReLU(Linear(64,128)(X1)))
H = LayerNorm(X1 + Dropout(FFN(X1)))
```

- `Wq/Wk/Wv/Wo` 均为可训练投影，主方案 D=64、FFN 隐藏维度 128、dropout=0.1。
- 允许所有有效 token 双向交互，不使用因果 mask。
- PAD key 被屏蔽；PAD query 行可产生有限输出，但池化和可视化必须排除这些行。
- 位置编码使模型能利用顺序；池化发生在上下文编码之后，因此不等同于 FC 基线的直接词嵌入平均。
- 分类 feature 是 H 经池化后的向量，不是注意力矩阵 A。
- 可视化返回 softmax 后、attention dropout 前的 A，并在 eval 模式生成图。

### 4.4 统一模型接口

建议三个模型均实现：

```python
forward(input_ids, attention_mask, return_features=False, return_attention=False)
# 返回字典：
# logits: [B,2]
# features: FC/Transformer 为 [B,64]，CNN 为 [B,96]；未请求则为 None
# attention: Transformer 为 [B,1,L,L]；其余模型或未请求则为 None
```

FC feature 指池化后、MLP 前的句向量；CNN 指拼接后、dropout 前的句向量；
Transformer 指池化后、dropout 前的句向量。允许各模型 feature 维度不同，统一的是分类输出和评估接口。

## 5. 训练与对比实验（已实现；三种子 CPU 验证）

### 5.1 第一轮候选配置

| 配置 | 初值 |
|---|---|
| Embedding 维度 | 64 |
| 最大词表 / 序列长度 | 10,000 / 64，待训练集统计后冻结 |
| batch size | 64 |
| 优化器 | Adam，learning_rate=0.001，weight_decay=0 |
| 损失 | CrossEntropyLoss；直接输入 logits，不提前 softmax |
| 最大 epoch | 10 |
| 提前停止 | 验证集 Macro-F1 连续 3 轮无提升 |
| 最佳 checkpoint | 验证 Macro-F1 最高；相同分数保留较早 epoch |
| 随机种子 | 首轮 42；资源允许时固定使用 42、43、44 |

这些是统一起点，不是已验证的最优参数或训练时长。
Embedding、特征提取器和分类头一起训练，不提前固定随机特征只训练分类头。
推理时对 logits 做 softmax 得到模型预测概率，取最大值对应类别；概率不等同于已校准置信度。

### 5.2 公平比较

- 三个模型使用同一实验数据版本、词表、截断规则、batch 构造及种子列表。
- 同一随机种子下尽量复用同一份初始 embedding 权重，随后各自独立训练；不要共享可变参数对象。
- 数据打乱使用独立固定种子的生成器，避免不同模型初始化消耗随机数而改变数据顺序。
- 使用同一硬件、数值精度、优化器初始设置、最大 epoch 和选模规则。
- 如开展调参，事先给三个模型相同搜索预算，保存所有试验结果，不只保留最好的一次。
- 验证集用于模型选择。配置冻结后测试集用于最终报告，不据测试结果反复改模型。
- 模型参数量不强行相等，需报告总参数量及可选的非 embedding 参数量，解释容量差异。
- 不预设 Transformer 一定优于 CNN；结果按实测报告。

### 5.3 指标与耗时口径

必报 Accuracy，补充 Macro-F1、每类 Precision/Recall/F1、混淆矩阵、实际训练 epoch 和多数类基线。
多数类由训练集确定，再在评估集计算始终预测该类的准确率。
冻结版训练集多数类为 Negative（8,751 / 15,390），始终预测 Negative 的测试集基线为 1,080 / 1,934 ≈ 55.84%。

训练计时从首个训练 batch 开始，至训练结束，包含各轮验证，排除下载和文本预处理；
checkpoint 写盘若包含在计时范围应明确记录。GPU 计时边界同步设备，记录硬件型号、运行设备、
软件版本、batch size、线程数及混合精度设置。
推理延迟单独统计，先预热后测量，注明 batch size、是否包含分词、模型是否已加载。
多种子实验报告均值与标准差；单次结果不能作为稳定优劣的证据。

### 5.4 保存与恢复

checkpoint 配套保存模型参数、模型配置、词表、分词规则、标签映射、数据版本/哈希、随机种子、
最佳 epoch 和验证指标。推理必须加载同一份词表，不在现场重新建词表。
保存逐样本预测：sample_id、真实标签、预测标签、两类概率，供组员 5 分析。

## 6. 注意力可视化与现场展示

- 至少展示 3 个句子：建议一条正类、一条负类、一条包含否定/转折的困难例或误判例。
- 固定样本 ID，标明真实标签、预测标签和模型输出概率；最终模型冻结后再做测试样例分析。
- eval 模式下取 `[L,L]` 注意力矩阵，裁去 PAD 行列；横轴为 key token，纵轴为 query token。
- 如有截断，图注说明；热力图 token 必须与真正送入模型的 token 对齐。
- 权重表示 token 间的信息聚合，不把高注意力直接解释为分类的因果依据。
- 提前训练和保存模型，现场只加载、推理和绘图，准备备用结果图或视频。

训练入口应提供 `auto`（默认）和强制 `cpu` 两种模式。`auto` 仅选择 PyTorch 报告可用且项目支持的 GPU 后端（例如 CUDA 或 MPS），否则使用 CPU；模型和输入张量须使用同一设备，日志记录实际选择。没有 GPU 的组员无需配置 GPU 即可完成实验。

课程原文要求「CPU 10 分钟内可训练完成」，与上台汇报的 10 分钟无关。三模型均强制在 CPU 实测，并按 §5.3 记录实际训练用时。有 GPU 时在相同数据、种子和训练配置下另测，按模型并列披露 CPU/GPU 型号、线程数（CPU）、实际轮数和用时；无 GPU 则记「未测」。某台 CPU 超过 10 分钟就报告实值，不用 GPU 成绩代替，也不外推到所有 CPU。

## 7. 模块分工与交付

| 成员 | 工作边界 | 交付物 |
|---|---|---|
| 1：背景与整合 | 任务背景、应用场景、报告串联、提交材料整合 | PPT 开场与收尾、分工表 |
| 2：原理 | Q/K/V、缩放点积、mask、残差与 FFN | 原理图、关键公式、与代码对应的解释 |
| 3：数据与设计（你） | 数据审计、实验数据版本、分词/词表/batch 规格、三模型架构和接口 | 数据报告、数据模块、workflow、架构图 |
| 4：实现与训练 | 按规格实现三个模型、训练评估、checkpoint 和推理入口 | 模型代码、训练记录、可恢复模型 |
| 5：结果与可视化 | 统一指标、错误分析、注意力热力图、演示 | 对比表、混淆矩阵、至少 3 张热力图 |

组员 3 与组员 4 联合检查 mask、padding 和输出形状；组员 2 与组员 4 对齐注意力公式与代码；
组员 5 使用固定数据版本和样本 ID，确保图表能回溯。

实现目录（均已创建）：

```text
src/data_map/text.py           # 分词、训练词表、编码和统计
src/data_map/dataset.py        # Dataset、动态 padding、DataLoader
src/models/common.py           # 统一 embedding 初始化、masked mean
src/models/fc.py
src/models/cnn.py
src/models/attention.py        # 手写单头缩放点积注意力
src/models/encoder.py
src/models/transformer.py
src/checkpoint.py              # checkpoint 保存/加载
src/inference.py               # 批量推理与 Predictor
src/train.py
src/evaluate.py
src/predict.py
src/visualize_attention.py
src/gui.py                    # Tkinter 单句推理、注意力图和模型对比
src/metrics.py
src/runtime.py
src/config.py
configs/default.json           # 数据、训练和三种模型配置
artifacts/                     # 词表、文本统计、checkpoint（不提交 Git）
results/                       # history、指标、逐样本预测和热力图
```

## 8. 实施顺序与验收点

| 阶段 | 状态 | 验收条件 |
|---|---|---|
| 原始数据与映射 | 已完成 | 固定来源版本；保留原划分；导出统计和哈希 |
| 数据审计 | 已完成 | 记录类别分布、重复组、冲突；不掩盖跨集合重叠 |
| 实验数据冻结 | 已完成 | v1 保留 19,239 条；归一化文本全局唯一；统计、删除记录、哈希与数据包已导出 |
| 分词、词表、batch | 已完成 | 仅训练集建词表；保存配置；未知词、短句、空输入行为明确 |
| 三模型前向传播 | 已完成 | 统一 logits `[B,2]`；池化和 mask 正确 |
| 训练与恢复 | 已完成 | 小批量能学习；保存加载前后 eval 输出一致 |
| 正式对比 | 已完成 | seed 42/123/2026 已跑通；均值、标准差和每 seed 结果已保存 |
| 池化消融 | 已完成 | Transformer mean / max / attention 三种池化均已跑三种子，结果见 README |
| 可视化与展示 | 已完成脚本，待整理报告 | 已生成 3 张热力图；推理演示可离线运行 |

必要正确性检查：

- eval 模式下给同一句额外补 PAD，三模型 logits 在数值误差范围内不变；改变同批其他句子的长度也不应影响它。
- FC 对有效 token 顺序置换保持同样输出（eval）；CNN、Transformer 不要求此性质。
- CNN 对短句、无有效卷积窗口的分支输出有限，且 PAD 窗口不参与最大池化。
- Transformer 对有效 query 的 attention 行和约为 1，PAD key 权重为 0；返回的是 dropout 前权重。
- 验证/测试没有反向传播，采用 eval 模式和无梯度计算；推理也如此。
- 人工输入、离线评估使用同一分词与词表；标签方向保持 0=Negative、1=Positive。

上述检查已由 `src/models/test_models.py`、`src/test_dataset.py`、`src/test_pipeline.py` 覆盖；
运行 `python -m unittest discover -s src -v` 即可复跑。三种子结果和命令见 [README](README.md)。

## 9. 参考与定位

- [课程任务](refs/翻转课堂2.md)：项目验收依据。
- [数据报告](dataset/reports/data_report.md)：当前实际数据结果。
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：Transformer 架构来源。
- [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882)：TextCNN 思路来源；本文采用从零训练的轻量配置，并非严格复现实验。

本文超参数、短句规则和检查阈值是本项目设计选择；seed 42/123/2026 的三种子实测已记录在 README。
