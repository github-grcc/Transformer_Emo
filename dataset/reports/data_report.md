# Emotion 二分类数据检查报告

- 数据来源：[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)，配置 `split`。
- 固定数据版本：`cab853a1dbdf4c42c2b3ef2173804746df8825fe`。
- 映射：sadness / anger / fear → Negative (0)；joy / love → Positive (1)；排除 surprise。
- 保留官方划分和原始文本，不重划、不平衡采样、不自动去重；这是情绪标签派生的极性标注。

## 数量与类别分布

| 集合 | 原始 | 删除 surprise | 保留 | 占总量 | Negative | Positive | 正类占比 | 多数类基线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 16000 | 572 | 15428 | 80.02% | 8762 | 6666 | 43.21% | 56.79% |
| validation | 2000 | 81 | 1919 | 9.95% | 1037 | 882 | 45.96% | 54.04% |
| test | 2000 | 66 | 1934 | 10.03% | 1080 | 854 | 44.16% | 55.84% |

过滤后总量：**19,281**。

## 检查结果

- PASS — train: filtering count：仅删除 surprise。
- PASS — train: split share：与 80%/10%/10% 目标相差不超过 2 个百分点。
- PASS — train: class balance：少数类占比至少 30%（项目经验阈值，不是统计学定理）。
- PASS — train: class distribution shift：Positive 占比与训练集相差不超过 5 个百分点。
- PASS — validation: filtering count：仅删除 surprise。
- PASS — validation: split share：与 80%/10%/10% 目标相差不超过 2 个百分点。
- PASS — validation: class balance：少数类占比至少 30%（项目经验阈值，不是统计学定理）。
- PASS — validation: class distribution shift：Positive 占比与训练集相差不超过 5 个百分点。
- PASS — validation: evaluation support：评估集每类至少 100 条（课程项目初筛阈值，不保证精度置信区间）。
- PASS — test: filtering count：仅删除 surprise。
- PASS — test: split share：与 80%/10%/10% 目标相差不超过 2 个百分点。
- PASS — test: class balance：少数类占比至少 30%（项目经验阈值，不是统计学定理）。
- PASS — test: class distribution shift：Positive 占比与训练集相差不超过 5 个百分点。
- PASS — test: evaluation support：评估集每类至少 100 条（课程项目初筛阈值，不保证精度置信区间）。

上述阈值用于课程项目的数据初筛，不代表样本独立性或标注准确性已经得到保证。

## 重复与标签冲突审计

检测时仅做大小写折叠和空白归一化，导出文本不变。
- 重复文本组：42。
- 集合内多余重复行：{"train": 24, "validation": 2, "test": 0}。
- 跨集合重复文本组：16。
- 跨集合分布：{"train/test": 9, "train/validation": 5, "validation/test": 2}。
- 二分类标签冲突组：0。
- 原六分类标签冲突组：41。
- 仅报告，不擅自删除或重新标注。详细样本 ID 见 `duplicate_audit.json`。

## 结论

数据量与类别比例通过本项目初筛：无需为了精确 8:1:1 重新划分，也无需强制正负类 1:1。
存在跨集合重复；当前数据是保留官方划分的映射版，不能称为完全无泄漏的清洗版。正式实验前需确定统一去重规则，并对三个模型一致应用。
后续评估至少报告 Accuracy、Macro-F1 和每类 Recall；当前阶段未安装训练依赖、未训练模型。
