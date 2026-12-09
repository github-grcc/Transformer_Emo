"""分类指标：Accuracy、Macro-F1、每类 P/R/F1 和混淆矩阵。"""

from __future__ import annotations

from collections import Counter

from .data_map.text import LABEL_NAMES


def confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int = 2) -> list[list[int]]:
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
    return matrix


def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    label_names: dict[int, str] = LABEL_NAMES,
) -> dict:
    """两个类都在 macro 平均中计算，避免只优化多数类。"""
    if not y_true:
        raise ValueError("评估集不能为空")
    matrix = confusion_matrix(y_true, y_pred, num_classes=len(label_names))
    per_class = {}
    f1_scores = []
    for label, name in label_names.items():
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in label_names if other != label)
        fn = sum(matrix[label][other] for other in label_names if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[label]),
        }
    return {
        "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true), 4),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def majority_baseline(train_labels: list[int], eval_labels: list[int]) -> dict:
    """多数类由训练集决定，再在评估集上计算始终预测该类的准确率。"""
    counts = Counter(train_labels)
    majority = max(sorted(counts), key=lambda label: counts[label])
    return {
        "label": majority,
        "label_name": LABEL_NAMES[majority],
        "train_counts": {str(label): counts[label] for label in sorted(counts)},
        "eval_count": len(eval_labels),
        "accuracy": round(sum(label == majority for label in eval_labels) / len(eval_labels), 4),
    }
