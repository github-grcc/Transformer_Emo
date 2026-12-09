"""指标单元测试。"""

from __future__ import annotations

import unittest

from src.metrics import classification_metrics, majority_baseline


class MetricsTests(unittest.TestCase):
    def test_confusion_and_macro_f1(self):
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 0])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["macro_f1"], 0.5)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["per_class"]["Negative"]["support"], 2)

    def test_perfect_prediction(self):
        metrics = classification_metrics([0, 1, 1], [0, 1, 1])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["per_class"]["Positive"]["recall"], 1.0)

    def test_majority_baseline(self):
        baseline = majority_baseline([0, 0, 0, 1], [0, 1, 1])
        self.assertEqual(baseline["label"], 0)
        self.assertEqual(baseline["accuracy"], 0.3333)


if __name__ == "__main__":
    unittest.main()
