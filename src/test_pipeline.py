"""小规模端到端测试：建词表、训练、checkpoint、评估和推理。"""

from __future__ import annotations

import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.checkpoint import load_checkpoint
from src.config import load_config
from src.data_map.dataset import read_split
from src.evaluate import evaluate_checkpoint
from src.inference import Predictor
from src.train import train_experiment


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_rows(split: str, count: int) -> list[dict]:
    positive = ["happy", "good", "great", "love", "nice", "wonderful"]
    negative = ["sad", "bad", "awful", "hate", "terrible", "angry"]
    rows = []
    for index in range(count):
        label = index % 2
        words = positive if label else negative
        text = f"i feel {words[index % len(words)]} and {words[(index * 3 + 1) % len(words)]}"
        rows.append({"sample_id": f"{split}:{index}", "text": text, "label": label})
    return rows


class PipelineTests(unittest.TestCase):
    def test_train_checkpoint_evaluate_and_predict(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = root / "data"
            data_dir.mkdir()
            for split, count in (("train", 80), ("validation", 20), ("test", 20)):
                write_rows(data_dir / f"{split}.jsonl", make_rows(split, count))

            config = deepcopy(load_config())
            config["data"].update({"processed_dir": str(data_dir), "manifest": None})
            config["text"].update({"max_length": 16, "max_vocab": 100})
            config["batching"].update({"batch_size": 8})
            config["training"].update({
                "max_epochs": 1, "device": "cpu", "num_threads": 1,
            })
            config["models"] = {
                "fc": {"embedding_dim": 8, "hidden_dim": 8, "dropout": 0.1},
                "cnn": {"embedding_dim": 8, "num_filters": 4,
                        "kernel_sizes": [3, 4, 5], "dropout": 0.1},
                "transformer": {"embedding_dim": 8, "ffn_dim": 16, "dropout": 0.1},
            }
            artifacts = root / "artifacts"
            results = root / "results"
            with contextlib.redirect_stdout(io.StringIO()):
                run = train_experiment(
                    "fc", config, seed=3, device="cpu", max_epochs=1,
                    batch_size=8, num_threads=1,
                    artifacts_dir=artifacts, results_dir=results,
                )

            checkpoint = artifacts / "fc_seed3.pt"
            self.assertTrue(checkpoint.exists())
            self.assertTrue((artifacts / "vocab.json").exists())
            self.assertTrue((artifacts / "text_stats.json").exists())
            self.assertTrue((results / "fc" / "seed3" / "history.json").exists())
            self.assertEqual(run["test_metrics"]["count"], 20)

            model, preprocessor, payload = load_checkpoint(checkpoint, "cpu")
            self.assertEqual(preprocessor.vocab_size, len(payload["vocab"]["tokens"]))
            self.assertEqual(model.__class__.__name__, "FCClassifier")

            predictor = Predictor(checkpoint, "cpu")
            results_one = predictor.predict_texts(["i feel happy and good"])
            self.assertEqual(len(results_one), 1)
            self.assertAlmostEqual(sum(results_one[0]["probs"]), 1.0, places=5)
            self.assertIn(results_one[0]["label"], (0, 1))
            with self.assertRaises(ValueError):
                predictor.predict_texts([""])

            metrics, predictions = evaluate_checkpoint(
                checkpoint, split="test", device="cpu",
                output_dir=root / "eval", data_dir=data_dir, benchmark=False,
            )
            self.assertEqual(metrics["count"], 20)
            self.assertEqual(len(predictions["labels"]), 20)
            self.assertTrue((root / "eval" / "test_metrics.json").exists())
            self.assertTrue((root / "eval" / "test_predictions.jsonl").exists())

            # 保存和加载前后，同一批测试样本的概率一致
            saved = [json.loads(line) for line in
                     (results / "fc" / "seed3" / "test_predictions.jsonl").read_text(
                         encoding="utf-8").splitlines()]
            texts = [row["text"] for row in read_split(data_dir / "test.jsonl")]
            loaded = predictor.predict_texts(texts)
            for expected, actual in zip(saved, loaded):
                self.assertAlmostEqual(expected["prob_positive"], actual["probs"][1], places=5)


if __name__ == "__main__":
    unittest.main()
