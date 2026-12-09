"""Dataset、动态 padding 和 DataLoader 单元测试。"""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
import unittest

import torch

from src.data_map.dataset import (
    EmotionDataset,
    collate_batch,
    make_loader,
    read_split,
)
from src.data_map.text import PAD_TOKEN, UNK_TOKEN, TextPreprocessor

PREPROCESSOR = TextPreprocessor(
    tokens=(PAD_TOKEN, UNK_TOKEN, "a", "b", "c", "d", "e"), max_length=5
)


def make_rows():
    return [
        {"sample_id": "train:0", "text": "a b", "label": 0},
        {"sample_id": "train:1", "text": "a b c d", "label": 1},
        {"sample_id": "train:2", "text": "a b c d e", "label": 0},
        {"sample_id": "train:3", "text": "a", "label": 1},
        {"sample_id": "train:4", "text": "d e", "label": 0},
    ]


class DatasetTests(unittest.TestCase):
    def test_dataset_caches_tokens(self):
        dataset = EmotionDataset(make_rows(), PREPROCESSOR)
        self.assertEqual(len(dataset), 5)
        self.assertEqual(dataset[1]["input_ids"], [2, 3, 4, 5])
        self.assertEqual(dataset[1]["tokens"], ["a", "b", "c", "d"])

    def test_collate_minimum_length_and_mask(self):
        rows = make_rows()
        dataset = EmotionDataset(rows, PREPROCESSOR)
        batch = collate_batch([dataset[0], dataset[1]], min_length=5, max_length=5)
        self.assertEqual(batch["input_ids"].shape, (2, 5))
        self.assertEqual(batch["attention_mask"].tolist()[0], [True, True, False, False, False])
        self.assertEqual(batch["labels"].tolist(), [0, 1])
        self.assertEqual(batch["sample_ids"], ["train:0", "train:1"])
        self.assertEqual(batch["texts"], ["a b", "a b c d"])

    def test_collate_rejects_overlong_batch(self):
        item = {
            "input_ids": list(range(6)), "label": 0, "sample_id": "x",
            "tokens": [], "text": "x",
        }
        with self.assertRaisesRegex(ValueError, "超过 max_length"):
            collate_batch([item], min_length=5, max_length=5)

    def test_loader_keeps_tail_and_shuffle_is_reproducible(self):
        loader = make_loader(make_rows(), PREPROCESSOR, batch_size=2, shuffle=False)
        self.assertEqual([len(batch["labels"]) for batch in loader], [2, 2, 1])
        first = make_loader(make_rows(), PREPROCESSOR, batch_size=2, shuffle=True, seed=7)
        second = make_loader(make_rows(), PREPROCESSOR, batch_size=2, shuffle=True, seed=7)
        first_ids = [sid for batch in first for sid in batch["sample_ids"]]
        second_ids = [sid for batch in second for sid in batch["sample_ids"]]
        self.assertEqual(first_ids, second_ids)

    def test_read_split_rejects_invalid_rows(self):
        with TemporaryDirectory() as temp:
            path = f"{temp}/train.jsonl"
            for row in ({"sample_id": "x", "text": " ", "label": 0},
                        {"sample_id": "x", "text": "a", "label": 2}):
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    read_split(path)


if __name__ == "__main__":
    unittest.main()
