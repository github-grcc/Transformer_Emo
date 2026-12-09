"""词表与分词单元测试（不依赖 PyTorch）。"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data_map.text import (
    PAD_TOKEN,
    UNK_TOKEN,
    TextPreprocessor,
    build_vocab,
    count_tokens,
    length_summary,
    split_statistics,
    tokenize,
)


class TextTests(unittest.TestCase):
    def test_tokenize_keeps_negation_and_punctuation(self):
        self.assertEqual(tokenize("I am NOT happy!"), ["i", "am", "not", "happy!"])
        for text in ("", "   ", None, 1):
            with self.subTest(text=text), self.assertRaises(ValueError):
                tokenize(text)

    def test_vocab_order_and_cutoff(self):
        counts = count_tokens(["b a c a"])
        self.assertEqual(build_vocab(counts), [PAD_TOKEN, UNK_TOKEN, "a", "b", "c"])
        self.assertEqual(build_vocab(counts, max_size=4), [PAD_TOKEN, UNK_TOKEN, "a", "b"])
        self.assertEqual(build_vocab(counts, min_frequency=2), [PAD_TOKEN, UNK_TOKEN, "a"])

    def test_encode_unknown_and_truncation(self):
        preprocessor = TextPreprocessor(
            tokens=(PAD_TOKEN, UNK_TOKEN, "good", "not"), max_length=3
        )
        self.assertEqual(preprocessor.encode("good not unknown good"), [2, 3, 1])
        self.assertEqual(preprocessor.encode("GOOD!"), [1])

    def test_save_load_and_tamper_detection(self):
        preprocessor = TextPreprocessor(
            tokens=(PAD_TOKEN, UNK_TOKEN, "good"), max_length=8, train_sha256="abc"
        )
        with TemporaryDirectory() as temp:
            path = f"{temp}/vocab.json"
            preprocessor.save(path)
            loaded = TextPreprocessor.load(path)
            self.assertEqual(loaded, preprocessor)
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            data["tokens"][2] = "bad"
            with self.assertRaisesRegex(ValueError, "哈希不匹配"):
                TextPreprocessor.from_dict(data)

    def test_statistics(self):
        summary = length_summary([1, 2, 3, 4, 5, 10])
        self.assertEqual(summary["p50"], 3)
        self.assertEqual(summary["p95"], 10)
        self.assertEqual(summary["le_2"], 2)
        preprocessor = TextPreprocessor(
            tokens=(PAD_TOKEN, UNK_TOKEN, "a", "b"), max_length=2
        )
        rows = [{"text": "a b c"}, {"text": "a"}]
        stats = split_statistics(preprocessor, rows)
        self.assertEqual(stats["truncated"], 1)
        self.assertEqual(stats["unk_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
