"""三个模型的前向形状、mask、短句和 padding 不变性测试。"""

from __future__ import annotations

import unittest

import torch

from src.models import build_model
from src.models.common import parameter_counts

CONFIGS = {
    "fc": {"embedding_dim": 8, "hidden_dim": 8, "dropout": 0.1},
    "cnn": {"embedding_dim": 8, "num_filters": 4, "kernel_sizes": [3, 4, 5], "dropout": 0.1},
    "transformer": {"embedding_dim": 8, "ffn_dim": 16, "dropout": 0.1},
}
VOCAB_SIZE = 30


def make_batch(lengths: list[int], length: int | None = None):
    batch_size = len(lengths)
    length = length or max(max(lengths), 5)
    input_ids = torch.randint(2, VOCAB_SIZE, (batch_size, length))
    attention_mask = torch.zeros((batch_size, length), dtype=torch.bool)
    for row, size in enumerate(lengths):
        attention_mask[row, :size] = True
        input_ids[row, size:] = 0
    return input_ids, attention_mask


def make_model(name: str):
    torch.manual_seed(0)
    return build_model(name, VOCAB_SIZE, CONFIGS[name])


class ModelTests(unittest.TestCase):
    def test_forward_shapes_and_features(self):
        input_ids, mask = make_batch([12, 7, 1])
        for name in CONFIGS:
            model = make_model(name)
            output = model(input_ids, mask)
            self.assertEqual(output["logits"].shape, (3, 2))
            self.assertIsNone(output["features"])
            self.assertIsNone(output["attention"])
            features = model(input_ids, mask, return_features=True)["features"]
            expected = CONFIGS[name]["num_filters"] * 3 if name == "cnn" else 8
            self.assertEqual(features.shape[1], expected)

    def test_transformer_attention_mask_and_before_dropout(self):
        input_ids, mask = make_batch([12, 7, 1])
        model = make_model("transformer")
        model.eval()
        attention = model(input_ids, mask, return_attention=True)["attention"]
        self.assertEqual(attention.shape, (3, 1, 12, 12))
        self.assertTrue(torch.allclose(attention.sum(dim=-1), torch.ones(3, 12)))
        for row in range(3):
            self.assertTrue(torch.all(attention[row, 0][:, ~mask[row]] == 0))

        # dropout=1 时返回的仍是 dropout 前的权重，行和仍为 1
        torch.manual_seed(0)
        model = build_model("transformer", VOCAB_SIZE, {
            "embedding_dim": 8, "ffn_dim": 16, "dropout": 1.0,
        })
        model.train()
        attention = model(input_ids, mask, return_attention=True)["attention"]
        self.assertTrue(torch.allclose(attention.sum(dim=-1), torch.ones(3, 12)))

    def test_cnn_short_sentences_and_finite_gradients(self):
        input_ids, mask = make_batch([1, 2, 5])
        model = make_model("cnn")
        output = model(input_ids, mask, return_features=True)
        self.assertTrue(torch.isfinite(output["logits"]).all())
        self.assertTrue(torch.isfinite(output["features"]).all())
        output["logits"].sum().backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

        # 整个 batch 长度小于所有卷积核时，三个分支都返回零
        input_ids, mask = make_batch([1, 2], length=2)
        output = model(input_ids, mask, return_features=True)
        self.assertTrue(torch.all(output["features"] == 0))

    def test_padding_and_companion_length_invariance(self):
        sent = torch.tensor([2, 3, 4, 5, 6, 7])
        long_other = torch.tensor(list(range(2, 12)))
        short_other = torch.tensor([2, 3, 4])

        def batch_with(other):
            length = max(6, len(other), 5)
            input_ids = torch.zeros((2, length), dtype=torch.long)
            mask = torch.zeros((2, length), dtype=torch.bool)
            input_ids[0, :6] = sent
            mask[0, :6] = True
            input_ids[1, :len(other)] = other
            mask[1, :len(other)] = True
            return input_ids, mask

        for name in CONFIGS:
            model = make_model(name)
            model.eval()
            with torch.no_grad():
                logits_long = model(*batch_with(long_other))["logits"][0]
                logits_short = model(*batch_with(short_other))["logits"][0]
            self.assertTrue(torch.allclose(logits_long, logits_short, atol=1e-5), name)

    def test_transformer_pooling_variants(self):
        input_ids, mask = make_batch([12, 7, 1])
        for pooling in ("mean", "max", "attention"):
            config = {"embedding_dim": 8, "ffn_dim": 16, "dropout": 0.1, "pooling": pooling}
            torch.manual_seed(0)
            model = build_model("transformer", VOCAB_SIZE, config)
            model.eval()
            output = model(input_ids, mask, return_features=True, return_attention=True)
            self.assertEqual(output["logits"].shape, (3, 2))
            self.assertEqual(output["features"].shape, (3, 8))
            self.assertEqual(output["attention"].shape, (3, 1, 12, 12))
            self.assertTrue(torch.isfinite(output["features"]).all())

    def test_pooling_padding_invariance(self):
        sent = torch.tensor([2, 3, 4, 5, 6, 7])
        long_other = torch.tensor(list(range(2, 12)))
        short_other = torch.tensor([2, 3, 4])

        def batch_with(other):
            length = max(6, len(other), 5)
            input_ids = torch.zeros((2, length), dtype=torch.long)
            mask = torch.zeros((2, length), dtype=torch.bool)
            input_ids[0, :6] = sent
            mask[0, :6] = True
            input_ids[1, :len(other)] = other
            mask[1, :len(other)] = True
            return input_ids, mask

        for pooling in ("mean", "max", "attention"):
            config = {"embedding_dim": 8, "ffn_dim": 16, "dropout": 0.1, "pooling": pooling}
            torch.manual_seed(0)
            model = build_model("transformer", VOCAB_SIZE, config)
            model.eval()
            with torch.no_grad():
                logits_long = model(*batch_with(long_other))["logits"][0]
                logits_short = model(*batch_with(short_other))["logits"][0]
            self.assertTrue(torch.allclose(logits_long, logits_short, atol=1e-5), pooling)

    def test_fc_is_permutation_invariant(self):
        model = make_model("fc")
        model.eval()
        tokens = torch.tensor([2, 3, 4, 5, 6])
        permutation = torch.tensor([4, 0, 3, 1, 2])
        first = torch.zeros((1, 5), dtype=torch.long)
        second = torch.zeros((1, 5), dtype=torch.long)
        first[0], second[0] = tokens, tokens[permutation]
        mask = torch.ones((1, 5), dtype=torch.bool)
        with torch.no_grad():
            logits_first = model(first, mask)["logits"]
            logits_second = model(second, mask)["logits"]
        self.assertTrue(torch.allclose(logits_first, logits_second, atol=1e-6))

    def test_shared_embedding_initialization(self):
        models = []
        for name in CONFIGS:
            torch.manual_seed(11)
            models.append(build_model(name, VOCAB_SIZE, CONFIGS[name]))
        for model in models[1:]:
            self.assertTrue(torch.equal(models[0].embedding.weight, model.embedding.weight))
        for model in models:
            self.assertTrue(torch.all(model.embedding.weight[0] == 0))

    def test_parameter_counts(self):
        counts = parameter_counts(make_model("cnn"))
        self.assertEqual(counts["total"], counts["embedding"] + counts["non_embedding"])
        self.assertGreater(counts["non_embedding"], 0)


if __name__ == "__main__":
    unittest.main()
