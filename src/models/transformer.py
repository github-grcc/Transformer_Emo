"""Transformer 主模型：位置编码 + 单层编码器 + 平均池化（工作流 §4.3）。"""

from __future__ import annotations

import math

import torch
from torch import nn

from .common import AttentionPooling, create_embedding, masked_max, masked_mean
from .encoder import EncoderLayer


class SinusoidalPositionalEncoding(nn.Module):
    """固定正弦/余弦位置编码，不参与训练。"""

    def __init__(self, dim: int, max_length: int = 512):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        encoding = torch.zeros(max_length, dim)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        ffn_dim: int = 128,
        dropout: float = 0.1,
        num_classes: int = 2,
        pooling: str = "mean",
    ):
        super().__init__()
        if pooling not in {"mean", "max", "attention"}:
            raise ValueError(f"未知池化方式：{pooling}")
        self.pooling = pooling
        self.embedding = create_embedding(vocab_size, embedding_dim)
        self.position = SinusoidalPositionalEncoding(embedding_dim)
        self.encoder = EncoderLayer(embedding_dim, ffn_dim, dropout)
        self.pooler = AttentionPooling(embedding_dim) if pooling == "attention" else None
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False,
        return_attention: bool = False,
    ) -> dict:
        # 词嵌入 + 固定位置编码
        x = self.position(self.embedding(input_ids))
        # 单层编码器，允许所有有效 token 双向交互
        hidden, attention = self.encoder(x, attention_mask, return_attention)
        # 池化排除 PAD 行；mean/max/attention 用于池化消融
        if self.pooling == "max":
            features = masked_max(hidden, attention_mask)
        elif self.pooling == "attention":
            features = self.pooler(hidden, attention_mask)
        else:
            features = masked_mean(hidden, attention_mask)
        logits = self.classifier(self.dropout(features))
        return {
            "logits": logits,
            "features": features if return_features else None,
            "attention": attention.unsqueeze(1) if return_attention else None,
        }
