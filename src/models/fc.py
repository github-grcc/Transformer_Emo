"""全连接基线：平均词嵌入 + MLP（工作流 §4.1）。"""

from __future__ import annotations

import torch
from torch import nn

from .common import create_embedding, masked_mean


class FCClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = create_embedding(vocab_size, embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False,
        return_attention: bool = False,
    ) -> dict:
        embedded = self.embedding(input_ids)          # [B,L,D]
        features = masked_mean(embedded, attention_mask)  # [B,D]
        logits = self.classifier(features)            # [B,2]
        return {
            "logits": logits,
            "features": features if return_features else None,
            "attention": None,  # FC 没有注意力
        }
