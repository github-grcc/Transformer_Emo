"""多卷积核 TextCNN 基线（工作流 §4.2）。"""

from __future__ import annotations

import torch
from torch import nn

from .common import create_embedding


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_filters: int = 32,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = create_embedding(vocab_size, embedding_dim)
        self.num_filters = num_filters
        self.kernel_sizes = tuple(kernel_sizes)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, num_filters, kernel_size=kernel)
            for kernel in self.kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(self.kernel_sizes), num_classes)

    @staticmethod
    def _masked_max(activations: torch.Tensor, attention_mask: torch.Tensor, kernel: int) -> torch.Tensor:
        """只有完全由真实 token 组成的窗口才参与最大池化。"""
        lengths = attention_mask.sum(dim=1)
        valid_count = (lengths - kernel + 1).clamp_min(0)
        positions = torch.arange(activations.size(2), device=activations.device).unsqueeze(0)
        valid = positions < valid_count.unsqueeze(1)  # [B,T]
        masked = activations.masked_fill(~valid.unsqueeze(1), float("-inf"))
        pooled = masked.max(dim=2).values
        # 没有有效窗口时输出全零，避免 -inf 进入分类器或产生 NaN 梯度
        return torch.where(valid.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_features: bool = False,
        return_attention: bool = False,
    ) -> dict:
        embedded = self.embedding(input_ids).transpose(1, 2)  # [B,D,L]
        branches = []
        for kernel, convolution in zip(self.kernel_sizes, self.convolutions):
            if embedded.size(2) < kernel:
                branches.append(embedded.new_zeros(embedded.size(0), self.num_filters))
                continue
            activations = torch.relu(convolution(embedded))  # [B,F,L-k+1]
            branches.append(self._masked_max(activations, attention_mask, kernel))
        features = torch.cat(branches, dim=1)  # [B,F*3]
        logits = self.classifier(self.dropout(features))
        return {
            "logits": logits,
            "features": features if return_features else None,
            "attention": None,
        }
