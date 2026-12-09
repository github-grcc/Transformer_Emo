"""三个模型共用的 embedding 初始化和 masked mean。"""

from __future__ import annotations

import torch
from torch import nn

EMBEDDING_STD = 0.1


def create_embedding(vocab_size: int, embedding_dim: int, padding_idx: int = 0) -> nn.Embedding:
    """显式初始化，保证同一随机种子下三个模型拿到相同的初始 embedding。"""
    embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
    nn.init.normal_(embedding.weight, mean=0.0, std=EMBEDDING_STD)
    with torch.no_grad():
        embedding.weight[padding_idx].zero_()
    return embedding


def masked_mean(x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """只在真实 token 上求平均，PAD 不参与句向量。"""
    weights = attention_mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def parameter_counts(model: nn.Module) -> dict:
    """同时报告总参数量和非 embedding 参数量，便于解释容量差异。"""
    total = sum(parameter.numel() for parameter in model.parameters())
    embedding = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("embedding.")
    )
    return {"total": total, "embedding": embedding, "non_embedding": total - embedding}
