"""手写单头缩放点积自注意力（工作流 §4.3）。"""

from __future__ import annotations

import torch
from torch import nn


class SingleHeadSelfAttention(nn.Module):
    """课程要求的手写实现：不使用 nn.MultiheadAttention 或 SDPA。"""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.scale = dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 1. Q/K/V 线性投影
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # 2. 缩放点积打分 [B,L,L]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 3. PAD 作为 key 时置为 -inf，softmax 后权重为 0
        scores = scores.masked_fill(~attention_mask[:, None, :], float("-inf"))

        # 4. 每行 query 对 key 做 softmax，得到注意力权重
        attention = torch.softmax(scores, dim=-1)

        # 5. 返回 dropout 前的权重供可视化；实际传播使用 dropout 后的权重
        dropped = self.attention_dropout(attention)
        context = torch.matmul(dropped, v)

        # 6. 输出投影 Wo
        return self.output(context), (attention if return_attention else None)
