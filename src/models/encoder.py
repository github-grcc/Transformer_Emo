"""单层 Transformer 编码器：自注意力 + 残差/LayerNorm + 逐位置 FFN。"""

from __future__ import annotations

import torch
from torch import nn

from .attention import SingleHeadSelfAttention


class EncoderLayer(nn.Module):
    def __init__(self, dim: int = 64, ffn_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.self_attention = SingleHeadSelfAttention(dim, dropout=dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 自注意力 + 残差 + LayerNorm
        attended, attention = self.self_attention(x, attention_mask, return_attention)
        x1 = self.norm1(x + self.attention_dropout(attended))

        # 逐位置前馈网络 + 残差 + LayerNorm
        hidden = self.norm2(x1 + self.ffn_dropout(self.ffn(x1)))
        return hidden, attention
