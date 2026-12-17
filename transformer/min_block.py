"""min_block.py —— 一个 Transformer Block

把前面拆开的组件组装起来，采用 GPT 风格的 Pre-Norm + 残差连接：

    x = x + Attention(LayerNorm(x))   # 先归一化再算注意力，结果加回原输入(残差)
    x = x + MLP(LayerNorm(x))         # 同上，再接一个前馈网络

残差让梯度能直通，深层堆叠也能稳定训练。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from min_attention import MinAttention
from min_MLP import MinMLP
from min_layernorm import MinLayerNorm


class MinBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.ln1 = MinLayerNorm(d_model)
        self.attn = MinAttention(d_model, n_heads, dropout)
        self.ln2 = MinLayerNorm(d_model)
        self.mlp = MinMLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # 注意力子层 + 残差
        x = x + self.mlp(self.ln2(x))   # MLP 子层 + 残差
        return x
