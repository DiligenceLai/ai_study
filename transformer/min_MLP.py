"""min_MLP.py —— 最小前馈网络 (Feed-Forward Network / MLP)

Transformer 每个 block 里，注意力负责「token 之间交换信息」，
MLP 负责「对每个 token 独立做非线性变换」。

结构很简单：
    d_model -> d_ff (GELU) -> d_model
通常 d_ff = 4 * d_model。注意力得到的序列每个位置单独过这层，不混合位置。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MinMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, T, d_ff) -> (B, T, D)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
