"""min_layernorm.py —— 层归一化 (LayerNorm)

对每个 token 的 d_model 维向量做归一化（均值 0、方差 1），
再用可学习的 gamma / beta 缩放平移，稳定训练。

这里手写而不是直接调用 nn.LayerNorm，是为了看清公式。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MinLayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta
