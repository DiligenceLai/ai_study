"""min_embedding.py —— 词嵌入 + 位置嵌入

Transformer 本身没有顺序概念，所以要把两件事加在一起：
  1. 词嵌入(tok_emb): 把 token id 查表变成一个 d_model 维向量
  2. 位置嵌入(pos_emb): 给每个位置一个可学习的向量，让模型知道先后顺序

输出形状: (batch, seq_len, d_model)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MinEmbedding(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, d_model: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.max_len = max_len

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) 整数 id
        B, T = idx.shape
        assert T <= self.max_len, f"序列长度 {T} 超过 max_len={self.max_len}"
        positions = torch.arange(T, device=idx.device)  # (T,)
        # (B, T, D) = (B, T, D) + (T, D)  —— 广播加到每个样本上
        return self.tok_emb(idx) + self.pos_emb(positions)
