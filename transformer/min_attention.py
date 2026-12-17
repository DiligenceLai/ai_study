"""min_attention.py —— 因果自注意力 (Causal Self-Attention)

只保留 Transformer 的核心：缩放点积注意力 + 多头 + 因果掩码。

步骤（单个 head，Q/K/V 形状均为 (T, d_head)）：
  1. scores = Q @ K^T / sqrt(d_head)      —— 两两 token 的相似度, 形状 (T, T)
  2. 因果掩码: 位置 i 只能看到 j <= i（不能偷看未来的词）
  3. attn = softmax(scores, dim=-1)        —— 每行权重和为 1
  4. out = attn @ V                        —— 按权重对 V 加权求和

多头(multi-head)：把 d_model 拆成 n_heads 份并行做注意力，
让不同 head 关注不同的关系（如相邻字、押韵、语法等），最后拼回 d_model。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MinAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 一次线性变换同时得到 Q、K、V（等价于三个独立 Linear）
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # 多头拼接后的输出投影
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        # 1) 生成 Q/K/V: (B, T, D) -> (B, T, 3D) -> 拆成三份
        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=-1)

        # 2) 拆成多头: (B, T, D) -> (B, H, T, Dh)
        q = q.view(B, T, H, Dh).transpose(1, 2)
        k = k.view(B, T, H, Dh).transpose(1, 2)
        v = v.view(B, T, H, Dh).transpose(1, 2)

        # 3) 缩放点积注意力: (B, H, T, Dh) @ (B, H, Dh, T) -> (B, H, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)

        # 4) 因果掩码：只允许看到当前位置及之前
        #    tril 生成下三角为 1 的矩阵，被遮住的位置填 -inf，softmax 后权重为 0
        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        # 5) softmax 得到注意力权重
        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0:
            attn = F.dropout(attn, p=self.dropout, training=self.training)

        # 6) 加权求和 V: (B, H, T, T) @ (B, H, T, Dh) -> (B, H, T, Dh)
        out = attn @ v

        # 7) 合并多头: (B, H, T, Dh) -> (B, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        # 8) 输出投影
        return self.proj(out)
