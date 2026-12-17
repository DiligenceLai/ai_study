"""min_model.py —— 最小 Transformer 语言模型 (GPT 风格, decoder-only)

把拆开的组件组装成完整模型：

    文本 ids (B, T)
      -> MinEmbedding          词嵌入 + 位置嵌入
      -> N × MinBlock          Attention + MLP
      -> MinLayerNorm          最终归一化
      -> Linear (lm_head)      映射到词表大小的 logits
      -> logits (B, T, vocab)

训练目标：给定前面的字，预测下一个字（next-token prediction）。
推理时用 generate(): 预测下一个字 -> 接到输入后面 -> 再预测，逐个生成文字。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from min_block import MinBlock
from min_embedding import MinEmbedding
from min_layernorm import MinLayerNorm


class MinTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int = 128,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_len = max_len
        self.embed = MinEmbedding(vocab_size, max_len, d_model)
        self.blocks = nn.ModuleList(
            [MinBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_f = MinLayerNorm(d_model)
        # 语言模型头：把隐藏向量映射到每个 token 的打分(logits)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # 参数共享：输出层权重和输入词嵌入共用，减少参数（GPT-2 做法，可省）
        self.lm_head.weight = self.embed.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) token ids -> logits: (B, T, vocab_size)"""
        assert idx.shape[1] <= self.max_len, f"序列长度超过 max_len={self.max_len}"
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 40,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """自回归生成：逐个预测下一个 token 并拼到序列后面。

        idx: (B, T) 提示词 ids
        返回: (B, T + max_new_tokens)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # 超过 max_len 时只保留最近的片段（位置编码有限）
            idx_cond = idx[:, -self.max_len :]
            logits = self(idx_cond)[:, -1, :]  # 只用最后一个位置的预测

            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
        return idx
