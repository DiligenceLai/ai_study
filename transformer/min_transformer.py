"""min_transformer.py —— 各组件串联的形状演示（不训练，只看数据怎么流）

运行: python min_transformer.py
"""

from __future__ import annotations

import torch

from min_attention import MinAttention
from min_block import MinBlock
from min_embedding import MinEmbedding
from min_MLP import MinMLP
from min_model import MinTransformer
from min_tokenize import MinTokenizer

text = "春眠不觉晓，处处闻啼鸟。"
tok = MinTokenizer.fit(text) # 构建一个分词器
ids = torch.tensor([tok.encode(text)], dtype=torch.long)
print(f"1. min_tokenize : 文本 {text} -> ids {tuple(ids.shape)}  {ids.tolist()[0]}")

V, D, H = tok.vocab_size, 32, 4
emb = MinEmbedding(V, max_len=64, d_model=D)
x = emb(ids)
print(f"2. min_embedding: ids -> x    {tuple(x.shape)}")

attn = MinAttention(D, H)
a = attn(x)
print(f"3. min_attention: x -> x      {tuple(a.shape)}")

mlp = MinMLP(D)
m = mlp(x)
print(f"4. min_MLP      : x -> x      {tuple(m.shape)}")

blk = MinBlock(D, H)
b = blk(x)
print(f"5. min_block    : x -> x      {tuple(b.shape)}")

model = MinTransformer(V, max_len=64, d_model=D, n_heads=H, n_layers=2)
logits = model(ids)
print(f"6. min_model    : ids -> logits {tuple(logits.shape)}")
print(f"   -> 每个位置对 {V} 个词打分，取 argmax 即预测的下一个字")
