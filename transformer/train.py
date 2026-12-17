"""train.py —— 训练最小 Transformer，并让它生成文字

运行:
    python train.py

流程:
  1. 读取 data/corpus.txt 语料
  2. MinTokenizer.fit 构建字符词表
  3. 把语料切成定长片段，做 next-token prediction 训练
  4. 训练完成后，给定一个开头，自回归生成文字
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from min_model import MinTransformer
from min_tokenize import EOS, MinTokenizer

HERE = Path(__file__).parent
torch.manual_seed(0)

# ---------------- 超参数 ----------------
BLOCK_SIZE = 32      # 训练时每个片段的长度(上下文窗口)
BATCH_SIZE = 16
STEPS = 800          # 训练步数
LR = 3e-3
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2


def get_batch(data: torch.Tensor, block_size: int, batch_size: int):
    """从数据流中随机采样 batch 个 (x, y) 片段。
    y 是 x 向右错一位的「下一个 token」，训练目标就是让模型预测 y。
    """
    max_start = len(data) - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    return x, y


def main():
    # 1) 读语料
    text = (HERE / "data" / "corpus.txt").read_text(encoding="utf-8")
    # 重复几遍让最小模型更容易记住这些诗
    text = text * 8

    # 2) 分词器
    tok = MinTokenizer.fit(text)
    ids = torch.tensor(tok.encode(text, add_bos=False, add_eos=False), dtype=torch.long)
    print(f"语料字符数: {len(text)} | 词表大小: {tok.vocab_size}")

    # 3) 模型
    model = MinTransformer(
        vocab_size=tok.vocab_size,
        max_len=BLOCK_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    # 4) 训练
    model.train()
    for step in range(1, STEPS + 1):
        x, y = get_batch(ids, BLOCK_SIZE, BATCH_SIZE)
        logits = model(x)                          # (B, T, vocab)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),   # (B*T, vocab)
            y.reshape(-1),                         # (B*T,)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 100 == 0 or step == 1:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    # 5) 生成：文字输入 -> 文字输出
    prompt = "春眠不觉"
    prompt_ids = torch.tensor(
        [tok.encode(prompt, add_bos=False, add_eos=False)], dtype=torch.long
    )
    out = model.generate(prompt_ids, max_new_tokens=40, temperature=0.8, top_k=10)
    print("\n--- 生成结果 ---")
    print(prompt + tok.decode(out[0, prompt_ids.shape[1] :].tolist()))

    # 6) 保存模型与分词器，供 generate.py 使用
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": dict(
                vocab_size=tok.vocab_size,
                max_len=BLOCK_SIZE,
                d_model=D_MODEL,
                n_heads=N_HEADS,
                n_layers=N_LAYERS,
            ),
        },
        HERE / "min_transformer.pt",
    )
    tok.save(HERE / "tokenizer.json")
    print("\n已保存 min_transformer.pt 和 tokenizer.json")


if __name__ == "__main__":
    main()
