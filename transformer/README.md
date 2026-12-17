# 最小 Transformer（组件拆解版）

文本输入 → 文字输出的最小 GPT 风格（decoder-only）Transformer，每个组件一个文件、可单独阅读。

## 组件一览

| 文件 | 作用 |
|---|---|
| `min_tokenize.py` | 字符级分词器：文本 ↔ id，含 `<pad>/<unk>/<bos>/<eos>` |
| `min_embedding.py` | 词嵌入 + 可学习位置嵌入 |
| `min_layernorm.py` | 手写 LayerNorm（公式可见） |
| `min_attention.py` | 多头因果自注意力（缩放点积 + tril 掩码） |
| `min_MLP.py` | 前馈网络 d_model → 4·d_model → d_model (GELU) |
| `min_block.py` | 一个 Block = Pre-Norm 残差 Attention + 残差 MLP |
| `min_model.py` | 组装完整模型 + `generate()` 自回归生成 |
| `min_transformer.py` | 形状演示：逐组件看张量怎么变 |
| `train.py` | 训练（next-token prediction）并保存模型 |
| `generate.py` | 加载模型，输入文字 → 输出文字 |
| `data/corpus.txt` | 训练语料（三首唐诗，训练时重复 8 遍） |

## 运行

```bash
python min_transformer.py      # 看各组件输入输出形状
python train.py                # 训练，约 1 分钟内 loss < 0.05，生成并保存
python generate.py --prompt 床前 --max_new 30
```

## 数据流

```
文本 → MinTokenizer → ids (B,T)
     → MinEmbedding (词嵌入+位置嵌入)
     → N × MinBlock [ LayerNorm → MinAttention → +残差 → LayerNorm → MinMLP → +残差 ]
     → LayerNorm → Linear → logits (B,T,vocab)
     → softmax/采样 → 下一个字 → 拼回输入循环 → 文字输出
```
