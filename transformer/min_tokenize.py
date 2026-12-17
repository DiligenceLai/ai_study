"""min_tokenize.py —— 最小分词器（字符级 char-level tokenizer）

作用：把「文字」和「数字 id 序列」互相转换。
Transformer 只能处理数字，所以文本输入 -> id，模型输出 id -> 文本。

最小实现只做字符级切分：
    每个汉字 / 标点 / 字母 就是一个 token。
真实模型里会用 BPE / SentencePiece 等子词分词器，接口类似。
"""

from __future__ import annotations

import json
from pathlib import Path

PAD = "<pad>"  # 填充符（本最小示例基本用不到，保留占位）
UNK = "<unk>"  # 未知字符
BOS = "<bos>"  # 序列开始
EOS = "<eos>"  # 序列结束


class MinTokenizer:
    SPECIALS = [PAD, UNK, BOS, EOS]

    def __init__(self, chars: list[str] | None = None):
        # itos: id -> token, stoi: token -> id
        self.itos: list[str] = list(self.SPECIALS) + (list(chars) if chars else []) # 下标是id，value是token
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    # ---------- 构建 ----------
    @classmethod
    def fit(cls, text: str) -> "MinTokenizer":
        """从语料中统计字符表（按字典序排序保证可复现）。"""
        chars = sorted(set(text))
        tok = cls(chars) # 构建一个分词器
        # 未收录进词表的字符统一映射到 <unk>
        return tok

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    # ---------- 编码 / 解码 ----------
    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """文本 -> id 列表。"""
        ids = [self.stoi.get(ch, self.stoi[UNK]) for ch in text]
        if add_bos:
            ids = [self.stoi[BOS]] + ids
        if add_eos:
            ids = ids + [self.stoi[EOS]]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """id 列表 -> 文本。"""
        specials = set(self.SPECIALS) if skip_special else set()
        return "".join(
            self.itos[i] for i in ids if 0 <= i < len(self.itos) and self.itos[i] not in specials
        )

    # ---------- 保存 / 加载 ----------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "MinTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.itos = data["itos"]
        tok.stoi = {tok_: i for i, tok_ in enumerate(tok.itos)}
        return tok


if __name__ == "__main__":
    # 自测：文本 <-> id 往返
    text = "春眠不觉晓，处处闻啼鸟。"
    tok = MinTokenizer.fit(text)
    ids = tok.encode(text)
    print("词表大小:", tok.vocab_size)
    print("文本:", text)
    print("ids :", ids)
    print("还原:", tok.decode(ids))
