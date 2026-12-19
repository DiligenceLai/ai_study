"""min_memory.py —— 最小 Memory（记忆）

分两类，和真实 Agent 框架里的划分一致：

1. WorkingMemory（短期 / 工作记忆）
   当前这一轮任务的中间消息：计划、ReAct 的 Thought/Action/Observation、步骤结果。
   特点：会话结束就丢，太长可截断。

2. LongTermMemory（长期记忆）
   跨任务保留的经验：事实、任务结果、反思（Reflexion 写入的就是这里）。
   特点：落到 JSON 文件，按关键词检索，下次任务开头先 recall 出来放进 prompt。

Memory 的价值：让 Agent 不每次都从零开始，避免重复犯错（反思记忆）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path


class WorkingMemory:
    """一轮任务内的临时记录。"""

    def __init__(self, max_chars: int = 8000):
        self.items: list[dict] = []
        self.max_chars = max_chars

    def add(self, role: str, content: str) -> None:
        self.items.append({"role": role, "content": content})
        self._trim()

    def _trim(self) -> None:
        """超长就丢掉最旧的（保留系统/第一条之外的最新记录）。"""
        while len(self.text()) > self.max_chars and len(self.items) > 2:
            self.items.pop(0)

    def text(self) -> str:
        return "\n".join(f"[{it['role']}] {it['content']}" for it in self.items)

    def clear(self) -> None:
        self.items.clear()


class LongTermMemory:
    """跨任务的长期记忆（简单关键词检索版）。"""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []  # {"kind": "fact"|"result"|"reflection", "text": str}
        if self.path and self.path.exists():
            self._load()

    # ---------- 写 ----------
    def add(self, text: str, kind: str = "fact") -> None:
        text = text.strip()
        if not text:
            return
        # 去重：完全相同的不重复存
        if any(it["text"] == text for it in self.items):
            return
        self.items.append({"kind": kind, "text": text})
        if self.path:
            self._save()

    # ---------- 读 ----------
    @staticmethod
    def _tokens(s: str) -> set[str]:
        """极简切词：英文/数字按词，中文按单字。够用来做关键词匹配。"""
        en = set(re.findall(r"[a-zA-Z0-9_]+", s.lower()))
        zh = set(re.findall(r"[\u4e00-\u9fff]", s))
        return en | zh

    def search(self, query: str, k: int = 3, kind: str | None = None) -> list[dict]:
        """按关键词重合度打分，返回最相关的 k 条。"""
        q = self._tokens(query)
        if not q:
            return []
        scored = []
        for it in self.items:
            if kind and it["kind"] != kind:
                continue
            overlap = len(q & self._tokens(it["text"]))
            if overlap > 0:
                scored.append((overlap, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:k]]

    def as_context(self, query: str, k: int = 3) -> str:
        """检索并拼成一段可放进 prompt 的文本。"""
        hits = self.search(query, k=k)
        if not hits:
            return ""
        lines = ["【长期记忆 / 过往经验】（来自以前的任务，供参考）"]
        for it in hits:
            tag = {"reflection": "反思", "result": "结果", "fact": "事实"}.get(it["kind"], "记忆")
            lines.append(f"- [{tag}] {it['text']}")
        return "\n".join(lines)

    def dump(self) -> str:
        return "\n".join(f"[{it['kind']}] {it['text']}" for it in self.items)

    # ---------- 持久化 ----------
    def _load(self) -> None:
        assert self.path
        self.items = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        assert self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.items, ensure_ascii=False, indent=2), encoding="utf-8"
        )


class MinMemory:
    """把短期和长期记忆合成一个门面，Agent 只和它打交道。"""

    def __init__(self, path: str | Path | None = None):
        self.working = WorkingMemory()
        self.long_term = LongTermMemory(path)

    def remember(self, text: str, kind: str = "fact") -> None:
        self.long_term.add(text, kind=kind)

    def recall_text(self, query: str, k: int = 3) -> str:
        return self.long_term.as_context(query, k=k)

    def reset_working(self) -> None:
        self.working.clear()
