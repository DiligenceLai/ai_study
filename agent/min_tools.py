"""min_tools.py —— 最小 Tool Use（工具系统）

Tool Use 要做三件事：
  1. 注册工具（名字、描述、参数、执行函数）
  2. 把工具描述写进 prompt，让 LLM 知道有哪些工具可用
  3. 解析 LLM 给出的 Action，执行对应函数，返回 Observation（出错也要变成文本，不能崩）

内置 4 个最小工具：calculator / read_file / write_file / list_dir
（文件工具限制在 workdir 内，防止误写到别处）
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Tool:
    name: str
    description: str
    func: callable


class ToolBox:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str):
        def deco(func):
            self._tools[name] = Tool(name, description, func)
            return func

        return deco

    def specs(self) -> str:
        """给 LLM 看的工具清单。"""
        return "\n".join(
            f"- {t.name}: {t.description}" for t in self._tools.values()
        )

    def run(self, name: str, args: dict | str) -> str:
        """执行工具；任何异常都转成文本 Observation，不打断循环。"""
        if name not in self._tools:
            return f"Error: 未知工具 '{name}'。可用工具: {', '.join(self._tools)}"
        if isinstance(args, str):
            args = {"input": args}
        try:
            result = self._tools[name].func(**args)
        except Exception as e:  # noqa: BLE001
            return f"Error: {type(e).__name__}: {e}"
        return str(result)


# ---------------- 安全计算器：用 ast 白名单，不用 eval ----------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("只支持数字和 + - * / // % ** 运算")


def _calculator(expression: str) -> str:
    value = _eval_node(ast.parse(expression, mode="eval"))
    return str(value)


def default_toolbox(workdir: str | Path = ".") -> ToolBox:
    """创建带 4 个内置工具的工具箱。"""
    root = Path(workdir).resolve()
    tb = ToolBox()

    tb.register("calculator", '四则运算计算器，参数: {"expression": "字符串表达式"}' )(
        _calculator
    )

    def _safe_path(p: str) -> Path:
        path = (root / p).resolve()
        if root not in path.parents and path != root:
            raise PermissionError(f"路径超出工作目录: {p}")
        return path

    @tb.register("read_file", '读取文件内容，参数: {"path": "文件路径"}')
    def read_file(path: str) -> str:
        return _safe_path(path).read_text(encoding="utf-8")

    @tb.register("write_file", '写入文件，参数: {"path": "路径", "content": "内容"}')
    def write_file(path: str, content: str) -> str:
        p = _safe_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"已写入 {p.name} ({len(content)} 字符)"

    @tb.register("list_dir", '列出目录文件，参数: {"path": "目录, 可省略"}')
    def list_dir(path: str = ".") -> str:
        return "\n".join(sorted(x.name for x in _safe_path(path).iterdir()))

    return tb
