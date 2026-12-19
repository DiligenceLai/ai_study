"""min_react.py —— 最小 ReAct 循环（Reason + Act）

ReAct 的核心：让 LLM 交替输出「思考」和「动作」，环境返回「观察」，
再把观察拼回上下文，循环直到给出 Final Answer。

约定文本格式（不依赖模型原生 function calling，任何模型都能用）：

    Thought: 我需要先算一下
    Action: calculator
    Action Input: {"expression": "(123+456)*3"}
    Observation: 1737              <- 由本程序执行工具后拼接
    Thought: 算出来了
    Final Answer: 1737
"""

from __future__ import annotations

import json
import re

from min_llm import BaseLLM
from min_memory import MinMemory
from min_tools import ToolBox

REACT_SYSTEM = """你是一个会用工具解决问题的助手。请严格按下面的格式输出，一次只输出一步：

Thought: 你的思考
Action: 工具名
Action Input: JSON 格式的参数

当你可以回答时，输出：
Thought: 我已经知道答案了
Final Answer: 最终答案

可用工具:
{tools}

{memory_context}
规则：每次只输出一个 Action 或一个 Final Answer；不要自己编造 Observation。"""


def parse_react(text: str) -> dict:
    """把 LLM 的文本解析成 thought / action / action_input / final。"""
    thought = ""
    m = re.search(r"Thought:\s*(.*?)(?=\n\s*(?:Action|Final Answer):|\Z)", text, re.S)
    if m:
        thought = m.group(1).strip()

    m = re.search(r"Final Answer:\s*(.*)", text, re.S)
    if m:
        return {"thought": thought, "final": m.group(1).strip()}

    m = re.search(r"Action:\s*(.+)", text)
    if not m:
        return {"thought": thought, "action": None, "action_input": {}, "final": None}
    action = m.group(1).strip()
    action_input: dict | str = {}

    # 支持两种写法：Action: calculator({"expression": "..."}) 或下一行 Action Input: {...}
    inline = re.match(r"(\w+)\s*[（(](.*)[)）]\s*$", action, re.S)
    if inline:
        action = inline.group(1)
        raw = inline.group(2).strip()
    else:
        m2 = re.search(r"Action Input:\s*(.*)", text, re.S)
        raw = m2.group(1).strip() if m2 else ""

    if raw:
        try:
            action_input = json.loads(raw)
        except json.JSONDecodeError:
            action_input = raw  # 不是 JSON 就原样当字符串传入
    return {"thought": thought, "action": action, "action_input": action_input, "final": None}


def react_loop(
    llm: BaseLLM,
    task: str,
    tools: ToolBox,
    memory: MinMemory,
    max_steps: int = 5,
    memory_context: str = "",
    verbose: bool = True,
) -> dict:
    """对单个任务（或计划中的一个步骤）跑 ReAct 循环。

    返回 {"answer": str, "ok": bool, "steps": int}
    ok=False 表示步数用尽还没给出 Final Answer。
    """
    system = REACT_SYSTEM.format(tools=tools.specs(), memory_context=memory_context)
    scratchpad = f"任务: {task}\n"
    steps = 0

    for steps in range(1, max_steps + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": scratchpad},
        ]
        # stop 防止模型自己编造 Observation
        text = llm.chat(messages, stop=["\nObservation:", "Observation:"]).strip()
        parsed = parse_react(text)

        if parsed["thought"]:
            memory.working.add("thought", parsed["thought"])
        if verbose:
            if parsed["thought"]:
                print(f"  Thought: {parsed['thought']}")

        if parsed["final"] is not None:
            memory.working.add("final", parsed["final"])
            if verbose:
                print(f"  Final Answer: {parsed['final']}")
            return {"answer": parsed["final"], "ok": True, "steps": steps}

        action = parsed["action"]
        if not action:
            # 模型没按格式输出：提示它重来
            scratchpad += f"\n{text}\n请严格按 Thought/Action/Action Input 或 Final Answer 格式输出。\n"
            continue

        observation = tools.run(action, parsed["action_input"])
        memory.working.add("action", f"{action}({parsed['action_input']})")
        memory.working.add("observation", observation)
        if verbose:
            print(f"  Action: {action} {parsed['action_input']}")
            print(f"  Observation: {observation}")

        scratchpad += f"\n{text}\nObservation: {observation}\n"

    return {"answer": "", "ok": False, "steps": steps}
