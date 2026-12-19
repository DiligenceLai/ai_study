"""min_planning.py —— 最小 Planning（规划）

先让 LLM 把任务拆成若干步骤（Plan），再逐步执行：
    任务 -> [步骤1, 步骤2, ...] -> 每步交给 ReAct 执行 -> 汇总结果

这样做的好处：复杂任务不会一步卡死，某步失败还能知道是哪一步。
本实现保持最小：规划一次，逐步执行；某步失败时不重规划（够用，可扩展）。
"""

from __future__ import annotations

import re

from min_llm import BaseLLM

PLAN_PROMPT = """【规划】请把下面的任务拆成不超过 {n} 个清晰、可执行的步骤。
只输出编号列表，每行一个步骤，不要解释。

任务: {task}

{memory_context}
"""


def parse_plan(text: str) -> list[str]:
    """从编号/无序列表中解析步骤。"""
    steps = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(?:\d+[.、)]|[-*])\s*(.+)$", line)
        if m:
            steps.append(m.group(1).strip())
    return steps or [ln.strip() for ln in text.splitlines() if ln.strip()]


def make_plan(
    llm: BaseLLM,
    task: str,
    max_steps: int = 5,
    memory_context: str = "",
    verbose: bool = True,
) -> list[str]:
    messages = [
        {
            "role": "user",
            "content": PLAN_PROMPT.format(n=max_steps, task=task, memory_context=memory_context),
        }
    ]
    text = llm.chat(messages)
    plan = parse_plan(text)
    if verbose:
        print("【Plan】")
        for i, s in enumerate(plan, 1):
            print(f"  {i}. {s}")
    return plan


def run_plan(
    llm: BaseLLM,
    task: str,
    plan: list[str],
    react_fn,  # 传入 react_loop，避免循环 import
    memory,
    max_steps_per_op: int = 5,
    memory_context: str = "",
    verbose: bool = True,
) -> list[dict]:
    """依次执行计划中的每一步，返回每步结果。"""
    results = []
    for i, step in enumerate(plan, 1):
        if verbose:
            print(f"\n【Step {i}/{len(plan)}】{step}")
        step_task = f"总任务: {task}\n当前步骤: {step}"
        r = react_fn(
            llm,
            step_task,
            memory=memory,
            max_steps=max_steps_per_op,
            memory_context=memory_context,
            verbose=verbose,
        )
        results.append({"step": step, "answer": r["answer"], "ok": r["ok"]})
        memory.working.add("step_result", f"{step} -> {r['answer'] or '(失败)'}")
        if verbose:
            print(f"  步骤结果: {r['answer'] or '(未完成)'}")
    return results
