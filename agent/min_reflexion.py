"""min_reflexion.py —— 最小 Reflexion（反思）

Reflexion 的流程：
    执行任务 -> 用简单规则判断成败 -> 失败则让 LLM 写一条「反思」
    -> 反思存进长期记忆 -> 带上反思重试

关键：反思不是安慰自己，而是一条可执行的经验，例如
    「上次失败是因为用了不存在的工具 web_search，下次应直接用 calculator」
下次做任务时长期记忆会把它召回进 prompt，避免重复犯错。

判断成败 evaluate() 用简单规则（不改用 LLM 打分，最小实现）：
    - 没拿到答案 -> 失败
    - 答案含「无法」「失败」「Error」等词 -> 失败
现实项目里可换成 LLM judge、单元测试或用户反馈。
"""

from __future__ import annotations

from min_llm import BaseLLM

FAIL_MARKERS = ["无法", "失败", "做不到", "Error", "error", "sorry", "抱歉"]

REFLECT_PROMPT = """【反思】你刚才执行下面的任务没有成功。

任务: {task}
执行过程:
{transcript}
失败原因: {reason}

请写一条简短、具体、下次能直接照做的经验教训（1-2 句）。
关注：哪里做错了？下次应该改用哪个工具或方法？只输出经验本身，不要输出别的。"""


def evaluate(task: str, answer: str) -> tuple[bool, str]:
    """判断任务是否成功，返回 (是否成功, 原因)。"""
    if not answer or not answer.strip():
        return False, "没有给出最终答案"
    if any(m in answer for m in FAIL_MARKERS):
        return False, f"答案显示任务未完成: {answer!r}"
    return True, ""


def reflect(llm: BaseLLM, task: str, transcript: str, reason: str) -> str:
    """让 LLM 根据失败过程写一条反思。"""
    prompt = REFLECT_PROMPT.format(task=task, transcript=transcript, reason=reason)
    return llm.chat([{"role": "user", "content": prompt}]).strip()
