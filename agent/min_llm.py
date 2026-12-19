"""min_llm.py —— 最小 LLM 客户端（OpenAI 兼容接口）+ 离线演示用 MockLLM

Agent 的所有「思考」都来自一次 chat(messages) 调用。
只要接口是 OpenAI 兼容的（/chat/completions），换模型只改环境变量：

    OPENAI_API_KEY=...
    OPENAI_BASE_URL=https://api.openai.com/v1   (或任意兼容服务)
    OPENAI_MODEL=gpt-4o-mini
"""

from __future__ import annotations

import os
import re

import requests


class BaseLLM:
    def chat(self, messages: list[dict], stop: list[str] | None = None) -> str:
        raise NotImplementedError


class OpenAICompatLLM(BaseLLM):
    """调用 OpenAI 兼容的 chat/completions 接口。"""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout: int = 60,
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict], stop: list[str] | None = None) -> str:
        if not self.api_key:
            raise RuntimeError(
                "缺少 OPENAI_API_KEY。设置环境变量后再运行，或用 --mock 跑离线演示。"
            )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if stop:
            payload["stop"] = stop
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""


class MockLLM(BaseLLM):
    """离线演示用：不联网的规则型假模型。

    用来验证「Planning / Memory / Tool Use / ReAct / Reflexion」五个组件确实串起来了：
      - 第 1 次尝试：故意调用不存在的工具 web_search -> 失败
      - 反思写入长期记忆后
      - 第 2 次尝试：看到过往反思 -> 改用 calculator -> 成功

    它不是真 LLM，只是按提示词里的标记返回固定脚本。
    """

    def __init__(self):
        self.plan_count = 0  # 第几次做计划 = 第几次尝试

    def chat(self, messages: list[dict], stop: list[str] | None = None) -> str:
        full = "\n".join(m["content"] for m in messages)
        if "【规划】" in full:
            return self._plan(full)
        if "【反思】" in full:
            return self._reflect(full)
        if "【汇总】" in full:
            return self._summary(full)
        return self._react(full)

    # ---- 规划 ----
    def _plan(self, full: str) -> str:
        self.plan_count += 1
        steps = ["理解任务要求"]
        if "计算" in full:
            steps.append("用计算器计算 (123+456)*3")
        else:
            steps.append("完成用户任务")
        return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))

    # ---- ReAct ----
    def _react(self, full: str) -> str:
        attempt = self.plan_count
        # 如果 prompt 里带着上次失败留下的长期记忆/反思，就直接走正确路径
        if "上次失败是因为" in full:
            attempt = max(attempt, 2)
        if attempt <= 1:
            # 第一次尝试：不会用工具，失败
            if "Observation:" not in full:
                return (
                    "Thought: 我先上网搜一下相关资料。\n"
                    "Action: web_search\n"
                    'Action Input: {"query": "123+456 乘以 3"}'
                )
            return "Final Answer: 抱歉，我无法完成这个任务。"

        # 第二次尝试：看到长期记忆中的反思后，走正确路径
        if "理解" in full:
            return "Final Answer: 任务要求计算 (123+456)*3 的值。"

        if "Observation:" not in full:
            return (
                "Thought: 上次反思提醒我别用不存在的工具，直接用 calculator。\n"
                "Action: calculator\n"
                'Action Input: {"expression": "(123+456)*3"}'
            )
        obs = re.findall(r"Observation:\s*(.+)", full)
        value = obs[-1].strip() if obs else "1737"
        return f"Final Answer: {value}"

    # ---- 反思 ----
    def _reflect(self, full: str) -> str:
        return (
            "上次失败是因为调用了不存在的工具 web_search。"
            "下次应该先看可用工具列表，直接用 calculator 计算 (123+456)*3。"
        )

    # ---- 汇总 ----
    def _summary(self, full: str) -> str:
        # 从「步骤 -> 答案」里取最后一个非空答案
        rows = re.findall(r"\d+\.\s.*?\s->\s(.+)", full)
        return rows[-1].strip() if rows else "（无结果）"
