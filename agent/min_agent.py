"""min_agent.py —— 把五个组件串起来的 MinAgent

五个组件各一个文件，这里只负责编排：

    Planning  (min_planning)  任务 -> 步骤计划
    ReAct     (min_react)     每个步骤：Thought -> Action -> Observation 循环
    Tool Use  (min_tools)     calculator / read_file / write_file / list_dir
    Memory    (min_memory)    WorkingMemory(本轮) + LongTermMemory(跨任务, 落盘)
    Reflexion (min_reflexion) 失败 -> 写反思 -> 存长期记忆 -> 重试

一次 run(task) 的流程：

    1. 从长期记忆回忆相关经验 (Memory.recall)
    2. 规划步骤 (Planning)
    3. 逐步用 ReAct + 工具执行 (ReAct + Tool Use)
    4. 判断成败 (Reflexion.evaluate)
       - 成功: 结果写入长期记忆，结束
       - 失败: 反思写入长期记忆，带着反思重试（最多 max_attempts 次）

运行:
    python min_agent.py "计算 (123+456)*3"            # 真实 LLM，需配 OPENAI_* 环境变量
    python min_agent.py --mock "计算 (123+456)*3"     # 离线演示（不需要网络/API Key）
"""

from __future__ import annotations

import argparse
from pathlib import Path

from min_llm import BaseLLM, MockLLM, OpenAICompatLLM
from min_memory import MinMemory
from min_planning import make_plan, run_plan
from min_react import react_loop
from min_reflexion import evaluate, reflect
from min_tools import default_toolbox


class MinAgent:
    def __init__(
        self,
        llm: BaseLLM,
        workdir: str | Path = ".",
        memory_path: str | Path | None = None,
        max_plan_steps: int = 5,
        max_react_steps: int = 5,
        max_attempts: int = 3,
        verbose: bool = True,
    ):
        self.llm = llm
        self.tools = default_toolbox(workdir)
        self.memory = MinMemory(memory_path)
        self.max_plan_steps = max_plan_steps
        self.max_react_steps = max_react_steps
        self.max_attempts = max_attempts
        self.verbose = verbose

    def log(self, *args) -> None:
        if self.verbose:
            print(*args)

    def _attempt(self, task: str, memory_context: str) -> tuple[bool, str, str]:
        """一次完整尝试：规划 + 逐步 ReAct 执行。返回 (成功?, 答案, 过程记录)。"""
        self.memory.reset_working()

        plan = make_plan(
            self.llm,
            task,
            max_steps=self.max_plan_steps,
            memory_context=memory_context,
            verbose=self.verbose,
        )

        results = self._run_plan(task, plan, memory_context)

        # 逐步骤判断成败（某步没跑完或答案显示失败，整次尝试就失败）
        transcript = self.memory.working.text()
        for r in results:
            step_ok, step_reason = evaluate(r["step"], r["answer"])
            if not r["ok"] or not step_ok:
                reason = step_reason or "步骤未完成"
                return False, r["answer"], transcript + f"\n失败原因: {reason}"

        answers = [r["answer"] for r in results if r["answer"]]
        if not answers:
            return False, "", transcript + "\n失败原因: 没有任何步骤产出答案"

        # 单步骤任务直接返回那一步答案；多步骤用汇总 LLM 合并
        answer = answers[0] if len(answers) == 1 else self._summarize(task, results)
        ok, reason = evaluate(task, answer)
        transcript = self.memory.working.text()
        return ok, answer, transcript + (f"\n失败原因: {reason}" if reason else "")

    def _run_plan(self, task: str, plan: list[str], memory_context: str) -> list[dict]:
        """执行计划（把 tools 传给 react_loop）。"""
        results = []
        for i, step in enumerate(plan, 1):
            self.log(f"\n【Step {i}/{len(plan)}】{step}")
            step_task = f"总任务: {task}\n当前步骤: {step}"
            r = react_loop(
                self.llm,
                step_task,
                tools=self.tools,
                memory=self.memory,
                max_steps=self.max_react_steps,
                memory_context=memory_context,
                verbose=self.verbose,
            )
            results.append({"step": step, "answer": r["answer"], "ok": r["ok"]})
            self.memory.working.add("step_result", f"{step} -> {r['answer'] or '(失败)'}")
            self.log(f"  步骤结果: {r['answer'] or '(未完成)'}")
        return results

    def _summarize(self, task: str, results: list[dict]) -> str:
        steps_text = "\n".join(f"{i + 1}. {r['step']} -> {r['answer']}" for i, r in enumerate(results))
        prompt = (
            f"【汇总】根据以下各步骤结果，用一句话回答总任务。\n"
            f"任务: {task}\n步骤结果:\n{steps_text}\n"
            f"直接输出答案内容本身，不要加任何前缀。\n"
        )
        return self.llm.chat([{"role": "user", "content": prompt}]).strip()

    def run(self, task: str) -> dict:
        """完整流程：记忆 -> 规划 -> ReAct 执行 -> 反思重试。"""
        self.log(f"【任务】{task}")
        memory_context = self.memory.recall_text(task, k=3)
        if memory_context:
            self.log(f"\n{memory_context}")

        attempt = 0
        last_answer = ""
        for attempt in range(1, self.max_attempts + 1):
            self.log(f"\n========== 尝试 {attempt}/{self.max_attempts} ==========")
            ok, answer, transcript = self._attempt(task, memory_context)
            last_answer = answer
            if ok:
                self.log("\n【结果】成功")
                # 成功结果也存入长期记忆，供以后参考
                self.memory.remember(f"任务「{task}」完成，答案: {answer}", kind="result")
                return {"ok": True, "answer": answer, "attempts": attempt}

            # 失败 -> 反思 -> 写入长期记忆 -> 下次尝试自动带上
            self.log(f"\n【结果】失败：{answer or '(无答案)'}")
            reflection = reflect(self.llm, task, transcript, answer or "未完成")
            self.log(f"【反思】{reflection}")
            self.memory.remember(reflection, kind="reflection")
            memory_context = self.memory.recall_text(task, k=3)

        self.log(f"\n【结果】尝试 {attempt} 次后仍未成功")
        return {"ok": False, "answer": last_answer, "attempts": attempt}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="*", default=["计算 (123+456)*3"])
    parser.add_argument("--mock", action="store_true", help="离线演示，用 MockLLM 不联网")
    parser.add_argument("--memory", default="agent_memory.json")
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()

    task = " ".join(args.task)
    llm = MockLLM() if args.mock else OpenAICompatLLM()
    agent = MinAgent(
        llm,
        workdir=Path(__file__).parent,
        memory_path=Path(__file__).parent / args.memory,
        max_attempts=args.attempts,
    )
    result = agent.run(task)
    print("\n最终结果:", result)


if __name__ == "__main__":
    main()
