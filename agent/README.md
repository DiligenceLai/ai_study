# MinAgent

一个最小但组件拆开的 Agent：**Planning + Memory + Tool Use + ReAct + Reflexion**，
文本输入任务 → 调用工具 → 文本输出答案。每个概念一个文件，方便单独阅读/替换。

## 组件一览

| 文件 | 职责 | 关键点 |
|---|---|---|
| `min_llm.py` | LLM 客户端 | OpenAI 兼容接口；另有离线 `MockLLM` 用于演示 |
| `min_tools.py` | Tool Use | 注册/描述/执行工具；`calculator`(ast 白名单), `read_file`, `write_file`, `list_dir`；异常转 Observation |
| `min_memory.py` | Memory | `WorkingMemory`(本轮临时) + `LongTermMemory`(跨任务, JSON 落盘, 关键词检索) |
| `min_react.py` | ReAct | 解析 Thought / Action / Action Input / Final Answer，循环直到答案或步数上限 |
| `min_planning.py` | Planning | 任务 → 编号步骤列表；逐步执行 |
| `min_reflexion.py` | Reflexion | 规则判断成败 → 让 LLM 写经验 → 存长期记忆 → 重试 |
| `min_agent.py` | 编排 | 把上面 5 件事串成 `MinAgent.run(task)` |

## 一次 run(task) 的流程

```
Memory.recall(task)                       # 先回忆过往经验，放进 prompt
  └─ Plan: [步骤1, 步骤2, ...]            # Planning
      └─ 每个步骤:
           ReAct 循环:                     # Thought -> Action -> Observation
             LLM 输出 Action
             ToolBox.run() 执行工具        # Tool Use
             Observation 拼回上下文
             ... 直到 Final Answer 或步数上限
  └─ 判断成败 (Rule)                       # Reflexion.evaluate
       成功 -> 结果写入 LongTermMemory，返回
       失败 -> reflect() 写反思 -> 存入 LongTermMemory -> 带记忆重试（最多 max_attempts 次）
```

## 运行

```bash
# 1) 离线演示（不联网、不需要 API Key）：第一次故意失败 -> 反思 -> 第二次成功
python min_agent.py --mock --memory agent_memory.json "计算 (123+456)*3"

# 再跑一次：读取上次的反思，第一次尝试就成功
python min_agent.py --mock --memory agent_memory.json "计算 (123+456)*3"

# 2) 真实 LLM（任何 OpenAI 兼容接口）
set OPENAI_API_KEY=...
set OPENAI_BASE_URL=https://api.openai.com/v1
set OPENAI_MODEL=gpt-4o-mini
python min_agent.py "计算 (123+456)*3"
```

## 离线演示输出要点

- **尝试 1**：Planner 拆 2 步；ReAct 调用不存在的 `web_search` → 工具明确报错 → 给出失败答案
- **Reflexion**：判断失败，LLM 写反思「上次失败是因为调用了不存在的工具 web_search…」
- **尝试 2**：长期记忆里的反思被召回进 prompt → 改用 `calculator` → Observation `1737` → 成功
- **下次启动**：`agent_memory.json` 里的反思被关键词检索出来，直接出现在 prompt 顶部

## 最小化的地方（可继续扩展）

- 规划只做一次，失败不重规划（可加 replan）
- 记忆检索是最简单的关键词重合度（可换 embedding 检索）
- 成败判断用规则词表（可换 LLM judge / 单测）
- ReAct 用文本格式而非原生 function calling（换模型更通用）
- `MockLLM` 只是离线演示的规则假模型，不是真 LLM
