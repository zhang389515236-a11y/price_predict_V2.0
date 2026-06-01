# 项目 agent 执行详细流程

本文档用于详细梳理这个项目里一次 agent 请求从入口到最终输出的完整链路。项目里最重要的两条主链路分别是：

- `deepresearch`：面向芯片行业研究/分析的工作流
- `scenarios`：面向价格预测的工作流

下面重点讲清楚它们是如何被启动、如何进入 graph、如何在 node 之间跳转、如何调用 agent 和 MCP 工具、以及最后如何生成结果的。

---

## 1. 总体理解：项目的执行不是“一个函数跑到底”，而是“图驱动流程”

这个项目的核心不是单个 LLM 调用，而是 **LangGraph 状态图** 驱动的多步任务流。

可以把它理解成：

1. 用户输入一句话
2. 入口函数把输入包装成初始状态
3. 状态图按节点依次执行
4. 每个节点内部可能再创建一个 agent
5. agent 通过工具和模型完成任务
6. 节点把结果写回状态，并决定下一跳
7. 最终节点输出总结结果或报告

所以整个系统本质上是：

> 入口函数 + 状态图 + 节点编排 + agent 执行 + MCP 工具调用 + LLM 生成结果

---

## 2. 总入口在哪里

项目主入口在 `xm_agent/main.py`。

这里定义了两个主要运行函数：

- `run_deepresearch(query, mcp_settings=None)`
- `run_scenarios(query, mcp_settings=None)`

它们分别启动两条不同的工作流。

### 2.1 deepresearch 入口

```10:76:xm_agent/main.py
async def run_deepresearch(query: str, mcp_settings: dict = None):
    """Run the deep research workflow.
    
    Args:
        query: User research query
        mcp_settings: Optional MCP server settings
    """
    logger.info(f"[DeepResearch] Starting research: {query[:100]}")

    graph = build_deepresearch_graph()
    thread_id = str(uuid.uuid4())
    ...
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "enable_background_investigation": True,
        "plan_iterations": 0,
        ...
    }

    result = await graph.ainvoke(initial_state, config=config)
```

它做了几件事：

- 构建 deepresearch graph
- 创建 `thread_id`
- 初始化 Langfuse tracing
- 组织 `config`
- 构造初始状态 `initial_state`
- 调用 `graph.ainvoke(...)`
- 打印最终报告

### 2.2 scenarios 入口

```79:123:xm_agent/main.py
async def run_scenarios(query: str, mcp_settings: dict = None):
    """Run the scenarios (price prediction) workflow.
    
    Args:
        query: User prediction query
        mcp_settings: Optional MCP server settings
    """
    logger.info(f"[Scenarios] Starting prediction: {query[:100]}")

    graph = build_scenarios_graph()
    thread_id = str(uuid.uuid4())
    ...
    config = {
        "configurable": {
            "thread_id": thread_id,
            "mcp_settings": mcp_settings or {"servers": {}},
            "is_predict": True,
            "predict_date": "",
            "data_ids": [],
        },
        "callbacks": callbacks,
    }

    initial_state = {
        "messages": [HumanMessage(content=query)],
    }

    result = await graph.ainvoke(initial_state, config=config)
```

它做的事情和 deepresearch 很像，但配置项不同：

- `is_predict=True`
- `predict_date`
- `data_ids`

这些字段会在后面的 report 节点里用到。

---

## 3. 两条链路的本质区别

项目里有两条主链路。

### 3.1 `deepresearch`

适合“研究型任务”，例如：

- 某类芯片市场分析
- 行业趋势研究
- 方案调研
- 分步骤研究与报告

它的特点是：

- 有 planner
- 可以有 background investigation
- 可以拆步骤执行 research team
- 可以有 analyst
- 最后 reporter 生成报告

### 3.2 `scenarios`

适合“预测型任务”，例如：

- 预测未来价格走势
- 基于数据处理 + 模型推理 + 报告输出的固定流程

它的特点是：

- 流程更固定
- 节点更少
- 更像一条标准化流水线
- 典型链路是：`data_processing -> prediction -> report`

---

## 4. `scenarios` 的完整执行链路

先讲你前面问到的 `scenario` 这条链路，因为它最短、最清晰，也最能帮助理解整个项目的工作方式。

### 4.1 图是怎么构建出来的

在 `xm_agent/src/graph/scenarios/builder.py` 中：

```1:24:xm_agent/src/graph/scenarios/builder.py
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph

from .nodes import data_processing_node, prediction_node, report_node
from .types import State


def _build_base_graph():
    """Build and return the base state graph with all nodes and edges."""
    builder = StateGraph(State)
    builder.add_edge(START, "data_processing")
    builder.add_node("data_processing", data_processing_node)
    builder.add_node("prediction", prediction_node)
    builder.add_node("report", report_node)
    return builder
```

这段代码表达了三件事：

1. 图的状态类型是 `State`
2. 起点是 `START`
3. 节点顺序是固定的

即：

```text
START -> data_processing -> prediction -> report
```

### 4.2 State 是什么

```1:7:xm_agent/src/graph/scenarios/types.py
class State(MessagesState):
    """State for the agent system, extends MessagesState with next field."""

    # Workflow control
    # Default next node
    goto: str
```

这里说明：

- 状态继承自 `MessagesState`
- 也就是说它天然保存消息历史
- 再额外加一个 `goto`

`goto` 的作用是控制下一跳。

虽然这个 scenario 里流程很固定，但 LangGraph 的设计方式仍然保留了“状态驱动跳转”的能力。

### 4.3 `data_processing` 节点做什么

```167:170:xm_agent/src/graph/scenarios/nodes.py
async def data_processing_node(
    state: State, config: RunnableConfig
) -> Command[Literal["prediction"]]:
    """Data processing node: fetch and prepare data via MCP tools (fetch_data, fetch_knowledge, fetch_graph)."""
    return await _run_agent_node(state, config, "data_processing", "prediction")
```

这个节点负责：

- 拉取数据
- 准备数据
- 调用与数据相关的 MCP 工具
- 结果写回状态
- 下一跳进入 `prediction`

### 4.4 `prediction` 节点做什么

```173:176:xm_agent/src/graph/scenarios/nodes.py
async def prediction_node(
    state: State, config: RunnableConfig
) -> Command[Literal["report"]]:
    """Prediction node: run model selection and prediction via MCP tools (model_choice, model_predict)."""
    return await _run_agent_node(state, config, "prediction", "report")
```

这个节点负责：

- 模型选择
- 执行预测
- 调用模型推理相关工具
- 结果写回状态
- 下一跳进入 `report`

### 4.5 `report` 节点做什么

```179:214:xm_agent/src/graph/scenarios/nodes.py
async def report_node(state: State, config: RunnableConfig):
    """Report node: generate the final prediction report."""
    is_predict = config.get("configurable", {}).get("is_predict", False)
    predict_date = config["configurable"]["predict_date"]
    data_ids = config["configurable"]["data_ids"]

    # Clean DSML markup from upstream messages before feeding to report LLM
    cleaned_state = {"messages": []}
    ...
    llm = get_llm_by_type(AGENT_LLM_MAP["report"])
    messages = apply_prompt_template(
        get_agent_prompt("report"),
        cleaned_state,
        extra_variables={
            "is_predict": is_predict,
            "predict_date": predict_date,
            "data_ids": data_ids,
        },
    )
    response = await llm.ainvoke(messages)
```

这个节点负责：

- 从配置中读取预测上下文
- 清洗上游消息中的 DSML 标记
- 套用报告模板
- 交给 LLM 生成最终报告
- 如果是预测模式，还会尝试把最后表格转换成 JSON 便于日志记录

### 4.6 这条链路可以抽象成什么

可以抽象成：

```text
用户输入
  ↓
数据处理
  ↓
预测推理
  ↓
报告生成
  ↓
最终输出
```

---

## 5. `scenarios` 节点内部如何执行

前面的三个节点都依赖同一个共享方法 `_run_agent_node`。

### 5.1 共享执行器 `_run_agent_node`

```67:133:xm_agent/src/graph/scenarios/nodes.py
async def _run_agent_node(
    state: State,
    config: RunnableConfig,
    agent_name: str,
    goto: str,
):
    """Shared logic for running a ReAct agent node with MCP tools."""
    logger.info(f"{agent_name} node is running.")

    _, loaded_tools = await merge_mcp_tools(
        agent_name, config["configurable"]["mcp_settings"], []
    )

    injection_tools = [wrap_tools_with_dynamic_params(t) for t in loaded_tools]
    agent = create_agent(
        graph_name,
        agent_name,
        injection_tools,
        "deepresearch/default/researcher",
    )
```

它的作用可以拆成 6 步：

1. 从配置里取 MCP 设置
2. 根据当前 `agent_name` 过滤并加载工具
3. 对工具做动态参数注入包装
4. 调用 `create_agent(...)` 创建 agent
5. 把当前消息作为输入喂给 agent
6. 把输出写回 graph 状态，并跳转到 `goto`

### 5.2 MCP 工具是怎么合并的

工具合并逻辑在 `xm_agent/src/agents/mcps.py`：

```1:43:xm_agent/src/agents/mcps.py
async def merge_mcp_tools(
    agent_name: str,
    mcp_settings: dict,
    default_tools: list,
) -> tuple[bool, list]:
    mcp_servers = {}
    enabled_tools = {}

    for server_name, server_config in mcp_settings["servers"].items():
        for i in server_config["enabled_tools"]:
            if agent_name == i["node"]:
                ...
                mcp_servers[server_name] = tmp_config
                for tool_name in i["tools"]:
                    enabled_tools[tool_name] = server_name
```

它做的事情是：

- 遍历所有 MCP server 配置
- 找出当前 agent_name 对应的工具配置
- 为这个 agent 组装一个可用工具列表
- 如果有 MCP server，就通过 `MultiServerMCPClient` 把工具真正加载出来

### 5.3 agent 是怎么创建的

agent 创建逻辑在 `xm_agent/src/agents/agents.py`：

```73:128:xm_agent/src/agents/agents.py
def create_agent(
    graph_name: str,
    agent_name: str,
    tools: list,
    prompt_template: str,
    pre_model_hook: Optional[Callable] = None,
    interrupt_before_tools: Optional[List[str]] = None,
    extra_variables: Optional[dict] = None,
):
    ...
    llm_type = AGENT_LLM_MAP.get(agent_name, "streaming")
    middleware = [
        SummarizationMiddleware(
            model=get_llm_by_type(llm_type),
            trigger=("tokens", get_int_env("AGENT_REACT_SUMMARY_TIGGER", 20000)),
            keep=("tokens", get_int_env("AGENT_REACT_SUMMARY_KEEP", 10000)),
            summary_prompt=render_system_prompt("common/summary"),
        ),
        ToolCallLimitMiddleware(run_limit=get_int_env("AGENT_REACT_TOOLS_LIMIT", 5)),
    ]

    agent = create_react_agent(
        name=graph_name,
        model=get_llm_by_type(llm_type),
        tools=tools,
        middleware=middleware,
        system_prompt=render_system_prompt(prompt_template, extra_variables),
    )
```

这里说明这个项目里的 agent 不是“裸 LLM”，而是：

- 带模型类型选择的 agent
- 带中间件的 ReAct agent
- 带工具调用能力
- 带上下文摘要能力
- 带工具调用次数限制

也就是说，node 实际上是调用了一个“更小的智能执行单元”。

### 5.4 这个 agent 执行的输入是什么

在 `_run_agent_node` 里：

```python
agent_input = {"messages": state["messages"]}
```

也就是说：

- 当前状态里的消息会被作为输入
- agent 根据这些消息和 system prompt、工具列表开始工作

### 5.5 执行异常时怎么处理

在 `_run_agent_node` 中，如果发生 `GraphRecursionError`，会走回退逻辑：

- 从 callback 中取可回放消息
- 用 summary LLM 进行摘要归纳
- 把摘要结果当成当前节点输出

如果发生其他异常：

- 会把错误封装成一个 `HumanMessage`
- 然后继续跳转到下一步

这使得链路尽量不会因为单点报错直接彻底中断。

---

## 6. `deepresearch` 的完整执行链路

`deepresearch` 比 `scenarios` 复杂很多，因为它是一个更完整的研究型工作流。

### 6.1 图入口

主入口还是 `xm_agent/main.py` 的 `run_deepresearch(...)`。

它调用：

- `build_deepresearch_graph()`
- 然后 `graph.ainvoke(initial_state, config=config)`

### 6.2 deepresearch 图里有哪些核心节点

在 `xm_agent/src/graph/deepresearch/nodes.py` 里可以看到主要节点包括：

- `coordinator_node`
- `background_investigation_node`
- `planner_node`
- `research_team_node`
- `researcher_node`
- `analyst_node`
- `reporter_node`
- `human_feedback_node`

它的整体风格是“研究计划驱动型”。

### 6.3 deepresearch 的流程可以理解成什么

可以抽象成：

```text
用户输入
  ↓
coordinator 识别主题
  ↓
background investigation 可选快速调查
  ↓
planner 制定研究计划
  ↓
research_team 根据计划调度 researcher / analyst
  ↓
reporter 输出最终报告
```

### 6.4 coordinator 节点

```24:52:xm_agent/src/graph/deepresearch/nodes.py
async def coordinator_node(
    state: State, config: RunnableConfig
) -> Command[Literal["background_investigator", "planner"]]:
    """Coordinator node: understand user intent, extract research topic."""
    logger.info("coordinator node is running.")
    agent_name = "coordinator"
    configurable = Configuration.from_runnable_config(config)

    messages = state.get("messages", [])
    _, user_message = get_latest_user_message(messages)
    ...
    research_topic = user_message
    enable_bg = state.get("enable_background_investigation", True)

    goto = "background_investigator" if enable_bg else "planner"
```

它的作用是：

- 识别用户想研究什么
- 提取 research topic
- 决定是否先做背景调查

### 6.5 background investigation 节点

```55:97:xm_agent/src/graph/deepresearch/nodes.py
async def background_investigation_node(
    state: State, config: RunnableConfig
):
    """Background investigation: quick data gathering on the research topic."""
```

它的作用是：

- 快速收集背景信息
- 如果有 MCP 工具，就优先用工具做
- 如果没有工具，就直接让 LLM 生成结果

输出会写入：

- `background_investigation_results`
- `messages`

### 6.6 planner 节点

```99:161:xm_agent/src/graph/deepresearch/nodes.py
async def planner_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team", "reporter"]]:
    """Planner node: create or refine the research plan."""
```

它是整条深度研究链路的核心调度点，负责：

- 根据 research topic 和背景信息生成计划
- 生成结构化 `Plan`
- 判断是否已经有足够上下文
- 决定进入 `research_team` 还是直接进入 `reporter`

### 6.7 research_team 节点

```163:169:xm_agent/src/graph/deepresearch/nodes.py
async def research_team_node(state: State, config: RunnableConfig):
    """Research team routing node: dispatches to researcher/analyst based on plan."""
    logger.info("research_team node is running.")
    # This node's routing is handled by continue_to_running_research_team
    # in builder.py via conditional edges. Just pass through.
    return {}
```

它本身不做实质工作，更多是一个路由节点。

### 6.8 researcher 节点

```171:253:xm_agent/src/graph/deepresearch/nodes.py
async def researcher_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """Researcher node: execute research steps using MCP tools."""
```

它负责：

- 找到计划里第一个未完成的 research step
- 通过 MCP 工具执行研究
- 把结果写回当前 step 的 `execution_res`
- 更新 observations
- 返回到 `research_team`

### 6.9 analyst 节点

```255:301:xm_agent/src/graph/deepresearch/nodes.py
async def analyst_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """Analyst node: analyze collected data."""
```

它负责：

- 找到第一个未完成的分析步骤
- 汇总 observations
- 用 LLM 做分析
- 把结果写回计划和 observations

### 6.10 reporter 节点

```303:324:xm_agent/src/graph/deepresearch/nodes.py
async def reporter_node(state: State, config: RunnableConfig):
    """Reporter node: generate final research report."""
```

它负责：

- 汇总 research_topic 和 observations
- 套用报告 prompt
- 调用 LLM 输出最终研究报告
- 将结果写入 `final_report`

### 6.11 human feedback 节点

```326:356:xm_agent/src/graph/deepresearch/nodes.py
async def human_feedback_node(
    state: State, config: RunnableConfig
) -> Command[Literal["planner", "reporter"]]:
    """Human feedback node: allow user to review and approve/modify the plan."""
```

它允许：

- 人工审核计划
- 决定是否接受
- 如果修改意见存在，再回到 planner

这说明 deepresearch 支持更强的人机协作。

---

## 7. deepresearch 为什么比 scenarios 更复杂

因为它不是简单的“处理 -> 预测 -> 报告”，而是“研究驱动的多阶段计划执行”。

它多了这些能力：

- 主题识别
- 背景调查
- 计划生成
- 计划细化
- 多轮执行
- 人工反馈
- 研究结果和分析结果交替推进

所以它更像一个“小型研究平台”。

---

## 8. agent 的角色到底是什么

在这个项目里，agent 不是最终顶层流程，而是节点里的执行单元。

可以这样分层理解：

### 第一层：入口函数

- `run_deepresearch`
- `run_scenarios`

负责启动流程。

### 第二层：graph

- `deepresearch` graph
- `scenarios` graph

负责决定流程顺序。

### 第三层：node

例如：

- `planner_node`
- `researcher_node`
- `data_processing_node`
- `prediction_node`

负责一段一段地执行任务。

### 第四层：agent

`create_agent(...)` 创建出来的 ReAct agent。

负责：

- 看消息
- 调工具
- 汇总工具结果
- 生成阶段输出

### 第五层：tool/MCP

真正访问外部能力：

- 数据源
- 业务接口
- 图表
- 模型预测
- 知识检索

---

## 9. 你可以把一次完整请求理解成下面这条链路

### 9.1 场景版链路

```text
用户输入
  ↓
main.py 里的 run_scenarios
  ↓
build_scenarios_graph()
  ↓
START
  ↓
data_processing_node
  ↓
create_agent + MCP 工具
  ↓
prediction_node
  ↓
create_agent + MCP 工具
  ↓
report_node
  ↓
LLM 生成最终报告
  ↓
main.py 打印结果
```

### 9.2 研究版链路

```text
用户输入
  ↓
main.py 里的 run_deepresearch
  ↓
build_deepresearch_graph()
  ↓
coordinator_node
  ↓
background_investigation_node（可选）
  ↓
planner_node
  ↓
research_team_node
  ↓
researcher_node / analyst_node 多轮交替
  ↓
reporter_node
  ↓
输出 final_report
```

---

## 10. 这个项目中 prompt 的作用

prompt 在这里不是普通“聊天提示词”，而是流程控制和角色定义的重要部分。

### 10.1 prompt 的来源

在各节点里可以看到：

- `load_prompts_tree()`
- `render_system_prompt(...)`
- `apply_prompt_template(...)`

这说明 prompt 是从一个结构化模板树里加载的。

### 10.2 prompt 的作用

- 定义 agent 身份
- 定义当前节点应该做什么
- 注入额外变量
- 控制输出格式
- 帮助不同节点承担不同职责

### 10.3 例如 scenarios 的 report 节点

它会用：

- `report` 的模板路径
- `is_predict`
- `predict_date`
- `data_ids`

来生成最终报告提示。

---

## 11. LLM 类型为什么会区分 streaming 和 block

在 `xm_agent/src/config/agents.py` 中：

```1:23:xm_agent/src/config/agents.py
AGENT_LLM_MAP: dict[AgentName, LLMType] = {
    "coordinator": "block",
    "planner": "streaming",
    "researcher": "block",
    "analyst": "block",
    "reporter": "streaming",
    "data_processing": "block",
    "prediction": "block",
    "report": "streaming",
    "suggested": "block",
}
```

这说明不同节点会用不同的模型模式：

- `block`：适合一次性输出、判断、执行型任务
- `streaming`：适合长文本生成、报告整理型任务

这也是为什么不同节点会有不同的“思考风格”。

---

## 12. 这套架构的设计思想是什么

我把它总结成 5 点：

### 12.1 流程显式化

不是把所有逻辑揉进一个大函数，而是拆成图和节点。

### 12.2 职责分离

- graph 负责流程
- node 负责一个阶段
- agent 负责智能执行
- tool 负责外部能力
- prompt 负责角色与输出约束

### 12.3 可扩展

后续如果要新增一个场景，只需要：

- 增加新的 graph 目录
- 定义 state
- 定义 nodes
- 接入新的入口函数

### 12.4 可恢复和容错

- 递归过深会回退到摘要
- 工具调用有限制
- 异常会写回状态而不是直接让整个流程崩掉

### 12.5 可观测

- 日志输出
- Langfuse tracing
- 中间消息保留

便于调试和审计。

---

## 13. 如果你从代码阅读角度看，建议优先看这几个文件

如果你想深入理解整个项目，建议按这个顺序读：

1. `xm_agent/main.py`
2. `xm_agent/src/graph/scenarios/builder.py`
3. `xm_agent/src/graph/scenarios/nodes.py`
4. `xm_agent/src/graph/deepresearch/nodes.py`
5. `xm_agent/src/agents/agents.py`
6. `xm_agent/src/agents/mcps.py`
7. `xm_agent/src/config/agents.py`
8. `xm_agent/src/prompts/template.py`

这样你能先看到“入口”，再看到“流程”，再看到“执行单元”，最后看到“能力来源”。

---

## 14. 最后用最简洁的话总结整个链路

这个项目的执行链路本质上就是：

- 用户输入一段任务描述
- `main.py` 把它装进初始状态
- LangGraph 选择对应 graph
- graph 按节点执行
- 每个 node 根据任务创建 agent
- agent 结合 prompt 和 MCP 工具完成阶段性目标
- 节点把结果写回状态并决定下一步
- 最后一个节点输出报告或预测结果

如果再压缩成一句话：

> 这是一个“用 LangGraph 把多个 agent、工具和 prompt 编排成业务流程”的项目。

---

## 15. 你可以把这份文档理解为一个导航图

- `scenario`：固定预测流程
- `deepresearch`：研究计划流程
- `node`：阶段处理器
- `agent`：阶段智能执行器
- `tool/MCP`：外部能力来源
- `prompt`：角色和输出约束
- `graph`：整个流程编排器

这就是整个项目 agent 执行链路的完整骨架。
