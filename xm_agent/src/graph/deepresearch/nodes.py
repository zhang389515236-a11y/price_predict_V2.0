"""Deep research graph nodes for chip industry analysis."""
import json
from typing import Literal, cast

from loguru import logger
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from langgraph.graph.state import CompiledStateGraph
from langgraph.errors import GraphRecursionError

from src.config.agents import AGENT_LLM_MAP
from src.config.configuration import Configuration
from src.llms.llm import get_llm_by_type, get_llm_token_limit_by_agent
from src.utils.context_manager import ContextManager, validate_message_content
from src.prompts.template import (
    load_prompts_tree,
    apply_prompt_template,
    render_system_prompt,
)
from src.agents import create_agent, merge_mcp_tools
from src.agents.utils import extract_replayable_messages, get_tool_callback
from src.agents.tool_injection import (
    wrap_tools_with_dynamic_params,
    wrap_tools_without_events,
)
from src.common.langfuse_callback import get_langfuse_client
from src.graph.utils import get_latest_user_message
from .planner_model import Plan, StepType
from .types import State


graph_name = "deepresearch"
init_prompts = load_prompts_tree()


def get_agent_prompt(agent_name: str) -> str:
    return f"{graph_name}/default/{agent_name}"


def _trace_graph_event(callbacks, event_name: str, payload: dict):
    for callback in callbacks or []:
        tracer = getattr(callback, "langfuse", None)
        trace = getattr(callback, "trace", None)
        if not tracer or not trace:
            continue
        try:
            trace.span(
                name=f"graph:{event_name}",
                input=json.dumps(payload, ensure_ascii=False)[:800],
                metadata={"graph": graph_name, "event": event_name},
            ).end(
                output=json.dumps({"status": "ok"}, ensure_ascii=False),
                metadata=payload,
            )
        except Exception:
            logger.debug(f"Failed to trace graph event: {event_name}")


async def coordinator_node(
    state: State, config: RunnableConfig
) -> Command[Literal["background_investigator", "planner"]]:
    """Coordinator node: understand user intent, extract research topic."""
    logger.info("coordinator node is running.")
    agent_name = "coordinator"
    configurable = Configuration.from_runnable_config(config)
    _trace_graph_event(config.get("callbacks", []), "coordinator_start", {"agent": agent_name})

    messages = state.get("messages", [])
    _, user_message = get_latest_user_message(messages)

    if not user_message:
        logger.warning("No user message found, forwarding to planner")
        return Command(
            update={"research_topic": "芯片行业分析"},
            goto="planner",
        )

    llm = get_llm_by_type(AGENT_LLM_MAP[agent_name])
    prompt_messages = apply_prompt_template(
        get_agent_prompt(agent_name), state
    )

    response = await llm.ainvoke(prompt_messages)
    logger.info(f"Coordinator response: {response.content[:200]}")

    research_topic = user_message
    enable_bg = state.get("enable_background_investigation", True)

    goto = "background_investigator" if enable_bg else "planner"

    return Command(
        update={
            "messages": [response],
            "research_topic": research_topic,
            "clarified_research_topic": research_topic,
        },
        goto=goto,
    )


async def background_investigation_node(
    state: State, config: RunnableConfig
):
    """Background investigation: quick data gathering on the research topic."""
    logger.info("background_investigation node is running.")
    agent_name = "researcher"
    configurable = Configuration.from_runnable_config(config)
    _trace_graph_event(config.get("callbacks", []), "background_investigation_start", {"agent": agent_name, "research_topic": state.get("research_topic", "")})
    research_topic = state.get("research_topic", "")

    mcp_settings = configurable.mcp_settings or config.get("configurable", {}).get(
        "mcp_settings", {"servers": {}}
    )

    _, loaded_tools = await merge_mcp_tools(agent_name, mcp_settings, [])

    if loaded_tools:
        wrapped_tools = [wrap_tools_without_events(t) for t in loaded_tools]
        agent = create_agent(
            graph_name,
            agent_name,
            wrapped_tools,
            get_agent_prompt("background_investigator"),
            extra_variables={"research_topic": research_topic},
        )

        agent = cast(CompiledStateGraph, agent)
        try:
            result = await agent.ainvoke(
                input={"messages": [HumanMessage(content=research_topic)]},
                config={
                    "recursion_limit": 30,
                    "callbacks": config.get("callbacks", []),
                },
            )
            bg_result = result.get("messages", [])[-1].content if result.get("messages") else ""
        except Exception as e:
            logger.error(f"Background investigation failed: {e}")
            bg_result = f"背景调查未能完成: {str(e)}"
    else:
        # No MCP tools available, use LLM directly
        llm = get_llm_by_type(AGENT_LLM_MAP[agent_name])
        prompt = render_system_prompt(
            get_agent_prompt("background_investigator"),
            {"research_topic": research_topic},
        )
        response = await llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=research_topic),
        ])
        bg_result = response.content

    logger.info(f"Background investigation result length: {len(bg_result)}")

    return {
        "background_investigation_results": bg_result,
        "messages": [AIMessage(content=bg_result, name="background_investigator")],
    }


async def planner_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team", "reporter"]]:
    """Planner node: create or refine the research plan."""
    logger.info("planner node is running.")
    agent_name = "planner"
    configurable = Configuration.from_runnable_config(config)

    research_topic = state.get("research_topic", "")
    bg_results = state.get("background_investigation_results", "")
    current_plan = state.get("current_plan")
    plan_iterations = state.get("plan_iterations", 0)
    max_iterations = configurable.max_plan_iterations
    max_steps = configurable.max_step_num
    observations = state.get("observations", [])

    llm = get_llm_by_type(AGENT_LLM_MAP[agent_name])

    # Build planning prompt
    extra_vars = {
        "research_topic": research_topic,
        "background_investigation_results": bg_results,
    }

    if current_plan and isinstance(current_plan, Plan) and current_plan.steps:
        # Refinement: include previous plan results
        completed_steps = [
            f"- {s.title}: {s.execution_res[:200] if s.execution_res else '未完成'}"
            for s in current_plan.steps
        ]
        extra_vars["background_investigation_results"] = (
            f"{bg_results}\n\n已完成的研究步骤:\n" + "\n".join(completed_steps)
        )

    prompt_messages = apply_prompt_template(
        get_agent_prompt(agent_name), state, extra_vars
    )

    # Use structured output to get Plan
    structured_llm = llm.with_structured_output(Plan)
    try:
        plan: Plan = await structured_llm.ainvoke(prompt_messages)
    except Exception as e:
        logger.error(f"Failed to generate structured plan: {e}")
        # Fallback: create a simple plan
        plan = Plan(
            locale="zh-CN",
            has_enough_context=bool(observations),
            thought="自动生成的基础研究计划",
            title=f"芯片行业研究: {research_topic}",
            steps=[],
        )

    # Enforce step limit
    if len(plan.steps) > max_steps:
        plan.steps = plan.steps[:max_steps]

    logger.info(
        f"Plan generated: '{plan.title}', "
        f"{len(plan.steps)} steps, "
        f"has_enough_context={plan.has_enough_context}"
    )

    new_iterations = plan_iterations + 1

    # Decide next step
    if plan.has_enough_context or new_iterations > max_iterations:
        goto = "reporter"
    else:
        goto = "research_team"

    return Command(
        update={
            "current_plan": plan,
            "plan_iterations": new_iterations,
            "locale": plan.locale,
            "messages": [
                AIMessage(
                    content=f"研究计划: {plan.title}\n思路: {plan.thought}",
                    name="planner",
                )
            ],
        },
        goto=goto,
    )


async def research_team_node(state: State, config: RunnableConfig):
    """Research team routing node: dispatches to researcher/analyst based on plan."""
    logger.info("research_team node is running.")
    # This node's routing is handled by continue_to_running_research_team
    # in builder.py via conditional edges. Just pass through.
    return {}


async def researcher_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """Researcher node: execute research steps using MCP tools."""
    logger.info("researcher node is running.")
    agent_name = "researcher"
    configurable = Configuration.from_runnable_config(config)

    current_plan = state.get("current_plan")
    if not current_plan or not isinstance(current_plan, Plan):
        logger.warning("No valid plan found, returning to research_team")
        return Command(update={}, goto="research_team")

    # Find the first incomplete research step
    current_step = None
    for step in current_plan.steps:
        if step.execution_res is None and step.step_type == StepType.RESEARCH:
            current_step = step
            break

    if not current_step:
        logger.info("No incomplete research steps, returning to research_team")
        return Command(update={}, goto="research_team")

    logger.info(f"Executing research step: {current_step.title}")

    mcp_settings = configurable.mcp_settings or config.get("configurable", {}).get(
        "mcp_settings", {"servers": {}}
    )

    _, loaded_tools = await merge_mcp_tools(agent_name, mcp_settings, [])
    injection_tools = [wrap_tools_with_dynamic_params(t) for t in loaded_tools]

    agent = create_agent(
        graph_name,
        agent_name,
        injection_tools,
        get_agent_prompt(agent_name),
        extra_variables={"current_step": f"{current_step.title}: {current_step.description}"},
    )

    agent_input = {
        "messages": [
            HumanMessage(
                content=f"请执行以下研究步骤:\n标题: {current_step.title}\n描述: {current_step.description}"
            )
        ]
    }

    agent = cast(CompiledStateGraph, agent)
    result = {}
    with get_tool_callback() as cb:
        try:
            result = await agent.ainvoke(
                input=agent_input,
                config={
                    "recursion_limit": 50,
                    "callbacks": config.get("callbacks", []),
                },
            )
        except GraphRecursionError:
            recursion_model = get_llm_by_type(AGENT_LLM_MAP.get(agent_name, "block"))
            recursion_msg = extract_replayable_messages(cb.messages)
            system_prompt = SystemMessage(
                render_system_prompt("common/summary").format(
                    messages=[i.content for i in recursion_msg]
                )
            )
            recursion_result = await recursion_model.ainvoke([system_prompt])
            result["messages"] = [recursion_result]
        except Exception as e:
            logger.error(f"Researcher execution failed: {e}")
            current_step.execution_res = f"研究执行失败: {str(e)}"
            return Command(
                update={
                    "current_plan": current_plan,
                    "messages": [
                        AIMessage(content=f"研究步骤失败: {str(e)}", name=agent_name)
                    ],
                },
                goto="research_team",
            )

    # Extract result and update step
    research_result = ""
    if result.get("messages"):
        last_msg = result["messages"][-1]
        research_result = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    current_step.execution_res = research_result

    # Update observations
    observations = state.get("observations", [])
    observations.append(f"[{current_step.title}]: {research_result[:500]}")

    return Command(
        update={
            "current_plan": current_plan,
            "observations": observations,
            "messages": result.get("messages", []),
        },
        goto="research_team",
    )


async def analyst_node(
    state: State, config: RunnableConfig
) -> Command[Literal["research_team"]]:
    """Analyst node: analyze collected data."""
    logger.info("analyst node is running.")
    agent_name = "analyst"

    current_plan = state.get("current_plan")
    if not current_plan or not isinstance(current_plan, Plan):
        return Command(update={}, goto="research_team")

    # Find first incomplete analysis step
    current_step = None
    for step in current_plan.steps:
        if step.execution_res is None and step.step_type == StepType.ANALYSIS:
            current_step = step
            break

    if not current_step:
        return Command(update={}, goto="research_team")

    logger.info(f"Executing analysis step: {current_step.title}")

    observations = state.get("observations", [])
    observations_text = "\n".join(observations) if observations else "暂无数据"

    llm = get_llm_by_type(AGENT_LLM_MAP[agent_name])
    prompt_messages = apply_prompt_template(
        get_agent_prompt(agent_name),
        state,
        extra_variables={
            "current_step": f"{current_step.title}: {current_step.description}",
            "observations": observations_text,
        },
    )

    try:
        response = await llm.ainvoke(prompt_messages)
        analysis_result = response.content
    except Exception as e:
        logger.error(f"Analyst execution failed: {e}")
        analysis_result = f"分析执行失败: {str(e)}"

    current_step.execution_res = analysis_result
    observations.append(f"[分析-{current_step.title}]: {analysis_result[:500]}")

    return Command(
        update={
            "current_plan": current_plan,
            "observations": observations,
            "messages": [AIMessage(content=analysis_result, name=agent_name)],
        },
        goto="research_team",
    )


async def reporter_node(state: State, config: RunnableConfig):
    """Reporter node: generate final research report."""
    logger.info("reporter node is running.")
    agent_name = "reporter"

    research_topic = state.get("research_topic", "")
    observations = state.get("observations", [])
    observations_text = "\n\n".join(observations) if observations else "暂无研究数据"

    llm = get_llm_by_type(AGENT_LLM_MAP[agent_name])
    prompt_messages = apply_prompt_template(
        get_agent_prompt(agent_name),
        state,
        extra_variables={
            "research_topic": research_topic,
            "observations": observations_text,
        },
    )

    response = await llm.ainvoke(prompt_messages)
    logger.info(f"Reporter generated report, length: {len(response.content)}")

    return {
        "messages": [response],
        "final_report": response.content,
    }


async def human_feedback_node(
    state: State, config: RunnableConfig
) -> Command[Literal["planner", "reporter"]]:
    """Human feedback node: allow user to review and approve/modify the plan."""
    logger.info("human_feedback node is running.")

    current_plan = state.get("current_plan")
    plan_summary = ""
    if current_plan and isinstance(current_plan, Plan):
        steps_desc = "\n".join(
            f"  {i+1}. [{s.step_type.value}] {s.title}: {s.description}"
            for i, s in enumerate(current_plan.steps)
        )
        plan_summary = f"研究计划: {current_plan.title}\n步骤:\n{steps_desc}"

    feedback = interrupt(
        f"请审核以下研究计划:\n\n{plan_summary}\n\n"
        "回复 'approved' 继续执行，或提供修改意见。"
    )

    if feedback and feedback.lower().strip() in (
        "approved", "approve", "yes", "ok", "继续", "通过"
    ):
        auto_accepted = True
        goto = "planner"
    else:
        auto_accepted = False
        goto = "planner"

    return Command(
        update={
            "auto_accepted_plan": auto_accepted,
            "messages": [
                HumanMessage(content=feedback if feedback else "approved", name="human")
            ],
        },
        goto=goto,
    )
