import re
from typing import cast, Literal

from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from src.config.agents import AGENT_LLM_MAP
from src.llms.llm import get_llm_by_type, get_llm_token_limit_by_agent
from src.utils.context_manager import ContextManager, validate_message_content
from src.prompts.template import (
    load_prompts_tree,
    apply_prompt_template,
    render_system_prompt,
)
from src.agents import create_agent, merge_mcp_tools
from src.agents.utils import extract_replayable_messages, get_tool_callback
from src.agents.tool_injection import wrap_tools_with_dynamic_params
from src.common.langfuse_callback import get_langfuse_client
from .types import State


graph_name = "scenarios"
init_prompts = load_prompts_tree()


def extract_tables_from_markdown(markdown_text):
    """使用正则表达式提取Markdown表格"""
    table_pattern = r"(\|[.\s\S]*?\|\s*\n\|[-:\s|]+\|[.\s\S]*?\|\s*\n(?:.*\|.*\n)*)"
    tables = re.findall(table_pattern, markdown_text)
    return tables


def markdown_table_to_json(md: str):
    lines = [line.strip() for line in md.strip().splitlines() if line.strip()]

    if len(lines) < 2:
        return []

    # 表头
    headers = [h.strip() for h in lines[0].strip("|").split("|")]
    headers = ["data_date" if i == "日期" else i for i in headers]

    # 数据行 (跳过分隔线)
    rows = []
    for line in lines[2:]:
        values = [v.strip() for v in line.strip("|").split("|")]
        rows.append(dict(zip(headers, values)))

    return rows


def get_agent_prompt(agent_name: str) -> str:
    return f"{graph_name}/{agent_name}"


def _trace_graph_event(callbacks, event_name: str, payload: dict):
    for callback in callbacks or []:
        tracer = getattr(callback, "langfuse", None)
        trace = getattr(callback, "trace", None)
        if not tracer or not trace:
            continue
        try:
            trace.span(
                name=f"graph:{event_name}",
                input=str(payload)[:800],
                metadata={"graph": graph_name, "event": event_name},
            ).end(output="ok", metadata=payload)
        except Exception:
            logger.debug(f"Failed to trace graph event: {event_name}")


_DSML_RE = re.compile(r'<[｜|]+DSML[｜|]+[^>]*>.*?</[｜|]+DSML[｜|]+[^>]*>', re.DOTALL)


def strip_dsml(text: str) -> str:
    """Remove DeepSeek DSML tool-call markup from text."""
    cleaned = _DSML_RE.sub('', text).strip()
    return cleaned if cleaned else text


async def _run_agent_node(
    state: State,
    config: RunnableConfig,
    agent_name: str,
    goto: str,
):
    """Shared logic for running a ReAct agent node with MCP tools."""
    logger.info(f"{agent_name} node is running.")
    _trace_graph_event(config.get("callbacks", []), f"{agent_name}_start", {"agent": agent_name})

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

    agent_input = {"messages": state["messages"]}
    logger.info(f"Agent input: {agent_input}")

    # Validate message content before invoking agent
    try:
        validated_messages = validate_message_content(agent_input["messages"])
        agent_input["messages"] = validated_messages
    except Exception as validation_error:
        logger.error(f"Error validating agent input messages: {validation_error}")

    # Apply context compression to prevent token overflow
    llm_token_limit = get_llm_token_limit_by_agent(agent_name)
    if llm_token_limit:
        token_count_before = sum(
            len(str(msg.content).split())
            for msg in agent_input.get("messages", [])
            if hasattr(msg, "content")
        )

        compressed_state = ContextManager(
            llm_token_limit, preserve_prefix_message_count=3
        ).compress_messages({"messages": agent_input["messages"]})
        agent_input["messages"] = compressed_state.get("messages", [])
        token_count_after = sum(
            len(str(msg.content).split())
            for msg in agent_input.get("messages", [])
            if hasattr(msg, "content")
        )

        logger.info(
            f"Context compression for {agent_name}: {len(compressed_state.get('messages', []))} messages, "
            f"estimated tokens before: ~{token_count_before}, after: ~{token_count_after}"
        )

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
            recursion_model = get_llm_by_type(
                AGENT_LLM_MAP.get(agent_name, "streaming")
            )
            recursion_msg = extract_replayable_messages(cb.messages)
            system_prompt = SystemMessage(
                render_system_prompt("common/summary").format(
                    messages=[i.content for i in recursion_msg]
                )
            )
            recursion_result = await recursion_model.ainvoke([system_prompt])
            result["messages"] = [recursion_result]
            logger.warning(f"ReAct rollback execution succeeded: {recursion_result}")
        except Exception as e:
            return Command(
                update={
                    "messages": [
                        HumanMessage(
                            content=str(e),
                            name=agent_name,
                        )
                    ],
                },
                goto=goto,
            )

    return Command(
        update={
            "messages": result.get("messages", []),
        },
        goto=goto,
    )


async def data_processing_node(
    state: State, config: RunnableConfig
) -> Command[Literal["prediction"]]:
    """Data processing node: fetch and prepare data via MCP tools (fetch_data, fetch_knowledge, fetch_graph)."""
    return await _run_agent_node(state, config, "data_processing", "prediction")


async def prediction_node(
    state: State, config: RunnableConfig
) -> Command[Literal["report"]]:
    """Prediction node: run model selection and prediction via MCP tools (model_choice, model_predict)."""
    return await _run_agent_node(state, config, "prediction", "report")


async def report_node(state: State, config: RunnableConfig):
    """Report node: generate the final prediction report."""
    is_predict = config.get("configurable", {}).get("is_predict", False)
    predict_date = config["configurable"]["predict_date"]
    data_ids = config["configurable"]["data_ids"]

    # Clean DSML markup from upstream messages before feeding to report LLM
    cleaned_state = {"messages": []}
    for msg in state.get("messages", []):
        if hasattr(msg, "content") and isinstance(msg.content, str):
            cleaned_content = strip_dsml(msg.content)
            cleaned_msg = msg.model_copy(update={"content": cleaned_content})
            cleaned_state["messages"].append(cleaned_msg)
        else:
            cleaned_state["messages"].append(msg)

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

    # Strip any DSML from the report output itself
    if hasattr(response, "content") and isinstance(response.content, str):
        response.content = strip_dsml(response.content)

    logger.info(f"Report response: {response.content}")

    if is_predict:
        try:
            logger.info(
                markdown_table_to_json(
                    extract_tables_from_markdown(response.content)[-1]
                )
            )
        except Exception:
            logger.warning("predict data extract error")

    return {"messages": response}
