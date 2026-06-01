#!/usr/bin/env python3
"""
XM Agent - Chip Industry Price Prediction System
Main entry point
"""
import asyncio
import uuid

from loguru import logger
from langchain_core.messages import HumanMessage

from src.config import app_env
from src.common.logger import configure_logging
from src.common.langfuse_callback import get_langfuse_handler, flush_langfuse
from src.graph.deepresearch import build_graph as build_deepresearch_graph
from src.graph.scenarios.builder import build_graph as build_scenarios_graph


async def run_deepresearch(query: str, mcp_settings: dict = None, callbacks: list | None = None):
    """Run the deep research workflow.
    
    Args:
        query: User research query
        mcp_settings: Optional MCP server settings
        callbacks: Optional extra callbacks to chain into LangGraph
    """
    logger.info(f"[DeepResearch] Starting research: {query[:100]}")

    graph = build_deepresearch_graph()
    thread_id = str(uuid.uuid4())

    # Langfuse tracing
    langfuse_handler = get_langfuse_handler(
        trace_name="deepresearch",
        session_id=thread_id,
        tags=["deepresearch", app_env],
        metadata={"query_preview": query[:100]},
    )
    callback_list = []
    if langfuse_handler:
        callback_list.append(langfuse_handler)
    if callbacks:
        callback_list.extend([cb for cb in callbacks if cb])

    config = {
        "configurable": {
            "thread_id": thread_id,
            "mcp_settings": mcp_settings or {"servers": {}},
        },
        "callbacks": callback_list,
    }

    initial_state = {
        "messages": [HumanMessage(content=query)],
        "enable_background_investigation": True,
        "plan_iterations": 0,
        "observations": [],
        "clarification_rounds": 0,
        "clarification_history": [],
        "is_clarification_complete": False,
        "max_clarification_rounds": 3,
        "enable_clarification": False,
        "is_simple_search": False,
        "simple_search_with_prompt": False,
    }

    result = await graph.ainvoke(initial_state, config=config)
    flush_langfuse()

    final_report = result.get("final_report", "")
    if final_report:
        logger.info(f"[DeepResearch] Report generated, length: {len(final_report)}")
        print("\n" + "=" * 60)
        print("研究报告")
        print("=" * 60)
        print(final_report)
    else:
        last_msg = result.get("messages", [])[-1] if result.get("messages") else None
        if last_msg:
            print(f"\n最终回复: {last_msg.content}")

    return result


async def run_scenarios(query: str, mcp_settings: dict = None, callbacks: list | None = None):
    """Run the scenarios (price prediction) workflow.
    
    Args:
        query: User prediction query
        mcp_settings: Optional MCP server settings
        callbacks: Optional extra callbacks to chain into LangGraph
    """
    logger.info(f"[Scenarios] Starting prediction: {query[:100]}")

    graph = build_scenarios_graph()
    thread_id = str(uuid.uuid4())

    # Langfuse tracing
    langfuse_handler = get_langfuse_handler(
        trace_name="scenarios",
        session_id=thread_id,
        tags=["scenarios", app_env],
        metadata={"query_preview": query[:100]},
    )
    callback_list = []
    if langfuse_handler:
        callback_list.append(langfuse_handler)
    if callbacks:
        callback_list.extend([cb for cb in callbacks if cb])

    config = {
        "configurable": {
            "thread_id": thread_id,
            "mcp_settings": mcp_settings or {"servers": {}},
            "is_predict": True,
            "predict_date": "",
            "data_ids": [],
        },
        "callbacks": callback_list,
    }

    initial_state = {
        "messages": [HumanMessage(content=query)],
    }

    result = await graph.ainvoke(initial_state, config=config)
    flush_langfuse()

    if result.get("messages"):
        last_msg = result["messages"][-1]
        print("\n" + "=" * 60)
        print("预测结果")
        print("=" * 60)
        print(last_msg.content if hasattr(last_msg, "content") else str(last_msg))

    return result


async def main():
    """Main application entry point."""
    configure_logging()
    logger.info(f"Starting XM Agent (env={app_env})...")
    logger.info("芯片行业价格预测系统 - Agent 核心已就绪")

    # Example: run deep research
    # await run_deepresearch("分析 DRAM DDR5 未来一个季度的价格走势")

    # Example: run scenarios prediction
    # await run_scenarios("预测未来一周 NAND Flash 现货价格")
