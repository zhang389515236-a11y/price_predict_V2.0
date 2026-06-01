"""
Analysis Router — 快速分析 (供需分析 / 产能分析 / 库存分析)
"""
import json
import time
import uuid

from fastapi import APIRouter, Request
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage
from sse_starlette.sse import EventSourceResponse

from deps import get_agent_modules
from observability import trace_web_request
from response_format import build_explainable_response

router = APIRouter(prefix="/api/analysis", tags=["analysis"])

ANALYSIS_SCENARIOS = {"供需分析", "产能分析", "库存分析"}


async def _run_fast_analysis(message: str, scenario: str) -> str:
    """Use LLM directly for fast analysis without full agent workflow."""
    get_llm_by_type = get_agent_modules()["get_llm_by_type"]
    llm = get_llm_by_type("block")
    system_prompt = (
        f"你是一位芯片行业{scenario}助手。"
        "请直接输出简洁、结构化的中文分析结果。"
        "要求包含：1. 核心结论 2. 关键驱动因素 3. 风险提示。"
        "控制在 300-500 字，优先保证速度和可读性，不要输出冗长铺垫。"
    )
    response = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=message),
    ])
    return getattr(response, "content", str(response))


@router.post("/chat")
async def analysis_chat(request: Request):
    """同步调用快速分析并返回 JSON 结果。"""
    data = await request.json()
    session_id = data.get("session_id", str(uuid.uuid4()))
    message = (data.get("message") or "").strip()
    scenario = data.get("scenario", "供需分析")

    if not message:
        return {"status": "error", "error": "消息不能为空"}

    if scenario not in ANALYSIS_SCENARIOS:
        return {"status": "error", "error": f"不支持的分析场景: {scenario}"}

    started_at = time.perf_counter()

    with trace_web_request(
        name="analysis_chat",
        session_id=session_id,
        tags=["analysis", scenario],
        metadata={"scenario": scenario, "message_preview": message[:120]},
    ):
        try:
            content = await _run_fast_analysis(message, scenario)
        except Exception as exc:
            logger.error(f"Analysis error: {exc}")
            return {"status": "error", "error": f"分析调用失败: {exc}"}

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    return build_explainable_response(
        content or "暂未生成有效结果，请稍后重试。",
        scenario=scenario,
        message=message,
        agent_type="analysis",
        elapsed_ms=elapsed_ms,
    ) | {"session_id": session_id}


@router.post("/stream")
async def analysis_stream(request: Request):
    """SSE 流式返回分析结果。"""
    data = await request.json()
    session_id = data.get("session_id", str(uuid.uuid4()))
    message = (data.get("message") or "").strip()
    scenario = data.get("scenario", "供需分析")

    async def event_generator():
        yield {"event": "start", "data": json.dumps({"session_id": session_id, "agent_type": "analysis"})}

        with trace_web_request(
            name="analysis_stream",
            session_id=session_id,
            tags=["analysis", scenario, "stream"],
            metadata={"scenario": scenario, "message_preview": message[:120]},
        ):
            try:
                content = await _run_fast_analysis(message, scenario)
                yield {"event": "message", "data": json.dumps({"content": content or "暂未生成有效结果"})}
            except Exception as exc:
                yield {"event": "error", "data": json.dumps({"error": str(exc)})}

        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(event_generator())
