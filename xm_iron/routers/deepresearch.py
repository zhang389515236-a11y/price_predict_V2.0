"""
DeepResearch Router — 深度研究 / 行业报告
"""
import asyncio
import json
import time
import uuid

from fastapi import APIRouter, Request
from loguru import logger
from sse_starlette.sse import EventSourceResponse

from deps import get_agent_modules, MCP_SETTINGS, build_agent_query, extract_agent_content
from observability import trace_web_request
from response_format import build_explainable_response

router = APIRouter(prefix="/api/deepresearch", tags=["deepresearch"])


@router.post("/chat")
async def deepresearch_chat(request: Request):
    """同步调用 deepresearch agent 并返回 JSON 结果。"""
    data = await request.json()
    session_id = data.get("session_id", str(uuid.uuid4()))
    message = (data.get("message") or "").strip()
    scenario = "行业报告"

    if not message:
        return {"status": "error", "error": "消息不能为空"}

    query = build_agent_query(message, scenario)
    started_at = time.perf_counter()

    with trace_web_request(
        name="deepresearch_chat",
        session_id=session_id,
        tags=["deepresearch", scenario],
        metadata={"scenario": scenario, "message_preview": message[:120]},
    ):
        try:
            run_deepresearch = get_agent_modules()["run_deepresearch"]
            result = await run_deepresearch(query, mcp_settings=MCP_SETTINGS)
            content = extract_agent_content(result)
        except Exception as exc:
            logger.error(f"DeepResearch error: {exc}")
            return {"status": "error", "error": f"Agent 调用失败: {exc}"}

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    return build_explainable_response(
        content or "暂未生成有效结果，请稍后重试。",
        scenario=scenario,
        message=message,
        agent_type="deepresearch",
        elapsed_ms=elapsed_ms,
    ) | {"session_id": session_id}


@router.post("/stream")
async def deepresearch_stream(request: Request):
    """SSE 流式返回 deepresearch 结果。"""
    data = await request.json()
    session_id = data.get("session_id", str(uuid.uuid4()))
    message = (data.get("message") or "").strip()
    scenario = "行业报告"

    async def event_generator():
        query = build_agent_query(message, scenario)
        yield {"event": "start", "data": json.dumps({"session_id": session_id, "agent_type": "deepresearch"})}

        with trace_web_request(
            name="deepresearch_stream",
            session_id=session_id,
            tags=["deepresearch", scenario, "stream"],
            metadata={"scenario": scenario, "message_preview": message[:120]},
        ):
            try:
                run_deepresearch = get_agent_modules()["run_deepresearch"]
                result = await run_deepresearch(query, mcp_settings=MCP_SETTINGS)
                content = extract_agent_content(result)
                yield {"event": "message", "data": json.dumps({"content": content or "暂未生成有效结果"})}
            except Exception as exc:
                yield {"event": "error", "data": json.dumps({"error": str(exc)})}

        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(event_generator())
