"""
XM Iron - 芯片AI预测系统
FastAPI Server 主入口
"""
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from loguru import logger

from deps import SCENARIO_ROUTER_MAP, MCP_SETTINGS, build_agent_query, extract_agent_content, get_agent_modules
from observability import trace_web_request
from response_format import build_explainable_response
from src.common.langfuse_callback import flush_langfuse
from routers import deepresearch, scenarios, analysis

app = FastAPI(title="芯片AI预测系统", version="1.0.0")

# Templates
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

# Register routers
app.include_router(deepresearch.router)
app.include_router(scenarios.router)
app.include_router(analysis.router)

# In-memory session store
chat_sessions: dict = {}

# Mock admin data
admin_data = [
    {
        "id": 1,
        "name": "价格预测_DDR5_合约价_Model1",
        "model": "ModelPriceForward",
        "status": "运行中",
        "created_at": "2025-02-17 10:48",
        "actions": ["详情", "暂停"],
    },
    {
        "id": 2,
        "name": "供需分析_AI芯片_服务器需求",
        "model": "ModelDemandForward",
        "status": "运行中",
        "created_at": "2024-10-01 15:19:59",
        "actions": ["详情", "暂停"],
    },
    {
        "id": 3,
        "name": "产能分析_晶圆代工_先进制程",
        "model": "ModelSupplyForward",
        "status": "运行中",
        "created_at": "2025-02-01 12:32:45",
        "actions": ["详情", "暂停"],
    },
]


# ── Pages ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """前端聊天页面"""
    return templates.TemplateResponse(request, "chat.html")


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    """后台管理页面"""
    return templates.TemplateResponse(request, "admin.html")


# ── Unified chat endpoint (routes to correct router) ─────────────────────

@app.post("/api/chat/new")
async def new_chat():
    """创建新对话"""
    session_id = str(uuid.uuid4())
    chat_sessions[session_id] = {
        "id": session_id,
        "messages": [],
        "created_at": datetime.now().isoformat(),
    }
    return {"session_id": session_id}


@app.post("/api/chat/send")
async def send_message(request: Request):
    """统一聊天入口 — 按场景路由到对应 Router 逻辑"""
    data = await request.json()
    session_id = data.get("session_id", "")
    message = (data.get("message") or "").strip()
    scenario = data.get("scenario", "价格预测")

    if not session_id or session_id not in chat_sessions:
        return {"status": "error", "error": "会话不存在或缺少会话ID"}

    if not message:
        return {"status": "error", "error": "消息不能为空"}

    # Save user message
    chat_sessions[session_id]["messages"].append({
        "role": "user",
        "content": message,
        "timestamp": datetime.now().isoformat(),
    })

    router_type = SCENARIO_ROUTER_MAP.get(scenario, "scenarios")
    query = build_agent_query(message, scenario)
    started_at = time.perf_counter()

    with trace_web_request(
        name=f"web-{router_type}",
        session_id=session_id,
        tags=[router_type, scenario, "web"],
        metadata={"scenario": scenario, "session_id": session_id, "message_preview": message[:120]},
    ) as langfuse_handler:
        try:
            modules = get_agent_modules()
            if router_type == "deepresearch":
                result = await modules["run_deepresearch"](query, mcp_settings=MCP_SETTINGS, callbacks=[langfuse_handler] if langfuse_handler else None)
                content = extract_agent_content(result)
            elif router_type == "analysis":
                from routers.analysis import _run_fast_analysis
                content = await _run_fast_analysis(message, scenario)
            else:
                result = await modules["run_scenarios"](query, mcp_settings=MCP_SETTINGS, callbacks=[langfuse_handler] if langfuse_handler else None)
                content = extract_agent_content(result)

            if langfuse_handler is not None:
                try:
                    langfuse_handler.update_current_trace(
                        metadata={
                            "scenario": scenario,
                            "router_type": router_type,
                            "session_id": session_id,
                            "message_preview": message[:120],
                            "result_preview": (content or "")[:200],
                        }
                    )
                except Exception:
                    pass
        except Exception as exc:
            logger.error(f"Agent error: {exc}")
            error_msg = f"Agent 调用失败: {exc}"
            chat_sessions[session_id]["messages"].append({
                "role": "assistant",
                "content": error_msg,
                "timestamp": datetime.now().isoformat(),
                "status": "error",
            })
            return {"status": "error", "error": error_msg}
        finally:
            flush_langfuse()

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    ai_response = content or "暂未生成有效结果，请稍后重试。"

    chat_sessions[session_id]["messages"].append({
        "role": "assistant",
        "content": ai_response,
        "timestamp": datetime.now().isoformat(),
        "scenario": scenario,
        "agent_type": router_type,
        "status": "success",
        "elapsed_ms": elapsed_ms,
    })

    return build_explainable_response(
        ai_response,
        scenario=scenario,
        message=message,
        agent_type=router_type,
        elapsed_ms=elapsed_ms,
    ) | {"session_id": session_id}


@app.get("/api/chat/history/{session_id}")
async def get_history(session_id: str):
    """获取对话历史"""
    if session_id not in chat_sessions:
        return {"error": "会话不存在"}
    return chat_sessions[session_id]


@app.get("/api/metrics/summary")
async def metrics_summary():
    """简易运行指标，供前端/运维查看。"""
    total_sessions = len(chat_sessions)
    total_messages = sum(len(s.get("messages", [])) for s in chat_sessions.values())
    assistant_messages = sum(
        1 for s in chat_sessions.values() for m in s.get("messages", []) if m.get("role") == "assistant"
    )
    error_messages = sum(
        1 for s in chat_sessions.values() for m in s.get("messages", []) if m.get("status") == "error"
    )
    scenario_counts = {}
    for session in chat_sessions.values():
        for msg in session.get("messages", []):
            scenario = msg.get("scenario")
            if scenario:
                scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
    return {
        "total_sessions": total_sessions,
        "total_messages": total_messages,
        "assistant_messages": assistant_messages,
        "error_messages": error_messages,
        "scenario_counts": scenario_counts,
    }


@app.post("/api/admin/audit")
async def write_audit_log(request: Request):
    """简单审计入口，记录关键操作。"""
    body = await request.json()
    entry = {
        "id": str(uuid.uuid4()),
        "actor": body.get("actor", "system"),
        "action": body.get("action", "unknown"),
        "resource": body.get("resource", "unknown"),
        "detail": body.get("detail", {}),
        "created_at": datetime.now().isoformat(),
    }
    admin_data.append({
        "id": len(admin_data) + 1,
        "name": f"审计记录_{entry['action']}",
        "model": "audit-log",
        "status": "已记录",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "actions": ["详情"],
        "audit": entry,
    })
    return {"success": True, "entry": entry}


@app.get("/api/admin/audit")
async def list_audit_logs(page: int = 1, page_size: int = 10):
    """获取审计记录列表。"""
    audit_rows = [item for item in admin_data if item.get("model") == "audit-log"]
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "data": audit_rows[start:end],
        "total": len(audit_rows),
        "page": page,
        "page_size": page_size,
    }


# ── Admin endpoints ──────────────────────────────────────────────────────

@app.get("/api/admin/data")
async def get_admin_data(page: int = 1, page_size: int = 10):
    """获取后台数据列表"""
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "data": admin_data[start:end],
        "total": len(admin_data),
        "page": page,
        "page_size": page_size,
    }


@app.delete("/api/admin/data/{data_id}")
async def delete_data(data_id: int):
    """删除数据"""
    global admin_data
    admin_data = [d for d in admin_data if d["id"] != data_id]
    return {"success": True}


@app.post("/api/admin/data/{data_id}/action")
async def data_action(data_id: int, request: Request):
    """执行数据操作（详情、暂停等）"""
    body = await request.json()
    action = body.get("action")
    data_item = next((d for d in admin_data if d["id"] == data_id), None)

    if not data_item:
        return {"error": "数据不存在"}

    if action == "暂停":
        data_item["status"] = "已暂停"
    elif action == "启动":
        data_item["status"] = "运行中"

    return {"success": True, "data": data_item}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=5001, reload=True)
