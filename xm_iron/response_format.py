"""Helpers for standardizing chip-industry analysis responses.

This module keeps the existing request flow unchanged while adding a
consistent, enterprise-friendly response structure for the frontend and
API consumers.
"""
from __future__ import annotations

from typing import Any, Optional


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def build_explainable_response(
    content: str,
    *,
    scenario: str,
    message: str,
    agent_type: str,
    elapsed_ms: int,
    trace_id: Optional[str] = None,
) -> dict:
    """Normalize free-form content into a structured response payload."""
    clean_content = _extract_text(content) or "暂未生成有效结果，请稍后重试。"

    sections = {
        "summary": "",
        "key_points": [],
        "data_sources": [],
        "risk_notes": [],
        "recommendations": [],
    }

    lines = [line.strip() for line in clean_content.splitlines() if line.strip()]
    current_key = None
    buffer = []
    mapping = {
        "结论": "summary",
        "核心结论": "summary",
        "依据": "key_points",
        "关键点": "key_points",
        "数据来源": "data_sources",
        "来源": "data_sources",
        "风险": "risk_notes",
        "风险提示": "risk_notes",
        "建议": "recommendations",
        "行动建议": "recommendations",
    }

    for line in lines:
        matched = False
        for prefix, key in mapping.items():
            if line.startswith(f"{prefix}：") or line.startswith(f"{prefix}:"):
                matched = True
                if current_key and buffer:
                    text = "；".join(buffer).strip("；")
                    if current_key == "summary":
                        sections[current_key] = text
                    else:
                        sections[current_key].append(text)
                current_key = key
                buffer = [line.split("：", 1)[-1].split(":", 1)[-1].strip()]
                break
        if not matched:
            buffer.append(line)

    if current_key and buffer:
        text = "；".join(buffer).strip("；")
        if current_key == "summary":
            sections[current_key] = text
        else:
            sections[current_key].append(text)

    if not sections["summary"]:
        sections["summary"] = clean_content

    if not sections["key_points"]:
        sections["key_points"] = [
            f"场景：{scenario}",
            f"输入：{message[:120]}",
            f"处理链路：{agent_type}",
        ]

    if not sections["data_sources"]:
        if scenario == "价格预测":
            sections["data_sources"] = ["芯片价格数据", "供需信号", "库存变化", "Agent 工具调用结果"]
        elif scenario in {"供需分析", "产能分析", "库存分析"}:
            sections["data_sources"] = ["供需/产能/库存数据", "Agent 工具调用结果", "历史对话上下文"]
        elif scenario == "行业报告":
            sections["data_sources"] = ["行业知识库", "研报/公告/新闻数据", "检索结果", "Agent 研究链路"]

    if not sections["risk_notes"]:
        sections["risk_notes"] = [
            "结果仍可能受上游数据质量和时效性影响。",
            "若工具调用失败，建议重新请求或切换简化分析路径。",
        ]

    if not sections["recommendations"]:
        sections["recommendations"] = [
            "结合最新数据继续观察趋势。",
            "必要时使用后台管理页检查数据状态。",
        ]

    return {
        "status": "success",
        "scenario": scenario,
        "agent_type": agent_type,
        "content": clean_content,
        "response": clean_content,
        "elapsed_ms": elapsed_ms,
        "trace_id": trace_id,
        "structured": sections,
    }
