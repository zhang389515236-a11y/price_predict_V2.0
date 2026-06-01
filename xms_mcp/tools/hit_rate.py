from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

from pydantic import Field

from main import mcp
from tools.data import (
    search_by_similarity,
    search_by_catalog,
    select_catalog_with_llm,
    select_index_codes_with_llm,
    format_index_info,
)


def _build_test_cases(start_date: datetime, end_date: datetime) -> list[dict[str, Any]]:
    return [
        {
            "query": "芯片月度出货量",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "芯片周度产能利用率",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "芯片月度产量",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "芯片价格指数",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "芯片库存数据",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "晶圆产能数据",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "存储芯片报价",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "GPU芯片价格走势",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "半导体设备出货量",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
        {
            "query": "芯片",
            "start_time": start_date.strftime("%Y-%m-%d"),
            "end_time": end_date.strftime("%Y-%m-%d"),
        },
    ]


async def _test_single_case(test_case: dict[str, Any]) -> dict[str, Any]:
    query = test_case["query"]
    start_time = test_case["start_time"]
    end_time = test_case["end_time"]

    result: dict[str, Any] = {
        "query": query,
        "start_time": start_time,
        "end_time": end_time,
        "similarity_count": 0,
        "catalog_count": 0,
        "selected_codes": [],
        "similarity_codes": [],
        "catalog_codes": [],
        "similarity_hit_count": 0,
        "catalog_hit_count": 0,
        "both_hit_count": 0,
        "hit_rate": 0.0,
        "overlap_count": 0,
        "union_count": 0,
        "similarity_only_count": 0,
        "catalog_only_count": 0,
        "overlap_rate": 0.0,
        "error": None,
    }

    try:
        similarity_task, (l1_name, l2_name, l3_name) = await asyncio.gather(
            search_by_similarity(query, start_time, end_time),
            select_catalog_with_llm(query),
        )

        catalog_task = await search_by_catalog(
            l1_name, l2_name, l3_name, start_time, end_time
        )

        similarity_text = format_index_info(similarity_task)
        catalog_text = format_index_info(catalog_task)

        result["similarity_count"] = len(similarity_task.get("data", []))
        result["catalog_count"] = len(catalog_task.get("data", []))

        if not similarity_text and not catalog_text:
            result["error"] = "no_data"
            return result

        selected_codes = await select_index_codes_with_llm(
            query, similarity_text, catalog_text
        )
        result["selected_codes"] = selected_codes

        similarity_codes = {
            item.get("indexCode", "")
            for item in similarity_task.get("data", [])
            if item.get("indexCode")
        }
        catalog_codes = {
            item.get("indexCode", "")
            for item in catalog_task.get("data", [])
            if item.get("indexCode")
        }

        result["similarity_codes"] = sorted(similarity_codes)
        result["catalog_codes"] = sorted(catalog_codes)

        overlap = similarity_codes & catalog_codes
        union = similarity_codes | catalog_codes
        similarity_only = similarity_codes - catalog_codes
        catalog_only = catalog_codes - similarity_codes

        result["overlap_count"] = len(overlap)
        result["union_count"] = len(union)
        result["similarity_only_count"] = len(similarity_only)
        result["catalog_only_count"] = len(catalog_only)
        result["overlap_rate"] = (len(overlap) / len(union) * 100) if len(union) > 0 else 0.0

        for code in selected_codes:
            in_similarity = code in similarity_codes
            in_catalog = code in catalog_codes

            if in_similarity:
                result["similarity_hit_count"] += 1
            if in_catalog:
                result["catalog_hit_count"] += 1
            if in_similarity and in_catalog:
                result["both_hit_count"] += 1

        if len(selected_codes) > 0:
            result["hit_rate"] = (
                result["similarity_hit_count"] + result["catalog_hit_count"]
            ) / (len(selected_codes) * 2) * 100

    except Exception as exc:  # pragma: no cover
        result["error"] = str(exc)

    return result


@mcp.tool()
async def hit_rate_test(
    days: int = Field(default=90, description="Lookback days if start/end not provided"),
    start_time: str | None = Field(default=None, description="YYYY-MM-DD"),
    end_time: str | None = Field(default=None, description="YYYY-MM-DD"),
) -> dict[str, Any]:
    """Run hit-rate test via MCP and return summary + details."""
    if start_time and end_time:
        start_date = datetime.strptime(start_time, "%Y-%m-%d")
        end_date = datetime.strptime(end_time, "%Y-%m-%d")
    else:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

    test_cases = _build_test_cases(start_date, end_date)

    results: list[dict[str, Any]] = []
    for case in test_cases:
        results.append(await _test_single_case(case))
        await asyncio.sleep(1)

    total_similarity_hit = sum(r["similarity_hit_count"] for r in results)
    total_catalog_hit = sum(r["catalog_hit_count"] for r in results)
    total_selected = sum(len(r["selected_codes"]) for r in results)

    total_similarity_candidates = sum(len(r["similarity_codes"]) for r in results)
    total_catalog_candidates = sum(len(r["catalog_codes"]) for r in results)
    total_overlap_candidates = sum(r["overlap_count"] for r in results)
    total_union_candidates = sum(r["union_count"] for r in results)
    total_similarity_only_candidates = sum(r["similarity_only_count"] for r in results)
    total_catalog_only_candidates = sum(r["catalog_only_count"] for r in results)

    summary = {
        "total_tests": len(results),
        "total_similarity_hit": total_similarity_hit,
        "total_catalog_hit": total_catalog_hit,
        "total_selected": total_selected,
        "similarity_rate": (total_similarity_hit / total_selected * 100) if total_selected > 0 else 0.0,
        "catalog_rate": (total_catalog_hit / total_selected * 100) if total_selected > 0 else 0.0,
        "total_similarity_candidates": total_similarity_candidates,
        "total_catalog_candidates": total_catalog_candidates,
        "total_overlap_candidates": total_overlap_candidates,
        "total_union_candidates": total_union_candidates,
        "total_similarity_only_candidates": total_similarity_only_candidates,
        "total_catalog_only_candidates": total_catalog_only_candidates,
        "overall_overlap_rate": (total_overlap_candidates / total_union_candidates * 100)
        if total_union_candidates > 0
        else 0.0,
    }

    return {"summary": summary, "details": results}