"""
Shared dependencies for routers — MCP config, agent imports, utility functions.
"""
import os
import sys
from pathlib import Path
from functools import lru_cache

ROOT_DIR = Path(__file__).resolve().parents[1]
XM_AGENT_DIR = ROOT_DIR / "xm_agent"
if str(XM_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(XM_AGENT_DIR))


# MCP 服务配置 —— 指向 xms_mcp HTTP 服务
MCP_BASE_URL = os.getenv("MCP_BASE_URL", "http://127.0.0.1:8000/mcp")

MCP_SETTINGS = {
    "servers": {
        "xms_mcp": {
            "transport": "streamable_http",
            "url": MCP_BASE_URL,
            "timeout": 60,
            "sse_read_timeout": 120,
            "enabled_tools": [
                {
                    "node": "researcher",
                    "tools": [
                        "fetch_data",
                        "fetch_knowledge",
                        "fetch_graph",
                        "fetch_background",
                        "draw_chart",
                    ],
                },
                {
                    "node": "data_processing",
                    "tools": [
                        "fetch_data",
                        "fetch_knowledge",
                        "fetch_graph",
                    ],
                },
                {
                    "node": "prediction",
                    "tools": [
                        "fetch_data",
                        "model_choice",
                        "model_predict",
                        "fetch_knowledge",
                        "fetch_graph",
                    ],
                },
            ],
        }
    }
}


# Scenario → Router mapping (used by frontend unified endpoint)
SCENARIO_ROUTER_MAP = {
    "价格预测": "scenarios",
    "供需分析": "analysis",
    "产能分析": "analysis",
    "库存分析": "analysis",
    "行业报告": "deepresearch",
}


def build_agent_query(message: str, scenario: str) -> str:
    """Build agent query with scenario-specific prefix."""
    scenario_prefix = {
        "价格预测": "请基于芯片行业价格预测场景回答：",
        "供需分析": "请基于芯片行业供需分析场景回答：",
        "产能分析": "请基于芯片行业产能分析场景回答：",
        "库存分析": "请基于芯片行业库存分析场景回答：",
        "行业报告": "请输出芯片行业深度研究/行业报告：",
    }
    prefix = scenario_prefix.get(scenario, "请基于芯片行业场景回答：")
    return f"{prefix}\n{message}"


def extract_agent_content(result: dict) -> str:
    """Extract content string from agent result dict."""
    if not result:
        return ""

    final_report = result.get("final_report")
    if final_report:
        return str(final_report)

    messages = result.get("messages") or []
    if messages:
        last_message = messages[-1]
        content = getattr(last_message, "content", last_message)
        if isinstance(content, list):
            return "\n".join(str(item) for item in content)
        return str(content)

    return ""


@lru_cache(maxsize=1)
def get_agent_modules() -> dict:
    """Lazy-load agent modules to avoid import-time side effects."""
    from main import run_deepresearch, run_scenarios
    from src.llms.llm import get_llm_by_type
    return {
        "run_deepresearch": run_deepresearch,
        "run_scenarios": run_scenarios,
        "get_llm_by_type": get_llm_by_type,
    }
