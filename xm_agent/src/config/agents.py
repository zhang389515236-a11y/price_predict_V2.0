from typing import Literal

from src.config.loader import get_int_env

# Define available LLM types
LLMType = Literal["streaming", "block"]
AgentName = Literal[
    "coordinator",
    "planner",
    "researcher",
    "analyst",
    "reporter",
    "predict_reasoning",
    "predict_report",
    "suggested",
]

# Define agent-LLM mapping
AGENT_LLM_MAP: dict[AgentName, LLMType] = {
    "coordinator": "block",
    "planner": "streaming",
    "researcher": "block",
    "analyst": "block",
    "reporter": "streaming",
    "predict_reasoning": "block",
    "predict_report": "streaming",
    "suggested": "block",
}

AGENT_TOKEN_LIMIT: dict[AgentName, int] = {
    "coordinator": get_int_env("TOKEN_LIMIT_COORDINATOR"),
    "planner": get_int_env("TOKEN_LIMIT_PLANNER", 7000),
    "researcher": get_int_env("TOKEN_LIMIT_RESEARCHER"),
    "analyst": get_int_env("TOKEN_LIMIT_ANALYST"),
    "reporter": get_int_env("TOKEN_LIMIT_REPORTER"),
    "predict_reasoning": get_int_env("TOKEN_LIMIT_PREDICT_REASONING"),
    "predict_report": get_int_env("TOKEN_LIMIT_PREDICT_REPORT"),
    "suggested": get_int_env("TOKEN_LIMIT_SUGGESTED"),
}
