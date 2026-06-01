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
    "data_processing",
    "prediction",
    "report",
    "suggested",
]

# Define agent-LLM mapping
AGENT_LLM_MAP: dict[AgentName, LLMType] = {
    "coordinator": "block",
    "planner": "streaming",
    "researcher": "block",
    "analyst": "block",
    "reporter": "streaming",
    "data_processing": "block",
    "prediction": "block",
    "report": "streaming",
    "suggested": "block",
}

AGENT_TOKEN_LIMIT: dict[AgentName, int] = {
    "coordinator": get_int_env("TOKEN_LIMIT_COORDINATOR"),
    "planner": get_int_env("TOKEN_LIMIT_PLANNER", 7000),
    "researcher": get_int_env("TOKEN_LIMIT_RESEARCHER"),
    "analyst": get_int_env("TOKEN_LIMIT_ANALYST"),
    "reporter": get_int_env("TOKEN_LIMIT_REPORTER"),
    "data_processing": get_int_env("TOKEN_LIMIT_DATA_PROCESSING"),
    "prediction": get_int_env("TOKEN_LIMIT_PREDICTION"),
    "report": get_int_env("TOKEN_LIMIT_REPORT"),
    "suggested": get_int_env("TOKEN_LIMIT_SUGGESTED"),
}
