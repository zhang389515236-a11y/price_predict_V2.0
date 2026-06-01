from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class AgentType(str, Enum):
    DEFAULT = "default"
    DEEP_RESEARCH = "deep_research"
    SCENARIOS = "scenarios"


class ChatRequest(BaseModel):
    message: str = Field(..., description="User message content")
    thread_id: Optional[str] = Field(None, description="Conversation thread ID")
    agent_type: AgentType = Field(AgentType.DEFAULT, description="Agent type to use")
    scenario: Optional[str] = Field(None, description="Scenario name for scenarios agent")
    mcp_settings: Optional[dict] = Field(None, description="MCP server settings")


class ChatResponse(BaseModel):
    thread_id: str
    content: str
    finish_reason: str = "stop"
    agent_type: AgentType = AgentType.DEFAULT
