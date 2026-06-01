from functools import lru_cache

from loguru import logger
from langchain_openai import ChatOpenAI

from src.config.loader import get_str_env, get_int_env


@lru_cache(maxsize=4)
def _create_llm(llm_type: str) -> ChatOpenAI:
    """Create and cache LLM instance by type."""
    base_url = get_str_env("LLM_BASE_URL", "https://api.openai.com/v1")
    api_key = get_str_env("LLM_API_KEY", "")
    temperature = float(get_str_env("LLM_TEMPERATURE", "0.7"))

    if llm_type == "streaming":
        model = get_str_env("LLM_STREAMING_MODEL", "gpt-4o")
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            streaming=True,
            max_tokens=get_int_env("LLM_STREAMING_MAX_TOKENS", 4096),
            stream_usage=True,
        )
    else:  # block
        model = get_str_env("LLM_BLOCK_MODEL", "gpt-4o")
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            streaming=False,
            max_tokens=get_int_env("LLM_BLOCK_MAX_TOKENS", 4096),
        )


def get_llm_by_type(llm_type: str) -> ChatOpenAI:
    """Get LLM instance by type.
    
    Args:
        llm_type: "streaming" or "block"
    
    Returns:
        ChatOpenAI instance
    """
    logger.debug(f"Getting LLM instance for type: {llm_type}")
    return _create_llm(llm_type)


def get_llm_token_limit_by_agent(agent_name: str) -> int:
    """Get token limit for a specific agent.
    
    Args:
        agent_name: Name of the agent
    
    Returns:
        Token limit value, 0 means no limit
    """
    from src.config.agents import AGENT_TOKEN_LIMIT
    return AGENT_TOKEN_LIMIT.get(agent_name, 0)
