from typing import Any, List

from loguru import logger
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage


class ContextManager:
    """Manages conversation context to prevent token overflow.
    
    Compresses messages by truncating older messages while preserving
    the most recent ones and any system messages.
    """

    def __init__(
        self,
        token_limit: int,
        preserve_prefix_message_count: int = 3,
    ):
        self.token_limit = token_limit
        self.preserve_prefix_count = preserve_prefix_message_count

    def _estimate_tokens(self, messages: List[BaseMessage]) -> int:
        """Rough token estimation: ~4 chars per token for mixed CJK/English."""
        total = 0
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            total += len(content) // 3 + 1
        return total

    def compress_messages(self, state: dict) -> dict:
        """Compress messages to fit within token limit.
        
        Strategy:
        1. Always keep system messages
        2. Keep the first N messages (preserve_prefix_count)
        3. Keep the most recent messages
        4. Drop middle messages if over limit
        """
        messages: List[BaseMessage] = state.get("messages", [])
        if not messages:
            return state

        estimated_tokens = self._estimate_tokens(messages)
        if self.token_limit <= 0 or estimated_tokens <= self.token_limit:
            return state

        logger.info(
            f"Context compression triggered: ~{estimated_tokens} tokens "
            f"exceeds limit {self.token_limit}"
        )

        # Separate system messages (always keep)
        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        non_system = [m for m in messages if not isinstance(m, SystemMessage)]

        if len(non_system) <= self.preserve_prefix_count + 2:
            # Too few messages to compress
            return state

        # Keep prefix and recent messages, drop middle
        prefix = non_system[: self.preserve_prefix_count]
        recent_count = max(2, len(non_system) // 3)
        recent = non_system[-recent_count:]

        compressed = system_msgs + prefix + recent

        logger.info(
            f"Compressed {len(messages)} messages -> {len(compressed)} messages"
        )
        return {"messages": compressed}


def validate_message_content(messages: List[Any]) -> List[Any]:
    """Validate and sanitize message content.
    
    Ensures all messages have valid content that can be sent to LLM.
    
    Args:
        messages: List of LangChain messages
    
    Returns:
        List of validated messages
    """
    validated = []
    for msg in messages:
        if msg is None:
            continue

        content = getattr(msg, "content", None)
        if content is None:
            # Skip messages with None content
            logger.warning(f"Skipping message with None content: {type(msg).__name__}")
            continue

        # Ensure content is string
        if not isinstance(content, str):
            try:
                msg.content = str(content)
            except Exception as e:
                logger.warning(f"Failed to convert message content to string: {e}")
                continue

        validated.append(msg)

    return validated
