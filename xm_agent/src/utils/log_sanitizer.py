def sanitize_feedback(feedback: str) -> str:
    """Sanitize feedback content for logging."""
    if not feedback:
        return ""
    return feedback


def sanitize_log_input(log_input: str, max_length: int = 200) -> str:
    """Sanitize log input content."""
    if not log_input:
        return ""
    if len(log_input) > max_length:
        return log_input[:max_length] + "..."
    return log_input


def sanitize_tool_name(tool_name: str) -> str:
    """Sanitize tool name for logging."""
    if not tool_name:
        return "unknown"
    return tool_name
