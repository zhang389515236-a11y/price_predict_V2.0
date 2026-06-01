"""Web-layer observability helpers for XM Iron.

This module adds lightweight Langfuse tracing for the FastAPI layer without
changing the existing Agent/MCP execution flow.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

from loguru import logger

from src.common.langfuse_callback import get_langfuse_handler


@contextmanager
def trace_web_request(
    *,
    name: str,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[dict] = None,
) -> Iterator[object]:
    """Create a best-effort Langfuse trace for a web request.

    The context manager never blocks the request flow if Langfuse is disabled
    or fails to initialize.
    """
    handler = get_langfuse_handler(
        trace_name=name,
        user_id=user_id,
        session_id=session_id,
        tags=tags or [],
        metadata=metadata or {},
    )

    try:
        yield handler
    except Exception as exc:
        if handler is not None:
            try:
                handler.update_current_trace(
                    metadata={**(metadata or {}), "error": str(exc)[:500]}
                )
            except Exception:
                pass
        raise
    finally:
        if handler is not None:
            try:
                handler.update_current_trace(metadata=metadata or {})
            except Exception:
                pass
