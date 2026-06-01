"""Langfuse observability integration for LangChain/LangGraph tracing (v4 SDK).

Provides full-chain tracing for:
- LLM calls (model, tokens, latency, cost)
- Tool/MCP invocations (input/output, duration)
- LangGraph node transitions (state flow)
- RAG retrieval (query, results, scores)

Langfuse v4 reads credentials from environment variables automatically:
    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

Usage:
    from src.common.langfuse_callback import get_langfuse_handler, get_langfuse_client

    # As LangChain callback
    handler = get_langfuse_handler(trace_name="scenarios", user_id="user_123")
    result = await agent.ainvoke(input, config={"callbacks": [handler]})

    # Direct scoring
    client = get_langfuse_client()
    client.score(trace_id=..., name="relevance", value=0.85)
"""

import os
import sys
from typing import Optional
from functools import lru_cache

from loguru import logger

from src.config.loader import get_str_env, get_bool_env

# ── Compatibility shim ──────────────────────────────────────────────────
# Langfuse v2 SDK imports from langchain.callbacks.base, which no longer
# exists in langchain >= 1.0 (moved to langchain_core.callbacks).
# Patch sys.modules so the import resolves correctly.
try:
    import langchain_core.callbacks as _lc_callbacks
    if "langchain.callbacks" not in sys.modules:
        import types
        _stub = types.ModuleType("langchain.callbacks")
        _stub.base = _lc_callbacks  # type: ignore[attr-defined]
        sys.modules["langchain.callbacks"] = _stub
    if "langchain.callbacks.base" not in sys.modules:
        sys.modules["langchain.callbacks.base"] = _lc_callbacks
except ImportError:
    pass


def _is_langfuse_enabled() -> bool:
    """Check if Langfuse is enabled via environment config."""
    return get_bool_env("LANGFUSE_ENABLED", False)


def _ensure_langfuse_env():
    """Ensure Langfuse env vars are set for the SDK to auto-detect."""
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", get_str_env("LANGFUSE_PUBLIC_KEY", ""))
    os.environ.setdefault("LANGFUSE_SECRET_KEY", get_str_env("LANGFUSE_SECRET_KEY", ""))
    os.environ.setdefault("LANGFUSE_HOST", get_str_env("LANGFUSE_HOST", "http://localhost:3000"))


@lru_cache(maxsize=1)
def get_langfuse_client():
    """Get singleton Langfuse client for direct API calls (scoring, etc.).

    Returns:
        Langfuse client instance, or None if disabled
    """
    if not _is_langfuse_enabled():
        return None

    try:
        _ensure_langfuse_env()
        from langfuse import Langfuse

        client = Langfuse()
        logger.info(f"Langfuse client initialized: {os.environ.get('LANGFUSE_HOST')}")
        return client
    except Exception as e:
        logger.warning(f"Failed to initialize Langfuse client: {e}")
        return None


def get_langfuse_handler(
    trace_name: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[dict] = None,
):
    """Create a Langfuse CallbackHandler for LangChain/LangGraph tracing.

    Args:
        trace_name: Name of the trace (e.g. "scenarios", "deepresearch")
        user_id: User identifier for filtering traces
        session_id: Session/thread ID for grouping traces
        tags: Tags for categorization (e.g. ["production", "芯片选型"])
        metadata: Additional metadata dict

    Returns:
        CallbackHandler instance, or None if Langfuse is disabled
    """
    if not _is_langfuse_enabled():
        return None

    _ensure_langfuse_env()

    # Try official CallbackHandler first (requires langchain compat layer).
    # Fall back to lightweight custom handler that uses Langfuse client API directly.
    try:
        from langfuse.callback import CallbackHandler

        handler = CallbackHandler(
            public_key=os.environ.get("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.environ.get("LANGFUSE_SECRET_KEY"),
            host=os.environ.get("LANGFUSE_HOST"),
            trace_name=trace_name,
            user_id=user_id,
            session_id=session_id,
            tags=tags or [],
            metadata=metadata or {},
        )
        logger.info(f"Langfuse official handler created: trace={trace_name}")
        return handler
    except Exception:
        pass

    # Fallback: use custom handler with direct Langfuse client API
    handler = _create_decorator_handler(trace_name, user_id, session_id, tags, metadata)
    if handler:
        logger.info(f"Langfuse custom handler created: trace={trace_name}")
    else:
        logger.warning(f"Langfuse handler creation failed for trace={trace_name}")
    return handler


def _get_base_callback_handler():
    """Get BaseCallbackHandler class with fallback for different langchain versions."""
    try:
        from langchain_core.callbacks import BaseCallbackHandler
        return BaseCallbackHandler
    except ImportError:
        try:
            from langchain.callbacks.base import BaseCallbackHandler
            return BaseCallbackHandler
        except ImportError:
            return object


_BaseCB = _get_base_callback_handler()


class _LangfuseTraceHandler(_BaseCB):
    """Lightweight handler that uses Langfuse client API directly.
    
    Inherits from langchain_core.BaseCallbackHandler for proper interface compatibility.
    """

    run_inline = False
    raise_error = False
    ignore_llm = False
    ignore_chain = False
    ignore_agent = False
    ignore_retriever = False
    ignore_chat_model = False
    ignore_custom_event = True

    def __init__(self, langfuse_client, trace_name, user_id, session_id, tags, metadata):
        super().__init__()
        self.langfuse = langfuse_client
        self.trace = langfuse_client.trace(
            name=trace_name or "agent",
            user_id=user_id,
            session_id=session_id,
            tags=tags or [],
            metadata=metadata or {},
        )
        self._spans = {}

    def on_llm_start(self, serialized, prompts, **kwargs):
        run_id = kwargs.get("run_id", "")
        inv = kwargs.get("invocation_params") or {}
        model = inv.get("model") or inv.get("model_name") or "llm"
        self._spans[str(run_id)] = self.trace.generation(
            name=model,
            model=model,
            input=prompts,
            metadata={
                "serialized": str(serialized)[:200],
                "stage": kwargs.get("tags", []),
            },
        )

    def on_llm_end(self, response, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        gen = self._spans.pop(run_id, None)
        if gen:
            output = ""
            token_usage = {}

            if response.generations:
                g0 = response.generations[0][0]
                output = str(g0.text) if hasattr(g0, "text") else str(g0)

                # Path 1: message.usage_metadata (streaming with stream_usage=True)
                msg = getattr(g0, "message", None)
                um = getattr(msg, "usage_metadata", None)
                if um and isinstance(um, dict) and um.get("total_tokens"):
                    token_usage = {
                        "prompt_tokens": um.get("input_tokens", 0),
                        "completion_tokens": um.get("output_tokens", 0),
                        "total_tokens": um.get("total_tokens", 0),
                    }

            # Path 2: llm_output.token_usage (block mode)
            if not token_usage:
                llm_output = getattr(response, "llm_output", None) or {}
                token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}

            usage = None
            if token_usage:
                usage = {
                    "input": token_usage.get("prompt_tokens", 0),
                    "output": token_usage.get("completion_tokens", 0),
                    "total": token_usage.get("total_tokens", 0),
                }

            gen.end(output=output, usage=usage, metadata={"status": "completed"})

    def on_retriever_start(self, serialized, query, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        name = serialized.get("name", "retriever") if isinstance(serialized, dict) else "retriever"
        self._spans[run_id] = self.trace.span(
            name=f"retriever:{name}",
            input=str(query)[:500],
            metadata={"stage": "rag_retrieval"},
        )

    def on_retriever_end(self, documents, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        span = self._spans.pop(run_id, None)
        if span:
            span.end(
                output=str(documents)[:1000],
                metadata={"documents_count": len(documents) if hasattr(documents, "__len__") else None},
            )

    def on_chain_start(self, serialized, inputs, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        name = serialized.get("name", "chain") if isinstance(serialized, dict) else "chain"
        self._spans[run_id] = self.trace.span(
            name=name,
            input=str(inputs)[:500],
            metadata={"stage": "graph_chain"},
        )

    def on_chain_end(self, outputs, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(outputs)[:500], metadata={"status": "completed"})

    def on_tool_start(self, serialized, input_str, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        name = serialized.get("name", "tool") if isinstance(serialized, dict) else "tool"
        self._spans[run_id] = self.trace.span(
            name=f"tool:{name}",
            input=input_str[:500],
            metadata={"stage": "tool_call", "tool_name": name},
        )

    def on_tool_end(self, output, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(output)[:500], metadata={"status": "completed"})

    def on_chain_start(self, serialized, inputs, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        name = serialized.get("name", "chain") if isinstance(serialized, dict) else "chain"
        self._spans[run_id] = self.trace.span(name=name, input=str(inputs)[:500])

    def on_chain_end(self, outputs, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(outputs)[:500])

    def on_tool_start(self, serialized, input_str, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        name = serialized.get("name", "tool") if isinstance(serialized, dict) else "tool"
        self._spans[run_id] = self.trace.span(name=f"tool:{name}", input=input_str[:500])

    def on_tool_end(self, output, **kwargs):
        run_id = str(kwargs.get("run_id", ""))
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(output)[:500])

    def on_chain_error(self, error, **kwargs):
        pass

    def on_llm_error(self, error, **kwargs):
        pass

    def on_tool_error(self, error, **kwargs):
        pass


def _create_decorator_handler(trace_name, user_id, session_id, tags, metadata):
    """Create a lightweight Langfuse handler using the client API directly."""
    client = get_langfuse_client()
    if not client:
        return None
    try:
        handler = _LangfuseTraceHandler(client, trace_name, user_id, session_id, tags, metadata)
        logger.debug(f"Langfuse decorator handler created: trace={trace_name}")
        return handler
    except Exception as e:
        logger.warning(f"Failed to create Langfuse decorator handler: {e}")
        return None


def flush_langfuse():
    """Flush pending Langfuse events (call on shutdown)."""
    client = get_langfuse_client()
    if client:
        try:
            client.flush()
            logger.info("Langfuse events flushed")
        except Exception as e:
            logger.warning(f"Langfuse flush error: {e}")
