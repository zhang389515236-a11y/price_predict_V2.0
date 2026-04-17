from typing import Any, Dict, Optional

from langchain_openai import ChatOpenAI

from common.config import settings


# Allowed LLM configuration keys to prevent unexpected parameters from being passed
# to LLM constructors
ALLOWED_LLM_CONFIG_KEYS = {
    # Common LLM configuration keys
    "model",
    "api_key",
    "base_url",
    "api_base",
    "max_retries",
    "timeout",
    "max_tokens",
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "n",
    "streaming",
    "logprobs",
    "echo",
    "best_of",
    "logit_bias",
    "user",
    "seed",
    # SSL and HTTP client settings
    "verify_ssl",
    "http_client",
    "http_async_client",
    "extra_body",
    # Token limit for context compression (removed before passing to LLM)
    "token_limit",
    # Default headers
    "default_headers",
    "default_query",
}


class CustomChatOpenAI(ChatOpenAI):
    """自定义ChatOpenAI，支持通过extra_body传递thinking参数。"""

    thinking_enabled: Optional[bool] = None  # 可选：定义一个类属性来控制

    @property
    def _default_params(self) -> Dict[str, Any]:
        # 获取父类的默认参数
        default_params = super()._default_params

        # 准备要注入的额外请求体参数
        extra_body_dict = default_params.get("extra_body", {})
        # 将你的 thinking 配置合并进去
        # 这里可以根据 thinking_enabled 属性动态设置，目前硬编码为开启
        if settings.llm_enable_thinking:
            extra_body_dict.update({"thinking": {"type": "enabled"}})
        else:
            extra_body_dict.update({"thinking": {"type": "disabled"}})
        extra_body_dict.update({"max_tokens": settings.llm_max_tokens})
        # 将更新后的字典赋回给 extra_body 参数
        default_params["extra_body"] = extra_body_dict
        return default_params
