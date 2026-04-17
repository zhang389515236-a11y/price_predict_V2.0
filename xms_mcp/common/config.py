import os

from pydantic_settings import BaseSettings


app_env = os.environ.get("XMSCHAIN_MCP_ENV", "dev")
assert app_env in ("dev", "prod", "test", "local"), (
    f'Invalid APP_ENV environment value: "{app_env}"'
)


class Settings(BaseSettings):
    project_name: str = "xmschain-mcp"
    project_version: str = "1.0.0"

    # 预测模型配置
    predict_url: str = ""
    predict_max_wait: int = 300
    predict_state_check_interval: int = 5

    # 结构化数据配置
    structured_data_url: str = ""
    structured_data_max_wait: int = 60
    structured_data_top: int = 5
    
    # 知识库配置
    knowledge_url: str = ""
    knowledge_max_wait: int = 180
    knowledge_base_top: int = 5
    knowledge_graph_score: float = 0.45
    knowledge_graph_size: int = 3
    knowledge_graph_current: int = 1
    knowledge_bg_base_top: int = 3
    knowledge_bg_graph_size: int = 3
    knowledge_bg_graph_current: int = 1
    knowledge_graph_props_key: list = []
    knowledge_enable_base_summary: bool = False
    knowledge_enable_graph_summary: bool = False

    # 图表配置
    chart_url: str = ""
    chart_max_wait: int = 30

    # LLM配置
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_enable_thinking: bool = False
    llm_max_tokens: int = 4096

    # 日志配置
    log_output_type: str = "stdout"  # stdout, file
    log_level: str = "INFO"
    log_file_path: str = "logs/xmschain_mcp.log"
    log_file_max_size: int = 50  # MB
    log_file_backup_count: int = 10

    model_config = {
        "env_file": f".env.{app_env}",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


settings = Settings()
