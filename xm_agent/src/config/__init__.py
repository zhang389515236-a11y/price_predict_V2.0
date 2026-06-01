import os
from pathlib import Path
from dotenv import load_dotenv

app_env = os.environ.get("XMSCHAIN_AGENT_ENV", "dev")
assert app_env in ("dev", "prod", "test", "local"), (
    f'Invalid APP_ENV environment value: "{app_env}"'
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / f".env.{app_env}")
