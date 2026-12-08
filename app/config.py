from functools import lru_cache
from pathlib import Path
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_SERVICE_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_FILE = _SERVICE_ROOT / ".env"


class Settings(BaseSettings):
    internal_api_key: str = "test-internal-key"
    ninerouter_api_key: str = ""
    ninerouter_base_url: str = "http://localhost:20128/v1"
    ninerouter_model: str = "gemini/gemini-2.5-flash"
    cosmos_api_key: str = ""
    cosmos_base_url: str = "https://api.cosmosin.io/v1"
    cosmos_model: str = "deepseek-v4-flash"
    deepseek_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    llm_timeout_seconds: float = 20.0
    ml_model_version: str = "rf-v1"
    intent_model_path: str = ""
    intent_model_sha256: str = ""

    model_config = SettingsConfigDict(env_file=str(_DEFAULT_ENV_FILE), env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="after")
    def _resolve_cosmos_model_alias(self) -> "Settings":
        if self.deepseek_model.strip() and self.cosmos_model == "deepseek-v4-flash":
            self.cosmos_model = self.deepseek_model.strip()
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
