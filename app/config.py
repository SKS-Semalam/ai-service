from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    internal_api_key: str = "test-internal-key"
    ninerouter_api_key: str = ""
    ninerouter_base_url: str = "http://localhost:20128/v1"
    ninerouter_model: str = "gemini/gemini-2.5-flash"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    llm_timeout_seconds: float = 20.0
    ml_model_version: str = "rf-v1"
    storage_db_path: str = "data/ai_service.db"
    backend_api_url: str = ""
    backend_order_endpoint: str = "/api/v1/orders"
    backend_api_key: str = ""
    backend_timeout_seconds: float = 10.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
