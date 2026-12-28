"""Application configuration"""

from enum import Enum
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMService(str, Enum):
    """Supported LLM Providers"""

    GEMINI = "gemini"
    OPENAI = "openai"


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider selection
    llm_service: LLMService = LLMService.GEMINI

    # gemini config
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    # openai config
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-astra"

    # shared llm config
    timeout_seconds: float = 45.0
    max_output_tokens: int = 500

@lru_cache
def get_settings() -> Settings:
    """Returned cached application settings"""

    return Settings()