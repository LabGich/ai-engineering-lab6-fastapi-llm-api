"""Application configuration"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr
    gemini_model: str

    ## for openai
    # openai_api_key: SecretStr
    # openai_model: str

    # openai_timeout_seconds: float = 45.0


    gemini_timeout_seconds: float = 45.0
    max_output_tokens: int = 500

    @lru_cache
    def get_settings() -> Settings:
        """Returned cached application settings"""

        return Settings()