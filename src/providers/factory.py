"""Factory for creating LLM Providers"""

import logging

from src.core.config import LLMService, Settings, get_settings
from src.providers.base import LLMProvider, LLMProviderError
from src.providers.gemini_provider import GeminiProvider
from src.providers.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)

def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """
        Create an LLM provider based on the application configuration

        Args:
            settings: optional application settings
                defaults to cached application settings

        Returns:
            an initialized LLM provider

        Raises:
            LLMProviderError: if the provider is unsupported or
            its required config is missing
    
    """

    settings = settings or get_settings()

    if settings.llm_service == LLMService.GEMINI:

        if not settings.gemini_api_key:
            raise LLMProviderError("GEMINI_API_KEY required when LLM_SERVICE=gemini")

        logger.info("Initializing Gemini provider")

        return GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            timeout_seconds=settings.timeout_seconds
        )

    if settings.llm_service == LLMService.OPENAI:

        if not settings.openai_api_key:
            raise LLMProviderError("OPENAI_API_KEY required when LLM_SERVICE=openai")

        logger.info("Initializing OpenAI provider")

        return OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            timeout_seconds=settings.timeout_seconds
        )

    raise LLMProviderError(f"Unsupported LLM provider: {settings.llm_service}")