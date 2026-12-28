"""Main FastAPI application."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from src.api.routes.chat import router as chat_router
from src.core.config import get_settings
from src.providers.factory import create_llm_provider
from src.services.chat_service import ChatService

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise application resources."""

    settings = get_settings()

    provider = create_llm_provider(settings)

    app.state.settings = settings
    app.state.chat_service = ChatService(provider=provider)

    logger.info("Application started with LLM Provider: %s", settings.llm_service.value)

    # provider = OpenAIProvider(
    #     api_key=settings.openai_api_key.get_secret_value(),
    #     model=settings.openai_model,
    #     timeout_seconds=settings.openai_timeout_seconds,
    # )

    app.state.settings = settings
    app.state.chat_service = ChatService(
        provider=provider,
    )

    yield

    await provider.close()


app = FastAPI(
    title="FastAPI LLM API",
    description="A structured backend for integrating hosted LLMs.",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(
    chat_router,
    prefix="/api/v1",
)


@app.get(
    "/health",
    tags=["Health"],
)
async def health_check():
    """Check application process availability."""

    return {
        "status": "healthy",
        "service": "fastapi-llm-api",
    }