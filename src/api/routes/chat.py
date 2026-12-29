"""HTTP endpoints for AI chat operations."""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import StreamingResponse

from src.core.config import Settings
from src.providers.base import (
    LLMProviderError,
    LLMRateLimitError,
    LLMUnavailableError,
)
from src.schemas.chat import (
    ChatRequest,
    ChatResponse,
    UsageResponse,
)
from src.services.chat_service import ChatService


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


def get_chat_service(request: Request) -> ChatService:
    """Retrieve the application chat service."""

    return request.app.state.chat_service


def get_settings(request: Request) -> Settings:
    """Retrieve application settings"""

    return request.app.state.settings


def resolve_max_output_tokens(payload: ChatRequest, settings: Settings) -> int:
    """Resolve and validate the requested output token limit"""

    max_output_tokens = (
        payload.max_output_tokens
        if payload.max_output_tokens is not None
        else settings.max_output_tokens
    )

    if max_output_tokens > settings.max_output_tokens:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=("Requested max_output_tokens exceeds the configured server limit."),
        )

    return max_output_tokens


def create_sse_event(event: str, data: dict) -> str:
    """Format a Server-Sent Event"""

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


def handle_provider_error(exc: Exception) -> tuple[str, str]:
    """Convert provider exceptions into safe SSE error details"""

    if isinstance(exc, LLMRateLimitError):
        return (
            "rate limited",
            "AI Service is temporarily rate-limiting requests"
        )

    if isinstance(exc, LLMUnavailableError):
        return (
            "unavailable",
            "AI Service is temporarily unavailable"
        )

    return (
        "provider_error",
        "AI response could not be completed"
    )


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def create_chat(
    payload: ChatRequest,
    service: ChatService = Depends(get_chat_service),
    settings: Settings = Depends(get_settings)
) -> ChatResponse:
    """Generate a complete response from the configured LLM."""

    max_output_tokens = resolve_max_output_tokens(
        payload,
        settings
    )

    try:
        result = await service.generate(
            message=payload.message,
            max_output_tokens=max_output_tokens,
        )

    except LLMRateLimitError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is temporarily rate-limiting requests.",
        ) from None

    except LLMUnavailableError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is temporarily unavailable.",
        ) from None

    except LLMProviderError:
        logger.exception("AI provider request failed.")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate an AI response.",
        ) from None

    return ChatResponse(
        response=result.text,
        model=result.model,
        usage=UsageResponse(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
        ),
        request_id=result.request_id,
    )


@router.post(
    "/stream",
    response_class=StreamingResponse,
)
async def stream_chat(
    payload: ChatRequest,
    service: ChatService = Depends(get_chat_service),
    settings: Settings = Depends(get_settings)
) -> StreamingResponse:
    """Stream generated text using Server-Sent Events."""

    max_output_tokens = resolve_max_output_tokens(
        payload,
        settings
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for chunk in service.stream(
                message=payload.message,
                max_output_tokens=max_output_tokens,
            ):
                yield create_sse_event(
                    "token",
                    {"delta": chunk}
                )

            yield create_sse_event(
                "done",
                {"completed": True}
            )

        except (
            LLMRateLimitError,
            LLMUnavailableError,
            LLMProviderError
        ) as exc:

            if isinstance(exc, LLMProviderError) and not isinstance(
                exc, (LLMRateLimitError, LLMUnavailableError)
            ):
                logger.exception("AI streaming request failed")

            code, message = handle_provider_error(exc)

            yield create_sse_event(
                "error",
                {
                    "code": code,
                    "message": message
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )