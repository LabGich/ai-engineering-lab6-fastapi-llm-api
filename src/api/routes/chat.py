"""HTTP endpoints for AI chat operations."""

import json
import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import StreamingResponse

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


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def create_chat(
    payload: ChatRequest,
    request: Request,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Generate a complete response from the configured LLM."""

    settings = request.app.state.settings

    max_output_tokens = (
        payload.max_output_tokens
        if payload.max_output_tokens is not None
        else settings.max_output_tokens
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
    request: Request,
    service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    """Stream generated text using Server-Sent Events."""

    settings = request.app.state.settings

    max_output_tokens = (
        payload.max_output_tokens
        if payload.max_output_tokens is not None
        else settings.max_output_tokens
    )

    async def event_stream():
        try:
            async for chunk in service.stream(
                message=payload.message,
                max_output_tokens=max_output_tokens,
            ):
                yield (
                    "event: token\n"
                    f"data: {json.dumps({'delta': chunk})}\n\n"
                )

            yield (
                "event: done\n"
                f"data: {json.dumps({'completed': True})}\n\n"
            )

        except LLMRateLimitError:
            yield (
                "event: error\n"
                f"data: {json.dumps({'code': 'rate_limited', 'message': 'AI service is temporarily rate-limiting requests.'})}\n\n"
            )

        except LLMUnavailableError:
            yield (
                "event: error\n"
                f"data: {json.dumps({'code': 'unavailable', 'message': 'AI service is temporarily unavailable.'})}\n\n"
            )

        except LLMProviderError:
            logger.exception("AI streaming request failed.")

            yield (
                "event: error\n"
                f"data: {json.dumps({'code': 'provider_error', 'message': 'AI response could not be completed.'})}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )