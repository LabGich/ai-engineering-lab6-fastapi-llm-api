
"""Google Gemini implementation using the OpenAI SDK."""

from collections.abc import AsyncIterator
import logging

import openai
from openai import AsyncOpenAI

from app.providers.base import (
    GenerationResult,
    LLMProviderError,
    LLMRateLimitError,
    LLMUnavailableError,
)


logger = logging.getLogger(__name__)


SYSTEM_INSTRUCTIONS = """You are a helpful AI assistant.

                         Provide clear, accurate and well-structured responses.
                         Use practical examples when appropriate.
                         If you are uncertain about an answer, communicate that uncertainty.
                         Do not invent facts or claim to have performed actions you have not performed.
                     """


class GeminiProvider:
    """Generate responses using Google's Gemini API via the OpenAI SDK."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.model = model

        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=self.BASE_URL,
            timeout=timeout_seconds,
            max_retries=2,
        )

    async def generate(
        self,
        prompt: str,
        max_output_tokens: int,
    ) -> GenerationResult:

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_INSTRUCTIONS,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                max_tokens=max_output_tokens,
            )

            usage = response.usage

            return GenerationResult(
                text=response.choices[0].message.content or "",
                model=self.model or response.model,
                input_tokens=(
                    usage.prompt_tokens if usage else 0
                ),
                output_tokens=(
                    usage.completion_tokens if usage else 0
                ),
                total_tokens=(
                    usage.total_tokens if usage else 0
                ),
                request_id=response.id,
            )

        except openai.RateLimitError as exc:
            logger.warning("Gemini rate limit reached.")
            raise LLMRateLimitError(
                "The model provider is rate-limiting requests."
            ) from exc

        except (
            openai.APITimeoutError,
            openai.APIConnectionError,
        ) as exc:
            logger.error("Unable to connect to Gemini.")
            raise LLMUnavailableError(
                "The model provider is temporarily unavailable."
            ) from exc

        except openai.APIStatusError as exc:
            logger.error(
                "Gemini returned HTTP status %s.",
                exc.status_code,
            )
            raise LLMProviderError(
                "The model provider rejected the request."
            ) from exc

        except openai.APIError as exc:
            logger.exception("Gemini SDK error.")
            raise LLMProviderError(
                "The model request failed."
            ) from exc

    async def stream(
        self,
        prompt: str,
        max_output_tokens: int,
    ) -> AsyncIterator[str]:

        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_INSTRUCTIONS,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                max_tokens=max_output_tokens,
                stream=True,
            )

            completed = False

            async for chunk in stream:

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                if choice.delta.content:
                    yield choice.delta.content

                if choice.finish_reason is not None:
                    completed = True

                    if choice.finish_reason == "content_filter":
                        raise LLMProviderError(
                            "The model stream was stopped by a content filter."
                        )

            if not completed:
                raise LLMProviderError(
                    "The model stream ended before completion."
                )

        except openai.RateLimitError as exc:
            raise LLMRateLimitError(
                "The model provider is rate-limiting requests."
            ) from exc

        except (
            openai.APITimeoutError,
            openai.APIConnectionError,
        ) as exc:
            raise LLMUnavailableError(
                "The model provider is temporarily unavailable."
            ) from exc

        except openai.APIStatusError as exc:
            raise LLMProviderError(
                "The model provider rejected the request."
            ) from exc

        except openai.APIError as exc:
            raise LLMProviderError(
                "The streaming request failed."
            ) from exc

    async def close(self) -> None:
        """Close the underlying asynchronous SDK client."""

        await self._client.close()
