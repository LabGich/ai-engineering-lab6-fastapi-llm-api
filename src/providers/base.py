"""Common interfaces and result models for LLM providers."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenerationResult:
    """Normalised text generation result."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    request_id: str | None


class LLMProviderError(Exception):
    """Base exception for model provider failures."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the provider rate-limits requests."""


class LLMUnavailableError(LLMProviderError):
    """Raised when the provider cannot be reached."""


class LLMProvider(Protocol):
    """Contract required by the application service."""

    async def generate(
        self,
        prompt: str,
        max_output_tokens: int,
    ) -> GenerationResult:
        ...

    def stream(
        self,
        prompt: str,
        max_output_tokens: int,
    ) -> AsyncIterator[str]:
        ...

    async def close(self) -> None:
        ...