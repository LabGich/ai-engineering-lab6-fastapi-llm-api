"""Application service for AI chat operations."""

from collections.abc import AsyncIterator

from src.providers.base import (
    GenerationResult,
    LLMProvider,
)


class ChatService:
    """Coordinate application-level chat operations."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def generate(
        self,
        message: str,
        max_output_tokens: int,
    ) -> GenerationResult:
        """Generate a complete AI response."""

        return await self.provider.generate(
            prompt=message,
            max_output_tokens=max_output_tokens,
        )

    async def stream(
        self,
        message: str,
        max_output_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream generated response chunks."""

        async for chunk in self.provider.stream(
            prompt=message,
            max_output_tokens=max_output_tokens,
        ):
            yield chunk

    async def close(self) -> None:
        """Release provider resources"""

        await self.provider.close()