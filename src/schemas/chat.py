"""Request and response schemas for chat operations."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class ChatRequest(BaseModel):
    """Incoming chat request."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        max_length=8000,
        description="The user's message.",
    )

    max_output_tokens: int | None = Field(
        default=None,
        ge=32,
        le=2000,
        description="Optional maximum output token limit. Cannot exceed the server configured minimum.",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        """Reject messages containing only whitespace."""

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Message cannot be empty.")

        return cleaned


class UsageResponse(BaseModel):
    """Normalised model usage information."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    """Application response for a completed chat request."""

    response: str
    model: str
    usage: UsageResponse
    request_id: str | None = None