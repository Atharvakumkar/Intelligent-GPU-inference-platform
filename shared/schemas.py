from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ComplexityLevel(StrEnum):
    SIMPLE = "Simple"
    MODERATE = "Moderate"
    COMPLEX = "Complex"


class ModelTier(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class RoutingPreference(StrEnum):
    COST_OPTIMIZED = "cost_optimized"
    BALANCED = "balanced"
    LOW_LATENCY = "low_latency"


class InferenceRequest(BaseModel):
    """Client-facing inference request payload with strict validation bounds."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="Input text prompt to classify and route for inference.",
    )
    max_tokens: int = Field(
        default=256,
        ge=1,
        le=2048,
        description="Maximum number of tokens to generate.",
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for generation.",
    )
    routing_preference: RoutingPreference = Field(
        default=RoutingPreference.BALANCED,
        description="Optional optimization hint for the routing engine.",
    )

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return cleaned


class ClassificationResult(BaseModel):
    """Validated structured output produced by the isolated LLM request classifier."""

    model_config = ConfigDict(extra="forbid")

    complexity: ComplexityLevel
    recommended_tier: ModelTier
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., min_length=1, max_length=300)


class RoutingMetadata(BaseModel):
    """Transparent routing, latency, and cost metadata returned with each response."""

    complexity: ComplexityLevel
    selected_tier: ModelTier
    model_name: str
    fallback_used: bool = False
    latency_ms: float = Field(..., ge=0.0)
    estimated_cost_usd: float = Field(..., ge=0.0)


class InferenceResponse(BaseModel):
    """Standardized response returned by the API Gateway."""

    request_id: str
    output: str
    metadata: RoutingMetadata


class HealthResponse(BaseModel):
    """Liveness and readiness response payload."""

    status: str
    service: str
    environment: str
