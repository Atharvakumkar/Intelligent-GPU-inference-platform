from pydantic import BaseModel, Field

from shared.schemas import ComplexityLevel, ModelTier


class ModelTierConfig(BaseModel):
    """Static configuration and cost/SLO profile for a single model tier."""

    tier: ModelTier
    model_name: str
    endpoint_url: str
    capability_rank: int = Field(..., ge=1, le=3)
    cost_per_1k_tokens_usd: float = Field(..., gt=0.0)
    target_p95_latency_ms: float = Field(..., gt=0.0)
    max_queue_depth: int = Field(..., ge=1)


class TierTelemetry(BaseModel):
    """Real-time operational metrics for a model tier (from Redis/DCGM/Prometheus)."""

    tier: ModelTier
    healthy: bool = True
    queue_depth: int = Field(default=0, ge=0)
    gpu_utilization_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    vram_utilization_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    p95_latency_ms: float = Field(default=100.0, ge=0.0)


class RoutingDecision(BaseModel):
    """Auditable decision produced by the Intelligent Routing Engine."""

    selected_tier: ModelTier
    model_name: str
    endpoint_url: str
    complexity: ComplexityLevel
    score: float = Field(..., ge=0.0, le=1.0)
    fallback_used: bool = False
    estimated_cost_usd: float = Field(..., ge=0.0)
    candidate_scores: dict[str, float] = Field(default_factory=dict)
    reason: str


def default_tier_configs() -> dict[ModelTier, ModelTierConfig]:
    """Default Qwen 2.5 tier profiles aligned with our GCP L4/T4 architecture."""
    return {
        ModelTier.SMALL: ModelTierConfig(
            tier=ModelTier.SMALL,
            model_name="Qwen2.5-3B-Instruct-AWQ",
            endpoint_url="http://vllm-small:8001",
            capability_rank=1,
            cost_per_1k_tokens_usd=0.00015,
            target_p95_latency_ms=400.0,
            max_queue_depth=30,
        ),
        ModelTier.MEDIUM: ModelTierConfig(
            tier=ModelTier.MEDIUM,
            model_name="Qwen2.5-7B-Instruct-AWQ",
            endpoint_url="http://vllm-medium:8002",
            capability_rank=2,
            cost_per_1k_tokens_usd=0.00045,
            target_p95_latency_ms=900.0,
            max_queue_depth=20,
        ),
        ModelTier.LARGE: ModelTierConfig(
            tier=ModelTier.LARGE,
            model_name="Qwen2.5-14B-Instruct-AWQ",
            endpoint_url="http://vllm-large:8003",
            capability_rank=3,
            cost_per_1k_tokens_usd=0.00120,
            target_p95_latency_ms=2000.0,
            max_queue_depth=10,
        ),
    }
