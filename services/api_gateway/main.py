import asyncio
import logging
import time
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status

from services.api_gateway.security import verify_api_key_and_rate_limit
from services.classifier.classifier import RequestClassifier
from services.routing_engine.engine import IntelligentRoutingEngine, NoAvailableModelError
from services.routing_engine.models import RoutingDecision, TierTelemetry
from shared.config import Settings, get_settings
from shared.logging import configure_logging
from shared.schemas import (
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ModelTier,
    RoutingMetadata,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("api_gateway")

app = FastAPI(
    title="Intelligent Multi-Model GPU Inference Platform",
    version="0.2.0",
    description="Unified API Gateway for complexity-aware multi-model GPU inference routing.",
)

routing_engine = IntelligentRoutingEngine()


def get_tier_telemetry() -> dict[ModelTier, TierTelemetry]:
    """Return current tier telemetry (backed by Redis + DCGM in Phases 6 & 13)."""
    return {
        ModelTier.SMALL: TierTelemetry(
            tier=ModelTier.SMALL,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=15.0,
            vram_utilization_pct=30.0,
            p95_latency_ms=150.0,
        ),
        ModelTier.MEDIUM: TierTelemetry(
            tier=ModelTier.MEDIUM,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=20.0,
            vram_utilization_pct=35.0,
            p95_latency_ms=400.0,
        ),
        ModelTier.LARGE: TierTelemetry(
            tier=ModelTier.LARGE,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=20.0,
            vram_utilization_pct=40.0,
            p95_latency_ms=900.0,
        ),
    }


async def dispatch_to_model_tier(
    request_id: str,
    decision: RoutingDecision,
    payload: InferenceRequest,
) -> str:
    """Dispatch request to selected tier (replaced by Redis queue + vLLM in Phases 6 & 8)."""
    await asyncio.sleep(0.01)
    return (
        f"[{decision.model_name} | {request_id}] "
        f"Processed {decision.complexity.value} prompt ({len(payload.prompt)} chars)."
    )


async def execute_inference_pipeline(
    request_id: str,
    payload: InferenceRequest,
    app_settings: Settings,
) -> tuple[str, RoutingMetadata]:
    """Classify prompt, score eligible tiers, and dispatch with bounded fallback."""
    start = time.perf_counter()

    classifier = RequestClassifier(
        mode=app_settings.classifier_mode,
        endpoint_url=app_settings.classifier_endpoint_url,
        model_name=app_settings.classifier_model_name,
        timeout_seconds=app_settings.classifier_timeout_seconds,
    )
    classification = await classifier.classify(request_id=request_id, prompt=payload.prompt)
    telemetry_map = get_tier_telemetry()

    visited_tiers: set[ModelTier] = set()
    max_attempts = 2
    last_error: Exception | None = None

    for _attempt in range(max_attempts):
        decision = routing_engine.select_model(
            request_id=request_id,
            classification=classification,
            telemetry_map=telemetry_map,
            prompt=payload.prompt,
            max_tokens=payload.max_tokens,
            preference=payload.routing_preference,
            visited_tiers=visited_tiers,
        )

        try:
            output = await dispatch_to_model_tier(
                request_id=request_id,
                decision=decision,
                payload=payload,
            )
            routing_engine.circuit_breaker.record_success(decision.selected_tier)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            metadata = RoutingMetadata(
                complexity=decision.complexity,
                selected_tier=decision.selected_tier,
                model_name=decision.model_name,
                fallback_used=decision.fallback_used,
                latency_ms=latency_ms,
                estimated_cost_usd=decision.estimated_cost_usd,
            )
            return output, metadata
        except (RuntimeError, TimeoutError, OSError) as exc:
            last_error = exc
            routing_engine.circuit_breaker.record_failure(decision.selected_tier)
            visited_tiers.add(decision.selected_tier)
            logger.warning(
                "Model tier dispatch failed; attempting fallback",
                extra={
                    "request_id": request_id,
                    "context": {
                        "failed_tier": decision.selected_tier.value,
                        "error": str(exc),
                    },
                },
            )

    raise NoAvailableModelError(
        f"Inference failed after {max_attempts} attempts: {last_error}"
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    app_settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Liveness probe endpoint."""
    return HealthResponse(
        status="ok",
        service="api-gateway",
        environment=app_settings.app_env,
    )


@app.get("/ready", response_model=HealthResponse, tags=["Health"])
async def readiness_check(
    app_settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Readiness probe endpoint."""
    return HealthResponse(
        status="ready",
        service="api-gateway",
        environment=app_settings.app_env,
    )


@app.post("/v1/infer", response_model=InferenceResponse, tags=["Inference"])
async def infer(
    payload: InferenceRequest,
    response: Response,
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    app_settings: Annotated[Settings, Depends(get_settings)],
) -> InferenceResponse:
    """Accept an inference request, classify, route, and return the response."""
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    logger.info(
        "Inference request accepted",
        extra={
            "request_id": request_id,
            "context": {
                "prompt_length": len(payload.prompt),
                "max_tokens": payload.max_tokens,
                "routing_preference": payload.routing_preference.value,
            },
        },
    )

    try:
        output, metadata = await asyncio.wait_for(
            execute_inference_pipeline(
                request_id=request_id,
                payload=payload,
                app_settings=app_settings,
            ),
            timeout=app_settings.request_timeout_seconds,
        )
    except TimeoutError as exc:
        logger.error("Inference request timed out", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Inference request timed out.",
        ) from exc
    except NoAvailableModelError as exc:
        logger.error("No healthy model tier available", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No healthy model tier is currently available.",
        ) from exc

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Selected-Model"] = metadata.model_name
    response.headers["X-Routing-Tier"] = metadata.selected_tier.value

    logger.info(
        "Inference request completed",
        extra={
            "request_id": request_id,
            "context": {
                "complexity": metadata.complexity.value,
                "selected_tier": metadata.selected_tier.value,
                "model_name": metadata.model_name,
                "latency_ms": metadata.latency_ms,
                "fallback_used": metadata.fallback_used,
                "estimated_cost_usd": metadata.estimated_cost_usd,
            },
        },
    )

    return InferenceResponse(
        request_id=request_id,
        output=output,
        metadata=metadata,
    )
