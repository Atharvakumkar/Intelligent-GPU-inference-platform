import asyncio
import logging
import time
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status

from services.api_gateway.security import verify_api_key_and_rate_limit
from shared.config import Settings, get_settings
from shared.logging import configure_logging
from shared.schemas import (
    ComplexityLevel,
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
    version="0.1.0",
    description="Unified API Gateway for complexity-aware multi-model GPU inference routing.",
)


async def execute_inference_pipeline(
    request_id: str,
    payload: InferenceRequest,
) -> tuple[str, RoutingMetadata]:
    """Temporary stub pipeline; replaced by Classifier + Routing Engine in Phases 4-5."""
    start = time.perf_counter()
    await asyncio.sleep(0.01)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    metadata = RoutingMetadata(
        complexity=ComplexityLevel.MODERATE,
        selected_tier=ModelTier.MEDIUM,
        model_name="stub-medium-placeholder",
        fallback_used=False,
        latency_ms=latency_ms,
        estimated_cost_usd=0.0,
    )
    output = f"[stub-response:{request_id}] Received prompt ({len(payload.prompt)} chars)."
    return output, metadata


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
    """Accept an inference request, validate it, enforce timeout, and return routed output."""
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
            execute_inference_pipeline(request_id=request_id, payload=payload),
            timeout=app_settings.request_timeout_seconds,
        )
    except TimeoutError as exc:
        logger.error("Inference request timed out", extra={"request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Inference request timed out.",
        ) from exc

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Selected-Model"] = metadata.model_name
    response.headers["X-Routing-Tier"] = metadata.selected_tier.value

    logger.info(
        "Inference request completed",
        extra={
            "request_id": request_id,
            "context": {
                "selected_tier": metadata.selected_tier.value,
                "model_name": metadata.model_name,
                "latency_ms": metadata.latency_ms,
                "fallback_used": metadata.fallback_used,
            },
        },
    )

    return InferenceResponse(
        request_id=request_id,
        output=output,
        metadata=metadata,
    )
