import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from services.api_gateway.security import verify_api_key_and_rate_limit
from services.classifier.classifier import RequestClassifier
from services.routing_engine.engine import IntelligentRoutingEngine, NoAvailableModelError
from services.routing_engine.models import RoutingDecision
from shared.config import Settings, get_settings
from shared.logging import configure_logging
from shared.redis_store import RedisStore, RequestStatus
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

routing_engine = IntelligentRoutingEngine()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize and cleanly tear down shared Redis connection pool."""
    app_settings = get_settings()
    redis_client = Redis.from_url(app_settings.redis_url)
    application.state.redis_client = redis_client
    application.state.redis_store = RedisStore(
        client=redis_client,
        state_ttl_seconds=app_settings.redis_state_ttl_seconds,
        result_ttl_seconds=app_settings.redis_result_ttl_seconds,
        telemetry_ttl_seconds=app_settings.redis_telemetry_ttl_seconds,
    )
    try:
        yield
    finally:
        await redis_client.aclose()


app = FastAPI(
    title="Intelligent Multi-Model GPU Inference Platform",
    version="0.3.0",
    description="Unified API Gateway for complexity-aware multi-model GPU inference routing.",
    lifespan=lifespan,
)


def get_redis_store(request: Request) -> RedisStore:
    """Return the application's shared RedisStore instance."""
    store: RedisStore | None = getattr(request.app.state, "redis_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis store is not initialized.",
        )
    return store


async def dispatch_to_model_tier(
    request_id: str,
    decision: RoutingDecision,
    payload: InferenceRequest,
) -> str:
    """Dispatch request to selected tier (replaced by real/mock vLLM HTTP calls in Phase 8)."""
    await asyncio.sleep(0.01)
    return (
        f"[{decision.model_name} | {request_id}] "
        f"Processed {decision.complexity.value} prompt ({len(payload.prompt)} chars)."
    )


async def execute_inference_pipeline(
    request_id: str,
    payload: InferenceRequest,
    app_settings: Settings,
    redis_store: RedisStore,
) -> tuple[str, RoutingMetadata]:
    """Classify prompt, read live Redis telemetry, route, track state, and dispatch."""
    start = time.perf_counter()

    classifier = RequestClassifier(
        mode=app_settings.classifier_mode,
        endpoint_url=app_settings.classifier_endpoint_url,
        model_name=app_settings.classifier_model_name,
        timeout_seconds=app_settings.classifier_timeout_seconds,
    )
    classification = await classifier.classify(request_id=request_id, prompt=payload.prompt)
    telemetry_map = await redis_store.get_all_tier_telemetry()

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

        await redis_store.enqueue_request(
            request_id=request_id,
            tier=decision.selected_tier,
            payload={
                "max_tokens": payload.max_tokens,
                "temperature": payload.temperature,
            },
        )
        await redis_store.dequeue_request(decision.selected_tier)
        await redis_store.set_request_state(
            request_id=request_id,
            status=RequestStatus.PROCESSING,
            selected_tier=decision.selected_tier,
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
            await redis_store.set_request_state(
                request_id=request_id,
                status=RequestStatus.COMPLETED,
                selected_tier=decision.selected_tier,
                extra={"model_name": decision.model_name},
            )
            await redis_store.store_temp_result(
                request_id=request_id,
                result_payload={
                    "output": output,
                    "metadata": metadata.model_dump(mode="json"),
                },
            )
            return output, metadata
        except (RuntimeError, TimeoutError, OSError) as exc:
            last_error = exc
            routing_engine.circuit_breaker.record_failure(decision.selected_tier)
            visited_tiers.add(decision.selected_tier)
            await redis_store.set_request_state(
                request_id=request_id,
                status=RequestStatus.FAILED,
                selected_tier=decision.selected_tier,
                extra={"error": str(exc)[:200]},
            )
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
    redis_store: Annotated[RedisStore, Depends(get_redis_store)],
) -> HealthResponse:
    """Readiness probe verifying Redis connectivity."""
    try:
        is_alive = await redis_store.ping()
    except (RedisError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis dependency is unreachable.",
        ) from exc

    if not is_alive:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis ping returned false.",
        )

    return HealthResponse(
        status="ready",
        service="api-gateway",
        environment=app_settings.app_env,
    )


@app.get("/v1/requests/{request_id}", tags=["Inference"])
async def get_request_status(
    request_id: str,
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    redis_store: Annotated[RedisStore, Depends(get_redis_store)],
) -> dict[str, Any]:
    """Return current Redis lifecycle state and temporary cached result for a request."""
    state = await redis_store.get_request_state(request_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Request '{request_id}' not found or expired.",
        )
    result = await redis_store.get_temp_result(request_id)
    return {"state": state, "result": result}


@app.post("/v1/infer", response_model=InferenceResponse, tags=["Inference"])
async def infer(
    payload: InferenceRequest,
    response: Response,
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    app_settings: Annotated[Settings, Depends(get_settings)],
    redis_store: Annotated[RedisStore, Depends(get_redis_store)],
) -> InferenceResponse:
    """Accept an inference request, classify, route via live Redis telemetry, and respond."""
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
                redis_store=redis_store,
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
