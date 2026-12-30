import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from services.api_gateway.security import verify_api_key_and_rate_limit
from services.classifier.classifier import RequestClassifier
from services.model_serving.vllm_client import VLLMClient
from services.routing_engine.engine import IntelligentRoutingEngine, NoAvailableModelError
from services.routing_engine.models import RoutingDecision
from shared.config import Settings, get_settings
from shared.logging import configure_logging
from shared.postgres_store import PostgresStore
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
    """Initialize and cleanly tear down Redis, PostgreSQL, and vLLM HTTP pools."""
    app_settings = get_settings()
    redis_client = Redis.from_url(app_settings.redis_url)
    postgres_store = PostgresStore(
        database_url=app_settings.postgres_url,
        pool_size=app_settings.postgres_pool_size,
    )
    await postgres_store.init_schema()

    vllm_http_client = httpx.AsyncClient(timeout=app_settings.vllm_timeout_seconds)
    vllm_client = VLLMClient(
        timeout_seconds=app_settings.vllm_timeout_seconds,
        api_key=app_settings.vllm_api_key,
        http_client=vllm_http_client,
    )

    application.state.redis_client = redis_client
    application.state.redis_store = RedisStore(
        client=redis_client,
        state_ttl_seconds=app_settings.redis_state_ttl_seconds,
        result_ttl_seconds=app_settings.redis_result_ttl_seconds,
        telemetry_ttl_seconds=app_settings.redis_telemetry_ttl_seconds,
    )
    application.state.postgres_store = postgres_store
    application.state.vllm_http_client = vllm_http_client
    application.state.vllm_client = vllm_client
    try:
        yield
    finally:
        await vllm_http_client.aclose()
        await redis_client.aclose()
        await postgres_store.close()


app = FastAPI(
    title="Intelligent Multi-Model GPU Inference Platform",
    version="0.5.0",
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


def get_postgres_store(request: Request) -> PostgresStore:
    """Return the application's shared PostgresStore instance."""
    store: PostgresStore | None = getattr(request.app.state, "postgres_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL store is not initialized.",
        )
    return store


def get_vllm_client(request: Request) -> VLLMClient:
    """Return the application's shared VLLMClient instance."""
    client: VLLMClient | None = getattr(request.app.state, "vllm_client", None)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="vLLM client is not initialized.",
        )
    return client


def resolve_tier_endpoint(tier: ModelTier, app_settings: Settings) -> str:
    """Map a model tier to its configured vLLM endpoint URL."""
    endpoints = {
        ModelTier.SMALL: app_settings.vllm_small_url,
        ModelTier.MEDIUM: app_settings.vllm_medium_url,
        ModelTier.LARGE: app_settings.vllm_large_url,
    }
    return endpoints[tier]


async def dispatch_to_model_tier(
    request_id: str,
    decision: RoutingDecision,
    payload: InferenceRequest,
    endpoint_url: str,
    vllm_client: VLLMClient,
) -> str:
    """Dispatch inference request to the selected tier's OpenAI-compatible vLLM endpoint."""
    return await vllm_client.generate(
        request_id=request_id,
        endpoint_url=endpoint_url,
        model_name=decision.model_name,
        prompt=payload.prompt,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
    )


async def _safe_audit_log(
    postgres_store: PostgresStore,
    *,
    request_id: str,
    complexity: str,
    selected_tier: str,
    model_name: str,
    routing_preference: str,
    fallback_used: bool,
    status_value: str,
    prompt_length: int,
    max_tokens: int,
    latency_ms: float,
    estimated_cost_usd: float,
    routing_score: float = 0.0,
    error_message: str | None = None,
) -> None:
    """Persist an audit record to PostgreSQL without failing the caller on transient DB errors."""
    try:
        await postgres_store.log_request(
            request_id=request_id,
            complexity=complexity,
            selected_tier=selected_tier,
            model_name=model_name,
            routing_preference=routing_preference,
            fallback_used=fallback_used,
            status=status_value,
            prompt_length=prompt_length,
            max_tokens=max_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            routing_score=routing_score,
            error_message=error_message,
        )
    except (SQLAlchemyError, OSError) as exc:
        logger.error(
            "Failed to write PostgreSQL audit log",
            extra={
                "request_id": request_id,
                "context": {"error": str(exc)},
            },
        )


async def execute_inference_pipeline(
    request_id: str,
    payload: InferenceRequest,
    app_settings: Settings,
    redis_store: RedisStore,
    postgres_store: PostgresStore,
    vllm_client: VLLMClient,
) -> tuple[str, RoutingMetadata]:
    """Classify prompt, route via live Redis telemetry, dispatch to vLLM, and audit in Postgres."""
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
    last_decision: RoutingDecision | None = None

    for _attempt in range(max_attempts):
        try:
            decision = routing_engine.select_model(
                request_id=request_id,
                classification=classification,
                telemetry_map=telemetry_map,
                prompt=payload.prompt,
                max_tokens=payload.max_tokens,
                preference=payload.routing_preference,
                visited_tiers=visited_tiers,
            )
        except NoAvailableModelError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            await _safe_audit_log(
                postgres_store,
                request_id=request_id,
                complexity=classification.complexity.value,
                selected_tier="none",
                model_name="none",
                routing_preference=payload.routing_preference.value,
                fallback_used=bool(visited_tiers),
                status_value=RequestStatus.FAILED.value,
                prompt_length=len(payload.prompt),
                max_tokens=payload.max_tokens,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
                error_message=str(exc)[:500],
            )
            raise

        last_decision = decision
        endpoint_url = resolve_tier_endpoint(decision.selected_tier, app_settings)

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
                endpoint_url=endpoint_url,
                vllm_client=vllm_client,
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
            await _safe_audit_log(
                postgres_store,
                request_id=request_id,
                complexity=decision.complexity.value,
                selected_tier=decision.selected_tier.value,
                model_name=decision.model_name,
                routing_preference=payload.routing_preference.value,
                fallback_used=decision.fallback_used,
                status_value=RequestStatus.COMPLETED.value,
                prompt_length=len(payload.prompt),
                max_tokens=payload.max_tokens,
                latency_ms=latency_ms,
                estimated_cost_usd=decision.estimated_cost_usd,
                routing_score=decision.score,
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
                        "endpoint_url": endpoint_url,
                        "error": str(exc),
                    },
                },
            )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    await _safe_audit_log(
        postgres_store,
        request_id=request_id,
        complexity=classification.complexity.value,
        selected_tier=last_decision.selected_tier.value if last_decision else "none",
        model_name=last_decision.model_name if last_decision else "none",
        routing_preference=payload.routing_preference.value,
        fallback_used=True,
        status_value=RequestStatus.FAILED.value,
        prompt_length=len(payload.prompt),
        max_tokens=payload.max_tokens,
        latency_ms=latency_ms,
        estimated_cost_usd=0.0,
        error_message=str(last_error)[:500] if last_error else "Unknown dispatch error",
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
    postgres_store: Annotated[PostgresStore, Depends(get_postgres_store)],
) -> HealthResponse:
    """Readiness probe verifying both Redis and PostgreSQL connectivity."""
    try:
        redis_ok = await redis_store.ping()
    except (RedisError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis dependency is unreachable.",
        ) from exc

    if not redis_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis ping returned false.",
        )

    try:
        postgres_ok = await postgres_store.ping()
    except (SQLAlchemyError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL dependency is unreachable.",
        ) from exc

    if not postgres_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL ping returned false.",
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


@app.get("/v1/audit/{request_id}", tags=["Analytics"])
async def get_audit_record(
    request_id: str,
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    postgres_store: Annotated[PostgresStore, Depends(get_postgres_store)],
) -> dict[str, Any]:
    """Return the durable PostgreSQL audit log record for a specific request_id."""
    record = await postgres_store.get_request_log(request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit record for '{request_id}' not found.",
        )
    return record


@app.get("/v1/analytics/summary", tags=["Analytics"])
async def get_analytics_summary(
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    postgres_store: Annotated[PostgresStore, Depends(get_postgres_store)],
) -> dict[str, Any]:
    """Return aggregate request counts, fallback rate, latency, and cost by tier."""
    return await postgres_store.get_analytics_summary()


@app.post("/v1/infer", response_model=InferenceResponse, tags=["Inference"])
async def infer(
    payload: InferenceRequest,
    response: Response,
    _api_key: Annotated[str, Depends(verify_api_key_and_rate_limit)],
    app_settings: Annotated[Settings, Depends(get_settings)],
    redis_store: Annotated[RedisStore, Depends(get_redis_store)],
    postgres_store: Annotated[PostgresStore, Depends(get_postgres_store)],
    vllm_client: Annotated[VLLMClient, Depends(get_vllm_client)],
) -> InferenceResponse:
    """Accept an inference request, classify, route to vLLM, and audit in Postgres."""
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
                postgres_store=postgres_store,
                vllm_client=vllm_client,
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
